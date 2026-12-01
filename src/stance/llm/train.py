"""QLoRA fine-tuning and zero/few-shot evaluation runs; each (config, seed) is logged to runs.jsonl.

Selection: only the 555-row selection dev (slice 'dev') is scored during training, every
`eval_every` optimizer steps, for early stopping on Macro-F1. Other slices (e.g. the Dhoroni
Bengali news proxy) are scored ONCE after training with the best adapter and reported under
`dev_slices`; they never influence which step is kept.

Records: the selection result is written (run.json + one runs.jsonl line, record_stage
'selection', dev_slices {} and dev_slices_pending listing the extra slices) BEFORE the extra
slices are scored, so a failure there cannot lose a finished run. Once they are scored, run.json
is rewritten and a second line with the same run_id / config_id / seed / timestamp and
record_stage 'final' is appended; readers keep the LAST line per run (stance.report.latest_per_seed
keeps the last per (config_id, seed)). A run without extra slices writes one 'final' line.
An extra slice that runs out of GPU memory even at batch size 1 is recorded as
{'oom': True, ...} (provenance and truncation, no metrics) instead of aborting the run.
"""

from __future__ import annotations

import json
import logging
import math
import time
import uuid
from collections.abc import Mapping
from datetime import datetime
from functools import partial
from importlib import metadata
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import yaml
from torch.utils.data import DataLoader

from stance.llm.config import LLMConfig, jsonable
from stance.llm.data import (
    IGNORE_INDEX, ORIGIN, SELECTION_SLICE, assert_no_eval_text, bucketed_batches, build_prompts, collate, encode_sft,
    few_shot_pairs, oversample, rows_per_file, select_few_shot, synthetic_names,
)
from stance.llm.model import (
    autocast_ctx, free_cuda_cache, generate_answers, load_model, model_device, predictions_table, resolved_revision,
    score_labels, torch_dtype,
)
from stance.llm.prompt import prompt_sha
from stance.llm.verbalizer import Verbalizer, build_verbalizer, parse_answer
from stance.metrics import evaluate
from stance.predict import resolve_device
from stance.runlog import append_run, make_record
from stance.train import (
    EarlyStopping, _check_disjoint, _check_frame, _fingerprint, _lang_tag, _sizes, class_weights,
    seed_everything,
)

# Where/how a run executes, what it reports besides selection, or a guard that never changes a
# valid run; left out of the logged config so seeds (and runs with/without the extra Dhoroni
# report) group by one config_id.
RUN_ONLY_KEYS = ("seeds", "device", "runs_dir", "runs_log", "eval_dhoroni", "dhoroni_dev", "max_skipped_update_frac",
                 "generation_check_rows")
# The optimizer keys were added after AdamW runs had been logged. With optimizer adamw both are left
# out of the logged config (the ratio is unused), so those runs keep their config_id; with loraplus
# both are logged and enter config_id.
# Keys added later that are logged (and enter config_id) only when they differ from these defaults, so
# runs logged before they existed keep their config_id.
LOGGED_UNLESS_DEFAULT = {"text_only": False}
VERSION_PACKAGES = ("torch", "transformers", "peft", "bitsandbytes", "accelerate")
ADAPTER_DIR = "adapter"
PISSA_INIT_DIR = "pissa_init"
CONFIG_FILE = "llm_config.yaml"
TOKENIZER_DIR = "tokenizer"  # the run's tokenizer files, chat template included
INVALID_FILE = "run_invalid.json"  # written instead of run.json when a run is aborted as invalid
log = logging.getLogger(__name__)


# ------------------------------------------------------------------------------- helpers

def new_run_dir(runs_dir: Path, name: str, seed: int) -> Path:
    """runs/<name>_s<seed>_<timestamp>_<6 hex>; not created here."""
    return Path(runs_dir) / f"{name}_s{seed}_{datetime.now():%Y%m%d-%H%M%S}_{uuid.uuid4().hex[:6]}"


def write_run_config(run_dir: Path, cfg: LLMConfig, seed: int) -> None:
    """Create `run_dir` and save the full config + seed (stance.llm.config.load_saved_config reads it)."""
    run_dir.mkdir(parents=True)
    (run_dir / CONFIG_FILE).write_text(
        yaml.safe_dump({**jsonable(cfg), "seed": seed}, sort_keys=False, allow_unicode=True), encoding="utf-8")


def save_tokenizer(tokenizer, run_dir: Path) -> None:
    """Save the tokenizer the run used (vocab, special tokens, chat template) to run_dir/tokenizer."""
    tokenizer.save_pretrained(run_dir / TOKENIZER_DIR)


def versions() -> dict[str, str | None]:
    out = {}
    for pkg in VERSION_PACKAGES:
        try:
            out[pkg] = metadata.version(pkg)
        except metadata.PackageNotFoundError:
            out[pkg] = None
    return out


def peak_gpu_mib(device: torch.device) -> tuple[float | None, float | None]:
    """(max allocated, max reserved) MiB since the last reset; (None, None) off CUDA."""
    if device.type != "cuda":
        return None, None
    return torch.cuda.max_memory_allocated(device) / 2**20, torch.cuda.max_memory_reserved(device) / 2**20


def reset_peak(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)


def _max_or_none(*values: float | None) -> float | None:
    present = [v for v in values if v is not None]
    return max(present) if present else None


def distinct_truncated(ids, examples: list[dict]) -> int:
    """Distinct rows (by id) whose comment was cut; oversampled copies repeat their id and count once."""
    return len({i for i, ex in zip(ids, examples, strict=True) if ex["truncated"]})


def check_frames(cfg: LLMConfig, train_df: pd.DataFrame | None, dev_frames: Mapping[str, pd.DataFrame]) -> None:
    """Schema/label checks on every frame; train must not share a base id with any dev slice, and
    synthetic train rows (check_synthetic_rows) must be identifiable and never repeat a dev-slice text."""
    labels = list(cfg.labels)
    if SELECTION_SLICE not in dev_frames:
        raise ValueError(f"dev_frames needs the selection slice {SELECTION_SLICE!r}, got {list(dev_frames)}")
    for name, df in dev_frames.items():
        _check_frame(df, labels, name)
    if train_df is not None:
        _check_frame(train_df, labels, "train")
        for df in dev_frames.values():
            _check_disjoint(train_df, df)
        check_synthetic_rows(cfg, train_df, dev_frames)


def check_synthetic_rows(cfg: LLMConfig, train_df: pd.DataFrame, dev_frames: Mapping[str, pd.DataFrame]) -> None:
    """With cfg.synthetic_files: the train frame must carry ORIGIN (stance.llm.data.load_train_data) and
    no synthetic row may repeat a text of any dev slice (exact, whitespace-stripped). Ids are already
    checked by base id (_check_disjoint); a translated or near-duplicate eval text is NOT detected."""
    if not cfg.synthetic_files:
        return
    if ORIGIN not in train_df.columns:
        raise ValueError(f"config lists synthetic_files but the train frame has no {ORIGIN!r} column: "
                         "load it with stance.llm.data.load_train_data")
    synthetic = train_df[train_df[ORIGIN].isin(synthetic_names(cfg))]
    assert_no_eval_text(synthetic, dev_frames, "synthetic train")


def check_train_files(cfg: LLMConfig, files: Mapping[str, Mapping[str, str]]) -> None:
    """ValueError unless the train provenance (`data_files['train']`) holds the sha256 of every synthetic file."""
    missing = sorted(synthetic_names(cfg) - set(files.get("train") or {}))
    if missing:
        raise ValueError(f"data_files['train'] lacks the sha256 of synthetic files {missing}: pass the "
                         "{file name: sha256} that stance.llm.data.load_train_data returned")


def slice_info(df: pd.DataFrame, files: Mapping[str, str] | None = None) -> dict:
    return {"files": dict(files or {}), "n_rows": len(df), "langs": _sizes(df), "fingerprint": _fingerprint(df)}


def run_config(cfg: LLMConfig, seed: int, tags: Mapping | None, **extra) -> dict:
    config = {k: v for k, v in jsonable(cfg).items() if k not in RUN_ONLY_KEYS}
    if cfg.optimizer == "adamw":
        config.pop("optimizer", None)
        config.pop("loraplus_lr_ratio", None)
    for key, default in LOGGED_UNLESS_DEFAULT.items():
        if config.get(key) == default:
            config.pop(key)
    config.update(tags or {})
    config.update(seed=seed, prompt_sha=prompt_sha(), **extra)
    return config


def score_slice(model, tokenizer, verbalizer: Verbalizer, df: pd.DataFrame, prompts: list[str],
                truncated: list[bool], cfg: LLMConfig, *, on_oom=None) -> tuple[dict, pd.DataFrame]:
    """(stance.metrics.evaluate output, per-row predictions table) for one fitted slice.

    `on_oom(new_batch_size)` is called whenever score_labels halves the batch after an out-of-memory error.
    """
    logp = score_labels(model, tokenizer, verbalizer, prompts, cfg.eval_batch_size, cfg.max_len_infer, on_oom=on_oom)
    table = predictions_table(df, logp, cfg.labels, truncated)
    metrics = evaluate(df["label"].tolist(), table["pred"].tolist(), list(cfg.labels), langs=df["lang"].tolist())
    return metrics, table


def _slice_report(df: pd.DataFrame, files: Mapping[str, str] | None, table: pd.DataFrame, metrics: dict) -> dict:
    return {**slice_info(df, files), "truncated": int(table["truncated"].sum()),
            "label_mass_mean": float(table["label_mass"].mean()), "metrics": metrics}


def _prompt_tokens(tokenizer, prompts: list[str]) -> int:
    return sum(len(tokenizer(p, add_special_tokens=False)["input_ids"]) for p in prompts)


def score_extra_slices(model, tokenizer, verbalizer: Verbalizer, dev_frames: Mapping[str, pd.DataFrame],
                       cfg: LLMConfig, run_dir: Path, files: Mapping[str, Mapping[str, str]], *,
                       few_shot=()) -> tuple[dict[str, dict], int, float]:
    """Score every slice except the selection one ONCE (reporting only); write dev_<name>_predictions.csv.

    Each report is _slice_report(...) plus oom_retries (batch halvings). A slice that still runs out
    of GPU memory at batch size 1 is recorded as {provenance, truncated, 'oom': True, 'error'} with
    no metrics and no predictions file, and the next slice is scored. Returns
    ({slice: report}, prompt tokens scored, scoring seconds).
    """
    device = model_device(model)
    slices, tokens, seconds = {}, 0, 0.0
    for name, df in dev_frames.items():
        if name == SELECTION_SLICE:
            continue
        prompts, cut = build_prompts(df, tokenizer, cfg, max_len=cfg.max_len_infer, few_shot=few_shot)
        retries: list[int] = []
        error = None
        tick = time.perf_counter()
        try:
            metrics, table = score_slice(model, tokenizer, verbalizer, df, prompts, cut, cfg, on_oom=retries.append)
        except torch.cuda.OutOfMemoryError as err:
            error = (str(err).strip().splitlines() or ["CUDA out of memory"])[0][:300]
        seconds += time.perf_counter() - tick
        if error is not None:
            free_cuda_cache(device)
            log.warning("slice %s: out of memory even at batch size 1; recorded as oom (%s)", name, error)
            slices[name] = {**slice_info(df, files.get(name)), "truncated": int(sum(cut)), "oom": True,
                            "oom_retries": len(retries), "error": error}
            continue
        tokens += _prompt_tokens(tokenizer, prompts)
        table.to_csv(run_dir / f"dev_{name}_predictions.csv", index=False, encoding="utf-8")
        slices[name] = {**_slice_report(df, files.get(name), table, metrics), "oom_retries": len(retries)}
    return slices, tokens, seconds


def generation_agreement(model, tokenizer, verbalizer: Verbalizer, prompts: list[str], preds: list[str],
                         cfg: LLMConfig, seed: int) -> dict | None:
    """Diagnostic (cfg.generation_check_rows > 0, else None); never changes predictions.

    For a seeded sample of that many selection-dev prompts, greedy generation (stopped after the
    longest answer + end-of-turn) is parsed with stance.llm.verbalizer.parse_answer and compared with
    the first-token argmax prediction `preds[i]`. Returns {'rows', 'agree', 'unparsed', 'rate'}
    (rate = agree / rows; an unparsed reply counts as disagreement), or {'rows', 'oom': True, 'error'}
    if generation runs out of GPU memory.
    """
    n = min(cfg.generation_check_rows, len(prompts))
    if n == 0:
        return None
    rows = sorted(np.random.default_rng(seed).choice(len(prompts), size=n, replace=False).tolist())
    error = None
    try:
        texts = generate_answers(model, tokenizer, [prompts[i] for i in rows], max_new_tokens=verbalizer.max_answer_len + 1,
                                 batch_size=cfg.eval_batch_size, eos_token_id=verbalizer.eot_id)
    except torch.cuda.OutOfMemoryError as err:
        error = (str(err).strip().splitlines() or ["CUDA out of memory"])[0][:300]
    if error is not None:
        free_cuda_cache(model_device(model))
        return {"rows": n, "oom": True, "error": error}
    parsed = [parse_answer(text, cfg.answers) for text in texts]
    agree = sum(label == preds[i] for label, i in zip(parsed, rows))
    return {"rows": n, "agree": int(agree), "unparsed": sum(label is None for label in parsed), "rate": agree / n}


def slice_macro_f1(record: Mapping) -> dict[str, float | str]:
    """{extra slice: Macro-F1 rounded to 4 places, or 'oom'} for log lines."""
    return {name: "oom" if s.get("oom") else round(s["metrics"]["macro_f1"], 4)
            for name, s in (record.get("dev_slices") or {}).items()}


def _finish(record: dict, run_dir: Path, cfg: LLMConfig) -> dict:
    """Append `record` to cfg.runs_log and (re)write run_dir/run.json."""
    append_run(Path(cfg.runs_log), record)
    (run_dir / "run.json").write_text(json.dumps(record, indent=2), encoding="utf-8")
    return record


def _with_slices(record: dict, slices: Mapping[str, dict]) -> dict:
    """The 'final' record: extra-slice reports and their truncation counts added, nothing pending."""
    record.update({"dev_slices": dict(slices), "dev_slices_pending": [], "record_stage": "final",
                   "truncated": {**record["truncated"], **{name: s["truncated"] for name, s in slices.items()}}})
    return record


def _invalid_run(run_dir: Path, reason: str, info: Mapping) -> RuntimeError:
    """Write run_dir/run_invalid.json (no run.json, no runs.jsonl record) and return the error to raise."""
    (run_dir / INVALID_FILE).write_text(json.dumps({"reason": reason, **info}, indent=2), encoding="utf-8")
    return RuntimeError(f"{run_dir.name}: {reason}; run aborted as invalid ({INVALID_FILE}, no runs.jsonl record)")


# ------------------------------------------------------------------------------- training steps

def sft_loss(model, batch: Mapping[str, torch.Tensor], weights: torch.Tensor | None = None) -> torch.Tensor:
    """Mean token cross-entropy over the supervised tail (answer + end-of-turn).

    Batches are left-padded, so supervised tokens sit in the last columns of every row; only the
    last (max supervised + 1) positions' logits are computed. With `weights` (per class, cfg.labels
    order) the FIRST answer token's loss is weighted by its row's class weight and the mean is
    taken over the weights (as torch's weighted CrossEntropyLoss does); other tokens weigh 1.
    """
    labels = batch["labels"]
    keep = int((labels != IGNORE_INDEX).sum(dim=1).max()) + 1
    out = model(input_ids=batch["input_ids"], attention_mask=batch["attention_mask"],
                position_ids=batch["position_ids"], use_cache=False, logits_to_keep=keep)
    logits = out.logits[:, :-1, :].float()
    targets = labels[:, -(keep - 1):]
    ce = torch.nn.functional.cross_entropy(logits.reshape(-1, logits.size(-1)), targets.reshape(-1),
                                           ignore_index=IGNORE_INDEX, reduction="none").view_as(targets)
    weight = (targets != IGNORE_INDEX).to(ce.dtype)
    if weights is not None:
        first = batch["answer_first"][:, -(keep - 1):]
        row_weight = weights.to(ce.device)[batch["class_idx"]].unsqueeze(1).expand_as(weight)
        weight = torch.where(first, row_weight, weight)
    return (ce * weight).sum() / weight.sum()


def label_head_loss(model, batch: Mapping[str, torch.Tensor], n_labels: int,
                    weights: torch.Tensor | None = None) -> torch.Tensor:
    """label_head=label_rows: cross-entropy of the last prompt position's label logits vs class_idx.

    Batches hold left-padded prompts only, so the last column is every row's last prompt token, the
    position that predicts the answer's first token. `weights` (per class, cfg.labels order) are the
    usual weighted-CE class weights (mean over weights).
    """
    out = model(input_ids=batch["input_ids"], attention_mask=batch["attention_mask"],
                position_ids=batch["position_ids"], use_cache=False, logits_to_keep=1)
    logits = out.logits[:, -1, :].float()
    if logits.size(-1) != n_labels:
        raise ValueError(f"label_head_loss needs a {n_labels}-row label head, got {logits.size(-1)} logits")
    w = None if weights is None else weights.to(logits.device)
    return torch.nn.functional.cross_entropy(logits, batch["class_idx"].to(logits.device), weight=w)


def make_optimizer(model, cfg: LLMConfig) -> torch.optim.AdamW:
    """torch AdamW over the trainable parameters only (adapters, and a trainable label head).

    optimizer adamw: one group at cfg.lr. optimizer loraplus (LoRA+): peft's create_loraplus_optimizer
    puts lora_B (and 1-D adapter parameters such as DoRA magnitudes) at loraplus_lr_ratio x lr and
    every other trainable parameter (lora_A, a trainable label head) at lr. peft sets each group's
    weight decay from `loraplus_weight_decay` (a plain weight_decay= would be overridden by 0), so
    cfg.weight_decay is passed under that name. Every trainable parameter must land in a group.
    """
    params = [p for p in model.parameters() if p.requires_grad]
    if not params:
        raise ValueError("model has no trainable parameters")
    if cfg.optimizer == "adamw":
        return torch.optim.AdamW(params, lr=cfg.lr, weight_decay=cfg.weight_decay)
    from peft.optimizers import create_loraplus_optimizer

    optimizer = create_loraplus_optimizer(model, torch.optim.AdamW, lr=cfg.lr, loraplus_lr_ratio=cfg.loraplus_lr_ratio,
                                          loraplus_weight_decay=cfg.weight_decay)
    grouped = {id(p) for group in optimizer.param_groups for p in group["params"]}
    missing = [n for n, p in model.named_parameters() if p.requires_grad and id(p) not in grouped]
    if missing:
        raise RuntimeError(f"LoRA+ optimizer left trainable parameters out: {missing[:5]}")
    return optimizer


def make_scaler(device: torch.device, cfg: LLMConfig) -> torch.amp.GradScaler:
    """Loss scaling only for fp16 compute on CUDA (T4); bf16 and fp32 need none."""
    return torch.amp.GradScaler(device.type, enabled=device.type == "cuda" and cfg.compute_dtype == "float16")


def micro_step(model, batch: Mapping[str, torch.Tensor], weights, scaler, group_size: int, device: torch.device,
               cfg: LLMConfig) -> tuple[float, int]:
    """Forward + backward of one micro-batch (loss / group_size); returns (loss, non-pad tokens).

    The returned loss may be NaN/inf (e.g. an fp16 overflow); the caller counts those, and
    optimizer_step skips the update their gradients would corrupt.
    Raises RuntimeError in eval mode: HF gradient checkpointing only runs when model.training is
    True, and without it autograd keeps every layer's dequantized weights (measured OOM on 6 GB).
    """
    if not model.training:
        raise RuntimeError("micro_step needs train mode (call model.train()): checkpointing is off in eval mode")
    batch = {k: v.to(device) for k, v in batch.items()}
    with autocast_ctx(device, torch_dtype(cfg.compute_dtype)):
        if cfg.label_head == "label_rows":
            loss = label_head_loss(model, batch, len(cfg.labels), weights)
        else:
            loss = sft_loss(model, batch, weights)
    scaler.scale(loss / group_size).backward()
    return float(loss.detach()), int(batch["attention_mask"].sum())


def optimizer_step(model, optimizer, scheduler, scaler, cfg: LLMConfig) -> bool:
    """Unscale, clip, step; returns False when the update was SKIPPED because a gradient was non-finite.

    With an enabled GradScaler (fp16) the scaler skips such a step itself and lowers its scale, so a
    scale that went down marks the skip. Without one (bf16 / fp32) a non-finite gradient norm skips
    the update here: AdamW would otherwise write NaN into the adapters. The scheduler always steps,
    so the learning-rate schedule keeps its planned length.
    """
    scaler.unscale_(optimizer)
    norm = torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad], cfg.max_grad_norm)
    if scaler.is_enabled():
        scale = scaler.get_scale()
        scaler.step(optimizer)
        scaler.update()
        updated = scaler.get_scale() >= scale
    else:
        updated = bool(torch.isfinite(norm))
        if updated:
            optimizer.step()
    scheduler.step()
    optimizer.zero_grad(set_to_none=True)
    return updated


def train_loader(examples: list[dict], cfg: LLMConfig, pad_id: int, seed: int, epoch: int = 1) -> DataLoader:
    """Left-padded batches in a seeded order that differs per epoch, length-bucketed per cfg.length_bucket."""
    batches = bucketed_batches([len(ex["input_ids"]) for ex in examples], cfg.batch_size, cfg.length_bucket,
                               (seed, epoch))
    return DataLoader(examples, batch_sampler=batches, collate_fn=partial(collate, pad_id=pad_id))


def pad_id_of(tokenizer) -> int:
    return tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id


def save_pissa_init(model, run_dir: Path) -> None:
    """PiSSA rewrites the base weights (W -> W - BA); keep its initial adapter so saves can convert.

    init_lora_weights is set to True on the saved copy's config as peft requires: re-loading it must
    not decompose the (already residual) weights a second time.
    """
    model.peft_config["default"].init_lora_weights = True
    model.save_pretrained(run_dir / PISSA_INIT_DIR)


def save_adapter(model, run_dir: Path, cfg: LLMConfig) -> None:
    """Save the adapter to run_dir/adapter. PiSSA adapters are converted to plain LoRA deltas against
    the ORIGINAL base weights (rank doubles), so they load with PeftModel.from_pretrained on the hub model."""
    kwargs = {"path_initial_model_for_weight_conversion": str(run_dir / PISSA_INIT_DIR)} if cfg.is_pissa else {}
    was_training = model.training
    model.save_pretrained(run_dir / ADAPTER_DIR, **kwargs)
    model.train(was_training)  # the PiSSA conversion loads a temporary adapter, which calls eval()


def _lora_state(model) -> dict[str, torch.Tensor]:
    from peft import get_peft_model_state_dict

    return {k: v.detach().to("cpu", copy=True) for k, v in get_peft_model_state_dict(model).items()}


def _restore_lora(model, state: dict[str, torch.Tensor]) -> None:
    from peft import set_peft_model_state_dict

    set_peft_model_state_dict(model, state)


# ------------------------------------------------------------------------------- QLoRA run

def _skip_guard(run_dir: Path, cfg: LLMConfig, skipped: int, steps: int, budget: int, info: Mapping) -> None:
    """Abort as invalid once skipped updates exceed cfg.max_skipped_update_frac x `budget` steps.

    Mid-run `budget` is total_steps (the final share can then only be higher, so stopping early
    never rejects a run the end-of-run check would accept); after the loop it is the steps run.
    """
    if skipped > cfg.max_skipped_update_frac * budget:
        reason = (f"{skipped} optimizer updates skipped for non-finite gradients after {steps} steps, more than "
                  f"max_skipped_update_frac={cfg.max_skipped_update_frac} of {budget} steps")
        raise _invalid_run(run_dir, reason, info)


def train_qlora(cfg: LLMConfig, train_df: pd.DataFrame, dev_frames: Mapping[str, pd.DataFrame], seed: int,
                run_dir: Path, *, data_files: Mapping[str, Mapping[str, str]] | None = None,
                tags: Mapping | None = None, notes: str = "") -> dict:
    """Fine-tune LoRA adapters on `train_df`; keep the step with the best selection-dev Macro-F1.

    `dev_frames` maps slice name -> frame and must contain 'dev' (selection). Writes to `run_dir`
    (created after the model loads): adapter/ (best only), llm_config.yaml, tokenizer/,
    dev_predictions.csv, dev_<slice>_predictions.csv for extra slices, run.json. The selection
    record is logged BEFORE the extra slices are scored and superseded by a 'final' record after
    them (module docstring); the final record is returned. Peak GPU memory is logged for training
    (with its selection-dev evals) and for the extra-slice scoring separately; truncated train rows
    are counted once per distinct row. Updates skipped for non-finite gradients are counted
    (skipped_updates; non-finite micro-batch losses in nonfinite_losses); more than
    cfg.max_skipped_update_frac of the steps aborts the run as invalid (RuntimeError,
    run_invalid.json, nothing logged). `data_files` = {"train" | slice name: {file name: sha256}}
    is logged as provenance and must hold every cfg.synthetic_files entry (checked before the model
    loads); train.per_file adds rows / langs / label counts per train file from the frame's ORIGIN
    column (None for a frame without it). The train fingerprint (config.train_fingerprint) covers
    every train row, synthetic rows included. `tags` join the logged config (a smoke run never
    shares a config_id with a real one).
    """
    if not cfg.is_training:
        raise ValueError(f"train_qlora needs kind llm-qlora, got {cfg.kind}")
    check_frames(cfg, train_df, dev_frames)
    files = data_files or {}
    check_train_files(cfg, files)
    run_dir = Path(run_dir)
    if run_dir.exists():
        raise FileExistsError(f"{run_dir} already exists")
    labels = list(cfg.labels)
    t0 = time.perf_counter()
    device = resolve_device(cfg.device)
    reset_peak(device)
    seed_everything(seed)
    model, tokenizer = load_model(cfg, for_training=True)
    verbalizer = build_verbalizer(tokenizer, cfg.answers, labels=cfg.labels, eot_token=cfg.eot_token)

    write_run_config(run_dir, cfg, seed)
    save_tokenizer(tokenizer, run_dir)
    if cfg.is_pissa:
        save_pissa_init(model, run_dir)
    rows = oversample(train_df, seed) if cfg.oversample else train_df
    examples = encode_sft(rows, tokenizer, verbalizer, cfg)
    n_batches = math.ceil(len(examples) / cfg.batch_size)  # per epoch, bucketed or not
    weights = class_weights(train_df["label"].tolist(), labels).to(device) if cfg.class_weighted else None
    optimizer = make_optimizer(model, cfg)
    total_steps = math.ceil(n_batches / cfg.grad_accum) * cfg.epochs
    from transformers import get_linear_schedule_with_warmup

    scheduler = get_linear_schedule_with_warmup(optimizer, int(cfg.warmup_ratio * total_steps), total_steps)
    scaler = make_scaler(device, cfg)

    selection = dev_frames[SELECTION_SLICE]
    sel_prompts, sel_cut = build_prompts(selection, tokenizer, cfg, max_len=cfg.max_len_infer)
    sel_retries: list[int] = []
    stopper, history = EarlyStopping(cfg.patience), []
    best_metrics, best_table, best_state = {}, None, None
    keep_state = len(dev_frames) > 1 or cfg.generation_check_rows > 0  # both need the best adapter back
    step, tokens, train_time, losses, stop = 0, 0, 0.0, [], False
    skipped, nonfinite = 0, 0

    def evidence() -> dict:
        return {"seed": seed, "skipped_updates": skipped, "nonfinite_losses": nonfinite, "steps_run": step,
                "total_steps": total_steps, "max_skipped_update_frac": cfg.max_skipped_update_frac,
                "history": history}

    model.train()
    for epoch in range(1, cfg.epochs + 1):
        loader = train_loader(examples, cfg, pad_id_of(tokenizer), seed, epoch)
        if len(loader) != n_batches:
            raise RuntimeError(f"epoch {epoch} has {len(loader)} batches, expected {n_batches}")
        for i, batch in enumerate(loader):
            tick = time.perf_counter()
            group_size = min(cfg.grad_accum, n_batches - (i // cfg.grad_accum) * cfg.grad_accum)
            loss, n_tok = micro_step(model, batch, weights, scaler, group_size, device, cfg)
            if math.isfinite(loss):
                losses.append(loss)
            else:
                nonfinite += 1
            tokens += n_tok
            boundary = (i + 1) % cfg.grad_accum == 0 or i + 1 == n_batches
            if boundary:
                skipped += not optimizer_step(model, optimizer, scheduler, scaler, cfg)
                step += 1
                _skip_guard(run_dir, cfg, skipped, step, total_steps, evidence())
            train_time += time.perf_counter() - tick
            if not boundary or (step % cfg.eval_every and step != total_steps):
                continue
            metrics, table = score_slice(model, tokenizer, verbalizer, selection, sel_prompts, sel_cut, cfg,
                                         on_oom=sel_retries.append)
            history.append({
                "step": step, "epoch": epoch, "train_loss": sum(losses) / len(losses) if losses else None,
                "lr": scheduler.get_last_lr()[0], "dev_macro_f1": metrics["macro_f1"],
                "dev_macro_f1_per_lang": {g: m["macro_f1"] for g, m in metrics["per_language"].items()},
            })
            losses = []
            if stopper.update(metrics["macro_f1"], step):
                best_metrics, best_table = metrics, table
                save_adapter(model, run_dir, cfg)
                best_state = _lora_state(model) if keep_state else None
            model.train()  # scoring and saving may leave eval mode; checkpointing needs train mode
            if stopper.should_stop:
                stop = True
                break
        if stop:
            break
    _skip_guard(run_dir, cfg, skipped, step, step, evidence())

    # Training peak (incl. the in-loop selection-dev evals), read before the extra slices are scored.
    peak_train, peak_train_reserved = peak_gpu_mib(device)
    best_table.to_csv(run_dir / "dev_predictions.csv", index=False, encoding="utf-8")
    # Free optimizer state before the long-context scoring of extra slices (Dhoroni at max_len_infer).
    del optimizer, scheduler, scaler
    free_cuda_cache(device)
    if best_state is not None:
        _restore_lora(model, best_state)
    agreement = generation_agreement(model, tokenizer, verbalizer, sel_prompts, best_table["pred"].tolist(), cfg, seed)
    train_info = {**slice_info(train_df, files.get("train")),
                  "per_file": rows_per_file(train_df, files.get("train") or {}, labels),
                  "label_counts": {lab: int((train_df["label"] == lab).sum()) for lab in labels},
                  "label_counts_trained": {lab: int((rows["label"] == lab).sum()) for lab in labels},
                  "truncated": distinct_truncated(rows["id"], examples),
                  "truncated_examples_trained": int(sum(ex["truncated"] for ex in examples))}
    dev_info = {**slice_info(selection, files.get(SELECTION_SLICE)), "truncated": int(sum(sel_cut)),
                "label_mass_mean": float(best_table["label_mass"].mean()), "oom_retries": len(sel_retries)}
    config = run_config(cfg, seed, tags, train_fingerprint=train_info["fingerprint"],
                        dev_fingerprint=dev_info["fingerprint"])
    record = make_record(
        model=cfg.short_name,
        name=f"{cfg.name} | train={_lang_tag(train_info['langs'])} | dev={_lang_tag(dev_info['langs'])}",
        config=config, train=train_info, dev=dev_info, metrics=best_metrics, notes=notes,
    )
    extra = [name for name in dev_frames if name != SELECTION_SLICE]
    record.update({
        "run_id": run_dir.name, "kind": cfg.kind, "run_dir": str(run_dir), "device": str(device),
        "resolved_revision": resolved_revision(cfg.model_name, cfg.revision),
        "record_stage": "selection" if extra else "final",
        "best_step": stopper.best_epoch, "steps_run": step, "total_steps": total_steps, "evals": len(history),
        "history": history, "dev_slices": {}, "dev_slices_pending": extra,
        "class_weights": None if weights is None else dict(zip(labels, map(float, weights.cpu()))),
        "trainable_params": sum(p.numel() for p in model.parameters() if p.requires_grad),
        "truncated": {"train": train_info["truncated"], SELECTION_SLICE: dev_info["truncated"]},
        "skipped_updates": skipped, "nonfinite_losses": nonfinite, "first_token_generation_agreement": agreement,
        "peak_gpu_mib": peak_train, "peak_gpu_reserved_mib": peak_train_reserved,
        "peak_gpu_mib_train": peak_train, "peak_gpu_reserved_mib_train": peak_train_reserved,
        "peak_gpu_mib_extra_slices": None, "peak_gpu_reserved_mib_extra_slices": None,
        "wall_time_s": round(time.perf_counter() - t0, 2), "train_time_s": round(train_time, 2),
        "tokens_per_s": round(tokens / train_time, 1) if train_time > 0 else None,
        "versions": versions(),
    })
    _finish(record, run_dir, cfg)  # the selection result is safe before the long-context extra slices
    if not extra:
        return record

    reset_peak(device)
    slices, _, _ = score_extra_slices(model, tokenizer, verbalizer, dev_frames, cfg, run_dir, files)
    peak_extra, peak_extra_reserved = peak_gpu_mib(device)
    _with_slices(record, slices)
    record.update({
        "peak_gpu_mib": _max_or_none(peak_train, peak_extra),
        "peak_gpu_reserved_mib": _max_or_none(peak_train_reserved, peak_extra_reserved),
        "peak_gpu_mib_extra_slices": peak_extra, "peak_gpu_reserved_mib_extra_slices": peak_extra_reserved,
        "wall_time_s": round(time.perf_counter() - t0, 2),
    })
    return _finish(record, run_dir, cfg)


# ------------------------------------------------------------------------------- prompting run

def eval_prompting(cfg: LLMConfig, model, tokenizer, dev_frames: Mapping[str, pd.DataFrame], seed: int,
                   run_dir: Path, *, few_shot_pool: pd.DataFrame | None = None,
                   data_files: Mapping[str, Mapping[str, str]] | None = None, tags: Mapping | None = None,
                   notes: str = "") -> dict:
    """Zero-/few-shot scoring of every dev slice with an already loaded model; no training.

    Few-shot examples (cfg.few_shot_per_class per label, chosen with `seed`) come from
    `few_shot_pool`, which must be TRAIN rows; their ids go in the record (not the config, so the
    seeds of one config share a config_id). Writes llm_config.yaml, tokenizer/,
    dev[_<slice>]_predictions.csv + run.json to `run_dir`. The selection dev is scored and logged
    first; extra slices follow and supersede it with a 'final' record (module docstring), which is
    returned.
    """
    if cfg.is_training:
        raise ValueError("eval_prompting is for kinds llm-zeroshot / llm-fewshot")
    shots = None
    if cfg.few_shot_per_class:
        if few_shot_pool is None:
            raise ValueError("few-shot config needs few_shot_pool (train rows)")
        check_frames(cfg, few_shot_pool, dev_frames)
        shots = select_few_shot(few_shot_pool, cfg.few_shot_per_class, seed, cfg.labels)
    else:
        check_frames(cfg, None, dev_frames)
    run_dir = Path(run_dir)
    if run_dir.exists():
        raise FileExistsError(f"{run_dir} already exists")
    files = data_files or {}
    t0 = time.perf_counter()
    device = model_device(model)  # the decoder layers' device (an embed_on_cpu embedding stays on the CPU)
    reset_peak(device)
    seed_everything(seed)
    verbalizer = build_verbalizer(tokenizer, cfg.answers, labels=cfg.labels, eot_token=cfg.eot_token)
    pairs = few_shot_pairs(shots, cfg.answers) if shots is not None else ()
    write_run_config(run_dir, cfg, seed)
    save_tokenizer(tokenizer, run_dir)

    sel_df = dev_frames[SELECTION_SLICE]
    prompts, cut = build_prompts(sel_df, tokenizer, cfg, max_len=cfg.max_len_infer, few_shot=pairs)
    sel_retries: list[int] = []
    tick = time.perf_counter()
    best_metrics, table = score_slice(model, tokenizer, verbalizer, sel_df, prompts, cut, cfg,
                                      on_oom=sel_retries.append)
    score_time = time.perf_counter() - tick
    tokens = _prompt_tokens(tokenizer, prompts)
    table.to_csv(run_dir / "dev_predictions.csv", index=False, encoding="utf-8")
    selection = {**_slice_report(sel_df, files.get(SELECTION_SLICE), table, best_metrics),
                 "oom_retries": len(sel_retries)}
    selection.pop("metrics")
    agreement = generation_agreement(model, tokenizer, verbalizer, prompts, table["pred"].tolist(), cfg, seed)

    train_info = ({"files": {}, "n_rows": 0, "langs": {}} if shots is None else
                  {**slice_info(few_shot_pool, files.get("train")), "role": "few-shot pool"})
    config = run_config(cfg, seed, tags, dev_fingerprint=selection["fingerprint"],
                        **({} if shots is None else {"train_fingerprint": train_info["fingerprint"]}))
    peak, peak_reserved = peak_gpu_mib(device)
    record = make_record(
        model=cfg.short_name,
        name=f"{cfg.name} | train={_lang_tag(train_info['langs']) or '-'} | dev={_lang_tag(selection['langs'])}",
        config=config, train=train_info, dev=selection, metrics=best_metrics, notes=notes,
    )
    extra = [name for name in dev_frames if name != SELECTION_SLICE]
    record.update({
        "run_id": run_dir.name, "kind": cfg.kind, "run_dir": str(run_dir), "device": str(device),
        "resolved_revision": resolved_revision(cfg.model_name, cfg.revision),
        "record_stage": "selection" if extra else "final",
        "few_shot_ids": [] if shots is None else shots["id"].tolist(),
        "dev_slices": {}, "dev_slices_pending": extra, "first_token_generation_agreement": agreement,
        "truncated": {SELECTION_SLICE: selection["truncated"]},
        "peak_gpu_mib": peak, "peak_gpu_reserved_mib": peak_reserved,
        "wall_time_s": round(time.perf_counter() - t0, 2),
        "tokens_per_s": round(tokens / score_time, 1) if score_time > 0 else None,
        "versions": versions(),
    })
    _finish(record, run_dir, cfg)  # the selection result is safe before the long-context extra slices
    if not extra:
        return record

    slices, extra_tokens, extra_time = score_extra_slices(model, tokenizer, verbalizer, dev_frames, cfg, run_dir,
                                                          files, few_shot=pairs)
    peak, peak_reserved = peak_gpu_mib(device)
    _with_slices(record, slices)
    seconds = score_time + extra_time
    record.update({
        "peak_gpu_mib": peak, "peak_gpu_reserved_mib": peak_reserved,
        "wall_time_s": round(time.perf_counter() - t0, 2),
        "tokens_per_s": round((tokens + extra_tokens) / seconds, 1) if seconds > 0 else None,
    })
    return _finish(record, run_dir, cfg)
