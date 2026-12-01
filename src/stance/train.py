"""Fine-tune one encoder as a flat 3-way stance classifier; early stopping on dev Macro-F1.

Optional extra eval slices (e.g. the Dhoroni Bengali proxy) are scored ONCE after training with the
best checkpoint; they never enter early stopping or selection.
"""

from __future__ import annotations

import gc
import json
import logging
import math
import random
import time
import uuid
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass, field
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import transformers
import yaml
from torch.utils.data import DataLoader
from transformers import get_linear_schedule_with_warmup

from stance.config import TRAIN_LANGS, TrainConfig
from stance.metrics import evaluate
from stance.models.encoder import build_model, freeze_input_embeddings, load_tokenizer
from stance.predict import (
    autocast_for,
    count_truncated,
    load_run,
    predict_proba,
    prediction_table,
    resolve_device,
)
from stance.runlog import append_run, make_record
from stance.split_files import frame_fingerprint

FRAME_COLUMNS = ("id", "text", "label", "lang")
# Where/how a run executes (or what it is additionally scored on), not what it is: left out of the
# logged config so seeds group by config_id. eval_dhoroni/dhoroni_dev change no trained weight.
RUN_ONLY_KEYS = ("seeds", "device", "runs_dir", "runs_log", "eval_dhoroni", "dhoroni_dev")
# Logged only when set, so configs that predate them keep their config_id.
OPTIONAL_KEYS = ("extra_train",)
SELECTION_SLICE = "dev"
NO_DECAY = ("bias", "LayerNorm.weight", "layer_norm.weight")
log = logging.getLogger(__name__)


@dataclass
class TrainResult:
    run_id: str
    run_dir: Path
    seed: int
    best_epoch: int
    dev_metrics: dict
    history: list[dict]
    peak_gpu_mib: float | None
    wall_time_s: float
    record: dict = field(repr=False)
    slice_metrics: dict = field(default_factory=dict, repr=False)  # slice name -> evaluate() output


@dataclass
class EarlyStopping:
    """Track the best score; stop after `patience` epochs without a strict improvement."""

    patience: int
    best: float = -math.inf
    best_epoch: int = 0
    bad_epochs: int = 0

    def update(self, score: float, epoch: int) -> bool:
        """Record `score` for `epoch`; return True if it is a new best."""
        if score > self.best:
            self.best, self.best_epoch, self.bad_epochs = score, epoch, 0
            return True
        self.bad_epochs += 1
        return False

    @property
    def should_stop(self) -> bool:
        return self.bad_epochs >= self.patience


def seed_everything(seed: int) -> None:
    """Seed python, numpy and torch (torch.manual_seed also seeds CUDA lazily, no context)."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def class_weights(train_labels: Sequence[str], labels: Sequence[str]) -> torch.Tensor:
    """Inverse-frequency weights n / (k * n_c) from TRAIN labels only, in `labels` order.

    Raises ValueError if a class has no training row (its weight would be infinite).
    """
    train_labels = list(train_labels)
    counts = pd.Series(train_labels, dtype=object).value_counts()
    absent = [lab for lab in labels if counts.get(lab, 0) == 0]
    if absent:
        raise ValueError(f"no training rows for {absent}; cannot weight the loss")
    n, k = len(train_labels), len(labels)
    return torch.tensor([n / (k * counts[lab]) for lab in labels], dtype=torch.float32)


def _check_frame(df: pd.DataFrame, labels: Sequence[str], name: str) -> None:
    missing = [c for c in FRAME_COLUMNS if c not in df.columns]
    if missing:
        raise ValueError(f"{name} frame lacks columns {missing}")
    if df.empty:
        raise ValueError(f"{name} frame is empty")
    unknown = sorted(set(df["label"]) - set(labels), key=repr)
    if unknown:
        raise ValueError(f"{name} has labels {unknown} outside {list(labels)}")
    if df["id"].duplicated().any():
        raise ValueError(f"{name} has duplicate ids, e.g. {df.loc[df['id'].duplicated(), 'id'].iloc[0]!r}")


def _check_disjoint(train_df: pd.DataFrame, dev_df: pd.DataFrame) -> None:
    """Raise if train and dev share a base id ('<id>#hi' is a translated copy of '<id>')."""

    def base(df: pd.DataFrame) -> set[str]:
        return set(df["id"].astype(str).str.split("#", n=1).str[0])

    shared = sorted(base(train_df) & base(dev_df))
    if shared:
        raise ValueError(f"train and dev share {len(shared)} base ids, e.g. {shared[:3]}")


_fingerprint = frame_fingerprint  # sha256 over sorted (id, lang, label, text): exactly which data a run saw


def _optimizer(model, cfg: TrainConfig) -> torch.optim.AdamW:
    """AdamW; no weight decay on biases and LayerNorm weights; frozen params excluded."""
    named = [(n, p) for n, p in model.named_parameters() if p.requires_grad]
    groups = [
        {"params": [p for n, p in named if not any(k in n for k in NO_DECAY)], "weight_decay": cfg.weight_decay},
        {"params": [p for n, p in named if any(k in n for k in NO_DECAY)], "weight_decay": 0.0},
    ]
    return torch.optim.AdamW([g for g in groups if g["params"]], lr=cfg.lr)


def _loader(texts: list[str], targets: list[int], tokenizer, cfg: TrainConfig, seed: int) -> DataLoader:
    """Shuffled batches (seeded generator) with dynamic padding to each batch's longest text."""

    def collate(idx: list[int]) -> dict[str, torch.Tensor]:
        batch = dict(tokenizer([texts[i] for i in idx], truncation=True, max_length=cfg.max_len_train,
                               padding=True, return_tensors="pt"))
        batch["labels"] = torch.tensor([targets[i] for i in idx], dtype=torch.long)
        return batch

    gen = torch.Generator().manual_seed(seed)
    return DataLoader(list(range(len(texts))), batch_size=cfg.batch_size, shuffle=True,
                      generator=gen, collate_fn=collate)


def _train_epoch(model, loader, optimizer, scheduler, loss_fn, cfg: TrainConfig, device) -> float:
    """One pass with gradient accumulation; a trailing partial group is averaged over its own size.

    Returns the mean per-example training loss of the epoch.
    """
    model.train()
    n_batches, total, seen = len(loader), 0.0, 0
    for step, batch in enumerate(loader):
        group_start = (step // cfg.grad_accum) * cfg.grad_accum
        group_size = min(cfg.grad_accum, n_batches - group_start)
        targets = batch.pop("labels").to(device)
        batch = {k: v.to(device) for k, v in batch.items()}
        with autocast_for(device):
            logits = model(**batch).logits
        loss = loss_fn(logits.float(), targets)
        (loss / group_size).backward()
        total += loss.item() * len(targets)
        seen += len(targets)
        if (step + 1) % cfg.grad_accum == 0 or step + 1 == n_batches:
            torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.max_grad_norm)
            optimizer.step()
            scheduler.step()
            optimizer.zero_grad(set_to_none=True)
    return total / max(seen, 1)


_dev_table = prediction_table


def _save_checkpoint(run_dir: Path, model, tokenizer, table: pd.DataFrame) -> None:
    model.save_pretrained(run_dir)
    tokenizer.save_pretrained(run_dir)
    table.to_csv(run_dir / "dev_predictions.csv", index=False, encoding="utf-8")


def _jsonable_config(cfg: TrainConfig) -> dict:
    return {k: list(v) if isinstance(v, tuple) else v for k, v in asdict(cfg).items()}


def logged_config(cfg: TrainConfig, seed: int, train_fingerprint: str, dev_fingerprint: str,
                  tags: dict | None = None) -> dict:
    """The config a run logs (its config_id source): run-only keys dropped, unset optional keys omitted."""
    out = {k: v for k, v in _jsonable_config(cfg).items()
           if k not in RUN_ONLY_KEYS and not (k in OPTIONAL_KEYS and not v)}
    out.update(tags or {})
    out.update(seed=seed, train_fingerprint=train_fingerprint, dev_fingerprint=dev_fingerprint)
    return out


def _lang_tag(langs: dict[str, int]) -> str:
    """'en+hi+bn' in TRAIN_LANGS order (then any others alphabetically) for the run name."""
    return "+".join([g for g in TRAIN_LANGS if g in langs] + sorted(set(langs) - set(TRAIN_LANGS)))


def _sizes(df: pd.DataFrame) -> dict[str, int]:
    return {str(k): int(v) for k, v in df["lang"].value_counts().sort_index().items()}


def _score_slices(run_dir: Path, slices: Mapping[str, pd.DataFrame], cfg: TrainConfig, labels: list[str],
                  device: torch.device, files: Mapping[str, Mapping[str, str]]) -> dict[str, dict]:
    """Score each slice ONCE with the best checkpoint saved in `run_dir` (reporting only).

    Writes <run_dir>/dev_<slice>_predictions.csv (id,lang,label,pred,p_<label>...) and returns
    {slice: {files, n_rows, langs, fingerprint, truncated, max_len_infer, metrics}}.
    """
    model, tokenizer, model_labs = load_run(run_dir, device)
    if model_labs != labels:
        raise ValueError(f"checkpoint labels {model_labs} differ from config labels {labels}")
    out: dict[str, dict] = {}
    for name, df in slices.items():
        texts = df["text"].astype(str).tolist()
        probs = predict_proba(model, tokenizer, texts, max_len=cfg.max_len_infer,
                              batch_size=cfg.eval_batch_size, device=device)
        table = _dev_table(df, probs, labels)
        table.to_csv(run_dir / f"dev_{name}_predictions.csv", index=False, encoding="utf-8")
        out[name] = {
            "files": dict(files.get(name, {})), "n_rows": len(df), "langs": _sizes(df),
            "fingerprint": _fingerprint(df), "truncated": count_truncated(tokenizer, texts, cfg.max_len_infer),
            "max_len_infer": cfg.max_len_infer,
            "metrics": evaluate(df["label"].tolist(), table["pred"].tolist(), labels, langs=df["lang"].tolist()),
        }
    del model
    return out


def train_encoder(cfg: TrainConfig, train_df: pd.DataFrame, dev_df: pd.DataFrame, *,
                  seed: int | None = None, data_files: dict[str, dict[str, str]] | None = None,
                  tags: dict | None = None, notes: str = "",
                  eval_slices: Mapping[str, pd.DataFrame] | None = None) -> TrainResult:
    """Fine-tune `cfg.model_name` on `train_df`, keep the epoch with the best dev Macro-F1, log a JSON line.

    Frames need columns id, text, label (canonical, in cfg.labels) and lang. `seed` defaults to
    cfg.seeds[0]. The best checkpoint (model, tokenizer, dev_predictions.csv with the dev class
    probabilities p_<label> that calibration reads) plus train_config.yaml and run.json go to
    <cfg.runs_dir>/<run_id>/; one stance.runlog record is appended to cfg.runs_log.
    `data_files` = {"train"|"dev"|<slice>: {file name: sha256}} is logged as provenance;
    `tags` (e.g. {"limit": 30}) join the logged config, so they change its config_id.
    `eval_slices` = {name: frame} (e.g. {"dhoroni_bn": ...}) are scored once AFTER training with the
    best checkpoint at max_len_infer -> dev_<name>_predictions.csv and record["dev_slices"]; they
    never influence early stopping. Class weights come from train label counts only; train must not
    share a base id with dev or any slice.
    """
    labels = list(cfg.labels)
    eval_slices = dict(eval_slices or {})
    _check_frame(train_df, labels, "train")
    _check_frame(dev_df, labels, "dev")
    _check_disjoint(train_df, dev_df)
    for name, frame in eval_slices.items():
        if name in (SELECTION_SLICE, "train"):
            raise ValueError(f"eval slice name {name!r} is reserved")
        _check_frame(frame, labels, f"slice {name}")
        _check_disjoint(train_df, frame)
    seed = cfg.seeds[0] if seed is None else int(seed)
    t0 = time.perf_counter()
    device = resolve_device(cfg.device)
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)

    seed_everything(seed)
    tokenizer = load_tokenizer(cfg.model_name)
    model = build_model(cfg.model_name, len(labels), labels=labels)
    frozen = freeze_input_embeddings(model) if cfg.freeze_embeddings else 0
    model.to(device)

    # created only once the model loaded, so a bad model name leaves no orphan run directory
    run_id = f"{cfg.name}_s{seed}_{datetime.now():%Y%m%d-%H%M%S}_{uuid.uuid4().hex[:6]}"
    run_dir = Path(cfg.runs_dir) / run_id
    run_dir.mkdir(parents=True, exist_ok=False)
    (run_dir / "train_config.yaml").write_text(
        yaml.safe_dump({**_jsonable_config(cfg), "seed": seed}, sort_keys=False), encoding="utf-8")

    label2id = {lab: i for i, lab in enumerate(labels)}
    loader = _loader(train_df["text"].astype(str).tolist(), [label2id[x] for x in train_df["label"]],
                     tokenizer, cfg, seed)
    weights = class_weights(train_df["label"].tolist(), labels) if cfg.class_weighted else None
    loss_fn = torch.nn.CrossEntropyLoss(weight=None if weights is None else weights.to(device))
    optimizer = _optimizer(model, cfg)
    total_steps = math.ceil(len(loader) / cfg.grad_accum) * cfg.epochs
    scheduler = get_linear_schedule_with_warmup(optimizer, int(cfg.warmup_ratio * total_steps), total_steps)

    dev_texts, dev_langs = dev_df["text"].astype(str).tolist(), dev_df["lang"].tolist()
    stopper, history, best_metrics = EarlyStopping(cfg.patience), [], {}
    for epoch in range(1, cfg.epochs + 1):
        train_loss = _train_epoch(model, loader, optimizer, scheduler, loss_fn, cfg, device)
        probs = predict_proba(model, tokenizer, dev_texts, max_len=cfg.max_len_infer,
                              batch_size=cfg.eval_batch_size, device=device)
        preds = [labels[i] for i in probs.argmax(axis=1)]
        metrics = evaluate(dev_df["label"].tolist(), preds, labels, langs=dev_langs)
        history.append({
            "epoch": epoch,
            "train_loss": train_loss,
            "dev_macro_f1": metrics["macro_f1"],
            "dev_macro_f1_per_lang": {g: m["macro_f1"] for g, m in metrics["per_language"].items()},
        })
        if stopper.update(metrics["macro_f1"], epoch):
            best_metrics = metrics
            _save_checkpoint(run_dir, model, tokenizer, _dev_table(dev_df, probs, labels))
        if stopper.should_stop:
            break

    peak = torch.cuda.max_memory_allocated(device) / 2**20 if device.type == "cuda" else None
    files = data_files or {}
    slices: dict[str, dict] = {}
    slice_error, slice_peak = None, None
    if eval_slices:  # after training and selection: the slice cannot influence either
        del optimizer, scheduler, model  # free the last-epoch weights before loading the best checkpoint
        gc.collect()  # break optimizer/scheduler reference cycles so the CUDA memory is really released
        if device.type == "cuda":
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats(device)
        try:
            slices = _score_slices(run_dir, eval_slices, cfg, labels, device, files)
        except (RuntimeError, ValueError, OSError) as exc:  # reporting only: never lose the run's record
            slice_error = f"{type(exc).__name__}: {exc}"
            log.error("slice scoring failed after training (%s); the run is still logged. "
                      "scripts/score_encoder_dev.py can score the slice later.", slice_error)
        if device.type == "cuda":
            slice_peak = torch.cuda.max_memory_allocated(device) / 2**20
    wall = time.perf_counter() - t0
    train_info = {"files": files.get("train", {}), "n_rows": len(train_df), "langs": _sizes(train_df),
                  "fingerprint": _fingerprint(train_df),
                  "label_counts": {lab: int((train_df["label"] == lab).sum()) for lab in labels}}
    dev_info = {"files": files.get("dev", {}), "n_rows": len(dev_df), "langs": _sizes(dev_df),
                "fingerprint": _fingerprint(dev_df)}
    run_config = logged_config(cfg, seed, train_info["fingerprint"], dev_info["fingerprint"], tags)
    record = make_record(
        model=cfg.model_name.split("/")[-1],
        name=f"{cfg.name} | train={_lang_tag(train_info['langs'])} | dev={_lang_tag(dev_info['langs'])}",
        config=run_config, train=train_info, dev=dev_info, metrics=best_metrics, notes=notes,
    )
    record.update({
        "run_id": run_id,  # = run directory name, so predictions/<run_id>_test.csv traces back
        "kind": "encoder",
        "run_dir": str(run_dir),
        "device": str(device),
        "best_epoch": stopper.best_epoch,
        "epochs_run": len(history),
        "history": history,
        "class_weights": None if weights is None else dict(zip(labels, map(float, weights))),
        "frozen_params": frozen,
        "peak_gpu_mib": peak,  # training + dev scoring; post-training slice scoring is not included
        "wall_time_s": round(wall, 2),
        "dev_slices": slices,  # reporting-only slices, scored once with the best checkpoint
        "versions": {"torch": torch.__version__, "transformers": transformers.__version__},
    })
    if eval_slices:
        record["peak_gpu_mib_slices"] = slice_peak  # peak while scoring the slices only (None on CPU)
        if slice_error:
            record["dev_slices_error"] = slice_error
    append_run(Path(cfg.runs_log), record)
    (run_dir / "run.json").write_text(json.dumps(record, indent=2), encoding="utf-8")
    return TrainResult(run_id, run_dir, seed, stopper.best_epoch, best_metrics, history, peak, wall, record,
                       {name: s["metrics"] for name, s in slices.items()})
