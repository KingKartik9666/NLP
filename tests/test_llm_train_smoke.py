"""Scoring, loss and the QLoRA / prompting runs on a tiny RANDOM Qwen3 (built in-process, CPU only).

SYNTHETIC: model, tokenizer and frames are toys; every number here is a smoke check, never a result.
The 4-bit (bitsandbytes) path needs CUDA and is not exercised; these runs use the full-precision path.
"""

from __future__ import annotations

import json
import math
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch
from _tiny import synthetic_frame
from _tiny_llm import make_tiny_llm_dir, tiny_llm_config

import stance.llm.train as llm_train
from stance.llm.data import DHORONI_SLICE, IGNORE_INDEX, SELECTION_SLICE, build_prompts, collate, encode_sft
from stance.llm.model import load_model, model_device, score_labels
from stance.llm.prompt import build_messages, render_prompt
from stance.llm.train import (
    ADAPTER_DIR, CONFIG_FILE, INVALID_FILE, TOKENIZER_DIR, eval_prompting, make_optimizer, make_scaler, micro_step,
    optimizer_step, sft_loss, slice_macro_f1, train_qlora,
)
from stance.llm.verbalizer import build_verbalizer
from stance.report import latest_per_seed
from stance.runlog import read_runs
from stance.train import class_weights

LABELS = ["FAVOUR", "AGAINST", "NONE"]
CLAIM = "Climate change and global warming is a serious concern."


@pytest.fixture(scope="module")
def tiny_dir(tmp_path_factory) -> Path:
    return make_tiny_llm_dir(tmp_path_factory.mktemp("tiny_qwen3"))


@pytest.fixture
def frames() -> tuple[pd.DataFrame, dict[str, pd.DataFrame]]:
    train = synthetic_frame(16, ["en"], "tr")
    dev = synthetic_frame(9, ["en", "hi", "bn"], "dv")
    dhoroni = synthetic_frame(4, ["bn"], "dh")
    return train, {SELECTION_SLICE: dev, DHORONI_SLICE: dhoroni}


@pytest.fixture(scope="module")
def loaded(tiny_dir: Path, tmp_path_factory):
    cfg = tiny_llm_config(tiny_dir, tmp_path_factory.mktemp("cfg"), kind="llm-zeroshot")
    model, tok = load_model(cfg, for_training=False)
    return cfg, model, tok, build_verbalizer(tok, cfg.answers, labels=cfg.labels, eot_token=cfg.eot_token)


def _prompt(tok, text: str) -> str:
    return render_prompt(tok, build_messages(text, CLAIM))


# ---- scoring --------------------------------------------------------------------------------------

def test_load_model_pads_left_and_is_in_eval_mode(loaded) -> None:
    _, model, tok, _ = loaded
    assert tok.padding_side == "left" and tok.pad_token_id is not None
    assert not model.training and model.dtype == torch.float32


def test_score_labels_shape_and_log_probs(loaded) -> None:
    cfg, model, tok, v = loaded
    logp = score_labels(model, tok, v, [_prompt(tok, "hoax"), _prompt(tok, "real crisis")], 2, cfg.max_len_infer)
    assert logp.shape == (2, 3) and np.isfinite(logp).all() and (logp <= 0).all()
    assert (np.exp(logp).sum(axis=1) <= 1.0 + 1e-6).all()
    assert score_labels(model, tok, v, [], 2, cfg.max_len_infer).shape == (0, 3)


def test_score_labels_reads_the_last_real_position(loaded) -> None:
    """Left-padded batches give the same numbers as each prompt scored alone without padding."""
    cfg, model, tok, v = loaded
    texts = ["hoax", "the very serious crisis is real and we must act now " * 3, "cricket", "जलवायु परिवर्तन"]
    prompts = [_prompt(tok, t) for t in texts]
    batched = score_labels(model, tok, v, prompts, 4, cfg.max_len_infer)
    for i, p in enumerate(prompts):
        ids = torch.tensor([tok(p, add_special_tokens=False)["input_ids"]])
        with torch.no_grad():
            logits = model(input_ids=ids).logits[0, -1]
        expected = torch.log_softmax(logits, dim=-1)[v.first_ids].numpy()
        np.testing.assert_allclose(batched[i], expected, atol=1e-4)
    np.testing.assert_allclose(score_labels(model, tok, v, prompts, 1, cfg.max_len_infer), batched, atol=1e-4)


def test_score_labels_refuses_overlong_prompts(loaded) -> None:
    _, model, tok, v = loaded
    with pytest.raises(ValueError, match="max_len"):
        score_labels(model, tok, v, [_prompt(tok, "hoax")], 1, 10)


# ---- loss ------------------------------------------------------------------------------------------

def _manual_loss(model, examples, weights=None) -> torch.Tensor:
    """Reference: each row alone, full logits, CE on supervised tokens (first one class-weighted)."""
    num, den = 0.0, 0.0
    for ex in examples:
        ids = torch.tensor([ex["input_ids"]])
        logits = model(input_ids=ids).logits[0, :-1].float()
        target = torch.tensor(ex["labels"][1:])
        ce = torch.nn.functional.cross_entropy(logits, target, ignore_index=IGNORE_INDEX, reduction="none")
        w = (target != IGNORE_INDEX).float()
        if weights is not None:
            first = int((target != IGNORE_INDEX).nonzero()[0])
            w[first] = weights[ex["class_idx"]]
        num, den = num + (ce * w).sum(), den + w.sum()
    return num / den


@pytest.mark.parametrize("weighted", [False, True])
def test_sft_loss_matches_unpadded_reference(loaded, weighted: bool) -> None:
    cfg, model, tok, v = loaded
    qcfg = tiny_llm_config(Path(cfg.model_name), Path(cfg.runs_dir).parent)
    df = synthetic_frame(3, ["en"], "x")
    df.loc[1, "text"] = "the very serious crisis is real " * 4  # rows of different lengths
    examples = encode_sft(df, tok, v, qcfg)
    weights = torch.tensor([0.5, 3.0, 1.5]) if weighted else None
    with torch.no_grad():
        got = sft_loss(model, collate(examples, tok.pad_token_id), weights)
        want = _manual_loss(model, examples, weights)
    assert got.item() == pytest.approx(want.item(), rel=1e-4)


def test_training_steps_reduce_the_loss(tiny_dir: Path, tmp_path: Path) -> None:
    cfg = tiny_llm_config(tiny_dir, tmp_path, lr=2e-2, grad_accum=1)
    torch.manual_seed(0)  # LoRA A matrices are initialised randomly
    model, tok = load_model(cfg, for_training=True)
    assert any(p.requires_grad for p in model.parameters())
    assert all(not p.requires_grad for n, p in model.named_parameters() if "lora_" not in n)
    v = build_verbalizer(tok, cfg.answers, labels=cfg.labels, eot_token=cfg.eot_token)
    batch = collate(encode_sft(synthetic_frame(6, ["en"], "x"), tok, v, cfg), tok.pad_token_id)
    optimizer = make_optimizer(model, cfg)
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lambda _: 1.0)
    scaler = make_scaler(torch.device("cpu"), cfg)
    losses = []
    model.train()
    for _ in range(25):
        losses.append(micro_step(model, batch, None, scaler, 1, torch.device("cpu"), cfg)[0])
        optimizer_step(model, optimizer, scheduler, scaler, cfg)
    # The toy's frozen 32-dim tied embeddings (init std 0.02) bound its logits to about +-0.6, so the
    # loss cannot fall far below ln(vocab); the check is that gradients reach and move the adapters.
    assert losses[-1] < 0.95 * losses[0], losses
    lora_b = [p for n, p in model.named_parameters() if "lora_B" in n]
    assert lora_b and all(p.abs().sum() > 0 for p in lora_b)  # B starts at zero


def test_micro_step_refuses_eval_mode(tiny_dir: Path, tmp_path: Path) -> None:
    """Gradient checkpointing only runs in train mode; a step in eval mode would silently use far more memory."""
    cfg = tiny_llm_config(tiny_dir, tmp_path, gradient_checkpointing=True)
    model, tok = load_model(cfg, for_training=True)
    assert model.is_activation_checkpointing  # transformers 5.23 name of is_gradient_checkpointing
    v = build_verbalizer(tok, cfg.answers, labels=cfg.labels, eot_token=cfg.eot_token)
    batch = collate(encode_sft(synthetic_frame(3, ["en"], "x"), tok, v, cfg), tok.pad_token_id)
    model.eval()
    with pytest.raises(RuntimeError, match="train mode"):
        micro_step(model, batch, None, make_scaler(torch.device("cpu"), cfg), 1, torch.device("cpu"), cfg)
    model.train()
    loss, tokens = micro_step(model, batch, None, make_scaler(torch.device("cpu"), cfg), 1, torch.device("cpu"), cfg)
    assert loss > 0 and tokens == int(batch["attention_mask"].sum())


def test_load_model_for_training_needs_a_qlora_config(loaded) -> None:
    cfg = loaded[0]
    with pytest.raises(ValueError, match="training"):
        load_model(cfg, for_training=True)


# ---- QLoRA run --------------------------------------------------------------------------------------

def test_train_qlora_writes_adapter_predictions_and_selection_then_final_record(tiny_dir: Path, frames, tmp_path: Path,
                                                                                monkeypatch) -> None:
    train, dev_frames = frames
    cfg = tiny_llm_config(tiny_dir, tmp_path, eval_every=2, epochs=2, patience=10, length_bucket=4)
    scored = []
    real = llm_train.score_slice
    monkeypatch.setattr(llm_train, "score_slice",
                        lambda m, t, v, df, *a, **kw: scored.append(len(df)) or real(m, t, v, df, *a, **kw))
    run_dir = tmp_path / "runs" / "r1"
    rec = train_qlora(cfg, train, dev_frames, 7, run_dir, data_files={"train": {"train.csv": "abc"}}, tags={"limit": 16})

    # selection dev scored at every eval; Dhoroni exactly once, after training
    assert scored[:-1] == [len(dev_frames[SELECTION_SLICE])] * rec["evals"] and scored[-1] == len(dev_frames[DHORONI_SLICE])
    steps_per_epoch = math.ceil(math.ceil(16 / cfg.batch_size) / cfg.grad_accum)
    assert rec["total_steps"] == 2 * steps_per_epoch and rec["evals"] == rec["total_steps"] // 2
    assert [h["step"] for h in rec["history"]] == list(range(2, rec["total_steps"] + 1, 2))
    assert rec["best_step"] in [h["step"] for h in rec["history"]]
    assert rec["dev"]["metrics"]["macro_f1"] == pytest.approx(max(h["dev_macro_f1"] for h in rec["history"]))

    for name in (f"{ADAPTER_DIR}/adapter_config.json", f"{ADAPTER_DIR}/adapter_model.safetensors", CONFIG_FILE,
                 "dev_predictions.csv", f"dev_{DHORONI_SLICE}_predictions.csv", "run.json"):
        assert (run_dir / name).exists(), name
    preds = pd.read_csv(run_dir / "dev_predictions.csv")
    assert list(preds.columns) == ["id", "lang", "label", "pred", "p_FAVOUR", "p_AGAINST", "p_NONE", "label_mass", "truncated"]
    np.testing.assert_allclose(preds[["p_FAVOUR", "p_AGAINST", "p_NONE"]].sum(axis=1), 1.0, atol=1e-5)

    runs = read_runs(Path(cfg.runs_log))  # selection line (before the extra slices), then the final line
    assert [r["run_id"] for r in runs] == ["r1", "r1"] and rec["run_id"] == "r1"
    assert [r["record_stage"] for r in runs] == ["selection", "final"] and runs[-1] == json.loads(json.dumps(rec))
    assert runs[0]["dev_slices"] == {} and runs[0]["dev_slices_pending"] == [DHORONI_SLICE]
    assert rec["dev_slices_pending"] == [] and runs[0]["dev"] == runs[1]["dev"]
    assert runs[0]["config_id"] == rec["config_id"] and runs[0]["timestamp"] == rec["timestamp"]
    kept, dropped = latest_per_seed(runs)  # the report aggregator keeps only the final line
    assert dropped == 1 and kept[0]["record_stage"] == "final"
    assert Path(cfg.runs_log).parent == tmp_path  # tests never touch ml_pipeline/runs.jsonl
    assert rec["kind"] == "llm-qlora" and rec["model"] == Path(tiny_dir).name.lower()
    assert rec["seed"] == 7 and rec["config"]["seed"] == 7 and rec["config"]["limit"] == 16
    assert len(rec["config"]["prompt_sha"]) == 12
    for key in ("seeds", "device", "runs_dir", "runs_log", "eval_dhoroni", "dhoroni_dev"):
        assert key not in rec["config"], key
    assert rec["train"]["files"] == {"train.csv": "abc"} and rec["train"]["label_counts"]["AGAINST"] == 5
    assert set(rec["dev"]["metrics"]["per_language"]) == {"en", "hi", "bn"}
    assert rec["dev_slices"][DHORONI_SLICE]["n_rows"] == 4 and "metrics" in rec["dev_slices"][DHORONI_SLICE]
    assert rec["truncated"] == {"train": 0, SELECTION_SLICE: 0, DHORONI_SLICE: 0}
    assert rec["peak_gpu_mib"] is None and rec["tokens_per_s"] > 0 and rec["trainable_params"] > 0
    assert rec["peak_gpu_mib_train"] is None and rec["peak_gpu_mib_extra_slices"] is None  # CPU
    assert rec["config"]["revision"] == cfg.revision and rec["resolved_revision"] is None  # local model dir
    assert (run_dir / TOKENIZER_DIR / "chat_template.jinja").exists()
    assert rec["class_weights"] is None and rec["versions"]["peft"]
    assert rec["skipped_updates"] == 0 and rec["nonfinite_losses"] == 0
    assert rec["dev"]["oom_retries"] == 0 and rec["dev_slices"][DHORONI_SLICE]["oom_retries"] == 0
    assert json.loads((run_dir / "run.json").read_text(encoding="utf-8")) == json.loads(json.dumps(rec))


def test_saved_adapter_is_the_best_step_and_extra_slices_use_it(tiny_dir: Path, frames, tmp_path: Path) -> None:
    """lora_dropout 0.2 (the fixture default is 0): dev scores logged during training must be eval-mode
    scores, or the reloaded adapter (eval mode) would not reproduce them."""
    train, dev_frames = frames
    cfg = tiny_llm_config(tiny_dir, tmp_path, eval_every=1, epochs=3, patience=50, lr=3e-2, lora_dropout=0.2)
    run_dir = tmp_path / "runs" / "best"
    rec = train_qlora(cfg, train, dev_frames, 3, run_dir)
    infer_cfg = replace(cfg, kind="llm-zeroshot")
    model, tok = load_model(infer_cfg, for_training=False, adapter_dir=run_dir / ADAPTER_DIR)
    v = build_verbalizer(tok, cfg.answers, labels=cfg.labels, eot_token=cfg.eot_token)
    for name, df in dev_frames.items():
        saved = pd.read_csv(run_dir / ("dev_predictions.csv" if name == SELECTION_SLICE else f"dev_{name}_predictions.csv"))
        logp = score_labels(model, tok, v, [_prompt(tok, t) for t in df["text"]], 4, cfg.max_len_infer)
        probs = np.exp(logp - logp.max(axis=1, keepdims=True))
        probs /= probs.sum(axis=1, keepdims=True)
        np.testing.assert_allclose(saved[["p_FAVOUR", "p_AGAINST", "p_NONE"]].to_numpy(), probs, atol=1e-4)
    assert rec["evals"] > 1


def test_same_seed_reproduces_and_seeds_share_config_id(tiny_dir: Path, frames, tmp_path: Path) -> None:
    train, dev_frames = frames
    dev_only = {SELECTION_SLICE: dev_frames[SELECTION_SLICE]}
    cfg = tiny_llm_config(tiny_dir, tmp_path)
    a = train_qlora(cfg, train, dev_only, 11, tmp_path / "runs" / "a")
    b = train_qlora(cfg, train, dev_only, 11, tmp_path / "runs" / "b")
    c = train_qlora(cfg, train, dev_only, 12, tmp_path / "runs" / "c")
    cols = ["p_FAVOUR", "p_AGAINST", "p_NONE"]
    pa, pb, pc = (pd.read_csv(tmp_path / "runs" / r / "dev_predictions.csv")[cols].to_numpy() for r in "abc")
    np.testing.assert_allclose(pa, pb, atol=1e-6)
    assert not np.allclose(pa, pc, atol=1e-6)
    assert [h["train_loss"] for h in a["history"]] == pytest.approx([h["train_loss"] for h in b["history"]])
    assert a["config_id"] == b["config_id"] == c["config_id"] and a["dev_slices"] == {}
    assert a["record_stage"] == "final" and a["dev_slices_pending"] == []  # no extra slice: one line per run
    assert [r["run_id"] for r in read_runs(Path(cfg.runs_log))] == ["a", "b", "c"]


def test_imbalance_options_are_logged(tiny_dir: Path, frames, tmp_path: Path) -> None:
    train, dev_frames = frames
    dev_only = {SELECTION_SLICE: dev_frames[SELECTION_SLICE]}
    weighted = train_qlora(tiny_llm_config(tiny_dir, tmp_path, class_weighted=True), train, dev_only, 1,
                           tmp_path / "runs" / "w")
    assert set(weighted["class_weights"]) == set(LABELS) and weighted["class_weights"]["AGAINST"] > 1.0
    over = train_qlora(tiny_llm_config(tiny_dir, tmp_path, oversample=True), train, dev_only, 1, tmp_path / "runs" / "o")
    assert set(over["train"]["label_counts_trained"].values()) == {6}  # 6 / 5 / 5 -> 6 each
    assert over["train"]["label_counts"] == {"FAVOUR": 6, "AGAINST": 5, "NONE": 5}


def test_bad_inputs_raise_before_any_file(tiny_dir: Path, frames, tmp_path: Path) -> None:
    train, dev_frames = frames
    cfg = tiny_llm_config(tiny_dir, tmp_path)
    leaked = train.head(1).assign(id=train["id"].iat[0] + "#hi", lang="hi")
    with pytest.raises(ValueError, match="share"):
        train_qlora(cfg, train, {SELECTION_SLICE: pd.concat([dev_frames[SELECTION_SLICE], leaked])}, 1, tmp_path / "runs" / "x")
    with pytest.raises(ValueError, match="selection"):
        train_qlora(cfg, train, {DHORONI_SLICE: dev_frames[DHORONI_SLICE]}, 1, tmp_path / "runs" / "x")
    with pytest.raises(ValueError, match="outside"):
        train_qlora(cfg, train.assign(label="favor"), dev_frames, 1, tmp_path / "runs" / "x")
    with pytest.raises(ValueError, match="llm-qlora"):
        train_qlora(replace(cfg, kind="llm-zeroshot"), train, dev_frames, 1, tmp_path / "runs" / "x")
    assert not (tmp_path / "runs").exists() and not Path(cfg.runs_log).exists()


# ---- prompting runs ----------------------------------------------------------------------------------

def test_zero_shot_run_logs_every_slice(loaded, frames, tmp_path: Path) -> None:
    _, model, tok, _ = loaded
    cfg = tiny_llm_config(Path(loaded[0].model_name), tmp_path, kind="llm-zeroshot")
    _, dev_frames = frames
    rec = eval_prompting(cfg, model, tok, dev_frames, 42, tmp_path / "runs" / "z")
    assert rec["kind"] == "llm-zeroshot" and rec["few_shot_ids"] == [] and rec["train"]["n_rows"] == 0
    assert set(rec["dev_slices"]) == {DHORONI_SLICE} and rec["dev"]["n_rows"] == 9
    assert 0 < rec["dev"]["label_mass_mean"] <= 1
    assert (tmp_path / "runs" / "z" / f"dev_{DHORONI_SLICE}_predictions.csv").exists()
    assert (tmp_path / "runs" / "z" / CONFIG_FILE).exists()
    assert [r["record_stage"] for r in read_runs(Path(cfg.runs_log))] == ["selection", "final"]


def test_few_shot_examples_come_from_train_and_ids_stay_out_of_config(loaded, frames, tmp_path: Path) -> None:
    _, model, tok, _ = loaded
    cfg = tiny_llm_config(Path(loaded[0].model_name), tmp_path, kind="llm-fewshot", seeds=[1, 2])
    train, dev_frames = frames
    recs = [eval_prompting(cfg, model, tok, dev_frames, s, tmp_path / "runs" / f"f{s}", few_shot_pool=train)
            for s in (1, 2)]
    for rec in recs:
        assert len(rec["few_shot_ids"]) == 3 and set(rec["few_shot_ids"]) <= set(train["id"])
        assert rec["train"]["role"] == "few-shot pool"
    assert recs[0]["config_id"] == recs[1]["config_id"]
    with pytest.raises(ValueError, match="few_shot_pool"):
        eval_prompting(cfg, model, tok, dev_frames, 3, tmp_path / "runs" / "f3")
    with pytest.raises(ValueError, match="share"):  # a pool that overlaps dev is refused
        eval_prompting(cfg, model, tok, dev_frames, 3, tmp_path / "runs" / "f3",
                       few_shot_pool=pd.concat([train, dev_frames[SELECTION_SLICE]]))


# ---- device, memory and truncation bookkeeping ---------------------------------------------------------

def test_model_device_follows_the_decoder_layers(tiny_dir: Path) -> None:
    """With embed_on_cpu the first parameter (the embedding) is not where the decoder layers run."""
    from transformers import AutoModelForCausalLM

    model = AutoModelForCausalLM.from_pretrained(tiny_dir, dtype=torch.float32)
    model.model.embed_tokens.to("meta")  # stands in for an embedding kept on another device
    assert next(model.parameters()).device.type == "meta" and model_device(model).type == "cpu"


def test_eval_prompting_logs_the_decoder_device(loaded, frames, tmp_path: Path, monkeypatch) -> None:
    """eval_prompting measures and logs the device of model_device(model), as score_labels uses."""
    _, model, tok, _ = loaded
    cfg = tiny_llm_config(Path(loaded[0].model_name), tmp_path, kind="llm-zeroshot")
    gpu = torch.device("cuda", 0)  # never touched: the peak helpers are fakes, scoring stays on the CPU
    seen = []
    monkeypatch.setattr(llm_train, "model_device", lambda m: gpu)
    monkeypatch.setattr(llm_train, "reset_peak", lambda d: seen.append(("reset", d)))
    monkeypatch.setattr(llm_train, "peak_gpu_mib",
                        lambda d: seen.append(("peak", d)) or ((321.0, 400.0) if d.type == "cuda" else (None, None)))
    rec = eval_prompting(cfg, model, tok, {SELECTION_SLICE: frames[1][SELECTION_SLICE]}, 42, tmp_path / "runs" / "d")
    assert seen == [("reset", gpu), ("peak", gpu)]
    assert rec["device"] == "cuda:0" and (rec["peak_gpu_mib"], rec["peak_gpu_reserved_mib"]) == (321.0, 400.0)


def test_peak_memory_is_split_between_training_and_extra_slices(tiny_dir: Path, frames, tmp_path: Path,
                                                                 monkeypatch) -> None:
    """The training peak is read right after the loop; the peak is reset before the extra slices."""
    train, dev_frames = frames
    cfg = tiny_llm_config(tiny_dir, tmp_path, eval_every=2)
    events, peaks = [], iter([(100.0, 120.0), (40.0, 60.0), (90.0, 95.0)])
    real = llm_train.score_slice
    monkeypatch.setattr(llm_train, "reset_peak", lambda d: events.append("reset"))
    monkeypatch.setattr(llm_train, "peak_gpu_mib", lambda d: events.append("peak") or next(peaks))
    monkeypatch.setattr(llm_train, "score_slice",
                        lambda m, t, v, df, *a, **kw: events.append(len(df)) or real(m, t, v, df, *a, **kw))
    rec = train_qlora(cfg, train, dev_frames, 7, tmp_path / "runs" / "p")
    n_dev, n_extra = len(dev_frames[SELECTION_SLICE]), len(dev_frames[DHORONI_SLICE])
    assert events[0] == "reset" and set(events[1:-4]) == {n_dev} and events[-4:] == ["peak", "reset", n_extra, "peak"]
    assert (rec["peak_gpu_mib_train"], rec["peak_gpu_reserved_mib_train"]) == (100.0, 120.0)
    assert (rec["peak_gpu_mib_extra_slices"], rec["peak_gpu_reserved_mib_extra_slices"]) == (40.0, 60.0)
    assert (rec["peak_gpu_mib"], rec["peak_gpu_reserved_mib"]) == (100.0, 120.0)  # the run's overall peak

    only_dev = train_qlora(cfg, train, {SELECTION_SLICE: dev_frames[SELECTION_SLICE]}, 7, tmp_path / "runs" / "q")
    assert only_dev["peak_gpu_mib_train"] == 90.0 and only_dev["peak_gpu_mib_extra_slices"] is None
    assert only_dev["peak_gpu_mib"] == 90.0


def test_truncation_counts_distinct_train_rows_not_oversampled_copies(tiny_dir: Path, tmp_path: Path) -> None:
    labels = ["FAVOUR", "NONE"] * 3 + ["AGAINST"]
    train = synthetic_frame(7, ["en"], "tr", label_cycle=labels)  # 3 / 3 / 1 -> AGAINST oversampled x3
    train.loc[6, "text"] = "hoax scam lie fake myth " * 400  # far longer than max_len_train
    cfg = tiny_llm_config(tiny_dir, tmp_path, oversample=True)
    rec = train_qlora(cfg, train, {SELECTION_SLICE: synthetic_frame(6, ["en"], "dv")}, 1, tmp_path / "runs" / "t")
    assert rec["train"]["label_counts_trained"]["AGAINST"] == 3
    assert rec["train"]["truncated"] == rec["truncated"]["train"] == 1  # one distinct row was cut
    assert rec["train"]["truncated_examples_trained"] == 3              # seen three times in training


# ---- review 2026-11-30: scoring order, OOM retry, logits_to_keep, eval mode ---------------------------

ORIGINAL_SFT_LOSS = llm_train.sft_loss


def _recording_hooks(model, lm_head, seen: dict, *, oom_above: int | None = None):
    """Hooks recording each scoring forward (batch, width, logits_to_keep, training flag) and the lm_head
    output length; with `oom_above`, a batch larger than that raises a (synthetic) CUDA out-of-memory error."""
    def pre(module, args, kwargs):
        ids = kwargs["input_ids"]
        if oom_above is not None and ids.shape[0] > oom_above:
            raise torch.cuda.OutOfMemoryError("CUDA out of memory. Tried to allocate 2.00 GiB (synthetic)")
        seen["calls"].append((ids.shape[0], ids.shape[1], kwargs.get("logits_to_keep"), module.training))

    def head(module, args, output):
        seen["head_len"].append(output.shape[1])

    return [model.register_forward_pre_hook(pre, with_kwargs=True), lm_head.register_forward_hook(head)]


def test_score_labels_runs_longest_first_in_eval_mode_with_one_logit_position(loaded) -> None:
    cfg, model, tok, v = loaded
    texts = ["hoax", "the very serious crisis is real and we must act now " * 4, "cricket", "real crisis " * 2, "a"]
    prompts = [_prompt(tok, t) for t in texts]
    seen = {"calls": [], "head_len": []}
    hooks = _recording_hooks(model, model.get_output_embeddings(), seen)
    model.train()  # a caller in train mode (as in train_qlora) must still be scored in eval mode
    try:
        logp = score_labels(model, tok, v, prompts, 2, cfg.max_len_infer)
        restored = model.training
    finally:
        for h in hooks:
            h.remove()
        model.eval()
    assert restored  # the caller's mode comes back
    widths = [w for _, w, _, _ in seen["calls"]]
    longest = max(len(tok(p, add_special_tokens=False)["input_ids"]) for p in prompts)
    assert widths[0] == longest and widths == sorted(widths, reverse=True)  # an OOM would show on batch 1
    assert {k for _, _, k, _ in seen["calls"]} == {1} and set(seen["head_len"]) == {1}  # logits_to_keep=1
    assert not any(training for *_, training in seen["calls"])  # LoRA dropout is off while scoring
    np.testing.assert_allclose(score_labels(model, tok, v, prompts, 1, cfg.max_len_infer), logp, atol=1e-4)


def test_score_labels_halves_the_batch_after_out_of_memory(loaded) -> None:
    cfg, model, tok, v = loaded
    prompts = [_prompt(tok, t) for t in ["hoax", "real crisis now", "cricket", "warming is real " * 3, "act"]]
    want = score_labels(model, tok, v, prompts, 4, cfg.max_len_infer)
    seen, halvings = {"calls": [], "head_len": []}, []
    hooks = _recording_hooks(model, model.get_output_embeddings(), seen, oom_above=1)
    try:
        got = score_labels(model, tok, v, prompts, 4, cfg.max_len_infer, on_oom=halvings.append)
        sizes = [b for b, *_ in seen["calls"]]
        with pytest.raises(torch.cuda.OutOfMemoryError):  # min_batch: the probe measures the configured batch
            score_labels(model, tok, v, prompts, 4, cfg.max_len_infer, min_batch=4)
        for h in hooks:
            h.remove()
        hooks = _recording_hooks(model, model.get_output_embeddings(), seen, oom_above=0)
        model.train()
        with pytest.raises(torch.cuda.OutOfMemoryError):  # batch 1 still failing is raised ...
            score_labels(model, tok, v, prompts, 1, cfg.max_len_infer)
        restored = model.training                          # ... with the caller's mode restored
    finally:
        for h in hooks:
            h.remove()
        model.eval()
    assert halvings == [2, 1] and restored
    assert sizes == [1] * len(prompts)  # the halved size is kept for the remaining (shorter) rows
    np.testing.assert_allclose(got, want, atol=1e-4)


def test_label_head_loss_computes_only_the_last_logit(tiny_dir: Path, tmp_path: Path) -> None:
    cfg = tiny_llm_config(tiny_dir, tmp_path, label_head="label_rows")
    rows, tok = load_model(replace(cfg, kind="llm-zeroshot"), for_training=False)
    v = build_verbalizer(tok, cfg.answers, labels=cfg.labels, eot_token=cfg.eot_token)
    examples = encode_sft(synthetic_frame(3, ["en"], "x"), tok, v, cfg)
    seen = {"calls": [], "head_len": []}
    hooks = _recording_hooks(rows, rows.get_output_embeddings(), seen)
    try:
        with torch.no_grad():
            llm_train.label_head_loss(rows, collate(examples, tok.pad_token_id), 3)
    finally:
        for h in hooks:
            h.remove()
    assert [k for _, _, k, _ in seen["calls"]] == [1] and seen["head_len"] == [1]


# ---- class weights on the full-head path (shipped configs) ---------------------------------------------

def _peaked(tiny_dir: Path):
    """The tiny model with its tied embedding scaled x40: per-token CE then varies strongly between
    tokens, so a class weight on the first answer token visibly moves the mean (the random toy is
    otherwise near-uniform and weighted == unweighted to about 1e-5)."""
    from transformers import AutoModelForCausalLM

    model = AutoModelForCausalLM.from_pretrained(tiny_dir, dtype=torch.float32).eval()
    with torch.no_grad():
        model.get_input_embeddings().weight.mul_(40.0)
    return model


def test_sft_loss_class_weights_change_the_loss_and_match_the_reference(loaded, tiny_dir: Path) -> None:
    cfg, _, tok, v = loaded
    model = _peaked(tiny_dir)
    qcfg = tiny_llm_config(Path(cfg.model_name), Path(cfg.runs_dir).parent)
    df = synthetic_frame(3, ["en"], "x")
    df.loc[1, "text"] = "the very serious crisis is real " * 4
    examples = encode_sft(df, tok, v, qcfg)
    weights = torch.tensor([0.1, 10.0, 1.0])
    with torch.no_grad():
        plain = sft_loss(model, collate(examples, tok.pad_token_id), None).item()
        got = sft_loss(model, collate(examples, tok.pad_token_id), weights).item()
        want = _manual_loss(model, examples, weights).item()
    assert got == pytest.approx(want, rel=1e-4)
    assert abs(got - plain) > 0.01 * plain  # 100x the tolerance above: dropping the weights fails


@pytest.mark.parametrize("head,loss_fn,arg", [("full", "sft_loss", 2), ("label_rows", "label_head_loss", 3)])
def test_train_qlora_passes_the_class_weights_to_every_micro_step(tiny_dir: Path, frames, tmp_path: Path,
                                                                 monkeypatch, head: str, loss_fn: str, arg: int) -> None:
    train, dev_frames = frames
    dev_only = {SELECTION_SLICE: dev_frames[SELECTION_SLICE]}
    real, seen = getattr(llm_train, loss_fn), []
    monkeypatch.setattr(llm_train, loss_fn, lambda *a: seen.append(a[arg]) or real(*a))
    want = class_weights(train["label"].tolist(), LABELS)
    rec = train_qlora(tiny_llm_config(tiny_dir, tmp_path, class_weighted=True, label_head=head), train, dev_only, 1,
                      tmp_path / "runs" / "w")
    assert len(seen) == 8 and all(w is not None and torch.equal(w.cpu(), want) for w in seen)  # 8 micro-steps
    assert rec["class_weights"] == pytest.approx(dict(zip(LABELS, want.tolist())))
    seen.clear()
    train_qlora(tiny_llm_config(tiny_dir, tmp_path, label_head=head), train, dev_only, 1, tmp_path / "runs" / "u")
    assert len(seen) == 8 and all(w is None for w in seen)


# ---- early stopping inside train_qlora ----------------------------------------------------------------

def _scripted_scores(monkeypatch, scores: list[float]) -> None:
    """Selection Macro-F1 values replaced, in order, by `scores` (predictions stay real)."""
    real, values = llm_train.score_slice, iter(scores)

    def scripted(*a, **kw):
        metrics, table = real(*a, **kw)
        return {**metrics, "macro_f1": next(values)}, table

    monkeypatch.setattr(llm_train, "score_slice", scripted)


def test_early_stopping_ends_the_run_after_patience_bad_evals(tiny_dir: Path, frames, tmp_path: Path,
                                                              monkeypatch) -> None:
    """Scores 0.5, 0.4, 0.3, then better ones: with patience 2 the run must stop at step 3 of 8 (epoch 1)
    and keep step 1, never reaching the later 'improvements'."""
    train, dev_frames = frames
    _scripted_scores(monkeypatch, [0.5, 0.4, 0.3, 0.9, 0.95, 0.97, 0.98, 0.99])
    cfg = tiny_llm_config(tiny_dir, tmp_path, eval_every=1, epochs=2, patience=2)
    rec = train_qlora(cfg, train, {SELECTION_SLICE: dev_frames[SELECTION_SLICE]}, 1, tmp_path / "runs" / "es")
    assert rec["total_steps"] == 8 and rec["steps_run"] == 3 < rec["total_steps"]
    assert rec["evals"] == cfg.patience + 1 and [h["step"] for h in rec["history"]] == [1, 2, 3]
    assert {h["epoch"] for h in rec["history"]} == {1}  # no step of epoch 2 after the stop
    assert rec["best_step"] == 1 and rec["dev"]["metrics"]["macro_f1"] == 0.5


# ---- selection record first; an out-of-memory extra slice is recorded, not fatal ----------------------

def _oom_on_slice(monkeypatch, prefix: str, run_dir: Path, runs_log: Path, seen: list) -> None:
    """score_slice raises a (synthetic) CUDA OOM for the slice whose ids start with `prefix`, after
    noting whether the selection record had already been written."""
    real = llm_train.score_slice

    def fake(m, t, v, df, *a, **kw):
        if str(df["id"].iat[0]).startswith(prefix):
            seen.append(([r["record_stage"] for r in read_runs(runs_log)], (run_dir / "run.json").exists()))
            raise torch.cuda.OutOfMemoryError("CUDA out of memory. Tried to allocate 1.17 GiB (synthetic)")
        return real(m, t, v, df, *a, **kw)

    monkeypatch.setattr(llm_train, "score_slice", fake)


def _check_oom_record(rec: dict, run_dir: Path, runs_log: Path, n_extra: int) -> None:
    sl = rec["dev_slices"][DHORONI_SLICE]
    assert sl["oom"] is True and "metrics" not in sl and "CUDA out of memory" in sl["error"]
    assert sl["n_rows"] == n_extra and sl["fingerprint"] and sl["truncated"] == 0
    assert rec["truncated"][DHORONI_SLICE] == 0 and slice_macro_f1(rec) == {DHORONI_SLICE: "oom"}
    assert not (run_dir / f"dev_{DHORONI_SLICE}_predictions.csv").exists()
    runs = read_runs(runs_log)
    assert [r["record_stage"] for r in runs] == ["selection", "final"] and runs[-1] == json.loads(json.dumps(rec))
    assert json.loads((run_dir / "run.json").read_text(encoding="utf-8"))["record_stage"] == "final"


def test_train_qlora_logs_selection_before_extra_slices_and_survives_their_oom(tiny_dir: Path, frames,
                                                                              tmp_path: Path, monkeypatch) -> None:
    train, dev_frames = frames
    cfg = tiny_llm_config(tiny_dir, tmp_path)
    run_dir, seen = tmp_path / "runs" / "oom", []
    _oom_on_slice(monkeypatch, "dh", run_dir, Path(cfg.runs_log), seen)
    rec = train_qlora(cfg, train, dev_frames, 1, run_dir)
    assert seen == [(["selection"], True)]  # the selection result was logged before the extra slice ran
    assert rec["dev"]["metrics"]["macro_f1"] >= 0 and (run_dir / "dev_predictions.csv").exists()
    _check_oom_record(rec, run_dir, Path(cfg.runs_log), len(dev_frames[DHORONI_SLICE]))


def test_eval_prompting_logs_selection_before_extra_slices_and_survives_their_oom(loaded, frames, tmp_path: Path,
                                                                                 monkeypatch) -> None:
    _, model, tok, _ = loaded
    cfg = tiny_llm_config(Path(loaded[0].model_name), tmp_path, kind="llm-zeroshot")
    run_dir, seen = tmp_path / "runs" / "zo", []
    _oom_on_slice(monkeypatch, "dh", run_dir, Path(cfg.runs_log), seen)
    rec = eval_prompting(cfg, model, tok, frames[1], 42, run_dir)
    assert seen == [(["selection"], True)]
    _check_oom_record(rec, run_dir, Path(cfg.runs_log), len(frames[1][DHORONI_SLICE]))


# ---- non-finite losses / skipped optimizer updates -------------------------------------------------------

def _nan_micro_steps(monkeypatch, which) -> None:
    """sft_loss returns NaN on the micro-step calls whose 0-based index is in `which`."""
    calls = iter(range(10**6))
    monkeypatch.setattr(llm_train, "sft_loss",
                        lambda *a: ORIGINAL_SFT_LOSS(*a) * (float("nan") if next(calls) in which else 1.0))


@pytest.mark.parametrize("enabled", [False, True], ids=["no-scaler(bf16-fp32)", "grad-scaler(fp16)"])
def test_optimizer_step_reports_and_skips_non_finite_updates(tiny_dir: Path, tmp_path: Path, monkeypatch,
                                                             enabled: bool) -> None:
    cfg = tiny_llm_config(tiny_dir, tmp_path, grad_accum=1)
    torch.manual_seed(0)
    model, tok = load_model(cfg, for_training=True)
    v = build_verbalizer(tok, cfg.answers, labels=cfg.labels, eot_token=cfg.eot_token)
    batch = collate(encode_sft(synthetic_frame(4, ["en"], "x"), tok, v, cfg), tok.pad_token_id)
    optimizer = make_optimizer(model, cfg)
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lambda _: 1.0)
    # the fp16 path (GradScaler on) runs on the CPU too: torch.amp.GradScaler supports the CPU device
    scaler = torch.amp.GradScaler("cpu", enabled=enabled, init_scale=1024.0)
    cpu = torch.device("cpu")
    model.train()
    micro_step(model, batch, None, scaler, 1, cpu, cfg)
    assert optimizer_step(model, optimizer, scheduler, scaler, cfg) is True  # a normal update
    before = {n: p.detach().clone() for n, p in model.named_parameters() if p.requires_grad}
    _nan_micro_steps(monkeypatch, {0})
    loss, _ = micro_step(model, batch, None, scaler, 1, cpu, cfg)
    assert math.isnan(loss)
    scale = scaler.get_scale()
    assert optimizer_step(model, optimizer, scheduler, scaler, cfg) is False  # skipped ...
    for n, p in model.named_parameters():
        if p.requires_grad:
            assert torch.equal(p, before[n]), n  # ... and the adapters were not touched
    assert (scaler.get_scale() < scale) == enabled  # only an enabled scaler backs off


def test_skipped_updates_are_logged_and_too_many_abort_the_run(tiny_dir: Path, frames, tmp_path: Path,
                                                              monkeypatch) -> None:
    train, dev_frames = frames
    dev_only = {SELECTION_SLICE: dev_frames[SELECTION_SLICE]}
    _nan_micro_steps(monkeypatch, {0})  # 1 of 16 micro-batches -> 1 of 8 updates skipped (12.5%)
    rec = train_qlora(tiny_llm_config(tiny_dir, tmp_path, epochs=2, patience=50, max_skipped_update_frac=0.2), train,
                      dev_only, 1, tmp_path / "runs" / "ok")
    assert rec["skipped_updates"] == 1 and rec["nonfinite_losses"] == 1 and rec["steps_run"] == 8
    assert all(h["train_loss"] is not None and math.isfinite(h["train_loss"]) for h in rec["history"])
    assert "max_skipped_update_frac" not in rec["config"]  # a guard: config_id unchanged

    for name, nan_calls in (("bad", {0}), ("nan", range(10**3))):  # default limit 0.1; then every update NaN
        _nan_micro_steps(monkeypatch, set(nan_calls))
        with pytest.raises(RuntimeError, match="skipped.*invalid"):
            train_qlora(tiny_llm_config(tiny_dir, tmp_path, epochs=2), train, dev_only, 1, tmp_path / "runs" / name)
        evidence = json.loads((tmp_path / "runs" / name / INVALID_FILE).read_text(encoding="utf-8"))
        # aborted right after step 1: 1 skipped update already exceeds 0.1 x 8 planned steps
        assert evidence["skipped_updates"] == 1 and evidence["steps_run"] == 1 and evidence["total_steps"] == 8
        assert not (tmp_path / "runs" / name / "run.json").exists()
    assert [r["run_id"] for r in read_runs(tmp_path / "runs.jsonl")] == ["ok"]  # invalid runs are never logged


# ---- train / dev disjointness on every slice ---------------------------------------------------------

def test_train_rows_leaked_into_the_dhoroni_slice_are_refused(tiny_dir: Path, loaded, frames, tmp_path: Path) -> None:
    train, dev_frames = frames
    leak = train.head(1).assign(id=train["id"].iat[0] + "#bn", lang="bn")
    leaked = {**dev_frames, DHORONI_SLICE: pd.concat([dev_frames[DHORONI_SLICE], leak], ignore_index=True)}
    with pytest.raises(ValueError, match="share"):
        train_qlora(tiny_llm_config(tiny_dir, tmp_path), train, leaked, 1, tmp_path / "runs" / "x")
    _, model, tok, _ = loaded
    fs = tiny_llm_config(Path(loaded[0].model_name), tmp_path, kind="llm-fewshot")
    with pytest.raises(ValueError, match="share"):  # a few-shot pool overlapping the Dhoroni slice
        eval_prompting(fs, model, tok, leaked, 1, tmp_path / "runs" / "y", few_shot_pool=train)
    assert not (tmp_path / "runs").exists() and not (tmp_path / "runs.jsonl").exists()


# ---- per-slice truncation counts and label mass ---------------------------------------------------------

LONG = "hoax scam lie fake myth " * 400  # far longer than max_len_infer=1024 tokens


def _with_long_rows(frames):
    train, dev_frames = frames
    dev, dh = dev_frames[SELECTION_SLICE].copy(), dev_frames[DHORONI_SLICE].copy()
    dev.loc[4, "text"], dh.loc[2, "text"] = LONG, LONG
    return train, {SELECTION_SLICE: dev, DHORONI_SLICE: dh}


def _flagged(path: Path) -> list[str]:
    table = pd.read_csv(path)
    return table.loc[table["truncated"].astype(bool), "id"].tolist()


def test_train_qlora_counts_truncated_rows_per_slice(tiny_dir: Path, frames, tmp_path: Path) -> None:
    train, dev_frames = _with_long_rows(frames)
    run_dir = tmp_path / "runs" / "tr"
    rec = train_qlora(tiny_llm_config(tiny_dir, tmp_path), train, dev_frames, 1, run_dir)
    assert rec["truncated"] == {"train": 0, SELECTION_SLICE: 1, DHORONI_SLICE: 1}
    assert rec["dev"]["truncated"] == 1 and rec["dev_slices"][DHORONI_SLICE]["truncated"] == 1
    assert _flagged(run_dir / "dev_predictions.csv") == [dev_frames[SELECTION_SLICE]["id"].iat[4]]
    assert _flagged(run_dir / f"dev_{DHORONI_SLICE}_predictions.csv") == [dev_frames[DHORONI_SLICE]["id"].iat[2]]


def test_eval_prompting_truncation_and_label_mass_match_direct_scoring(loaded, frames, tmp_path: Path) -> None:
    cfg0, model, tok, v = loaded
    _, dev_frames = _with_long_rows(frames)
    cfg = tiny_llm_config(Path(cfg0.model_name), tmp_path, kind="llm-zeroshot")
    run_dir = tmp_path / "runs" / "lm"
    rec = eval_prompting(cfg, model, tok, dev_frames, 42, run_dir)
    assert rec["truncated"] == {SELECTION_SLICE: 1, DHORONI_SLICE: 1}
    for name, df in dev_frames.items():
        saved = pd.read_csv(run_dir / ("dev_predictions.csv" if name == SELECTION_SLICE else f"dev_{name}_predictions.csv"))
        prompts, cut = build_prompts(df, tok, cfg, max_len=cfg.max_len_infer)
        mass = np.exp(score_labels(model, tok, v, prompts, 2, cfg.max_len_infer)).sum(axis=1)
        np.testing.assert_allclose(saved["label_mass"], mass, rtol=1e-3)
        assert (saved["label_mass"] < 1).all() and saved["truncated"].astype(bool).tolist() == cut
    assert rec["dev"]["label_mass_mean"] == pytest.approx(pd.read_csv(run_dir / "dev_predictions.csv")["label_mass"].mean())


# ---- LoRA+ optimizer ------------------------------------------------------------------------------------

@pytest.mark.parametrize("variant", [{}, {"peft_method": "dora"},
                                     {"label_head": "label_rows", "label_head_trainable": True}],
                         ids=["lora", "dora", "trainable-label-head"])
def test_loraplus_groups_lora_b_at_ratio_times_lr(tiny_dir: Path, tmp_path: Path, variant: dict) -> None:
    from transformers import get_linear_schedule_with_warmup

    cfg = tiny_llm_config(tiny_dir, tmp_path, optimizer="loraplus", loraplus_lr_ratio=16.0, lr=1e-3,
                          weight_decay=0.01, **variant)
    model, _ = load_model(cfg, for_training=True)
    optimizer = make_optimizer(model, cfg)
    group_of = {id(p): g for g in optimizer.param_groups for p in g["params"]}
    named = [(n, p) for n, p in model.named_parameters() if p.requires_grad]
    assert all(id(p) in group_of for _, p in named)  # every trainable parameter is optimised
    a = [(group_of[id(p)]["lr"], group_of[id(p)]["weight_decay"]) for n, p in named if "lora_A" in n]
    b = [(group_of[id(p)]["lr"], group_of[id(p)]["weight_decay"]) for n, p in named if "lora_B" in n]
    assert a and b and a == [(1e-3, 0.01)] * len(a)  # weight decay reaches the LoRA+ groups (not silently 0)
    assert b == [(pytest.approx(16e-3), 0.01)] * len(b)
    head = [group_of[id(p)]["lr"] for n, p in named if "modules_to_save" in n]
    assert head == ([1e-3] if variant.get("label_head_trainable") else [])  # a trainable head learns at lr
    scheduler = get_linear_schedule_with_warmup(optimizer, 2, 10)
    for _ in range(3):
        optimizer.step()
        scheduler.step()
    lora_a = next(p for n, p in named if "lora_A" in n)
    lora_b = next(p for n, p in named if "lora_B" in n)
    assert group_of[id(lora_b)]["lr"] / group_of[id(lora_a)]["lr"] == pytest.approx(16.0)  # schedule keeps the ratio


def test_loraplus_trains_and_enters_the_config_id_only_when_used(tiny_dir: Path, frames, tmp_path: Path) -> None:
    train, dev_frames = frames
    dev_only = {SELECTION_SLICE: dev_frames[SELECTION_SLICE]}
    plus = train_qlora(tiny_llm_config(tiny_dir, tmp_path, optimizer="loraplus"), train, dev_only, 1,
                       tmp_path / "runs" / "p")
    adamw = train_qlora(tiny_llm_config(tiny_dir, tmp_path), train, dev_only, 1, tmp_path / "runs" / "a")
    assert plus["config"]["optimizer"] == "loraplus" and plus["config"]["loraplus_lr_ratio"] == 16.0
    assert "optimizer" not in adamw["config"] and "loraplus_lr_ratio" not in adamw["config"]  # earlier runs keep ids
    assert plus["config_id"] != adamw["config_id"] and plus["skipped_updates"] == 0


# ---- greedy-generation agreement diagnostic -------------------------------------------------------------

def test_generation_agreement_is_off_by_default_and_never_changes_predictions(loaded, frames, tmp_path: Path,
                                                                             monkeypatch) -> None:
    cfg0, model, tok, _ = loaded
    sel = {SELECTION_SLICE: frames[1][SELECTION_SLICE]}
    off = eval_prompting(tiny_llm_config(Path(cfg0.model_name), tmp_path, kind="llm-zeroshot"), model, tok, sel, 3,
                         tmp_path / "runs" / "off")
    assert off["first_token_generation_agreement"] is None

    texts = llm_train.generate_answers(model, tok, [_prompt(tok, "hoax"), _prompt(tok, "real")], max_new_tokens=3,
                                       batch_size=2, eos_token_id=tok.eos_token_id)  # real greedy decoding on the toy
    assert len(texts) == 2 and all(isinstance(x, str) for x in texts) and not model.training
    preds = pd.read_csv(tmp_path / "runs" / "off" / "dev_predictions.csv")["pred"].tolist()
    asked = []

    def scripted(m, t, prompts, **kw):
        """Agree on the first sampled row, a different label on the second, junk on the rest."""
        asked.append(kw)
        other = "NONE" if preds[1] != "NONE" else "FAVOUR"
        return [f"**{preds[0]}**", other] + ["maybe"] * (len(prompts) - 2)

    monkeypatch.setattr(llm_train, "generate_answers", scripted)
    cfg = tiny_llm_config(Path(cfg0.model_name), tmp_path, kind="llm-zeroshot", generation_check_rows=len(preds))
    on = eval_prompting(cfg, model, tok, sel, 3, tmp_path / "runs" / "on")
    assert on["first_token_generation_agreement"] == {"rows": len(preds), "agree": 1, "unparsed": len(preds) - 2,
                                                      "rate": 1 / len(preds)}
    assert asked[0]["max_new_tokens"] >= 2 and asked[0]["batch_size"] == cfg.eval_batch_size
    assert "generation_check_rows" not in on["config"] and on["config_id"] == off["config_id"]
    cols = ["pred", "p_FAVOUR", "p_AGAINST", "p_NONE"]
    pd.testing.assert_frame_equal(pd.read_csv(tmp_path / "runs" / "on" / "dev_predictions.csv")[cols],
                                  pd.read_csv(tmp_path / "runs" / "off" / "dev_predictions.csv")[cols])


def test_train_qlora_generation_check_uses_the_best_adapter(tiny_dir: Path, frames, tmp_path: Path,
                                                            monkeypatch) -> None:
    """Scores fall after step 1, so the best (saved) adapter is step 1 while training ran to step 8; the
    generation check must run with the saved adapter, even with no extra slice to restore it for."""
    from safetensors.torch import load_file

    train, dev_frames = frames
    _scripted_scores(monkeypatch, [0.9, 0.5, 0.4, 0.3, 0.2, 0.1, 0.05, 0.01])
    real, seen = llm_train.generate_answers, []
    monkeypatch.setattr(llm_train, "generate_answers",
                        lambda model, tok, prompts, **kw: seen.append(llm_train._lora_state(model)) or real(model, tok, prompts, **kw))
    cfg = tiny_llm_config(tiny_dir, tmp_path, eval_every=1, epochs=2, patience=50, lr=3e-2, generation_check_rows=4)
    run_dir = tmp_path / "runs" / "g"
    rec = train_qlora(cfg, train, {SELECTION_SLICE: dev_frames[SELECTION_SLICE]}, 1, run_dir)
    assert rec["best_step"] == 1 and rec["steps_run"] == 8 and len(seen) == 1
    agreement = rec["first_token_generation_agreement"]
    assert agreement["rows"] == 4 and 0 <= agreement["agree"] + agreement["unparsed"] <= 4
    saved = load_file(str(run_dir / ADAPTER_DIR / "adapter_model.safetensors"))
    assert set(saved) == set(seen[0])
    for key, value in saved.items():
        torch.testing.assert_close(seen[0][key], value)


# ---- round L3: synthetic TRAIN rows (cfg.synthetic_files) through train_qlora ---------------------------
# SYNTHETIC files under tmp_path and a tiny RANDOM model: smoke checks of provenance, never results.

SYNTH = ["data/synthetic/synth_hi.csv", "data/synthetic/synth_bn.csv"]


def _synthetic_project(tmp_path: Path) -> Path:
    """Toy en/hi/bn train + dev splits and two synthetic train files (texts no dev row uses); returns data dir."""
    data = tmp_path / "data" / "processed"
    data.mkdir(parents=True)
    for split, df in (("train", synthetic_frame(8, ["en"], "tr")), ("dev", synthetic_frame(6, ["en"], "dv"))):
        df.drop(columns="lang").to_csv(data / f"{split}.csv", index=False)
        for lang in ("hi", "bn"):
            df.assign(id=df["id"] + f"#{lang}", lang=lang).to_csv(data / f"{split}_{lang}.csv", index=False)
    (tmp_path / "data" / "synthetic").mkdir()
    for lang in ("hi", "bn"):
        rows = synthetic_frame(3, [lang], f"synth_{lang}_")
        rows["text"] = [f"{t} synthetic {lang} {i}" for i, t in enumerate(rows["text"])]
        rows.to_csv(tmp_path / "data" / "synthetic" / f"synth_{lang}.csv", index=False)
    return data


def _load_synthetic_run(tiny_dir: Path, tmp_path: Path):
    from stance.config import load_config
    from stance.llm.data import load_dev_data, load_train_data

    base = load_config(Path(__file__).resolve().parents[1] / "configs" / "default.yaml")
    data = _synthetic_project(tmp_path)
    cfg = tiny_llm_config(tiny_dir, tmp_path, train_langs=["en", "hi", "bn"], synthetic_files=SYNTH)
    train, train_files = load_train_data(cfg, base, data, tmp_path)
    dev_frames, dev_files = load_dev_data(cfg, base, data, tmp_path)
    return cfg, train, dev_frames, {"train": train_files, **dev_files}


def test_train_qlora_logs_synthetic_provenance_and_never_scores_synthetic_rows(tiny_dir: Path, tmp_path: Path) -> None:
    from stance.llm.data import ORIGIN
    from stance.split_files import file_sha256, frame_fingerprint

    cfg, train, dev_frames, files = _load_synthetic_run(tiny_dir, tmp_path)
    run_dir = tmp_path / "runs" / "syn"
    rec = train_qlora(cfg, train, dev_frames, 3, run_dir, data_files=files)
    per_file = rec["train"]["per_file"]
    assert {k: v["n_rows"] for k, v in per_file.items()} == {
        "train.csv": 8, "train_hi.csv": 8, "train_bn.csv": 8, "synth_hi.csv": 3, "synth_bn.csv": 3}
    for name, path in zip(("synth_hi.csv", "synth_bn.csv"), SYNTH):
        assert per_file[name]["sha256"] == rec["train"]["files"][name] == file_sha256(tmp_path / path)
        assert per_file[name]["label_counts"] == {"FAVOUR": 1, "AGAINST": 1, "NONE": 1}
    assert per_file["synth_bn.csv"]["langs"] == {"bn": 3} and rec["train"]["n_rows"] == 8 * 3 + 6
    assert rec["config"]["synthetic_files"] == SYNTH
    core = train[~train[ORIGIN].str.startswith("synth_")]
    assert rec["config"]["train_fingerprint"] == frame_fingerprint(train) != frame_fingerprint(core)
    preds = pd.read_csv(run_dir / "dev_predictions.csv")  # dev is untouched: its own rows only
    assert sorted(preds["id"]) == sorted(dev_frames[SELECTION_SLICE]["id"]) and not preds["id"].str.startswith("synth").any()
    assert rec["dev"]["n_rows"] == 18 and rec["dev"]["fingerprint"] == frame_fingerprint(dev_frames[SELECTION_SLICE])
    assert set(rec["dev"]["files"]) == {"dev.csv", "dev_hi.csv", "dev_bn.csv"}


def test_train_qlora_refuses_synthetic_rows_without_provenance_or_repeating_a_dev_text(tiny_dir: Path,
                                                                                       tmp_path: Path) -> None:
    from stance.llm.data import ORIGIN

    cfg, train, dev_frames, files = _load_synthetic_run(tiny_dir, tmp_path)
    run_dir = tmp_path / "runs" / "x"
    no_sha = {"train": {k: v for k, v in files["train"].items() if not k.startswith("synth_")}}
    with pytest.raises(ValueError, match="lacks the sha256"):
        train_qlora(cfg, train, dev_frames, 1, run_dir, data_files=no_sha)
    with pytest.raises(ValueError, match="origin"):
        train_qlora(cfg, train.drop(columns=ORIGIN), dev_frames, 1, run_dir, data_files=files)
    leaked = train.copy()
    leaked.loc[leaked.index[leaked[ORIGIN] == "synth_bn.csv"][0], "text"] = dev_frames[SELECTION_SLICE]["text"].iat[0]
    with pytest.raises(ValueError, match="repeat a dev"):
        train_qlora(cfg, leaked, dev_frames, 1, run_dir, data_files=files)
    assert not run_dir.exists() and not Path(cfg.runs_log).exists()  # refused before the model loads
