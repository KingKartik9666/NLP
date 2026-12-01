"""Inference with a saved run: probabilities, labels and the test prediction / submission files."""

from __future__ import annotations

from collections.abc import Sequence
from contextlib import nullcontext
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from stance.config import Config
from stance.models.encoder import load_tokenizer, model_labels
from stance.submission import write_submission

TEST_INPUT_COLUMNS = ("id", "raw_id", "lang", "text")


def resolve_device(name: str = "auto") -> torch.device:
    """'auto' -> cuda if available else cpu; anything else is passed to torch.device."""
    if name == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(name)


def autocast_for(device: torch.device):
    """bf16 autocast on CUDA, no-op elsewhere (bf16 needs no GradScaler)."""
    return torch.autocast("cuda", dtype=torch.bfloat16) if device.type == "cuda" else nullcontext()


def prob_columns(labels: Sequence[str]) -> list[str]:
    """Column names for class probabilities, in `labels` order."""
    return [f"p_{lab}" for lab in labels]


def prediction_table(df: pd.DataFrame, probs: np.ndarray, labels: Sequence[str]) -> pd.DataFrame:
    """id, lang, label, pred, p_<label>... for a labelled frame (the dev_*_predictions.csv layout)."""
    labels = list(labels)
    table = df[["id", "lang", "label"]].reset_index(drop=True).copy()
    table["pred"] = [labels[i] for i in np.asarray(probs).argmax(axis=1)]
    table[prob_columns(labels)] = probs
    return table


def count_truncated(tokenizer, texts: Sequence[str], max_len: int) -> int:
    """How many texts exceed `max_len` tokens (special tokens included), i.e. lose their tail."""
    texts = [str(t) for t in texts]
    if not texts:
        return 0
    return int(sum(len(x) > max_len for x in tokenizer(texts, truncation=False)["input_ids"]))


@torch.no_grad()
def predict_proba(model, tokenizer, texts: Sequence[str], *, max_len: int, batch_size: int,
                  device: torch.device) -> np.ndarray:
    """Softmax probabilities (n, num_labels) in the model's id order, rows in input order.

    Texts are tokenized once, sorted by token length and padded per batch, so batches of short
    texts do not pay for the longest one. Truncation at `max_len` includes special tokens.
    """
    texts = [str(t) for t in texts]
    n_labels = model.config.num_labels
    if not texts:
        return np.zeros((0, n_labels), dtype=np.float32)
    was_training = model.training
    model.eval()
    enc = tokenizer(texts, truncation=True, max_length=max_len)
    keys = list(enc.keys())
    order = sorted(range(len(texts)), key=lambda i: len(enc["input_ids"][i]))
    out = np.zeros((len(texts), n_labels), dtype=np.float32)
    for start in range(0, len(order), batch_size):
        idx = order[start:start + batch_size]
        batch = tokenizer.pad([{k: enc[k][i] for k in keys} for i in idx], return_tensors="pt")
        batch = {k: v.to(device) for k, v in batch.items()}
        with autocast_for(device):
            logits = model(**batch).logits
        out[idx] = torch.softmax(logits.float(), dim=-1).cpu().numpy()
    model.train(was_training)
    return out


def load_run(run_dir: Path, device: torch.device):
    """(model on device in eval mode, tokenizer, labels in output order) from a saved run dir."""
    from transformers import AutoModelForSequenceClassification

    run_dir = Path(run_dir)
    model = AutoModelForSequenceClassification.from_pretrained(run_dir).to(device).eval()
    return model, load_tokenizer(str(run_dir)), model_labels(model)


def predict(run_dir: Path, texts: Sequence[str], max_len: int, batch_size: int, *,
            device: str = "auto") -> tuple[list[str], np.ndarray]:
    """(argmax labels, probabilities) for `texts` with the checkpoint in `run_dir`.

    Probability columns follow the model's id order, i.e. the config label order it was trained
    with (see `stance.models.encoder.model_labels`).
    """
    dev = resolve_device(device)
    model, tokenizer, labels = load_run(run_dir, dev)
    probs = predict_proba(model, tokenizer, texts, max_len=max_len, batch_size=batch_size, device=dev)
    return [labels[i] for i in probs.argmax(axis=1)], probs


def write_test_predictions(run_dir: Path, inputs: pd.DataFrame, out_dir: Path, cfg: Config, *,
                           max_len: int, batch_size: int, device: str = "auto") -> dict[str, Path]:
    """Predict `inputs` (id, raw_id, lang, text) and write the per-row file plus one submission per lang.

    Writes <out_dir>/<run_id>_test.csv (id,raw_id,lang,label,p_<label>... in cfg.labels order) and
    <out_dir>/<run_id>_submission_<lang>.csv (cfg.submission_header; ids are raw_id). Returns the paths.
    Raises ValueError if the checkpoint's labels differ from cfg.labels.
    """
    missing = [c for c in TEST_INPUT_COLUMNS if c not in inputs.columns]
    if missing:
        raise ValueError(f"inputs lack columns {missing}")
    run_dir, out_dir = Path(run_dir), Path(out_dir)
    dev = resolve_device(device)
    model, tokenizer, labels = load_run(run_dir, dev)
    if sorted(labels) != sorted(cfg.labels):
        raise ValueError(f"checkpoint labels {labels} differ from config labels {list(cfg.labels)}")
    probs = predict_proba(model, tokenizer, inputs["text"].tolist(), max_len=max_len,
                          batch_size=batch_size, device=dev)
    probs = probs[:, [labels.index(lab) for lab in cfg.labels]]  # reorder to config order
    pred = [cfg.labels[i] for i in probs.argmax(axis=1)]
    table = inputs[list(TEST_INPUT_COLUMNS[:3])].reset_index(drop=True).copy()
    table["label"] = pred
    table[prob_columns(cfg.labels)] = probs
    out_dir.mkdir(parents=True, exist_ok=True)
    run_id = run_dir.name
    paths = {"predictions": out_dir / f"{run_id}_test.csv"}
    table.to_csv(paths["predictions"], index=False, encoding="utf-8")
    for lang, part in table.groupby("lang", sort=True):
        path = out_dir / f"{run_id}_submission_{lang}.csv"
        write_submission(part["raw_id"].tolist(), part["label"].tolist(), path, cfg)
        paths[f"submission_{lang}"] = path
    return paths
