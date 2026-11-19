"""SYNTHETIC helpers for encoder tests: a tiny random BERT + word-level tokenizer and toy frames.

Nothing here is real data or a real model; numbers produced with it are never results.
"""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import pandas as pd
import torch
from transformers import BertConfig, BertModel, BertTokenizer

from stance.config import TrainConfig

SPECIAL = ["[PAD]", "[UNK]", "[CLS]", "[SEP]", "[MASK]"]
CUES = {
    "FAVOUR": ["warming", "real", "serious", "crisis", "act"],
    "AGAINST": ["hoax", "scam", "lie", "fake", "myth"],
    "NONE": ["cricket", "movie", "song", "food", "train"],
}
FILLER = ["the", "is", "a", "this", "very", "so"]
VOCAB = SPECIAL + [w for ws in CUES.values() for w in ws] + FILLER


def make_tiny_model_dir(path: Path) -> Path:
    """Save a 1-layer, 32-wide random BERT (no head) and its word-level tokenizer to `path`."""
    path.mkdir(parents=True, exist_ok=True)
    BertTokenizer(vocab={w: i for i, w in enumerate(VOCAB)}).save_pretrained(path)
    torch.manual_seed(0)
    config = BertConfig(vocab_size=len(VOCAB), hidden_size=32, num_hidden_layers=1, num_attention_heads=2,
                        intermediate_size=37, max_position_embeddings=64, hidden_dropout_prob=0.1)
    BertModel(config).save_pretrained(path)
    return path


def synthetic_frame(n: int, langs: list[str], prefix: str, label_cycle: list[str] | None = None) -> pd.DataFrame:
    """n toy rows; text = cue words of the row's label + filler, with a varying length."""
    cycle = label_cycle or ["FAVOUR", "AGAINST", "NONE"]
    rows = []
    for i in range(n):
        label = cycle[i % len(cycle)]
        cues = CUES[label]
        words = [cues[i % 5], FILLER[i % 6], cues[(i + 2) % 5]] + FILLER[: i % 4]
        rows.append({"id": f"{prefix}{i}", "text": " ".join(words), "label": label, "lang": langs[i % len(langs)]})
    return pd.DataFrame(rows)


def tiny_train_config(model_dir: Path, tmp: Path, **overrides) -> TrainConfig:
    """CPU-only TrainConfig writing runs and the run log under `tmp`."""
    cfg = TrainConfig(
        name="tiny", model_name=str(model_dir), labels=("FAVOUR", "AGAINST", "NONE"), train_langs=("en",),
        max_len_train=16, max_len_infer=32, batch_size=4, grad_accum=2, lr=5e-3, epochs=1,
        warmup_ratio=0.1, weight_decay=0.01, class_weighted=True, patience=2, seeds=(7,),
        eval_batch_size=5, device="cpu", runs_dir=str(tmp / "runs"), runs_log=str(tmp / "runs.jsonl"),
    )
    return replace(cfg, **overrides)
