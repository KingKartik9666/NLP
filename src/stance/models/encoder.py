"""Pretrained encoder + linear head for the flat 3-way stance classifier (MuRIL / XLM-R / mBERT)."""

from __future__ import annotations

from collections.abc import Sequence

from transformers import AutoModelForSequenceClassification, AutoTokenizer, PreTrainedModel


def label_maps(labels: Sequence[str]) -> tuple[dict[str, int], dict[int, str]]:
    """label -> id and id -> label in `labels` order (the config's order)."""
    labels = list(labels)
    if len(set(labels)) != len(labels) or not labels:
        raise ValueError(f"labels must be non-empty and distinct, got {labels}")
    return {lab: i for i, lab in enumerate(labels)}, dict(enumerate(labels))


def build_model(name: str, num_labels: int, *, labels: Sequence[str] | None = None) -> PreTrainedModel:
    """Load `name` (hub id or local dir) with a freshly initialised `num_labels`-way head.

    With `labels`, the model config carries label2id/id2label so a saved checkpoint is
    self-describing; their count must equal `num_labels`. Seed torch before calling: the
    head's initialisation draws from torch's global RNG.
    """
    kwargs: dict = {"num_labels": num_labels}
    if labels is not None:
        if len(labels) != num_labels:
            raise ValueError(f"num_labels={num_labels} but {len(labels)} labels given: {list(labels)}")
        kwargs["label2id"], kwargs["id2label"] = label_maps(labels)
    return AutoModelForSequenceClassification.from_pretrained(name, **kwargs)


def load_tokenizer(name: str):
    """The tokenizer that belongs to `name` (hub id or local dir)."""
    return AutoTokenizer.from_pretrained(name)


def model_labels(model: PreTrainedModel) -> list[str]:
    """Labels in output-column order, from the model config (keys may come back as str)."""
    id2label = {int(k): v for k, v in model.config.id2label.items()}
    return [id2label[i] for i in range(len(id2label))]


def freeze_input_embeddings(model: PreTrainedModel) -> int:
    """Freeze the input embedding block (word/position/type + its LayerNorm); return #params frozen.

    A memory lever for XLM-R on 6 GB (a 250k-row embedding matrix needs no AdamW state when frozen).
    """
    emb = getattr(model.base_model, "embeddings", None)
    if emb is None:
        raise ValueError(f"{type(model).__name__} has no base_model.embeddings to freeze")
    n = 0
    for p in emb.parameters():
        p.requires_grad_(False)
        n += p.numel()
    return n
