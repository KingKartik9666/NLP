"""Typed project configuration loaded from YAML."""

from __future__ import annotations

from dataclasses import dataclass, fields
from pathlib import Path

import yaml

REQUIRED_KEYS = ("labels", "label_aliases", "columns", "max_len", "seed")
DEFAULT_SUBMISSION_HEADER = ("ID", "Label")


@dataclass(frozen=True)
class Config:
    labels: tuple[str, ...]
    label_aliases: dict[str, str]
    columns: dict[str, str]
    max_len: int
    seed: int
    submission_header: tuple[str, ...] = DEFAULT_SUBMISSION_HEADER


def _norm(label: object) -> str:
    """Normalise a label name from YAML the same way canonical() normalises raw labels."""
    return str(label).strip().upper()


def _header(raw: object) -> tuple[str, ...]:
    """Accept a header as a list or a comma-separated string; two non-empty column names."""
    parts = raw.split(",") if isinstance(raw, str) else list(raw)
    header = tuple(str(p).strip() for p in parts)
    if len(header) != 2 or not all(header):
        raise ValueError(f"submission_header must name 2 columns (id, label), got {raw!r}")
    return header


def load_config(path: Path) -> Config:
    """Load a YAML config; raise KeyError naming the first missing key."""
    raw = yaml.safe_load(Path(path).read_text(encoding="utf-8")) or {}
    for key in REQUIRED_KEYS:
        if key not in raw:
            raise KeyError(f"config {path} is missing required key '{key}'")
    return Config(
        labels=tuple(_norm(x) for x in raw["labels"]),
        label_aliases={_norm(k): _norm(v) for k, v in (raw["label_aliases"] or {}).items()},
        columns=dict(raw["columns"]),
        max_len=int(raw["max_len"]),
        seed=int(raw["seed"]),
        submission_header=_header(raw.get("submission_header", DEFAULT_SUBMISSION_HEADER)),
    )


# --------------------------------------------------------------------------------------------
# Encoder fine-tuning config (configs/models/<name>.yaml)
# --------------------------------------------------------------------------------------------

TRAIN_LANGS = ("en", "hi", "bn")
TRAIN_REQUIRED_KEYS = (
    "model_name", "train_langs", "max_len_train", "max_len_infer", "batch_size", "grad_accum",
    "lr", "epochs", "warmup_ratio", "weight_decay", "class_weighted", "patience", "seeds",
)


@dataclass(frozen=True)
class TrainConfig:
    """One encoder fine-tuning setup. `labels` comes from the project Config, not the model yaml.

    Paths (`runs_dir`, `runs_log`) are used as given; scripts resolve them against the project root.
    """

    name: str
    model_name: str
    labels: tuple[str, ...]
    train_langs: tuple[str, ...]
    max_len_train: int
    max_len_infer: int
    batch_size: int
    grad_accum: int
    lr: float
    epochs: int
    warmup_ratio: float
    weight_decay: float
    class_weighted: bool
    patience: int
    seeds: tuple[int, ...]
    eval_batch_size: int = 32
    max_grad_norm: float = 1.0
    freeze_embeddings: bool = False
    device: str = "auto"
    runs_dir: str = "runs"
    runs_log: str = "ml_pipeline/runs.jsonl"
    # Extra labelled files added to TRAIN only (e.g. data/synthetic/synth_hi.csv); project-relative
    # paths, never a dev*/holdout*/test* file or directory (stance.split_files.assert_train_only).
    extra_train: tuple[str, ...] = ()
    # Score the Dhoroni Bengali proxy slice ONCE after training with the best checkpoint (reporting
    # only; it never enters early stopping, selection or calibration fitting).
    eval_dhoroni: bool = False
    dhoroni_dev: str = "data/processed/dev_dhoroni_bn.csv"


def _validate_train(cfg: TrainConfig) -> None:
    """Raise ValueError on values that would silently produce a meaningless run."""
    bad_langs = [g for g in cfg.train_langs if g not in TRAIN_LANGS]
    if not cfg.train_langs or bad_langs:
        raise ValueError(f"train_langs must be a non-empty subset of {TRAIN_LANGS}, got {cfg.train_langs}")
    if "en" not in cfg.train_langs:
        raise ValueError("train_langs must include 'en' (translations are copies of English train rows)")
    if len(set(cfg.train_langs)) != len(cfg.train_langs):
        raise ValueError(f"duplicate entries in train_langs {cfg.train_langs}")
    for key in ("max_len_train", "max_len_infer", "batch_size", "eval_batch_size", "grad_accum", "epochs", "patience"):
        if getattr(cfg, key) < 1:
            raise ValueError(f"{key} must be >= 1, got {getattr(cfg, key)}")
    if not 0.0 <= cfg.warmup_ratio < 1.0:
        raise ValueError(f"warmup_ratio must be in [0, 1), got {cfg.warmup_ratio}")
    if cfg.lr <= 0 or cfg.weight_decay < 0 or cfg.max_grad_norm <= 0:
        raise ValueError("lr and max_grad_norm must be > 0 and weight_decay >= 0")
    if not cfg.seeds or len(set(cfg.seeds)) != len(cfg.seeds):
        raise ValueError(f"seeds must be a non-empty list of distinct ints, got {cfg.seeds}")
    if cfg.device not in ("auto", "cpu", "cuda") and not cfg.device.startswith("cuda:"):
        raise ValueError(f"device must be auto, cpu or cuda[:N], got {cfg.device!r}")
    from stance.split_files import assert_eval_slice, assert_train_only  # lazy: split_files imports this module

    if len(set(cfg.extra_train)) != len(cfg.extra_train):
        raise ValueError(f"duplicate entries in extra_train {cfg.extra_train}")
    for path in cfg.extra_train:
        assert_train_only(path)
    if cfg.eval_dhoroni:
        if not cfg.dhoroni_dev:
            raise ValueError("eval_dhoroni is true but dhoroni_dev names no file")
        assert_eval_slice(cfg.dhoroni_dev)


def _path_list(raw: object, key: str) -> tuple[str, ...]:
    """A YAML list of paths as a tuple; a bare string is an error (it would split into characters)."""
    if raw is None:
        return ()
    if not isinstance(raw, (list, tuple)):
        raise ValueError(f"{key} must be a YAML list of paths, got {raw!r}")
    return tuple(str(p) for p in raw)


def load_train_config(path: Path, base: Config) -> TrainConfig:
    """Load configs/models/<name>.yaml; labels come from `base`. Unknown keys raise (typo guard)."""
    path = Path(path)
    raw = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    missing = [k for k in TRAIN_REQUIRED_KEYS if k not in raw]
    if missing:
        raise KeyError(f"train config {path} is missing required keys {missing}")
    known = {f.name for f in fields(TrainConfig)} - {"labels"}
    unknown = sorted(set(raw) - known)
    if unknown:
        raise KeyError(f"train config {path} has unknown keys {unknown}")
    defaults = {f.name: f.default for f in fields(TrainConfig) if f.name in known and f.name not in TRAIN_REQUIRED_KEYS}
    merged = {**defaults, "name": path.stem, **raw}
    cfg = TrainConfig(
        name=str(merged["name"]),
        model_name=str(merged["model_name"]),
        labels=tuple(base.labels),
        train_langs=tuple(str(g).strip().lower() for g in merged["train_langs"]),
        max_len_train=int(merged["max_len_train"]),
        max_len_infer=int(merged["max_len_infer"]),
        batch_size=int(merged["batch_size"]),
        grad_accum=int(merged["grad_accum"]),
        lr=float(merged["lr"]),
        epochs=int(merged["epochs"]),
        warmup_ratio=float(merged["warmup_ratio"]),
        weight_decay=float(merged["weight_decay"]),
        class_weighted=bool(merged["class_weighted"]),
        patience=int(merged["patience"]),
        seeds=tuple(int(s) for s in merged["seeds"]),
        eval_batch_size=int(merged["eval_batch_size"]),
        max_grad_norm=float(merged["max_grad_norm"]),
        freeze_embeddings=bool(merged["freeze_embeddings"]),
        device=str(merged["device"]),
        runs_dir=str(merged["runs_dir"]),
        runs_log=str(merged["runs_log"]),
        extra_train=_path_list(merged["extra_train"], "extra_train"),
        eval_dhoroni=bool(merged["eval_dhoroni"]),
        dhoroni_dev=str(merged["dhoroni_dev"] or ""),
    )
    _validate_train(cfg)
    return cfg
