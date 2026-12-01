"""Typed config for the LLM/SLM stance runs, loaded from configs/llm/<name>.yaml.

Every value that changes a result lives in the YAML; this module only parses and validates.
Keys are flat. COMMON_KEYS are required for every kind; QLORA_KEYS are required for kind
'llm-qlora' and rejected for the prompting kinds (so a zero-shot config cannot silently carry
training settings it never uses). Unknown keys raise (typo guard), like stance.config.
Values are type-checked, never silently converted: a string where a list is expected, a non-bool
for a flag or a fractional number for an integer raises ValueError naming the key and the file.
`revision` pins the Hub snapshot (a 40-hex commit SHA) that every from_pretrained call loads.
"""

from __future__ import annotations

import math
import re
from collections.abc import Callable
from dataclasses import asdict, dataclass, replace
from pathlib import Path

import yaml

from stance.config import TRAIN_LANGS
from stance.labels import AGAINST, FAVOUR, NONE

KINDS = ("llm-zeroshot", "llm-fewshot", "llm-qlora")
DTYPES = ("bfloat16", "float16", "float32")
LABEL_SCHEME = (FAVOUR, AGAINST, NONE)

COMMON_KEYS = (
    "kind", "model_name", "revision", "claim", "labels", "answers", "eot_token", "max_len_infer", "eval_batch_size",
    "load_in_4bit", "bnb_quant_type", "bnb_double_quant", "compute_dtype", "attn_implementation",
    "train_langs", "dev_langs", "few_shot_per_class", "seeds",
)
QLORA_KEYS = (
    "max_len_train", "batch_size", "grad_accum", "lr", "epochs", "warmup_ratio", "weight_decay",
    "max_grad_norm", "eval_every", "patience", "lora_r", "lora_alpha", "lora_dropout", "target_modules",
    "gradient_checkpointing", "class_weighted", "oversample",
)
# Optional for llm-qlora only. kbit_prepare=True runs peft.prepare_model_for_kbit_training, which
# upcasts every non-4-bit parameter (the 152k-row embedding / tied lm_head) to fp32: that OOMed a
# 4B run on the 6 GB RTX 4050 (measured 2026-11-29), so the default is OFF.
# length_bucket = rows per shuffled chunk that is sorted by length before batching (cuts padding
# when batch_size > 1); 0 = plain shuffled batches. Must be a multiple of batch_size.
# peft_method: lora | dora (DoRA, Liu et al. ICML 2024; supported on bnb 4-bit layers by peft 0.22)
# | pissa | pissa_niter_<n> (PiSSA, Meng et al. 2024; peft 0.22 cannot initialise it on 4-bit weights).
# label_head_trainable: with label_head label_rows, train the 3-row head too (saved via modules_to_save).
# max_skipped_update_frac: a run whose optimizer updates were skipped (non-finite gradients: fp16
# GradScaler overflow, or NaN/inf on any dtype) more often than this fraction of its steps is aborted
# as invalid (no runs.jsonl record). A guard, not a hyper-parameter: it is left out of config_id.
# optimizer: adamw (torch AdamW, one group) | loraplus (LoRA+, Hayou et al. ICML 2024, arXiv 2402.12354:
# AdamW with lora_B at loraplus_lr_ratio x lr; peft.optimizers.create_loraplus_optimizer).
QLORA_OPTIONAL_KEYS = ("kbit_prepare", "length_bucket", "peft_method", "label_head_trainable",
                       "max_skipped_update_frac", "optimizer", "loraplus_lr_ratio")
# label_head: full (score the label tokens' rows of the full LM head) | label_rows (replace the LM head
# by a Linear holding only the verbalizer first-token rows; scores/loss are over the labels only).
# embed_on_cpu: keep the input embedding (and an lm_head that is tied or replaced) on the CPU.
# generation_check_rows: N > 0 logs, for N seeded selection-dev rows, whether greedy generation's first
# answer word agrees with the first-token argmax (record first_token_generation_agreement; diagnostic
# after Wang et al., Findings ACL 2024; never changes predictions). 0 = off.
# text_only: the checkpoint is an image-text model (e.g. google/gemma-3-4b-it, Gemma3ForConditionalGeneration);
# load ONLY its language model (config.text_config) as a causal LM. The vision tower and projector are
# never instantiated. Added after Qwen runs were logged: left out of the logged config (config_id) when false.
# synthetic_files: extra labelled TRAIN-only files (the encoders' extra_train), kind llm-qlora only. Loaded,
# cleaned and checked by stance.llm.data.load_train_data; never dev, early stopping or few-shot pools. The key
# predates round L3 and every run logs it (as [] when unused), so it keeps its name: config_ids stay unchanged.
OPTIONAL_KEYS = ("device", "runs_dir", "runs_log", "dhoroni_dev", "eval_dhoroni", "synthetic_files",
                 "label_head", "embed_on_cpu", "generation_check_rows", "text_only")
PEFT_METHODS = ("lora", "dora", "pissa")
OPTIMIZERS = ("adamw", "loraplus")
LABEL_HEADS = ("full", "label_rows")
PISSA_FAST = re.compile(r"pissa_niter_[1-9][0-9]*")
COMMIT_SHA = re.compile(r"[0-9a-f]{40}")  # a full Hub commit hash; branch or tag names move
# Model families whose activations overflow float16, so compute_dtype float16 is refused (bfloat16 or
# float32 only; a T4 therefore cannot run them). Matched case-insensitively as a substring of the Hub id
# (config check) and of the checkpoint's model_type (load-time check, which also covers local directories).
BF16_ONLY_FAMILIES = ("gemma",)


def requires_bf16(identifier: str) -> bool:
    """True if `identifier` (a Hub id, local path or HF model_type) names a BF16_ONLY_FAMILIES model."""
    return any(family in str(identifier).lower() for family in BF16_ONLY_FAMILIES)


def float16_refusal(identifier: str) -> str:
    return (f"{identifier} must not run with compute_dtype float16: its activations overflow fp16 (inf/NaN). "
            "Use compute_dtype bfloat16 (GPU with compute capability >= 8.0, e.g. the RTX 4050; not a T4) "
            "or float32")


@dataclass(frozen=True)
class LLMConfig:
    """One LLM run setup. Paths are used as given; scripts resolve them against the project root."""

    name: str
    kind: str
    model_name: str
    revision: str  # Hub commit SHA of model_name (ignored by transformers for a local directory)
    claim: str
    labels: tuple[str, ...]
    answers: dict[str, str]
    eot_token: str
    max_len_infer: int
    eval_batch_size: int
    load_in_4bit: bool
    bnb_quant_type: str
    bnb_double_quant: bool
    compute_dtype: str
    attn_implementation: str
    train_langs: tuple[str, ...]
    dev_langs: tuple[str, ...]
    few_shot_per_class: int
    seeds: tuple[int, ...]
    # kind == llm-qlora only (None otherwise)
    max_len_train: int | None = None
    batch_size: int | None = None
    grad_accum: int | None = None
    lr: float | None = None
    epochs: int | None = None
    warmup_ratio: float | None = None
    weight_decay: float | None = None
    max_grad_norm: float | None = None
    eval_every: int | None = None
    patience: int | None = None
    lora_r: int | None = None
    lora_alpha: int | None = None
    lora_dropout: float | None = None
    target_modules: tuple[str, ...] | None = None
    gradient_checkpointing: bool | None = None
    kbit_prepare: bool = False
    length_bucket: int = 0
    peft_method: str = "lora"
    label_head_trainable: bool = False
    max_skipped_update_frac: float = 0.1
    optimizer: str = "adamw"
    loraplus_lr_ratio: float = 16.0  # LoRA+ paper default; used only with optimizer loraplus
    # memory / head options for every kind
    label_head: str = "full"
    embed_on_cpu: bool = False
    generation_check_rows: int = 0
    text_only: bool = False  # load only the language model of an image-text checkpoint
    class_weighted: bool | None = None
    oversample: bool | None = None
    # where a run executes and what it reads besides the core splits
    device: str = "auto"
    runs_dir: str = "runs"
    runs_log: str = "ml_pipeline/runs.jsonl"
    dhoroni_dev: str | None = None
    eval_dhoroni: bool = False  # score the Dhoroni slice once per run (never during training evals)
    synthetic_files: tuple[str, ...] = ()

    @property
    def short_name(self) -> str:
        """Hub short name for run records, e.g. 'qwen3-4b-instruct-2507'."""
        return self.model_name.rstrip("/\\").replace("\\", "/").split("/")[-1].lower()

    @property
    def is_training(self) -> bool:
        return self.kind == "llm-qlora"

    @property
    def is_pissa(self) -> bool:
        return self.peft_method.startswith("pissa")

    def answer_for(self, label: str) -> str:
        return self.answers[label]


def jsonable(cfg: LLMConfig) -> dict:
    """asdict with tuples as lists (for YAML/JSON dumps)."""
    out = {}
    for key, value in asdict(cfg).items():
        out[key] = list(value) if isinstance(value, tuple) else value
    return out


def with_overrides(cfg: LLMConfig, root: Path, *, seeds: tuple[int, ...] | None = None, device: str | None = None,
                   runs_dir: str | None = None, runs_log: str | None = None) -> LLMConfig:
    """CLI overrides (None = keep), then runs_dir/runs_log made absolute against `root`; re-validated."""
    changes = {k: v for k, v in {"device": device, "runs_dir": runs_dir, "runs_log": runs_log}.items() if v is not None}
    if seeds:
        changes["seeds"] = tuple(int(s) for s in seeds)
    cfg = replace(cfg, **changes)
    cfg = replace(cfg, runs_dir=str(_under(root, cfg.runs_dir)), runs_log=str(_under(root, cfg.runs_log)))
    _validate(cfg)
    return cfg


def _under(root: Path, path: str) -> Path:
    p = Path(path)
    return p if p.is_absolute() else Path(root) / p


def _norm_label(label: object) -> str:
    return str(label).strip().upper()


def _langs(raw: object, key: str, source: str) -> tuple[str, ...]:
    langs = tuple(g.strip().lower() for g in _str_tuple(raw, key, source))
    bad = [g for g in langs if g not in TRAIN_LANGS]
    if not langs or bad or "en" not in langs or len(set(langs)) != len(langs):
        raise ValueError(f"{key} must be distinct values from {TRAIN_LANGS} including 'en', got {list(langs)}")
    return langs


def _validate(cfg: LLMConfig) -> None:
    """Raise ValueError on values that would silently produce a meaningless run."""
    if cfg.kind not in KINDS:
        raise ValueError(f"kind must be one of {KINDS}, got {cfg.kind!r}")
    if not COMMIT_SHA.fullmatch(cfg.revision):
        raise ValueError(f"revision must be a 40-character lowercase hex Hub commit SHA (not a branch or tag), "
                         f"got {cfg.revision!r}")
    if set(cfg.labels) != set(LABEL_SCHEME) or len(cfg.labels) != len(LABEL_SCHEME):
        raise ValueError(f"labels must be a permutation of {LABEL_SCHEME}, got {list(cfg.labels)}")
    if set(cfg.answers) != set(cfg.labels):
        raise ValueError(f"answers must map exactly the labels {list(cfg.labels)}, got {sorted(cfg.answers)}")
    words = [w.strip() for w in cfg.answers.values()]
    if not all(words) or len({w.upper() for w in words}) != len(words):
        raise ValueError(f"answers must be non-empty and distinct, got {cfg.answers}")
    if not cfg.claim.strip():
        raise ValueError("claim must not be empty")
    if cfg.compute_dtype not in DTYPES:
        raise ValueError(f"compute_dtype must be one of {DTYPES}, got {cfg.compute_dtype!r}")
    if cfg.compute_dtype == "float16" and requires_bf16(cfg.model_name):
        raise ValueError(float16_refusal(cfg.model_name))
    if cfg.text_only and cfg.embed_on_cpu:
        raise ValueError("embed_on_cpu is not supported with text_only: its CPU embedding is read from the "
                         "checkpoint by the plain causal-LM key, which an image-text checkpoint prefixes")
    if cfg.load_in_4bit and cfg.device == "cpu":
        raise ValueError("load_in_4bit needs a CUDA device (bitsandbytes NF4); set device auto/cuda")
    if cfg.device not in ("auto", "cpu", "cuda") and not cfg.device.startswith("cuda:"):
        raise ValueError(f"device must be auto, cpu or cuda[:N], got {cfg.device!r}")
    for key in ("max_len_infer", "eval_batch_size"):
        if getattr(cfg, key) < 1:
            raise ValueError(f"{key} must be >= 1, got {getattr(cfg, key)}")
    if not cfg.seeds or len(set(cfg.seeds)) != len(cfg.seeds):
        raise ValueError(f"seeds must be a non-empty list of distinct ints, got {list(cfg.seeds)}")
    if cfg.label_head not in LABEL_HEADS:
        raise ValueError(f"label_head must be one of {LABEL_HEADS}, got {cfg.label_head!r}")
    if cfg.embed_on_cpu and cfg.device == "cpu":
        raise ValueError("embed_on_cpu only applies to CUDA runs (device auto/cuda)")
    if cfg.eval_dhoroni and not cfg.dhoroni_dev:
        raise ValueError("eval_dhoroni is true but dhoroni_dev names no file")
    if cfg.generation_check_rows < 0:
        raise ValueError(f"generation_check_rows must be >= 0 (0 = off), got {cfg.generation_check_rows}")
    if cfg.kind == "llm-fewshot" and cfg.few_shot_per_class < 1:
        raise ValueError("kind llm-fewshot needs few_shot_per_class >= 1")
    if cfg.kind != "llm-fewshot" and cfg.few_shot_per_class != 0:
        raise ValueError(f"few_shot_per_class must be 0 for kind {cfg.kind}")
    _validate_synthetic_files(cfg)
    if cfg.is_training:
        _validate_qlora(cfg)


def _validate_synthetic_files(cfg: LLMConfig) -> None:
    """synthetic_files are extra TRAIN rows (the LLM twin of the encoders' extra_train key).

    Only kind llm-qlora may list them: a prompting config would draw its few-shot pool from
    stance.llm.data.load_train_data, so synthetic rows could become prompt examples. Paths must be
    distinct and have distinct file names (run records key data files by file name).
    """
    if not cfg.synthetic_files:
        return
    if not cfg.is_training:
        raise ValueError(f"synthetic_files are training-only rows for kind llm-qlora; kind {cfg.kind} must list none "
                         "(they must never become few-shot examples)")
    names = [Path(p.replace("\\", "/")).name.lower() for p in cfg.synthetic_files]
    if len(set(names)) != len(names):
        raise ValueError(f"synthetic_files must name distinct files, got {list(cfg.synthetic_files)}")


def _validate_qlora(cfg: LLMConfig) -> None:
    for key in ("max_len_train", "batch_size", "grad_accum", "epochs", "eval_every", "patience",
                "lora_r", "lora_alpha"):
        if getattr(cfg, key) < 1:
            raise ValueError(f"{key} must be >= 1, got {getattr(cfg, key)}")
    if cfg.lr <= 0 or cfg.max_grad_norm <= 0 or cfg.weight_decay < 0:
        raise ValueError("lr and max_grad_norm must be > 0 and weight_decay >= 0")
    if not 0.0 <= cfg.warmup_ratio < 1.0:
        raise ValueError(f"warmup_ratio must be in [0, 1), got {cfg.warmup_ratio}")
    if not 0.0 <= cfg.lora_dropout < 1.0:
        raise ValueError(f"lora_dropout must be in [0, 1), got {cfg.lora_dropout}")
    if not 0.0 <= cfg.max_skipped_update_frac < 1.0:
        raise ValueError(f"max_skipped_update_frac must be in [0, 1), got {cfg.max_skipped_update_frac}")
    if cfg.optimizer not in OPTIMIZERS:
        raise ValueError(f"optimizer must be one of {OPTIMIZERS}, got {cfg.optimizer!r}")
    if cfg.loraplus_lr_ratio < 1.0:
        raise ValueError(f"loraplus_lr_ratio (lr of lora_B / lr of lora_A) must be >= 1, got {cfg.loraplus_lr_ratio}")
    if not cfg.target_modules:
        raise ValueError("target_modules must name at least one module")
    if cfg.peft_method not in PEFT_METHODS and not PISSA_FAST.fullmatch(cfg.peft_method):
        raise ValueError(f"peft_method must be one of {PEFT_METHODS} or pissa_niter_<n>, got {cfg.peft_method!r}")
    if cfg.is_pissa and cfg.load_in_4bit:
        raise ValueError("peft_method pissa needs a 16/32-bit base: peft 0.22 pissa_init rejects 4-bit weights "
                         "(QPiSSA would need re-quantising the residual model, not implemented); use lora or dora")
    if cfg.label_head_trainable and cfg.label_head != "label_rows":
        raise ValueError("label_head_trainable needs label_head label_rows")
    if cfg.length_bucket < 0 or cfg.length_bucket % cfg.batch_size:
        raise ValueError(f"length_bucket must be 0 or a positive multiple of batch_size, got {cfg.length_bucket}")
    if cfg.class_weighted and cfg.oversample:
        raise ValueError("class_weighted and oversample are separate imbalance ablations; enable one")


def load_llm_config(path: Path) -> LLMConfig:
    """Load configs/llm/<name>.yaml; KeyError names any missing or unknown key; name = file stem."""
    path = Path(path)
    raw = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    if not isinstance(raw, dict):
        raise ValueError(f"{path}: expected a mapping at the top level")
    return config_from_mapping(raw, path.stem, str(path))


def load_saved_config(path: Path) -> LLMConfig:
    """Re-load the llm_config.yaml a run wrote (jsonable(cfg) + seed): name kept, seed and None dropped."""
    raw = yaml.safe_load(Path(path).read_text(encoding="utf-8")) or {}
    name = str(raw.pop("name"))
    raw.pop("seed", None)
    if raw.get("kind") != "llm-qlora":  # training-only fields with defaults are saved for every kind
        for key in QLORA_OPTIONAL_KEYS:
            raw.pop(key, None)
    return config_from_mapping({k: v for k, v in raw.items() if v is not None}, name, str(path))


# ------------------------------------------------------------------------------- typed coercion
# Every helper returns its value with the type checked (never a silent conversion) and names the key
# and the source file in its error.

def _type_error(key: str, source: str, expected: str, value: object) -> ValueError:
    return ValueError(f"llm config {source}: key '{key}' must be {expected}, got {type(value).__name__} {value!r}")


def _as_str(value: object, key: str, source: str) -> str:
    if not isinstance(value, str):
        raise _type_error(key, source, "a string", value)
    return value


def _lower_str(value: object, key: str, source: str) -> str:
    return _as_str(value, key, source).strip().lower()


def _as_bool(value: object, key: str, source: str) -> bool:
    """Only YAML true/false: bool("false") is True and 1/0 hide typos, so neither is accepted."""
    if not isinstance(value, bool):
        raise _type_error(key, source, "true or false", value)
    return value


def _as_int(value: object, key: str, source: str) -> int:
    """An int, or a float without a fractional part (4.0 -> 4); 2.5, bools and strings raise."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise _type_error(key, source, "an integer", value)
    if isinstance(value, float) and not value.is_integer():
        raise _type_error(key, source, "an integer (no fractional part)", value)
    return int(value)


def _as_float(value: object, key: str, source: str) -> float:
    """A finite number. A numeric string is accepted: YAML 1.1 reads 2e-4 (no dot) as a string."""
    if isinstance(value, bool) or not isinstance(value, (int, float, str)):
        raise _type_error(key, source, "a number", value)
    try:
        number = float(value)
    except ValueError:
        raise _type_error(key, source, "a number", value) from None
    if not math.isfinite(number):
        raise _type_error(key, source, "a finite number", value)
    return number


def _as_list(value: object, key: str, source: str) -> list:
    """A YAML list; a string is refused (iterating it would silently yield single characters)."""
    if not isinstance(value, (list, tuple)):
        raise _type_error(key, source, "a list", value)
    return list(value)


def _str_tuple(value: object, key: str, source: str) -> tuple[str, ...]:
    return tuple(_as_str(v, f"{key}[{i}]", source) for i, v in enumerate(_as_list(value, key, source)))


def _int_tuple(value: object, key: str, source: str) -> tuple[int, ...]:
    return tuple(_as_int(v, f"{key}[{i}]", source) for i, v in enumerate(_as_list(value, key, source)))


def _labels(value: object, key: str, source: str) -> tuple[str, ...]:
    return tuple(_norm_label(x) for x in _str_tuple(value, key, source))


def _answers(value: object, key: str, source: str) -> dict[str, str]:
    if not isinstance(value, dict):
        raise _type_error(key, source, "a mapping label -> answer word", value)
    return {_norm_label(_as_str(k, key, source)): _as_str(v, f"{key}.{k}", source) for k, v in value.items()}


Coerce = Callable[[object, str, str], object]
# One coercion per key; the key sets equal COMMON_KEYS, QLORA_KEYS, QLORA_OPTIONAL_KEYS, OPTIONAL_KEYS.
COMMON_TYPES: dict[str, Coerce] = {
    "kind": _as_str, "model_name": _as_str, "revision": _as_str, "claim": _as_str, "labels": _labels,
    "answers": _answers, "eot_token": _as_str, "max_len_infer": _as_int, "eval_batch_size": _as_int,
    "load_in_4bit": _as_bool, "bnb_quant_type": _as_str, "bnb_double_quant": _as_bool, "compute_dtype": _as_str,
    "attn_implementation": _as_str, "train_langs": _langs, "dev_langs": _langs, "few_shot_per_class": _as_int,
    "seeds": _int_tuple,
}
QLORA_TYPES: dict[str, Coerce] = {
    "max_len_train": _as_int, "batch_size": _as_int, "grad_accum": _as_int, "lr": _as_float, "epochs": _as_int,
    "warmup_ratio": _as_float, "weight_decay": _as_float, "max_grad_norm": _as_float, "eval_every": _as_int,
    "patience": _as_int, "lora_r": _as_int, "lora_alpha": _as_int, "lora_dropout": _as_float,
    "target_modules": _str_tuple, "gradient_checkpointing": _as_bool, "class_weighted": _as_bool,
    "oversample": _as_bool,
}
QLORA_OPTIONAL_TYPES: dict[str, Coerce] = {
    "kbit_prepare": _as_bool, "length_bucket": _as_int, "peft_method": _lower_str, "label_head_trainable": _as_bool,
    "max_skipped_update_frac": _as_float, "optimizer": _lower_str, "loraplus_lr_ratio": _as_float,
}
OPTIONAL_TYPES: dict[str, Coerce] = {
    "device": _as_str, "runs_dir": _as_str, "runs_log": _as_str, "dhoroni_dev": _as_str, "eval_dhoroni": _as_bool,
    "synthetic_files": _str_tuple, "label_head": _lower_str, "embed_on_cpu": _as_bool,
    "generation_check_rows": _as_int, "text_only": _as_bool,
}


def config_from_mapping(raw: dict, name: str, source: str) -> LLMConfig:
    """Parse and validate one config mapping; `source` names it in every error message.

    Required keys must be present with a value of the right type; an optional key that is absent
    or null keeps the LLMConfig default.
    """
    kind = raw.get("kind")
    required = COMMON_KEYS + (QLORA_KEYS if kind == "llm-qlora" else ())
    for key in required:
        if key not in raw:
            raise KeyError(f"llm config {source} is missing required key '{key}'")
    training = set(QLORA_KEYS) | set(QLORA_OPTIONAL_KEYS)
    allowed = set(COMMON_KEYS) | set(OPTIONAL_KEYS) | (training if kind == "llm-qlora" else set())
    unknown = sorted(set(raw) - allowed)
    if unknown:
        hint = " (training keys are only valid for kind llm-qlora)" if set(unknown) & training else ""
        raise KeyError(f"llm config {source} has unknown keys {unknown}{hint}")
    types = {**COMMON_TYPES, **OPTIONAL_TYPES, **QLORA_TYPES, **QLORA_OPTIONAL_TYPES}
    values = {key: types[key](value, key, source) for key, value in raw.items()
              if value is not None or key in required}
    cfg = LLMConfig(name=name, **values)
    try:
        _validate(cfg)
    except ValueError as err:
        raise ValueError(f"llm config {source}: {err}") from err
    return cfg
