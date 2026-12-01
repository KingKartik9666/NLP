"""Local inference overrides for a SAVED LLM run: memory placement, batch size and numerics only.

A run trained elsewhere (e.g. Qwen3-8B on a Colab T4) is re-scored or used for prediction on the
6 GB RTX 4050 by changing only how the same model is executed, never what it computes:

  embed_on_cpu     keep the input embedding (and a tied or replaced LM head) on the CPU
  label_head       full | label_rows: score the label tokens' rows of the full LM head, or a 3-row
                   head holding exactly those rows. With an untrained head both give the same
                   renormalised label probabilities (softmax over a subset of logits = full softmax
                   renormalised over that subset); only label_mass changes (1 with label_rows).
  eval_batch_size  rows per scoring batch (padding is left-sided, so results agree up to numerics)
  compute_dtype    bfloat16 | float16 | float32 (changes numerics; logged, never silent)
  device           auto | cpu | cuda[:N]

Every other setting (prompt, verbalizer, max_len_infer, revision, adapter) stays the run's own.
The overridden config is re-validated by stance.llm.config.with_overrides, so a combination the
config would refuse (e.g. float16 on a Gemma model, load_in_4bit on the CPU) is refused here too.
Overrides come from a YAML preset (configs/llm/local_*.yaml) and/or CLI flags; flags win.
scripts/rescore_llm_dev.py and scripts/predict_llm.py both use this module, so the local dev check
and the gated local test prediction run with identical settings.
"""

from __future__ import annotations

import argparse
from collections.abc import Mapping
from dataclasses import asdict, dataclass, fields, replace
from pathlib import Path

import yaml

from stance.llm.config import DTYPES, LABEL_HEADS, LLMConfig, with_overrides

OVERRIDE_KEYS = ("embed_on_cpu", "label_head", "eval_batch_size", "compute_dtype", "device")


@dataclass(frozen=True)
class InferenceOverrides:
    """Inference-only changes to a saved run's config; None = keep the run's value."""

    embed_on_cpu: bool | None = None
    label_head: str | None = None
    eval_batch_size: int | None = None
    compute_dtype: str | None = None
    device: str | None = None

    def given(self) -> dict[str, object]:
        """The overrides that are set, in OVERRIDE_KEYS order."""
        return {k: v for k, v in asdict(self).items() if v is not None}


def merge_overrides(base: InferenceOverrides, top: InferenceOverrides) -> InferenceOverrides:
    """`top`'s set values win over `base`'s (CLI flags over a YAML preset)."""
    return replace(base, **top.given())


def _typed(key: str, value: object, source: str) -> object:
    """Type-check one override value (no silent conversion: 'true' is not a bool, 2.0 is not an int)."""
    def bad(expected: str) -> ValueError:
        return ValueError(f"{source}: override '{key}' must be {expected}, got {type(value).__name__} {value!r}")

    if key == "embed_on_cpu":
        if not isinstance(value, bool):
            raise bad("true or false")
        return value
    if key == "eval_batch_size":
        if isinstance(value, bool) or not isinstance(value, int) or value < 1:
            raise bad("an integer >= 1")
        return value
    if not isinstance(value, str) or not value.strip():
        raise bad("a non-empty string")
    value = value.strip()
    if key == "label_head" and value.lower() not in LABEL_HEADS:
        raise bad(f"one of {LABEL_HEADS}")
    if key == "compute_dtype" and value not in DTYPES:
        raise bad(f"one of {DTYPES}")
    return value.lower() if key == "label_head" else value


def overrides_from_mapping(raw: Mapping, source: str) -> InferenceOverrides:
    """Typed InferenceOverrides from a mapping; unknown keys raise KeyError (typo guard); null = keep."""
    unknown = sorted(set(raw) - set(OVERRIDE_KEYS))
    if unknown:
        raise KeyError(f"{source}: unknown override keys {unknown}; allowed {list(OVERRIDE_KEYS)}")
    return InferenceOverrides(**{k: _typed(k, v, source) for k, v in raw.items() if v is not None})


def load_overrides(path: Path) -> InferenceOverrides:
    """Read a YAML preset such as configs/llm/local_rtx4050.yaml (a flat mapping of OVERRIDE_KEYS)."""
    raw = yaml.safe_load(Path(path).read_text(encoding="utf-8")) or {}
    if not isinstance(raw, dict):
        raise ValueError(f"{path}: expected a mapping of override keys")
    return overrides_from_mapping(raw, str(path))


def add_override_args(parser: argparse.ArgumentParser) -> None:
    """--overrides PRESET plus one flag per override key (all default None = keep the run's value)."""
    g = parser.add_argument_group("local inference overrides (default: the run's own settings)")
    g.add_argument("--overrides", help="YAML preset of overrides, e.g. configs/llm/local_rtx4050.yaml; "
                                       "the flags below win over it")
    g.add_argument("--embed-on-cpu", dest="embed_on_cpu", action=argparse.BooleanOptionalAction, default=None,
                   help="keep the input embedding (and a tied/replaced LM head) on the CPU")
    g.add_argument("--label-head", dest="label_head", choices=LABEL_HEADS,
                   help="full LM head or a 3-row label head (same label probabilities when untrained)")
    g.add_argument("--eval-batch-size", "--batch-size", dest="eval_batch_size", type=int,
                   help="scoring batch size")
    g.add_argument("--compute-dtype", dest="compute_dtype", choices=DTYPES, help="compute dtype (changes numerics)")
    g.add_argument("--device", help="auto | cpu | cuda[:N]")


def overrides_from_args(args: argparse.Namespace, root: Path) -> InferenceOverrides:
    """The preset named by args.overrides (relative to `root`), with the individual flags on top."""
    preset = InferenceOverrides()
    if getattr(args, "overrides", None):
        path = Path(args.overrides)
        preset = load_overrides(path if path.is_absolute() else Path(root) / path)
    flags = {f.name: getattr(args, f.name, None) for f in fields(InferenceOverrides)}
    return merge_overrides(preset, overrides_from_mapping(flags, "command line"))


def check_head_switch(cfg: LLMConfig, label_head: str | None) -> None:
    """ValueError if switching the label head would change what the saved run computes.

    A trained label head (label_head_trainable) lives in the adapter as modules_to_save, so it must
    stay label_rows. A LoRA on lm_head would not find its base layer once the head is replaced.
    """
    if label_head is None or label_head == cfg.label_head:
        return
    if cfg.label_head_trainable:
        raise ValueError(f"{cfg.name}: its label head was trained (label_head_trainable); label_head must stay "
                         f"{cfg.label_head!r}, got {label_head!r}")
    if label_head == "label_rows" and cfg.target_modules and "lm_head" in cfg.target_modules:
        raise ValueError(f"{cfg.name}: LoRA targets lm_head, so it cannot be replaced by a label-rows head")


def apply_overrides(cfg: LLMConfig, overrides: InferenceOverrides, root: Path) -> LLMConfig:
    """`cfg` with the set overrides, re-validated; ValueError names the overrides when it is refused."""
    changes = overrides.given()
    if not changes:
        return cfg
    check_head_switch(cfg, changes.get("label_head"))
    device = changes.pop("device", None)
    try:
        return with_overrides(replace(cfg, **changes), root, device=device)
    except ValueError as err:
        raise ValueError(f"{cfg.name}: local overrides {overrides.given()} are refused: {err}") from err


def override_changes(before: LLMConfig, after: LLMConfig) -> dict[str, dict[str, object]]:
    """{key: {'run': saved value, 'local': value used}} for every override key whose value changed."""
    return {k: {"run": getattr(before, k), "local": getattr(after, k)} for k in OVERRIDE_KEYS
            if getattr(before, k) != getattr(after, k)}
