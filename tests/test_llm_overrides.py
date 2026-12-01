"""stance.llm.overrides: local inference overrides of a saved LLM run (CPU only, no model loaded).

Configs here are SYNTHETIC mappings (tests/_tiny_llm.base_mapping) or the shipped YAML files; no
number in this file is a result.
"""

from __future__ import annotations

import argparse
from dataclasses import fields
from pathlib import Path

import pytest
import yaml
from _tiny_llm import base_mapping

from stance.llm.config import config_from_mapping, load_llm_config
from stance.llm.overrides import (
    OVERRIDE_KEYS, InferenceOverrides, add_override_args, apply_overrides, load_overrides, merge_overrides,
    override_changes, overrides_from_args, overrides_from_mapping,
)

ROOT = Path(__file__).resolve().parents[1]
PRESET = ROOT / "configs" / "local_rtx4050.yaml"


def _cfg(tmp: Path, **overrides):
    """A CUDA-style (device auto, NF4) QLoRA config; validation needs no GPU."""
    settings = {"device": "auto", "load_in_4bit": True, "compute_dtype": "float16", **overrides}
    raw = base_mapping(tmp / "model", tmp, kind="llm-qlora", **settings)
    return config_from_mapping(raw, "synthetic", "<synthetic>")


def _parse(argv: list[str]) -> argparse.Namespace:
    p = argparse.ArgumentParser()
    add_override_args(p)
    return p.parse_args(argv)


def test_dataclass_covers_exactly_the_override_keys() -> None:
    assert tuple(f.name for f in fields(InferenceOverrides)) == OVERRIDE_KEYS
    assert InferenceOverrides().given() == {}
    assert InferenceOverrides(eval_batch_size=1, device="cuda").given() == {"eval_batch_size": 1, "device": "cuda"}


def test_mapping_is_type_checked_and_typo_guarded() -> None:
    ok = overrides_from_mapping({"embed_on_cpu": True, "label_head": " LABEL_ROWS ", "eval_batch_size": 1,
                                 "compute_dtype": "bfloat16", "device": "cuda:0"}, "src")
    assert ok == InferenceOverrides(True, "label_rows", 1, "bfloat16", "cuda:0")
    assert overrides_from_mapping({"eval_batch_size": None}, "src") == InferenceOverrides()  # null = keep
    with pytest.raises(KeyError, match="unknown override keys"):
        overrides_from_mapping({"eval_batchsize": 1}, "src")
    for key, bad in [("embed_on_cpu", "true"), ("embed_on_cpu", 1), ("eval_batch_size", 2.0),
                     ("eval_batch_size", 0), ("eval_batch_size", True), ("label_head", "rows"),
                     ("compute_dtype", "fp16"), ("device", ""), ("device", 3)]:
        with pytest.raises(ValueError, match=key):
            overrides_from_mapping({key: bad}, "src")


def test_cli_flags_win_over_the_preset(tmp_path: Path) -> None:
    preset = tmp_path / "preset.yaml"
    preset.write_text(yaml.safe_dump({"embed_on_cpu": True, "label_head": "label_rows", "eval_batch_size": 1}),
                      encoding="utf-8")
    got = overrides_from_args(_parse(["--overrides", str(preset), "--eval-batch-size", "2", "--no-embed-on-cpu"]),
                              tmp_path)
    assert got == InferenceOverrides(embed_on_cpu=False, label_head="label_rows", eval_batch_size=2)
    assert overrides_from_args(_parse(["--batch-size", "3"]), tmp_path) == InferenceOverrides(eval_batch_size=3)
    assert overrides_from_args(_parse([]), tmp_path) == InferenceOverrides()
    rel = overrides_from_args(_parse(["--overrides", "preset.yaml"]), tmp_path)  # relative to root
    assert rel.label_head == "label_rows"
    assert merge_overrides(InferenceOverrides(device="cpu"), InferenceOverrides()) == InferenceOverrides(device="cpu")


def test_apply_changes_only_the_overridden_keys(tmp_path: Path) -> None:
    cfg = _cfg(tmp_path)
    local = apply_overrides(cfg, InferenceOverrides(embed_on_cpu=True, label_head="label_rows", eval_batch_size=1),
                            tmp_path)
    assert (local.embed_on_cpu, local.label_head, local.eval_batch_size) == (True, "label_rows", 1)
    keep = [f.name for f in fields(cfg) if f.name not in OVERRIDE_KEYS]
    assert all(getattr(local, k) == getattr(cfg, k) for k in keep)
    assert override_changes(cfg, local) == {"embed_on_cpu": {"run": False, "local": True},
                                            "label_head": {"run": "full", "local": "label_rows"},
                                            "eval_batch_size": {"run": 3, "local": 1}}
    assert apply_overrides(cfg, InferenceOverrides(), tmp_path) is cfg
    assert override_changes(cfg, apply_overrides(cfg, InferenceOverrides(eval_batch_size=3), tmp_path)) == {}


def test_apply_refuses_what_the_config_refuses(tmp_path: Path) -> None:
    cfg = _cfg(tmp_path)
    with pytest.raises(ValueError, match="local overrides .* refused: embed_on_cpu only applies"):
        apply_overrides(_cfg(tmp_path, load_in_4bit=False), InferenceOverrides(embed_on_cpu=True, device="cpu"),
                        tmp_path)
    with pytest.raises(ValueError, match="load_in_4bit needs a CUDA device"):
        apply_overrides(cfg, InferenceOverrides(device="cpu"), tmp_path)
    gemma = _cfg(tmp_path, model_name=str(tmp_path / "gemma-3-4b-it"), compute_dtype="bfloat16")
    with pytest.raises(ValueError, match="float16"):
        apply_overrides(gemma, InferenceOverrides(compute_dtype="float16"), tmp_path)


def test_label_head_switch_guards(tmp_path: Path) -> None:
    trained = _cfg(tmp_path, label_head="label_rows", label_head_trainable=True)
    with pytest.raises(ValueError, match="trained"):
        apply_overrides(trained, InferenceOverrides(label_head="full"), tmp_path)
    assert apply_overrides(trained, InferenceOverrides(label_head="label_rows"), tmp_path) is not None
    lora_head = _cfg(tmp_path, target_modules=["q_proj", "lm_head"])
    with pytest.raises(ValueError, match="lm_head"):
        apply_overrides(lora_head, InferenceOverrides(label_head="label_rows"), tmp_path)


def test_shipped_preset_fits_the_8b_run_config() -> None:
    preset = load_overrides(PRESET)
    assert preset == InferenceOverrides(embed_on_cpu=True, label_head="label_rows", eval_batch_size=1)
    cloud = load_llm_config(ROOT / "configs" / "llm" / "qwen3_8b_qlora_en_hi_bn.yaml")
    local = apply_overrides(cloud, preset, ROOT)
    assert local.compute_dtype == cloud.compute_dtype == "float16"  # numerics kept as trained
    assert set(override_changes(cloud, local)) == {"embed_on_cpu", "label_head", "eval_batch_size"}
    assert (local.max_len_infer, local.revision, local.claim) == (cloud.max_len_infer, cloud.revision, cloud.claim)
