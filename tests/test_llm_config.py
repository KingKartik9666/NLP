"""stance.llm.config: the shipped configs/llm/*.yaml and the loader's validation (no models loaded)."""

from __future__ import annotations

import math
from dataclasses import replace
from pathlib import Path

import pandas as pd
import pytest
import yaml
from _tiny_llm import base_mapping, write_yaml

from stance.llm.config import (
    COMMON_KEYS, QLORA_KEYS, config_from_mapping, jsonable, load_llm_config, load_saved_config, with_overrides,
)

ROOT = Path(__file__).resolve().parents[1]
CONFIG_DIR = ROOT / "configs" / "llm"
EXPECTED = {
    "qwen3_4b_zeroshot": "llm-zeroshot", "qwen3_4b_fewshot": "llm-fewshot", "qwen3_4b_qlora_en": "llm-qlora",
    "qwen3_4b_qlora_en_hi_bn": "llm-qlora", "qwen3_8b_qlora_en_hi_bn": "llm-qlora",
    "qwen3_1p7b_qlora_en_hi_bn": "llm-qlora", "qwen3_4b_qlora_en_hi_bn_loraplus": "llm-qlora",
    "gemma3_4b_zeroshot": "llm-zeroshot", "gemma3_4b_qlora_en_hi_bn": "llm-qlora",
    "qwen3_4b_qlora_en_hi_bn_synth": "llm-qlora", "qwen3_8b_qlora_en_hi_bn_synth": "llm-qlora",
    "qwen3_4b_qlora_en_hi_bn_cw": "llm-qlora", "qwen3_4b_qlora_en_hi_bn_oversample": "llm-qlora",  # rounds B1/B2
}
SYNTHETIC = ("data/synthetic/synth_hi.csv", "data/synthetic/synth_bn.csv")
IMBALANCE = {"qwen3_4b_qlora_en_hi_bn_cw": "class_weighted", "qwen3_4b_qlora_en_hi_bn_oversample": "oversample"}
SINGLE_SEED = {"qwen3_4b_qlora_en_hi_bn_synth", "qwen3_8b_qlora_en_hi_bn_synth", *IMBALANCE}  # user 2026-11-30
CLAIM = "Climate change and global warming is a serious concern."
EOT = {"Qwen": "<|im_end|>", "google": "<end_of_turn>"}  # end-of-turn token per Hub organisation (model family)


@pytest.fixture
def raw(tmp_path: Path) -> dict:
    return base_mapping(tmp_path / "model", tmp_path)


# ---- shipped configs -----------------------------------------------------------------------

@pytest.mark.parametrize("name,kind", sorted(EXPECTED.items()))
def test_shipped_configs_load(name: str, kind: str) -> None:
    cfg = load_llm_config(CONFIG_DIR / f"{name}.yaml")
    assert cfg.name == name and cfg.kind == kind
    assert cfg.claim == CLAIM
    assert cfg.labels == ("FAVOUR", "AGAINST", "NONE")
    assert cfg.answers == {"FAVOUR": "FAVOUR", "AGAINST": "AGAINST", "NONE": "NONE"}
    assert cfg.eot_token == EOT[cfg.model_name.split("/")[0]] and cfg.load_in_4bit and cfg.bnb_quant_type == "nf4"
    assert cfg.text_only == cfg.model_name.startswith("google/gemma-3")  # image-text checkpoint, used text-only
    assert cfg.dev_langs == ("en", "hi", "bn")
    assert cfg.max_len_infer >= 1024
    assert cfg.eval_dhoroni and cfg.dhoroni_dev == "data/processed/dev_dhoroni_bn.csv"
    assert cfg.runs_log == "ml_pipeline/runs.jsonl"


def test_shipped_config_set_is_complete() -> None:
    assert {p.stem for p in CONFIG_DIR.glob("*.yaml")} == set(EXPECTED)


def test_cloud_config_uses_fp16_and_local_ones_bf16() -> None:
    for name in EXPECTED:
        cfg = load_llm_config(CONFIG_DIR / f"{name}.yaml")
        assert cfg.compute_dtype == ("float16" if name.startswith("qwen3_8b") else "bfloat16"), name
    assert load_llm_config(CONFIG_DIR / "qwen3_8b_qlora_en_hi_bn.yaml").model_name == "Qwen/Qwen3-8B"
    assert load_llm_config(CONFIG_DIR / "qwen3_1p7b_qlora_en_hi_bn.yaml").model_name == "Qwen/Qwen3-1.7B"


@pytest.mark.parametrize("name", [n for n, k in EXPECTED.items() if k == "llm-qlora"])
def test_qlora_configs_follow_the_brief(name: str) -> None:
    cfg = load_llm_config(CONFIG_DIR / f"{name}.yaml")
    assert cfg.max_len_train == 512 and cfg.max_len_infer == 1280
    assert cfg.lr == pytest.approx(2e-4) and (cfg.lora_r, cfg.lora_alpha, cfg.lora_dropout) == (16, 32, 0.05)
    assert set(cfg.target_modules) == {"q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"}
    assert cfg.batch_size in (1, 2) and 8 <= cfg.grad_accum <= 16 and cfg.epochs in (1, 2)
    assert cfg.patience == 2 and cfg.seeds == ((42,) if name in SINGLE_SEED else (42, 43, 44))
    if cfg.oversample:  # keeps L1's eval_every on purpose; its cadence is checked in the oversample test below
        return
    # the selection dev is evaluated about 4 times per epoch (train size read from the train split files)
    rows = len(pd.read_csv(ROOT / "data" / "processed" / "train.csv")) * len(cfg.train_langs)
    rows += sum(len(pd.read_csv(ROOT / path)) for path in cfg.synthetic_files)
    steps_per_epoch = math.ceil(math.ceil(rows / cfg.batch_size) / cfg.grad_accum)
    assert 3.5 <= steps_per_epoch / cfg.eval_every <= 4.5, (steps_per_epoch, cfg.eval_every)


# ---- rounds B1/B2: class imbalance levers on TRAIN only (one change each vs L1) -------------------------------

@pytest.mark.parametrize("name,flag", sorted(IMBALANCE.items()))
def test_imbalance_configs_differ_from_l1_only_in_their_flag_and_seeds(name: str, flag: str) -> None:
    cfg = jsonable(load_llm_config(CONFIG_DIR / f"{name}.yaml"))
    base = jsonable(load_llm_config(CONFIG_DIR / "qwen3_4b_qlora_en_hi_bn.yaml"))
    assert {k for k in cfg if cfg[k] != base[k]} == {"name", flag, "seeds"}
    assert cfg[flag] is True and base[flag] is False and cfg["seeds"] == [42]


def test_oversample_config_trains_on_the_documented_rows_with_the_l1_eval_cadence() -> None:
    """Header of qwen3_4b_qlora_en_hi_bn_oversample.yaml: 8,586 rows, 537 steps, eval_every 105 -> 6 dev evals."""
    from stance.llm.data import oversample

    data = ROOT / "data" / "processed"
    frames = [pd.read_csv(data / "train.csv").assign(lang="en"),
              *(pd.read_csv(data / f"train_{g}.csv").assign(lang=g) for g in ("hi", "bn"))]
    cfg = load_llm_config(CONFIG_DIR / "qwen3_4b_qlora_en_hi_bn_oversample.yaml")
    rows = oversample(pd.concat(frames, ignore_index=True), seed=cfg.seeds[0])
    assert len(rows) == 8586 and set(rows.groupby("lang")["label"].value_counts()) == {954}
    steps = math.ceil(math.ceil(len(rows) / cfg.batch_size) / cfg.grad_accum)
    assert steps == 537 and cfg.epochs == 1
    assert len(range(cfg.eval_every, steps + 1, cfg.eval_every)) + (steps % cfg.eval_every != 0) == 6


def test_shipped_configs_name_no_holdout_or_test_file() -> None:
    for path in CONFIG_DIR.glob("*.yaml"):
        text = path.read_text(encoding="utf-8").lower()
        assert "holdout" not in text and "test_inputs" not in text and "aisome2026_test" not in text, path


# ---- loader validation ---------------------------------------------------------------------

@pytest.mark.parametrize("key", ["claim", "answers", "max_len_infer", "compute_dtype", "seeds"])
def test_missing_common_key_names_it(raw: dict, tmp_path: Path, key: str) -> None:
    del raw[key]
    with pytest.raises(KeyError, match=key):
        load_llm_config(write_yaml(tmp_path / "c.yaml", raw))


@pytest.mark.parametrize("key", ["lr", "eval_every", "lora_r", "max_len_train", "gradient_checkpointing"])
def test_missing_qlora_key_names_it(raw: dict, tmp_path: Path, key: str) -> None:
    del raw[key]
    with pytest.raises(KeyError, match=key):
        load_llm_config(write_yaml(tmp_path / "c.yaml", raw))


def test_fp32_upcast_is_optional_and_off_by_default(raw: dict) -> None:
    del raw["kbit_prepare"]
    assert config_from_mapping(raw, "x", "x").kbit_prepare is False
    assert config_from_mapping({**raw, "kbit_prepare": True}, "x", "x").kbit_prepare is True
    for path in CONFIG_DIR.glob("*qlora*.yaml"):
        assert load_llm_config(path).kbit_prepare is False, path  # measured OOM with the upcast on 6 GB


def test_unknown_key_raises(raw: dict, tmp_path: Path) -> None:
    raw["learning_rate"] = 1e-4
    with pytest.raises(KeyError, match="learning_rate"):
        load_llm_config(write_yaml(tmp_path / "c.yaml", raw))


def test_training_keys_are_rejected_for_prompting_kinds(tmp_path: Path) -> None:
    raw = base_mapping(tmp_path, tmp_path, kind="llm-zeroshot", lr=1e-4)
    with pytest.raises(KeyError, match="only valid for kind llm-qlora"):
        config_from_mapping(raw, "x", "x")
    cfg = config_from_mapping(base_mapping(tmp_path, tmp_path, kind="llm-zeroshot"), "x", "x")
    assert cfg.lr is None and cfg.max_len_train is None and not cfg.is_training


def test_name_is_file_stem_and_types_are_coerced(raw: dict, tmp_path: Path) -> None:
    raw.update(lr="2e-4", labels=["favour", "against", "none"], train_langs=["EN"])
    cfg = load_llm_config(write_yaml(tmp_path / "my_run.yaml", raw))
    assert cfg.name == "my_run" and cfg.lr == pytest.approx(2e-4)
    assert cfg.labels == ("FAVOUR", "AGAINST", "NONE") and cfg.train_langs == ("en",)
    assert isinstance(cfg.target_modules, tuple) and isinstance(cfg.seeds, tuple)


@pytest.mark.parametrize("change,match", [
    ({"labels": ["FAVOUR", "AGAINST"]}, "labels"),
    ({"labels": ["FAVOUR", "AGAINST", "NEUTRAL"]}, "labels"),
    ({"answers": {"FAVOUR": "YES", "AGAINST": "YES", "NONE": "NONE"}}, "distinct"),
    ({"answers": {"FAVOUR": "YES", "AGAINST": "NO"}}, "answers"),
    ({"compute_dtype": "half"}, "compute_dtype"),
    ({"load_in_4bit": True, "device": "cpu"}, "CUDA"),
    ({"class_weighted": True, "oversample": True}, "one"),
    ({"train_langs": ["hi"]}, "train_langs"),
    ({"dev_langs": ["en", "fr"]}, "dev_langs"),
    ({"seeds": [1, 1]}, "seeds"),
    ({"warmup_ratio": 1.0}, "warmup_ratio"),
    ({"lora_dropout": 1.5}, "lora_dropout"),
    ({"eval_every": 0}, "eval_every"),
    ({"eval_dhoroni": True}, "dhoroni"),
    ({"few_shot_per_class": 2}, "few_shot_per_class"),
    ({"length_bucket": 3}, "length_bucket"),  # batch_size 2 in the fixture
    ({"length_bucket": -2}, "length_bucket"),
])
def test_invalid_values_raise(raw: dict, change: dict, match: str) -> None:
    raw.update(change)
    with pytest.raises(ValueError, match=match):
        config_from_mapping(raw, "x", "x")


def test_fewshot_needs_examples(tmp_path: Path) -> None:
    raw = base_mapping(tmp_path, tmp_path, kind="llm-fewshot", few_shot_per_class=0)
    with pytest.raises(ValueError, match="few_shot_per_class"):
        config_from_mapping(raw, "x", "x")


def test_required_key_lists_do_not_overlap() -> None:
    assert not set(COMMON_KEYS) & set(QLORA_KEYS)


def test_short_name_is_hub_short_name(raw: dict) -> None:
    for model, short in [("Qwen/Qwen3-4B-Instruct-2507", "qwen3-4b-instruct-2507"), ("Qwen/Qwen3-8B", "qwen3-8b")]:
        assert config_from_mapping({**raw, "model_name": model}, "x", "x").short_name == short


def test_overrides_resolve_paths_and_revalidate(raw: dict, tmp_path: Path) -> None:
    raw.update(runs_dir="runs", runs_log="ml_pipeline/runs.jsonl")
    cfg = with_overrides(config_from_mapping(raw, "x", "x"), tmp_path, seeds=(1, 2))
    assert cfg.seeds == (1, 2)
    assert Path(cfg.runs_dir) == tmp_path / "runs" and Path(cfg.runs_log) == tmp_path / "ml_pipeline" / "runs.jsonl"
    assert with_overrides(cfg, tmp_path, runs_dir=str(tmp_path / "abs")).runs_dir == str(tmp_path / "abs")
    with pytest.raises(ValueError, match="device"):
        with_overrides(cfg, tmp_path, device="tpu")


def test_saved_config_round_trips(raw: dict, tmp_path: Path) -> None:
    for kind in ("llm-qlora", "llm-zeroshot", "llm-fewshot"):
        cfg = config_from_mapping(base_mapping(tmp_path, tmp_path, kind=kind), "named", "x")
        path = tmp_path / f"{kind}.yaml"
        path.write_text(yaml.safe_dump({**jsonable(cfg), "seed": 3}), encoding="utf-8")
        assert load_saved_config(path) == cfg
    assert replace(cfg, seeds=(9,)) != cfg


# ---- pinned model revision ---------------------------------------------------------------------

PINNED = {  # commit SHAs of the snapshots in the local HF cache (K:\hf_cache)
    "Qwen/Qwen3-4B-Instruct-2507": "cdbee75f17c01a7cc42f958dc650907174af0554",
    "Qwen/Qwen3-1.7B": "70d244cc86ccca08cf5af4e1e306ecf908b1ad5e",
    "Qwen/Qwen3-8B": "b968826d9c46dd6066d109eabc6255188de91218",
    "google/gemma-3-4b-it": "093f9f388b31de276ce2de164bdc2081324b9767",
}


@pytest.mark.parametrize("name", sorted(EXPECTED))
def test_shipped_configs_pin_the_model_revision(name: str) -> None:
    cfg = load_llm_config(CONFIG_DIR / f"{name}.yaml")
    assert cfg.revision == PINNED[cfg.model_name]
    assert jsonable(cfg)["revision"] == cfg.revision  # saved with the run and part of the logged config


def test_revision_is_required(raw: dict, tmp_path: Path) -> None:
    del raw["revision"]
    with pytest.raises(KeyError, match="revision"):
        load_llm_config(write_yaml(tmp_path / "c.yaml", raw))


@pytest.mark.parametrize("bad", ["main", "v1.0", "cdbee75", "CDBEE75F17C01A7CC42F958DC650907174AF0554",
                                 "cdbee75f17c01a7cc42f958dc650907174af05540", "g" * 40])
def test_revision_must_be_a_full_commit_sha(raw: dict, tmp_path: Path, bad: str) -> None:
    raw["revision"] = bad
    path = write_yaml(tmp_path / "c.yaml", raw)
    with pytest.raises(ValueError, match="revision") as err:
        load_llm_config(path)
    assert str(path) in str(err.value)


def test_saved_config_without_revision_is_refused(raw: dict, tmp_path: Path) -> None:
    """A run saved before revisions were pinned cannot be re-loaded as if it had one."""
    cfg = config_from_mapping(raw, "old", "x")
    saved = {**jsonable(cfg), "seed": 1}
    del saved["revision"]
    path = tmp_path / "llm_config.yaml"
    path.write_text(yaml.safe_dump(saved), encoding="utf-8")
    with pytest.raises(KeyError, match="revision"):
        load_saved_config(path)


# ---- typed coercion: no silent conversions; key and file named ---------------------------------

@pytest.mark.parametrize("key,value", [
    ("labels", "FAVOUR"),                 # a string where a list is expected
    ("target_modules", "q_proj"),
    ("train_langs", "en"),
    ("seeds", "42"),
    ("synthetic_files", "data/synthetic/synth_hi.csv"),
    ("labels", ["FAVOUR", "AGAINST", 3]),  # list elements are typed too
    ("seeds", [42, 1.5]),
    ("seeds", [True]),
    ("load_in_4bit", "false"),            # bool('false') would be True
    ("gradient_checkpointing", 1),
    ("class_weighted", None),             # a required key with no value
    ("embed_on_cpu", "no"),
    ("eval_every", 2.5),                  # int(2.5) would silently be 2
    ("max_len_infer", True),
    ("batch_size", "2"),
    ("lr", True),
    ("lr", "fast"),
    ("lr", float("inf")),
    ("claim", 42),
    ("revision", None),
    ("answers", ["FAVOUR", "AGAINST", "NONE"]),
    ("answers", {"FAVOUR": True, "AGAINST": "AGAINST", "NONE": "NONE"}),  # YAML reads YES as true
    ("device", 0),
    ("optimizer", 1),
    ("loraplus_lr_ratio", "x"),
    ("max_skipped_update_frac", True),
    ("generation_check_rows", 1.5),
    ("text_only", "true"),
])
def test_wrong_types_raise_naming_key_and_file(raw: dict, tmp_path: Path, key: str, value) -> None:
    raw[key] = value
    path = write_yaml(tmp_path / "typed.yaml", raw)
    with pytest.raises(ValueError) as err:
        load_llm_config(path)
    assert f"'{key}" in str(err.value) and str(path) in str(err.value), str(err.value)


def test_typed_values_that_are_accepted(raw: dict) -> None:
    raw.update(eval_every=4.0, lr="2e-4", warmup_ratio=0, seeds=[1, 2.0], dhoroni_dev=None, synthetic_files=None)
    cfg = config_from_mapping(raw, "x", "x")
    assert cfg.eval_every == 4 and isinstance(cfg.eval_every, int) and cfg.seeds == (1, 2)
    assert cfg.lr == pytest.approx(2e-4) and cfg.warmup_ratio == 0.0
    assert cfg.dhoroni_dev is None and cfg.synthetic_files == ()  # optional null = default


def test_validation_errors_name_the_file(raw: dict, tmp_path: Path) -> None:
    raw["warmup_ratio"] = 1.0
    path = write_yaml(tmp_path / "bad_warmup.yaml", raw)
    with pytest.raises(ValueError, match="warmup_ratio") as err:
        load_llm_config(path)
    assert str(path) in str(err.value)


def test_every_key_has_one_coercion() -> None:
    from stance.llm import config as llm_config

    assert set(llm_config.COMMON_TYPES) == set(COMMON_KEYS)
    assert set(llm_config.QLORA_TYPES) == set(QLORA_KEYS)
    assert set(llm_config.QLORA_OPTIONAL_TYPES) == set(llm_config.QLORA_OPTIONAL_KEYS)
    assert set(llm_config.OPTIONAL_TYPES) == set(llm_config.OPTIONAL_KEYS)


# ---- review 2026-11-30: optimizer, skipped-update guard, generation check ------------------------------

@pytest.mark.parametrize("change,match", [
    ({"optimizer": "sgd"}, "optimizer"), ({"loraplus_lr_ratio": 0.5}, "loraplus_lr_ratio"),
    ({"max_skipped_update_frac": 1.0}, "max_skipped_update_frac"), ({"max_skipped_update_frac": -0.1}, "max_skipped"),
    ({"generation_check_rows": -1}, "generation_check_rows"),
])
def test_new_option_values_are_validated(raw: dict, change: dict, match: str) -> None:
    with pytest.raises(ValueError, match=match):
        config_from_mapping({**raw, **change}, "x", "x")


def test_new_option_defaults_and_scope(raw: dict, tmp_path: Path) -> None:
    cfg = config_from_mapping(raw, "x", "x")
    assert (cfg.optimizer, cfg.loraplus_lr_ratio, cfg.max_skipped_update_frac, cfg.generation_check_rows) == (
        "adamw", 16.0, 0.1, 0)
    assert config_from_mapping({**raw, "optimizer": "LoRAPlus"}, "x", "x").optimizer == "loraplus"
    zs = base_mapping(tmp_path, tmp_path, kind="llm-zeroshot", generation_check_rows=64)
    assert config_from_mapping(zs, "x", "x").generation_check_rows == 64  # every kind
    with pytest.raises(KeyError, match="optimizer"):  # a training-only key on a prompting config
        config_from_mapping({**zs, "optimizer": "loraplus"}, "x", "x")


def test_loraplus_config_differs_from_its_adamw_twin_only_in_the_optimizer() -> None:
    plus = jsonable(load_llm_config(CONFIG_DIR / "qwen3_4b_qlora_en_hi_bn_loraplus.yaml"))
    base = jsonable(load_llm_config(CONFIG_DIR / "qwen3_4b_qlora_en_hi_bn.yaml"))
    assert {k for k in plus if plus[k] != base[k]} == {"name", "optimizer"}
    assert plus["optimizer"] == "loraplus" and plus["loraplus_lr_ratio"] == 16.0



# ---- round L3: synthetic TRAIN rows (synthetic_files, the encoders' extra_train) -----------------------------

@pytest.mark.parametrize("size", ["4b", "8b"])
def test_synth_configs_differ_from_their_twins_only_in_synthetic_files_and_seeds(size: str) -> None:
    synth = jsonable(load_llm_config(CONFIG_DIR / f"qwen3_{size}_qlora_en_hi_bn_synth.yaml"))
    base = jsonable(load_llm_config(CONFIG_DIR / f"qwen3_{size}_qlora_en_hi_bn.yaml"))
    assert {k for k in synth if synth[k] != base[k]} == {"name", "synthetic_files", "seeds"}
    assert synth["synthetic_files"] == list(SYNTHETIC) and base["synthetic_files"] == []
    assert synth["seeds"] == [42]


@pytest.mark.parametrize("kind", ["llm-zeroshot", "llm-fewshot"])
def test_synthetic_files_are_refused_for_prompting_kinds(tmp_path: Path, kind: str) -> None:
    """A prompting config draws few-shot examples from load_train_data: synthetic rows must never get there."""
    raw = base_mapping(tmp_path, tmp_path, kind=kind, synthetic_files=list(SYNTHETIC))
    with pytest.raises(ValueError, match="training-only"):
        config_from_mapping(raw, "x", "x")
    assert config_from_mapping({**raw, "synthetic_files": []}, "x", "x").synthetic_files == ()


def test_synthetic_files_must_have_distinct_names(raw: dict) -> None:
    with pytest.raises(ValueError, match="distinct"):
        config_from_mapping({**raw, "synthetic_files": ["a/synth_hi.csv", "b/synth_hi.csv"]}, "x", "x")
    cfg = config_from_mapping({**raw, "synthetic_files": list(SYNTHETIC)}, "x", "x")
    assert cfg.synthetic_files == SYNTHETIC
