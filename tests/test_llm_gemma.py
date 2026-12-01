"""Gemma 3 as a second LLM backbone: an image-text checkpoint used text-only, on CPU.

SYNTHETIC: a tiny RANDOM Gemma 3 image-text checkpoint saved in google/gemma-3-4b-it's key layout
(language_model.model.*, vision_tower.*, multi_modal_projector.*; tests/_tiny_gemma.py) and an in-process
tokenizer with the Gemma 3 chat template; nothing is downloaded and every number is a smoke check, never a
result. The tests marked `real_snapshot` read the cached google/gemma-3-4b-it snapshot's tokenizer, config
and safetensors HEADERS only (never weights) and are skipped when it is not in the local HF cache.
"""

from __future__ import annotations

import importlib.util
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch
from _tiny import synthetic_frame
from _tiny_gemma import (
    GEMMA_EOT, GEMMA_ID, GEMMA_REVISION, GEMMA_TEMPLATE, gemma_mapping, make_tiny_gemma3_dir, tiny_gemma_config,
)
from _tiny_llm import base_mapping, make_tiny_llm_dir, tiny_llm_config

import stance.llm.model as llm_model
from stance.llm.config import config_from_mapping, jsonable, load_llm_config
from stance.llm.data import SELECTION_SLICE, build_prompts
from stance.llm.model import load_model, load_tokenizer, score_labels
from stance.llm.prompt import build_messages, render_prompt, system_text
from stance.llm.train import ADAPTER_DIR, eval_prompting, run_config, train_qlora
from stance.llm.verbalizer import build_verbalizer
from stance.runlog import config_id

ROOT = Path(__file__).resolve().parents[1]
CONFIG_DIR = ROOT / "configs" / "llm"
CLAIM = "Climate change and global warming is a serious concern."
LABELS = ["FAVOUR", "AGAINST", "NONE"]
# config_id of every shipped Qwen config, computed with the code BEFORE Gemma support was added
# (2026-11-30; seed 42, fingerprints "T"/"D"): adding text_only must leave them all unchanged.
QWEN_CONFIG_IDS = {
    "qwen3_1p7b_qlora_en_hi_bn": "4d1d15f2ce49", "qwen3_4b_fewshot": "94f013280129",
    "qwen3_4b_qlora_en": "15124062a3c7", "qwen3_4b_qlora_en_hi_bn": "8a81273b2979",
    "qwen3_4b_qlora_en_hi_bn_loraplus": "777ecdecf821", "qwen3_4b_zeroshot": "50bdf3d2770f",
    "qwen3_8b_qlora_en_hi_bn": "aa257e391f0b",
}
GEMMA_TWINS = {"gemma3_4b_zeroshot": "qwen3_4b_zeroshot", "gemma3_4b_qlora_en_hi_bn": "qwen3_4b_qlora_en_hi_bn"}


@pytest.fixture(scope="module")
def g3_dir(tmp_path_factory) -> Path:
    return make_tiny_gemma3_dir(tmp_path_factory.mktemp("tiny_gemma3"))


@pytest.fixture(scope="module")
def qwen_dir(tmp_path_factory) -> Path:
    return make_tiny_llm_dir(tmp_path_factory.mktemp("tiny_qwen3"))


@pytest.fixture(scope="module")
def loaded(g3_dir: Path, tmp_path_factory):
    cfg = tiny_gemma_config(g3_dir, tmp_path_factory.mktemp("cfg"), kind="llm-zeroshot")
    model, tok = load_model(cfg, for_training=False)
    return cfg, model, tok, build_verbalizer(tok, cfg.answers, labels=cfg.labels, eot_token=cfg.eot_token)


@pytest.fixture
def frames() -> tuple[pd.DataFrame, dict[str, pd.DataFrame]]:
    train = synthetic_frame(16, ["en"], "tr")
    return train, {SELECTION_SLICE: synthetic_frame(9, ["en", "hi", "bn"], "dv")}


def _prompt(tok, text: str, few_shot=()) -> str:
    return render_prompt(tok, build_messages(text, CLAIM, few_shot))


# ---- chat template and verbalizer ------------------------------------------------------------------------

def test_template_folds_the_system_text_into_the_first_user_turn(loaded) -> None:
    _, _, tok, _ = loaded
    prompt = _prompt(tok, "hoax \n")
    assert prompt == ("<bos><start_of_turn>user\n" + system_text(CLAIM) + "\n\nComment: hoax<end_of_turn>\n"
                      "<start_of_turn>model\n")  # no system turn; the template trims each message's content
    ids = tok(prompt, add_special_tokens=False)["input_ids"]
    assert ids[0] == tok.bos_token_id and ids.count(tok.bos_token_id) == 1  # BOS from the template, once


def test_few_shot_turns_alternate_with_the_model_role(loaded) -> None:
    _, _, tok, _ = loaded
    prompt = _prompt(tok, "cricket", few_shot=[("real crisis", "FAVOUR"), ("hoax", "AGAINST")])
    assert prompt.count(system_text(CLAIM)) == 1 and "<start_of_turn>system" not in prompt
    assert "<start_of_turn>model\nFAVOUR<end_of_turn>\n<start_of_turn>user\nComment: hoax" in prompt
    assert prompt.endswith("Comment: cricket<end_of_turn>\n<start_of_turn>model\n")


def test_verbalizer_supervises_end_of_turn_not_eos(loaded) -> None:
    _, _, tok, v = loaded
    eot = tok.convert_tokens_to_ids(GEMMA_EOT)
    assert len(set(v.first_ids)) == 3 and v.eot_id == eot != tok.eos_token_id
    for lab in LABELS:
        assert v.target_ids(lab)[-1] == eot
        assert lab.startswith(tok.decode([v.answer_ids[lab][0]]))
    with pytest.raises(ValueError, match="vocabulary"):  # Qwen's end-of-turn token does not exist here
        build_verbalizer(tok, eot_token="<|im_end|>")


# ---- text-only loading -------------------------------------------------------------------------------------

def test_text_only_loads_the_language_model_with_the_checkpoint_weights(g3_dir: Path, loaded) -> None:
    from transformers import Gemma3ForCausalLM, Gemma3ForConditionalGeneration

    _, model, tok, _ = loaded
    assert isinstance(model, Gemma3ForCausalLM) and model.config.model_type == "gemma3_text"
    assert not any("vision" in n or "multi_modal" in n for n, _ in model.named_parameters())
    assert model.get_output_embeddings().weight is model.get_input_embeddings().weight  # tied, as in the 4B model
    full = Gemma3ForConditionalGeneration.from_pretrained(g3_dir, dtype=torch.float32).eval()
    ids = torch.tensor([tok(_prompt(tok, "the very serious crisis is real"), add_special_tokens=False)["input_ids"]])
    with torch.no_grad():
        torch.testing.assert_close(model(input_ids=ids).logits, full(input_ids=ids).logits)


def test_a_newly_initialised_weight_fails_the_load_loudly(g3_dir: Path, tmp_path: Path, monkeypatch) -> None:
    """Without the key renames transformers would silently initialise every text weight at random."""
    monkeypatch.setattr(llm_model, "TEXT_ONLY_KEY_MAPPING", {})
    with pytest.raises(RuntimeError, match="newly initialised"):
        load_model(tiny_gemma_config(g3_dir, tmp_path, kind="llm-zeroshot"), for_training=False)


def test_check_accepts_only_a_tied_head_as_absent(loaded) -> None:
    _, model, _, _ = loaded
    llm_model.check_text_only_load(model, {"missing_keys": {"lm_head.weight"}, "unexpected_keys": {"vision_tower.x"}},
                                   "tiny")  # tied head: fine
    with pytest.raises(RuntimeError, match="model.norm.weight"):
        llm_model.check_text_only_load(model, {"missing_keys": {"model.norm.weight"}}, "tiny")
    with pytest.raises(RuntimeError, match="shape mismatches"):
        llm_model.check_text_only_load(model, {"mismatched_keys": {("model.norm.weight", (3,), (4,))}}, "tiny")


def test_image_text_checkpoint_needs_text_only_and_text_only_needs_one(g3_dir: Path, qwen_dir: Path,
                                                                     tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="text_only: true"):
        load_model(tiny_gemma_config(g3_dir, tmp_path, kind="llm-zeroshot", text_only=False), for_training=False)
    with pytest.raises(ValueError, match="no text sub-config"):
        load_model(tiny_llm_config(qwen_dir, tmp_path, kind="llm-zeroshot", text_only=True), for_training=False)


# ---- dtype and option refusals -------------------------------------------------------------------------------

def test_float16_is_refused_for_gemma_by_name(tmp_path: Path) -> None:
    for name in (GEMMA_ID, "google/gemma-2-2b-it", str(tmp_path / "Gemma-3-local")):
        raw = gemma_mapping(Path(name), tmp_path, compute_dtype="float16")
        raw["model_name"] = name
        with pytest.raises(ValueError, match="bfloat16"):
            config_from_mapping(raw, "x", "x")
    for dtype in ("bfloat16", "float32"):
        ok = gemma_mapping(Path(GEMMA_ID), tmp_path, compute_dtype=dtype)
        ok["model_name"] = GEMMA_ID
        assert config_from_mapping(ok, "x", "x").compute_dtype == dtype
    qwen = base_mapping(Path("Qwen/Qwen3-8B"), tmp_path, compute_dtype="float16")
    qwen["model_name"] = "Qwen/Qwen3-8B"
    assert config_from_mapping(qwen, "x", "x").compute_dtype == "float16"  # the T4 cloud config stays valid


def test_float16_is_refused_at_load_by_model_type_before_any_weight_is_read(g3_dir: Path, tmp_path: Path,
                                                                           monkeypatch) -> None:
    """A local directory need not say 'gemma'; the checkpoint's model_type decides, from config.json alone."""
    import transformers

    def no_weights(*args, **kwargs):
        raise AssertionError("weights were read before the dtype check")

    monkeypatch.setattr(transformers.AutoModelForCausalLM, "from_pretrained", no_weights)
    cfg = replace(tiny_gemma_config(g3_dir, tmp_path, kind="llm-zeroshot"), compute_dtype="float16")
    with pytest.raises(ValueError, match="gemma3_text.*bfloat16"):
        load_model(cfg, for_training=False)


def test_text_only_with_embed_on_cpu_is_refused(g3_dir: Path, tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="embed_on_cpu"):
        config_from_mapping(gemma_mapping(g3_dir, tmp_path, embed_on_cpu=True), "x", "x")


# ---- scoring, prompting runs and QLoRA ------------------------------------------------------------------------

def test_left_padded_scores_equal_unpadded_with_a_sliding_window(loaded) -> None:
    """The tiny model's sliding window (8 tokens) is shorter than every prompt: padding must not shift it."""
    cfg, model, tok, v = loaded
    texts = ["hoax", "the very serious crisis is real and we must act now " * 3, "cricket", "জলবায়ু পরিবর্তন"]
    prompts = [_prompt(tok, t) for t in texts]
    batched = score_labels(model, tok, v, prompts, 4, cfg.max_len_infer)
    for i, p in enumerate(prompts):
        ids = torch.tensor([tok(p, add_special_tokens=False)["input_ids"]])
        with torch.no_grad():
            expected = torch.log_softmax(model(input_ids=ids).logits[0, -1], dim=-1)[v.first_ids].numpy()
        np.testing.assert_allclose(batched[i], expected, atol=1e-4)


@pytest.mark.parametrize("kind", ["llm-zeroshot", "llm-fewshot"])
def test_prompting_runs_log_text_only(loaded, frames, tmp_path: Path, kind: str) -> None:
    cfg0, model, tok, _ = loaded
    train, dev_frames = frames
    cfg = tiny_gemma_config(Path(cfg0.model_name), tmp_path, kind=kind)
    rec = eval_prompting(cfg, model, tok, dev_frames, 3, tmp_path / "runs" / kind,
                         few_shot_pool=train if kind == "llm-fewshot" else None)
    assert rec["kind"] == kind and rec["config"]["text_only"] is True and rec["record_stage"] == "final"
    assert 0 < rec["dev"]["label_mass_mean"] <= 1 and set(rec["dev"]["metrics"]["per_language"]) == {"en", "hi", "bn"}


def test_qlora_smoke_trains_saves_and_reloads_the_adapter(g3_dir: Path, frames, tmp_path: Path) -> None:
    train, dev_frames = frames
    cfg = tiny_gemma_config(g3_dir, tmp_path, gradient_checkpointing=True, eval_every=2)
    run_dir = tmp_path / "runs" / "g"
    rec = train_qlora(cfg, train, dev_frames, 1, run_dir)
    assert rec["config"]["text_only"] is True and rec["config"]["eot_token"] == GEMMA_EOT
    assert rec["skipped_updates"] == 0 and rec["nonfinite_losses"] == 0 and rec["evals"] >= 1
    assert rec["trainable_params"] > 0 and (run_dir / ADAPTER_DIR / "adapter_config.json").is_file()
    model, tok = load_model(cfg, for_training=False, adapter_dir=run_dir / ADAPTER_DIR)
    v = build_verbalizer(tok, cfg.answers, labels=cfg.labels, eot_token=cfg.eot_token)
    prompts, _ = build_prompts(dev_frames[SELECTION_SLICE], tok, cfg, max_len=cfg.max_len_infer)
    saved = pd.read_csv(run_dir / "dev_predictions.csv")
    probs = llm_model.probabilities(score_labels(model, tok, v, prompts, cfg.eval_batch_size, cfg.max_len_infer))
    np.testing.assert_allclose(probs, saved[[f"p_{lab}" for lab in LABELS]].to_numpy(), atol=1e-5)


# ---- configs: config_id stability and the shipped Gemma configs ------------------------------------------------

@pytest.mark.parametrize("name", sorted(QWEN_CONFIG_IDS))
def test_qwen_config_ids_are_unchanged(name: str) -> None:
    cfg = load_llm_config(CONFIG_DIR / f"{name}.yaml")
    extra = {"train_fingerprint": "T", "dev_fingerprint": "D"} if cfg.is_training else {"dev_fingerprint": "D"}
    logged = run_config(cfg, 42, None, **extra)
    assert "text_only" not in logged and not cfg.text_only
    assert config_id(logged) == QWEN_CONFIG_IDS[name]


@pytest.mark.parametrize("gemma,qwen", sorted(GEMMA_TWINS.items()))
def test_gemma_configs_mirror_their_qwen_twins(gemma: str, qwen: str) -> None:
    g, q = (jsonable(load_llm_config(CONFIG_DIR / f"{n}.yaml")) for n in (gemma, qwen))
    assert {k for k in g if g[k] != q[k]} == {"name", "model_name", "revision", "eot_token", "eval_batch_size",
                                              "text_only"}
    assert (g["model_name"], g["revision"]) == (GEMMA_ID, GEMMA_REVISION)
    assert g["text_only"] is True and g["eot_token"] == GEMMA_EOT and g["eval_batch_size"] == 2
    assert g["compute_dtype"] == "bfloat16" and g["eval_dhoroni"] is True
    extra = {"dev_fingerprint": "D"} if g["kind"] != "llm-qlora" else {"train_fingerprint": "T", "dev_fingerprint": "D"}
    logged = run_config(load_llm_config(CONFIG_DIR / f"{gemma}.yaml"), 42, None, **extra)
    assert logged["text_only"] is True and config_id(logged) != QWEN_CONFIG_IDS[qwen]


# ---- the real snapshot: tokenizer, config and checkpoint headers only -------------------------------------------

def _snapshot_cached() -> bool:
    from transformers.utils import cached_file

    try:
        return cached_file(GEMMA_ID, "config.json", revision=GEMMA_REVISION, local_files_only=True,
                           _raise_exceptions_for_missing_entries=False) is not None
    except OSError:
        return False


real_snapshot = pytest.mark.skipif(not _snapshot_cached(),
                                   reason="google/gemma-3-4b-it snapshot not in the local HF cache (HF_HOME=K:\\hf_cache)")


@pytest.fixture
def offline(monkeypatch):
    import huggingface_hub.constants as hub_constants

    monkeypatch.setattr(hub_constants, "HF_HUB_OFFLINE", True)  # never reach the network


@real_snapshot
def test_tiny_template_is_the_real_one(offline) -> None:
    assert load_tokenizer(GEMMA_ID, GEMMA_REVISION).chat_template == GEMMA_TEMPLATE


@real_snapshot
def test_offline_check_of_the_real_snapshot(offline) -> None:
    spec = importlib.util.spec_from_file_location("check_llm_tokenizer", ROOT / "scripts" / "check_llm_tokenizer.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    out = mod.check(CONFIG_DIR / "gemma3_4b_zeroshot.yaml", rows=20, data_dir=ROOT / "data" / "processed",
                    base_config=ROOT / "configs" / "default.yaml")
    v, ck = out["verbalizer"], out["checkpoint"]
    assert v["first_ids"] == {"FAVOUR": 4815, "AGAINST": 2807, "NONE": 53212} and v["distinct_first_ids"]
    assert v["eot_id"] == 106 and v["eos_id"] == 1 and out["prompt"]["bos_count"] == 1
    assert ck["model_class"] == "Gemma3ForCausalLM" and ck["tie_word_embeddings"]
    assert ck["missing"] == [] and ck["mismatched"] == [] and ck["tensors"] == 444
    assert set(ck["unloaded_prefixes"]) <= {"vision_tower.vision_model", "multi_modal_projector.mm_input_projection_weight",
                                            "multi_modal_projector.mm_soft_emb_norm"}
    for lang in ("hi", "bn"):
        rows = out["dev_rows"][lang]
        assert rows["n"] == 20 and not any(r["truncated"] for r in rows["rows"])
