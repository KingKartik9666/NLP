"""PEFT method (LoRA / DoRA / PiSSA), label-rows head and embed_on_cpu device maps, on a tiny RANDOM
in-process Qwen3 (CPU). SYNTHETIC fixtures; every number is a smoke check, never a result.

The bitsandbytes / CUDA paths (NF4 + DoRA, embed_on_cpu, fp16 + GradScaler, adapter reload) cannot run
on CPU; they are covered by test_gpu_nf4_dora_label_rows_embed_on_cpu, which only runs with
STANCE_GPU_TESTS=1 on a CUDA machine. The adapter-reload re-dispatch is reproduced on CPU with a fake
hf_device_map and recorded accelerate calls.
"""

from __future__ import annotations

import os
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch
from _tiny import synthetic_frame
from _tiny_llm import base_mapping, make_tiny_llm_dir, tiny_llm_config

from stance.llm.config import config_from_mapping
from stance.llm.data import DHORONI_SLICE, IGNORE_INDEX, SELECTION_SLICE, collate, encode_sft
from stance.llm.model import (
    apply_label_head, bridge_to, checkpoint_tensors, device_map, load_model, lora_config, materialize_offloaded,
    place_embedding_on_cpu, probabilities, score_labels,
)
from stance.llm.prompt import build_messages, render_prompt
from stance.llm.train import ADAPTER_DIR, PISSA_INIT_DIR, label_head_loss, train_qlora
from stance.llm.verbalizer import build_verbalizer

PROBS = ["p_FAVOUR", "p_AGAINST", "p_NONE"]


@pytest.fixture(scope="module")
def tiny_dir(tmp_path_factory) -> Path:
    return make_tiny_llm_dir(tmp_path_factory.mktemp("tiny_qwen3"))


@pytest.fixture
def frames():
    return synthetic_frame(16, ["en"], "tr"), {SELECTION_SLICE: synthetic_frame(9, ["en", "hi", "bn"], "dv"),
                                               DHORONI_SLICE: synthetic_frame(4, ["bn"], "dh")}


def _prompts(tok, cfg, texts) -> list[str]:
    return [render_prompt(tok, build_messages(t, cfg.claim)) for t in texts]


# ---- config -------------------------------------------------------------------------------------

def test_defaults_keep_plain_lora_and_full_head(tmp_path: Path) -> None:
    cfg = tiny_llm_config(tmp_path, tmp_path)
    assert (cfg.peft_method, cfg.label_head, cfg.label_head_trainable, cfg.embed_on_cpu) == ("lora", "full", False, False)


@pytest.mark.parametrize("change,match", [
    ({"peft_method": "qlora"}, "peft_method"),
    ({"peft_method": "pissa_niter_x"}, "peft_method"),
    ({"peft_method": "pissa", "load_in_4bit": True, "device": "cuda"}, "4-bit"),
    ({"label_head": "rows"}, "label_head"),
    ({"label_head_trainable": True}, "label_rows"),
    ({"embed_on_cpu": True}, "CUDA"),  # the fixture runs on CPU
])
def test_invalid_variant_values(tmp_path: Path, change: dict, match: str) -> None:
    with pytest.raises(ValueError, match=match):
        config_from_mapping(base_mapping(tmp_path, tmp_path, **change), "x", "x")


def test_valid_variant_values(tmp_path: Path) -> None:
    for change in ({"peft_method": "DoRA"}, {"peft_method": "pissa_niter_4"},
                   {"label_head": "label_rows", "label_head_trainable": True},
                   {"embed_on_cpu": True, "device": "cuda", "load_in_4bit": True}):
        config_from_mapping(base_mapping(tmp_path, tmp_path, **change), "x", "x")
    zs = config_from_mapping(base_mapping(tmp_path, tmp_path, kind="llm-zeroshot", label_head="label_rows"), "x", "x")
    assert zs.label_head == "label_rows"
    with pytest.raises(KeyError, match="peft_method"):  # training-only key on a prompting config
        config_from_mapping(base_mapping(tmp_path, tmp_path, kind="llm-zeroshot", peft_method="dora"), "x", "x")


def test_lora_config_per_method(tmp_path: Path) -> None:
    base = dict(model_dir=tmp_path, tmp=tmp_path)
    plain = lora_config(tiny_llm_config(**base))
    assert not plain.use_dora and plain.init_lora_weights is True and not plain.modules_to_save
    assert lora_config(tiny_llm_config(**base, peft_method="dora")).use_dora
    assert lora_config(tiny_llm_config(**base, peft_method="pissa_niter_4")).init_lora_weights == "pissa_niter_4"
    head = lora_config(tiny_llm_config(**base, label_head="label_rows", label_head_trainable=True))
    assert list(head.modules_to_save) == ["lm_head"]
    assert not lora_config(tiny_llm_config(**base, label_head="label_rows")).modules_to_save


# ---- embed_on_cpu device map (pure function; no CUDA needed) ---------------------------------------

def test_device_map_variants(tmp_path: Path) -> None:
    gpu = torch.device("cuda", 0)
    cfg = tiny_llm_config(tmp_path, tmp_path, device="cuda")
    assert device_map(cfg, torch.device("cpu"), tied=False) is None
    assert device_map(cfg, gpu, tied=False) == {"": 0}
    off = replace(cfg, embed_on_cpu=True)
    dmap = device_map(off, gpu, tied=False)
    assert dmap["model.embed_tokens"] == "cpu" and dmap["model.layers"] == 0 and dmap["lm_head"] == 0
    assert device_map(off, gpu, tied=True)["lm_head"] == "cpu"  # tied weights share a device
    assert device_map(replace(off, label_head="label_rows"), gpu, tied=False)["lm_head"] == "cpu"  # replaced at load


# ---- embed_on_cpu: real CPU weights instead of accelerate's meta offload ---------------------------------
# CPU reproduction of the failure seen on the GPU: accelerate.cpu_offload leaves the weights on the
# meta device behind an AlignDevicesHook, exactly as a 'cpu' device_map entry does next to a GPU model.

def _offloaded(model_dir: Path, tied: bool):
    from accelerate import cpu_offload
    from transformers import AutoModelForCausalLM

    ref = AutoModelForCausalLM.from_pretrained(model_dir, dtype=torch.float32).eval()
    model = AutoModelForCausalLM.from_pretrained(model_dir, dtype=torch.float32).eval()
    cpu_offload(model.model.embed_tokens, execution_device="cpu")
    if tied:  # as with a device_map: the tied head shares the (now meta) embedding weight
        model.lm_head.weight = model.model.embed_tokens.weight
    else:
        cpu_offload(model.lm_head, execution_device="cpu")
    return ref, model


@pytest.mark.parametrize("tied,shard", [(True, None), (False, None), (True, "20KB"), (False, "20KB")],
                         ids=["tied", "untied", "tied-sharded", "untied-sharded"])
def test_materialize_offloaded_gives_real_cpu_weights(tmp_path: Path, tied: bool, shard) -> None:
    model_dir = make_tiny_llm_dir(tmp_path / "m", tied=tied, max_shard_size=shard)
    assert (model_dir / "model.safetensors.index.json").exists() == bool(shard)
    ref, model = _offloaded(model_dir, tied)
    meta = [n for n, p in model.named_parameters() if p.device.type == "meta"]
    assert "model.embed_tokens.weight" in meta and ("lm_head.weight" in meta) != tied
    with pytest.raises(RuntimeError, match="meta"):
        apply_label_head(model, [1, 2, 3], trainable=False)  # the failure seen on the GPU, now explicit

    place_embedding_on_cpu(model, str(model_dir), torch.float32, torch.device("cpu"))
    assert not [n for n, p in model.named_parameters() if p.device.type == "meta"]
    for module in (model.model.embed_tokens, model.lm_head):
        assert not hasattr(module, "_hf_hook")  # accelerate hooks removed
    assert (model.lm_head.weight is model.model.embed_tokens.weight) == tied  # tie restored, one CPU copy
    torch.testing.assert_close(model.model.embed_tokens.weight, ref.model.embed_tokens.weight)
    ids = torch.tensor([[5, 6, 7, 8], [9, 10, 11, 12]])
    with torch.no_grad():
        torch.testing.assert_close(model(input_ids=ids).logits, ref(input_ids=ids).logits)
    apply_label_head(model, [10, 11, 12], trainable=False)  # rows from REAL weights (lm_head or embedding)
    torch.testing.assert_close(model.lm_head.weight, ref.lm_head.weight[[10, 11, 12]])


@pytest.mark.parametrize("shard", [None, "20KB"], ids=["single", "sharded"])
def test_tied_head_split_onto_meta_is_retied_not_read_from_the_checkpoint(tmp_path: Path, shard) -> None:
    """The state the real device-map path leaves (GPU run, 2026-11-30): a TIED model whose lm_head.weight
    is its own meta parameter behind an accelerate hook, while a tied checkpoint stores no lm_head.weight.
    Reading it from the checkpoint raised KeyError; the head must be re-tied to the materialised embedding."""
    from accelerate import cpu_offload

    model_dir = make_tiny_llm_dir(tmp_path / "m", tied=True, max_shard_size=shard)
    ref, model = _offloaded(model_dir, tied=True)
    model.lm_head.weight = torch.nn.Parameter(ref.lm_head.weight.detach().clone())  # split the tie ...
    cpu_offload(model.lm_head, execution_device="cpu")                              # ... and offload it to meta
    meta = {n for n, p in model.named_parameters() if p.device.type == "meta"}
    assert meta == {"model.embed_tokens.weight", "lm_head.weight"} and model.config.tie_word_embeddings
    with pytest.raises(KeyError, match="lm_head"):
        checkpoint_tensors(str(model_dir), ["lm_head.weight"], torch.float32)  # not stored: tied checkpoint

    place_embedding_on_cpu(model, str(model_dir), torch.float32, torch.device("cpu"))
    assert not [n for n, p in model.named_parameters() if p.device.type == "meta"]
    assert model.lm_head.weight is model.model.embed_tokens.weight and not hasattr(model.lm_head, "_hf_hook")
    ids = torch.tensor([[5, 6, 7, 8], [9, 10, 11, 12]])
    with torch.no_grad():
        torch.testing.assert_close(model(input_ids=ids).logits, ref(input_ids=ids).logits)


def test_missing_head_of_an_untied_model_still_raises(tmp_path: Path) -> None:
    """Only a TIED head is re-tied instead of read; for an untied model a tensor absent from the
    checkpoint is a genuine error."""
    from accelerate import cpu_offload

    model_dir = make_tiny_llm_dir(tmp_path / "m", tied=True)  # checkpoint without lm_head.weight
    ref, model = _offloaded(model_dir, tied=True)
    model.lm_head.weight = torch.nn.Parameter(ref.lm_head.weight.detach().clone())
    cpu_offload(model.lm_head, execution_device="cpu")
    model.config.tie_word_embeddings = False
    with pytest.raises(KeyError, match="lm_head.weight"):
        materialize_offloaded(model, str(model_dir), torch.float32)


def test_bridge_hands_output_to_the_target_device_and_keeps_input_grads(tiny_dir: Path) -> None:
    from transformers import AutoModelForCausalLM

    model = AutoModelForCausalLM.from_pretrained(tiny_dir, dtype=torch.float32)
    embed = model.get_input_embeddings()
    bridge_to(embed, torch.device("meta"))  # 'meta' stands in for the GPU: no data, but a real device move
    out = embed(torch.tensor([[1, 2, 3]]))
    assert out.device.type == "meta" and embed.weight.device.type == "cpu"

    model = AutoModelForCausalLM.from_pretrained(tiny_dir, dtype=torch.float32)
    place_embedding_on_cpu(model, str(tiny_dir), torch.float32, torch.device("cpu"))
    model.enable_input_require_grads()  # what checkpointed training registers after loading
    assert model.get_input_embeddings()(torch.tensor([[1, 2]])).requires_grad


def test_checkpoint_tensors_reads_and_reports_missing_keys(tiny_dir: Path) -> None:
    got = checkpoint_tensors(str(tiny_dir), ["model.embed_tokens.weight"], torch.bfloat16)
    assert got["model.embed_tokens.weight"].dtype == torch.bfloat16 and got["model.embed_tokens.weight"].device.type == "cpu"
    with pytest.raises(KeyError, match="lm_head"):
        checkpoint_tensors(str(tiny_dir), ["lm_head.weight"], torch.float32)  # tied: not stored


# ---- label-rows head ----------------------------------------------------------------------------------

def test_label_rows_scores_equal_renormalised_full_head(tiny_dir: Path, tmp_path: Path) -> None:
    cfg = tiny_llm_config(tiny_dir, tmp_path, kind="llm-zeroshot")
    full, tok = load_model(cfg, for_training=False)
    rows, _ = load_model(replace(cfg, label_head="label_rows"), for_training=False)
    v = build_verbalizer(tok, cfg.answers, labels=cfg.labels, eot_token=cfg.eot_token)
    head = rows.get_output_embeddings()
    assert tuple(head.weight.shape) == (3, full.config.hidden_size) and not rows.config.tie_word_embeddings
    torch.testing.assert_close(head.weight, full.get_input_embeddings().weight[v.first_ids])  # tied rows copied
    prompts = _prompts(tok, cfg, ["hoax", "real crisis now", "cricket"])
    a = score_labels(full, tok, v, prompts, 2, cfg.max_len_infer)
    b = score_labels(rows, tok, v, prompts, 2, cfg.max_len_infer)
    np.testing.assert_allclose(probabilities(a), np.exp(b), atol=1e-5)
    np.testing.assert_allclose(np.exp(b).sum(axis=1), 1.0, atol=1e-5)


def test_apply_label_head_trainable_flag(tiny_dir: Path, tmp_path: Path) -> None:
    cfg = tiny_llm_config(tiny_dir, tmp_path, kind="llm-zeroshot")
    model, _ = load_model(cfg, for_training=False)
    apply_label_head(model, [5, 6, 7], trainable=True)
    head = model.get_output_embeddings()
    assert head.weight.requires_grad and head.weight.dtype == torch.float32 and head.out_features == 3


def test_encode_sft_label_rows_is_prompt_only(tiny_dir: Path, tmp_path: Path) -> None:
    cfg = tiny_llm_config(tiny_dir, tmp_path, label_head="label_rows")
    _, tok = load_model(replace(cfg, kind="llm-zeroshot"), for_training=False)
    v = build_verbalizer(tok, cfg.answers, labels=cfg.labels, eot_token=cfg.eot_token)
    df = synthetic_frame(3, ["en"], "x")
    examples = encode_sft(df, tok, v, cfg)
    for ex, text in zip(examples, df["text"]):
        assert ex["input_ids"] == tok(_prompts(tok, cfg, [text])[0], add_special_tokens=False)["input_ids"]
        assert set(ex["labels"]) == {IGNORE_INDEX}
    assert [ex["class_idx"] for ex in examples] == [0, 1, 2]


@pytest.mark.parametrize("weighted", [False, True])
def test_label_head_loss_is_three_way_ce_at_the_last_prompt_token(tiny_dir: Path, tmp_path: Path, weighted: bool) -> None:
    cfg = tiny_llm_config(tiny_dir, tmp_path, label_head="label_rows")
    full, tok = load_model(replace(cfg, kind="llm-zeroshot", label_head="full"), for_training=False)
    rows, _ = load_model(replace(cfg, kind="llm-zeroshot"), for_training=False)
    v = build_verbalizer(tok, cfg.answers, labels=cfg.labels, eot_token=cfg.eot_token)
    df = synthetic_frame(4, ["en"], "x")
    df.loc[1, "text"] = "the very serious crisis is real " * 3
    examples = encode_sft(df, tok, v, cfg)
    weights = torch.tensor([0.5, 3.0, 1.5]) if weighted else None
    with torch.no_grad():
        got = label_head_loss(rows, collate(examples, tok.pad_token_id), 3, weights)
        ref_logits = torch.stack([full(input_ids=torch.tensor([ex["input_ids"]])).logits[0, -1, v.first_ids]
                                  for ex in examples])
        want = torch.nn.functional.cross_entropy(ref_logits, torch.tensor([ex["class_idx"] for ex in examples]),
                                                 weight=weights)
    assert got.item() == pytest.approx(want.item(), rel=1e-4)
    with pytest.raises(ValueError, match="label head"):
        label_head_loss(full, collate(examples, tok.pad_token_id), 3)


# ---- training runs with each variant ----------------------------------------------------------------

@pytest.mark.parametrize("variant", [
    {"peft_method": "dora"},
    {"peft_method": "pissa"},
    {"peft_method": "pissa_niter_2"},
    {"label_head": "label_rows"},
    {"label_head": "label_rows", "label_head_trainable": True, "class_weighted": True},
    {"peft_method": "dora", "label_head": "label_rows", "label_head_trainable": True},
], ids=lambda v: "+".join(f"{k}={x}" for k, x in v.items()))
def test_variant_trains_and_saved_adapter_reproduces_predictions(tiny_dir: Path, tmp_path: Path, frames, variant) -> None:
    train, dev_frames = frames
    # lora_dropout > 0: in-training dev scores must be eval-mode scores to be reproduced by the reload
    cfg = tiny_llm_config(tiny_dir, tmp_path, eval_every=1, epochs=2, patience=50, lr=3e-2, lora_dropout=0.1, **variant)
    run_dir = tmp_path / "runs" / "v"
    rec = train_qlora(cfg, train, dev_frames, 3, run_dir)
    assert rec["evals"] == rec["total_steps"] > 1  # several saves; training resumed after each
    for key, value in variant.items():
        assert rec["config"][key] == value
    assert (run_dir / PISSA_INIT_DIR).is_dir() == cfg.is_pissa

    # the saved adapter on the ORIGINAL base reproduces the best step (selection dev) and the
    # once-scored extra slice (PiSSA adapters are converted to plain LoRA deltas on save)
    model, tok = load_model(replace(cfg, kind="llm-zeroshot"), for_training=False, adapter_dir=run_dir / ADAPTER_DIR)
    v = build_verbalizer(tok, cfg.answers, labels=cfg.labels, eot_token=cfg.eot_token)
    for name, df in dev_frames.items():
        saved = pd.read_csv(run_dir / ("dev_predictions.csv" if name == SELECTION_SLICE else f"dev_{name}_predictions.csv"))
        logp = score_labels(model, tok, v, _prompts(tok, cfg, df["text"]), 4, cfg.max_len_infer)
        np.testing.assert_allclose(saved[PROBS].to_numpy(), probabilities(logp), atol=1e-4)

    if cfg.label_head == "label_rows":
        initial = load_model(replace(cfg, kind="llm-zeroshot"), for_training=False)[0].get_output_embeddings().weight
        trained = [p for n, p in model.named_parameters() if "lm_head" in n and "modules_to_save" in n]
        assert bool(trained) == cfg.label_head_trainable
        if trained:
            assert not torch.allclose(trained[0].float(), initial.float())  # the head itself was trained
    if cfg.peft_method == "dora":
        assert any("lora_magnitude_vector" in n for n, _ in model.named_parameters())


# ---- adapter load must not re-dispatch an embed_on_cpu model (review 2026-11-30) -----------------------
# A CPU-only stand-in for the GPU state: the hf_device_map accelerate leaves after loading with
# embed_on_cpu ('cpu' for the embedding and head). peft 0.22 re-dispatches any model whose map holds
# 'cpu'; its accelerate calls are replaced by recorders so nothing needs CUDA.

FAKE_MAP = {"model.embed_tokens": "cpu", "model.layers": 0, "model.norm": 0, "model.rotary_emb": 0, "lm_head": "cpu"}


def _saved_adapter(tiny_dir: Path, tmp_path: Path) -> tuple[Path, object]:
    cfg = tiny_llm_config(tiny_dir, tmp_path)
    torch.manual_seed(0)
    model, _ = load_model(cfg, for_training=True)
    with torch.no_grad():  # a non-zero adapter, so loading it visibly changes the scores
        for name, param in model.named_parameters():
            if "lora_B" in name:
                param.normal_(std=0.5)
    model.save_pretrained(tmp_path / "adapter")
    return tmp_path / "adapter", replace(cfg, kind="llm-zeroshot")


def _patch_peft_dispatch(monkeypatch, calls: list, *, move_embedding: bool = False) -> None:
    import peft.peft_model as pm

    def dispatch(model, device_map=None, **kwargs):
        calls.append(("dispatch", device_map))
        if move_embedding:  # what a real re-dispatch does to the CPU embedding (here: to 'meta')
            model.get_input_embeddings().to("meta")

    monkeypatch.setattr(pm, "dispatch_model", dispatch)
    monkeypatch.setattr(pm, "get_balanced_memory", lambda *a, **k: {0: 5 * 2**30, "cpu": 32 * 2**30})
    monkeypatch.setattr(pm, "infer_auto_device_map", lambda *a, **k: {"": 0})
    monkeypatch.setattr(pm, "remove_hook_from_submodules", lambda module: calls.append(("remove_hooks", None)))


def _with_fake_map(monkeypatch) -> None:
    import stance.llm.model as llm_model

    real = llm_model._base_model

    def base(cfg, device):
        model = real(cfg, device)
        model.hf_device_map = dict(FAKE_MAP)
        return model

    monkeypatch.setattr(llm_model, "_base_model", base)


def test_adapter_load_keeps_a_cpu_device_map_from_being_redispatched(tiny_dir: Path, tmp_path: Path,
                                                                    monkeypatch) -> None:
    adapter, cfg = _saved_adapter(tiny_dir, tmp_path)
    plain, tok = load_model(cfg, for_training=False, adapter_dir=adapter)  # reference: no device map at all
    calls: list = []
    _patch_peft_dispatch(monkeypatch, calls)
    _with_fake_map(monkeypatch)
    model, _ = load_model(cfg, for_training=False, adapter_dir=adapter)
    assert calls == []  # peft neither stripped hooks nor re-dispatched the model
    assert model.get_base_model().hf_device_map == FAKE_MAP  # the map is restored after the load
    assert model.get_input_embeddings().weight.device.type == "cpu"
    v = build_verbalizer(tok, cfg.answers, labels=cfg.labels, eot_token=cfg.eot_token)
    prompts = _prompts(tok, cfg, ["hoax", "real crisis now", "cricket"])
    np.testing.assert_allclose(score_labels(model, tok, v, prompts, 2, cfg.max_len_infer),
                               score_labels(plain, tok, v, prompts, 2, cfg.max_len_infer), atol=1e-5)  # adapter applied
    base, _ = load_model(cfg, for_training=False)
    assert not np.allclose(score_labels(base, tok, v, prompts, 2, cfg.max_len_infer),
                           score_labels(model, tok, v, prompts, 2, cfg.max_len_infer), atol=1e-4)


def test_adapter_load_refuses_a_model_whose_parameters_moved(tiny_dir: Path, tmp_path: Path, monkeypatch) -> None:
    """If peft ever re-dispatches anyway (here: the map is not hidden), the placement check refuses the model."""
    import stance.llm.model as llm_model

    adapter, cfg = _saved_adapter(tiny_dir, tmp_path)
    calls: list = []
    _patch_peft_dispatch(monkeypatch, calls, move_embedding=True)
    _with_fake_map(monkeypatch)
    monkeypatch.setattr(llm_model, "_hide_offload_map", lambda model: None)  # the pre-fix behaviour
    with pytest.raises(RuntimeError, match="moved base parameters"):
        load_model(cfg, for_training=False, adapter_dir=adapter)
    assert ("dispatch", {"": 0}) in calls


# ---- trainable parameters stay fp32 under fp16 compute (the Kaggle T4 / GradScaler path) -------------------

@pytest.mark.parametrize("tied", [True, False], ids=["tied", "untied"])
@pytest.mark.parametrize("variant", [{}, {"peft_method": "dora"},
                                     {"label_head": "label_rows", "label_head_trainable": True}],
                         ids=["lora-full-head", "dora", "trainable-label-head"])
def test_trainable_parameters_are_fp32_with_float16_compute(tmp_path: Path, tied: bool, variant: dict) -> None:
    """GradScaler.unscale_ refuses fp16 gradients ('Attempting to unscale FP16 gradients'), which would
    first show at step 1 on Kaggle; every trainable tensor must be fp32 while the base runs in fp16."""
    model_dir = make_tiny_llm_dir(tmp_path / "m", tied=tied)
    cfg = tiny_llm_config(model_dir, tmp_path, compute_dtype="float16", **variant)
    model, _ = load_model(cfg, for_training=True)
    trainable = {n: p.dtype for n, p in model.named_parameters() if p.requires_grad}
    assert trainable and set(trainable.values()) == {torch.float32}, trainable
    assert model.get_input_embeddings().weight.dtype == torch.float16  # the frozen base really is fp16
    if variant.get("label_head_trainable"):
        assert any("modules_to_save" in n for n in trainable)


# ---- CUDA / bitsandbytes (opt-in) ---------------------------------------------------------------------

@pytest.mark.skipif(os.environ.get("STANCE_GPU_TESTS") != "1" or not torch.cuda.is_available(),
                    reason="opt-in CUDA test: set STANCE_GPU_TESTS=1 on a free GPU")
@pytest.mark.parametrize("tied,label_head,dtype,embed_on_cpu", [
    (True, "label_rows", "bfloat16", True), (False, "label_rows", "bfloat16", True), (True, "full", "bfloat16", True),
    (False, "full", "float16", False),  # the Kaggle 8B config: untied, full head, fp16 + GradScaler, no CPU embedding
], ids=["tied-4b-like", "untied-8b-like", "tied-full-head", "untied-8b-fp16-gradscaler"])
def test_gpu_nf4_dora_label_rows_embed_on_cpu(tmp_path: Path, frames, tied: bool, label_head: str, dtype: str,
                                              embed_on_cpu: bool) -> None:
    train, dev_frames = frames
    model_dir = make_tiny_llm_dir(tmp_path / "m", tied=tied)
    cfg = tiny_llm_config(model_dir, tmp_path, device="cuda", load_in_4bit=True, compute_dtype=dtype,
                          peft_method="dora", label_head=label_head, label_head_trainable=label_head == "label_rows",
                          embed_on_cpu=embed_on_cpu, gradient_checkpointing=True, eval_every=2)
    model, _ = load_model(cfg, for_training=True)
    assert not [n for n, p in model.named_parameters() if p.device.type == "meta"]
    assert {p.dtype for p in model.parameters() if p.requires_grad} == {torch.float32}
    if embed_on_cpu:
        assert model.get_input_embeddings().weight.device.type == "cpu"
        head_devices = {p.device.type for n, p in model.named_parameters() if "lm_head" in n}
        assert head_devices == ({"cuda"} if label_head == "label_rows" else {"cpu"})  # full head never on the GPU here
    del model
    torch.cuda.empty_cache()
    run_dir = tmp_path / "runs" / "gpu"
    rec = train_qlora(cfg, train, dev_frames, 1, run_dir)
    assert rec["peak_gpu_mib"] > 0 and rec["dev"]["metrics"]["macro_f1"] >= 0
    assert rec["skipped_updates"] <= cfg.max_skipped_update_frac * rec["steps_run"]
    # reloading the saved adapter (the Gate C path) must keep the embedding where it was trained
    infer, tok = load_model(replace(cfg, kind="llm-zeroshot"), for_training=False, adapter_dir=run_dir / ADAPTER_DIR)
    want = "cpu" if embed_on_cpu else "cuda"
    assert infer.get_input_embeddings().weight.device.type == want
    v = build_verbalizer(tok, cfg.answers, labels=cfg.labels, eot_token=cfg.eot_token)
    saved = pd.read_csv(run_dir / "dev_predictions.csv")
    logp = score_labels(infer, tok, v, _prompts(tok, cfg, dev_frames[SELECTION_SLICE]["text"]), 4, cfg.max_len_infer)
    assert (np.array(cfg.labels)[logp.argmax(axis=1)] == saved["pred"].to_numpy()).mean() >= 0.8
