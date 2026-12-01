"""Pinned Hub revisions: every from_pretrained / checkpoint lookup reads cfg.revision, and runs record it.

SYNTHETIC: a private, OFFLINE Hugging Face cache under tmp_path holds one fake repo 'toy/tiny' with two
snapshots of tiny RANDOM Qwen3 models: A (pinned in the configs below) and B (what refs/main points
to, so an unpinned load would get B). Nothing is downloaded; numbers here are never results.
"""

from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch
from _tiny import synthetic_frame
from _tiny_llm import HYBRID_TEMPLATE, INSTRUCT_TEMPLATE, TINY_REVISION, make_tiny_llm_dir, tiny_llm_config

from stance.llm.data import SELECTION_SLICE
from stance.llm.model import (
    _is_tied, checkpoint_tensors, load_model, load_tokenizer, place_embedding_on_cpu, probabilities, resolved_revision,
    score_labels,
)
from stance.llm.prompt import build_messages, render_prompt
from stance.llm.train import ADAPTER_DIR, TOKENIZER_DIR, eval_prompting, run_config, train_qlora
from stance.llm.verbalizer import build_verbalizer
from stance.runlog import config_id

REPO = "toy/tiny"
SHA_A = "a" * 39 + "1"  # pinned snapshot: tied, hybrid chat template, weights seed 0
SHA_B = "b" * 39 + "2"  # refs/main: untied, instruct chat template, weights seed 1
SHA_ABSENT = "c" * 39 + "3"
EMBED = "model.embed_tokens.weight"


@pytest.fixture
def hub(tmp_path: Path, monkeypatch) -> dict[str, Path]:
    """Offline HF cache with snapshots A and B of REPO; returns {sha: snapshot dir}."""
    import huggingface_hub.constants as hub_constants

    repo = tmp_path / "hub" / "models--toy--tiny"
    snapshots = {
        SHA_A: make_tiny_llm_dir(repo / "snapshots" / SHA_A, HYBRID_TEMPLATE, tied=True, seed=0),
        SHA_B: make_tiny_llm_dir(repo / "snapshots" / SHA_B, INSTRUCT_TEMPLATE, tied=False, seed=1),
    }
    (repo / "refs").mkdir()
    (repo / "refs" / "main").write_text(SHA_B, encoding="utf-8")
    monkeypatch.setattr(hub_constants, "HF_HUB_CACHE", str(tmp_path / "hub"))
    monkeypatch.setattr(hub_constants, "HF_HUB_OFFLINE", True)  # never reach the network
    return snapshots


def _weights(snapshot: Path) -> torch.Tensor:
    return checkpoint_tensors(str(snapshot), [EMBED], torch.float32)[EMBED]


def test_fixture_snapshots_differ_and_main_is_b(hub) -> None:
    assert not torch.equal(_weights(hub[SHA_A]), _weights(hub[SHA_B]))
    assert load_tokenizer(REPO).chat_template == INSTRUCT_TEMPLATE  # unpinned = refs/main = B


def test_every_lookup_reads_the_pinned_snapshot(hub) -> None:
    assert load_tokenizer(REPO, SHA_A).chat_template == HYBRID_TEMPLATE
    assert _is_tied(REPO, SHA_A) is True and _is_tied(REPO, SHA_B) is False  # AutoConfig at the revision
    torch.testing.assert_close(checkpoint_tensors(REPO, [EMBED], torch.float32, revision=SHA_A)[EMBED],
                               _weights(hub[SHA_A]))


def test_load_model_uses_the_pinned_weights_and_tokenizer(hub, tmp_path: Path) -> None:
    cfg = tiny_llm_config(REPO, tmp_path, kind="llm-zeroshot", revision=SHA_A)
    model, tok = load_model(cfg, for_training=False)
    torch.testing.assert_close(model.get_input_embeddings().weight, _weights(hub[SHA_A]))
    assert tok.chat_template == HYBRID_TEMPLATE and model.config.tie_word_embeddings
    with pytest.raises(OSError):  # a commit that is not in the cache is never silently replaced by main
        load_model(replace(cfg, revision=SHA_ABSENT), for_training=False)


def test_embed_on_cpu_checkpoint_lookup_uses_the_revision(hub) -> None:
    """place_embedding_on_cpu re-reads offloaded weights from the checkpoint: it must be the pinned one."""
    from accelerate import cpu_offload
    from transformers import AutoModelForCausalLM

    model = AutoModelForCausalLM.from_pretrained(REPO, revision=SHA_A, dtype=torch.float32)
    cpu_offload(model.model.embed_tokens, execution_device="cpu")
    model.lm_head.weight = model.model.embed_tokens.weight
    place_embedding_on_cpu(model, REPO, torch.float32, torch.device("cpu"), revision=SHA_A)
    torch.testing.assert_close(model.get_input_embeddings().weight, _weights(hub[SHA_A]))


def test_resolved_revision(hub, tmp_path: Path, monkeypatch) -> None:
    assert resolved_revision(REPO, SHA_A) == SHA_A
    assert resolved_revision(str(hub[SHA_B]), TINY_REVISION) is None  # a local directory has no commit
    with pytest.raises(FileNotFoundError, match="cache"):
        resolved_revision(REPO, SHA_ABSENT)
    import transformers.utils.hub as hf_hub

    monkeypatch.setattr(hf_hub, "extract_commit_hash", lambda path, commit: SHA_B)
    with pytest.raises(RuntimeError, match="requested revision"):
        resolved_revision(REPO, SHA_A)


def test_runs_record_the_revision_and_save_the_tokenizer(hub, tmp_path: Path) -> None:
    train = synthetic_frame(8, ["en"], "tr")
    dev = {SELECTION_SLICE: synthetic_frame(6, ["en", "hi", "bn"], "dv")}

    zs_cfg = tiny_llm_config(REPO, tmp_path, kind="llm-zeroshot", revision=SHA_A)
    model, tok = load_model(zs_cfg, for_training=False)
    zs = eval_prompting(zs_cfg, model, tok, dev, 1, tmp_path / "runs" / "zs")

    q_cfg = tiny_llm_config(REPO, tmp_path, revision=SHA_A, eval_every=1, patience=10)
    q = train_qlora(q_cfg, train, dev, 1, tmp_path / "runs" / "q")

    for rec in (zs, q):
        run_dir = Path(rec["run_dir"])
        assert rec["config"]["revision"] == SHA_A and rec["resolved_revision"] == SHA_A
        assert json.loads((run_dir / "run.json").read_text(encoding="utf-8"))["resolved_revision"] == SHA_A
        assert (run_dir / TOKENIZER_DIR / "chat_template.jinja").read_text(encoding="utf-8") == HYBRID_TEMPLATE
        assert load_tokenizer(str(run_dir / TOKENIZER_DIR)).get_vocab() == tok.get_vocab()
    adapter_cfg = json.loads((tmp_path / "runs" / "q" / ADAPTER_DIR / "adapter_config.json").read_text(encoding="utf-8"))
    assert adapter_cfg["revision"] == SHA_A  # the adapter names the base commit it was trained on
    same_but_b = config_id(run_config(replace(zs_cfg, revision=SHA_B), 1, None, dev_fingerprint=zs["config"]["dev_fingerprint"]))
    assert zs["config_id"] == config_id(zs["config"]) != same_but_b  # the revision is part of the config_id

    # the saved adapter on the pinned base reproduces the best step's dev predictions
    model, tok = load_model(replace(q_cfg, kind="llm-zeroshot"), for_training=False,
                            adapter_dir=tmp_path / "runs" / "q" / ADAPTER_DIR)
    v = build_verbalizer(tok, q_cfg.answers, labels=q_cfg.labels, eot_token=q_cfg.eot_token)
    prompts = [render_prompt(tok, build_messages(t, q_cfg.claim)) for t in dev[SELECTION_SLICE]["text"]]
    saved = pd.read_csv(tmp_path / "runs" / "q" / "dev_predictions.csv")
    np.testing.assert_allclose(saved[["p_FAVOUR", "p_AGAINST", "p_NONE"]].to_numpy(),
                               probabilities(score_labels(model, tok, v, prompts, 4, q_cfg.max_len_infer)), atol=1e-4)

