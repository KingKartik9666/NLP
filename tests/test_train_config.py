"""TrainConfig loading and the six encoder configs (no model is loaded)."""

from __future__ import annotations

from pathlib import Path

import pytest

from stance.config import load_train_config

MODELS_DIR = Path(__file__).resolve().parents[1] / "configs" / "models"
EXPECTED = {
    "muril": "google/muril-base-cased",
    "xlmr": "FacebookAI/xlm-roberta-base",
    "mbert": "google-bert/bert-base-multilingual-cased",
}
VARIANTS = {"en_only": ("en",), "en_hi_bn": ("en", "hi", "bn")}


@pytest.mark.parametrize("family", sorted(EXPECTED))
@pytest.mark.parametrize("variant", sorted(VARIANTS))
def test_encoder_configs_load(family: str, variant: str, cfg) -> None:
    tc = load_train_config(MODELS_DIR / f"{family}_{variant}.yaml", cfg)
    assert tc.name == f"{family}_{variant}"
    assert tc.model_name == EXPECTED[family]
    assert tc.train_langs == VARIANTS[variant]
    assert tc.labels == cfg.labels
    assert tc.max_len_train == 128 and tc.max_len_infer == 512
    assert tc.batch_size * tc.grad_accum == 16
    assert len(tc.seeds) >= 3
    assert tc.class_weighted and tc.patience == 2 and tc.epochs == 5


def test_variants_differ_only_in_train_langs(cfg) -> None:
    for family in EXPECTED:
        a = load_train_config(MODELS_DIR / f"{family}_en_only.yaml", cfg).__dict__
        b = load_train_config(MODELS_DIR / f"{family}_en_hi_bn.yaml", cfg).__dict__
        assert {k for k in a if a[k] != b[k]} == {"name", "train_langs"}


def _write(tmp_path: Path, body: str) -> Path:
    base = MODELS_DIR.joinpath("muril_en_only.yaml").read_text(encoding="utf-8")
    p = tmp_path / "x.yaml"
    p.write_text(base + body, encoding="utf-8")
    return p


def test_unknown_key_raises(tmp_path: Path, cfg) -> None:
    with pytest.raises(KeyError, match="learning_rate"):
        load_train_config(_write(tmp_path, "learning_rate: 1.0\n"), cfg)


def test_missing_key_raises(tmp_path: Path, cfg) -> None:
    p = tmp_path / "y.yaml"
    p.write_text("model_name: m\ntrain_langs: [en]\n", encoding="utf-8")
    with pytest.raises(KeyError, match="batch_size"):
        load_train_config(p, cfg)


@pytest.mark.parametrize("body, match", [
    ("train_langs: [en, ta]\n", "train_langs"),
    ("train_langs: [hi]\n", "en"),
    ("warmup_ratio: 1.5\n", "warmup_ratio"),
    ("batch_size: 0\n", "batch_size"),
    ("seeds: []\n", "seeds"),
    ("device: tpu\n", "device"),
])
def test_bad_values_raise(tmp_path: Path, cfg, body: str, match: str) -> None:
    with pytest.raises(ValueError, match=match):
        load_train_config(_write(tmp_path, body), cfg)


def test_submission_header_default_and_override(tmp_path: Path, cfg) -> None:
    from stance.config import load_config

    assert cfg.submission_header == ("ID", "Label")
    p = tmp_path / "c.yaml"
    p.write_text("labels: [FAVOUR, AGAINST, NONE]\nlabel_aliases: {}\ncolumns: {text: text}\nmax_len: 8\n"
                 "seed: 0\nsubmission_header: 'Id, Predicted Label'\n", encoding="utf-8")
    assert load_config(p).submission_header == ("Id", "Predicted Label")
    p.write_text("labels: [FAVOUR]\nlabel_aliases: {}\ncolumns: {}\nmax_len: 8\nseed: 0\n", encoding="utf-8")
    assert load_config(p).submission_header == ("ID", "Label")
