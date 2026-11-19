"""TF-IDF + linear SVM baseline. All data here is SYNTHETIC (tiny hand-made frames), never reported."""

from __future__ import annotations

import re
from pathlib import Path

import numpy as np
import pytest

from stance.models.tfidf import TfidfConfig, TfidfSvm, build_pipeline, load_tfidf_config

ROOT = Path(__file__).resolve().parents[1]
LABELS = ("FAVOUR", "AGAINST", "NONE")


@pytest.fixture
def tfidf_cfg() -> TfidfConfig:
    """The project's tfidf.yaml, with char min_df relaxed to 1 for the tiny SYNTHETIC corpus."""
    cfg = load_tfidf_config(ROOT / "configs" / "models" / "tfidf.yaml")
    return cfg.with_overrides(char_min_df=1)


def _synthetic(n_per_class: int = 8) -> tuple[list[str], list[str]]:
    """SYNTHETIC separable corpus: each class has its own vocabulary."""
    vocab = {
        "FAVOUR": "warming is a serious crisis we must act now",
        "AGAINST": "warming is a hoax scam lie exaggerated nonsense",
        "NONE": "the weather report said rain tomorrow afternoon",
    }
    rng = np.random.default_rng(0)
    texts, labels = [], []
    for lab, words in vocab.items():
        toks = words.split()
        for _ in range(n_per_class):
            texts.append(" ".join(rng.choice(toks, size=6)))
            labels.append(lab)
    return texts, labels


def test_load_config_reads_yaml_into_typed_fields(tfidf_cfg: TfidfConfig) -> None:
    assert tfidf_cfg.word_ngram == (1, 2)
    assert tfidf_cfg.char_ngram == (2, 5)
    assert tfidf_cfg.class_weight == "balanced"
    assert tfidf_cfg.calibration_cv == 3
    assert isinstance(tfidf_cfg.C, float)


def test_load_config_names_missing_key(tmp_path: Path) -> None:
    bad = tmp_path / "bad.yaml"
    bad.write_text("word: {ngram_range: [1, 2]}\n", encoding="utf-8")
    with pytest.raises(KeyError, match="char"):
        load_tfidf_config(bad)


def test_word_token_pattern_keeps_indic_words_whole(tfidf_cfg: TfidfConfig) -> None:
    """sklearn's default pattern would cut these words at the vowel signs."""
    pat = re.compile(tfidf_cfg.word_token_pattern)
    hi = "जलवायु परिवर्तन गंभीर है।"
    bn = "জলবায়ু পরিবর্তন গুরুতর।"
    assert pat.findall(hi) == ["जलवायु", "परिवर्तन", "गंभीर", "है"]
    assert pat.findall(bn) == ["জলবায়ু", "পরিবর্তন", "গুরুতর"]
    assert pat.findall("Climate change, really!") == ["Climate", "change", "really"]


def test_pipeline_uses_word_and_char_views_and_balanced_svm(tfidf_cfg: TfidfConfig) -> None:
    pipe = build_pipeline(tfidf_cfg, seed=7)
    union = pipe.named_steps["features"]
    names = [name for name, _ in union.transformer_list]
    assert names == ["word", "char"]
    assert union.transformer_list[1][1].analyzer == "char_wb"
    svm = pipe.named_steps["clf"]
    assert svm.class_weight == "balanced"
    assert svm.random_state == 7


def test_fit_predict_learns_synthetic_vocabulary(tfidf_cfg: TfidfConfig) -> None:
    texts, labels = _synthetic()
    model = TfidfSvm(tfidf_cfg, seed=1).fit(texts, labels)
    pred = model.predict(["a hoax scam lie", "serious crisis act now", "rain tomorrow afternoon"])
    assert pred == ["AGAINST", "FAVOUR", "NONE"]
    assert all(isinstance(p, str) for p in pred)
    assert set(model.classes_) == set(LABELS)


def test_same_seed_same_predictions(tfidf_cfg: TfidfConfig) -> None:
    texts, labels = _synthetic()
    a = TfidfSvm(tfidf_cfg, seed=3).fit(texts, labels).predict(texts)
    b = TfidfSvm(tfidf_cfg, seed=3).fit(texts, labels).predict(texts)
    assert a == b


def test_predict_before_fit_raises(tfidf_cfg: TfidfConfig) -> None:
    with pytest.raises(RuntimeError, match="fit"):
        TfidfSvm(tfidf_cfg, seed=0).predict(["x"])


def test_fit_rejects_length_mismatch(tfidf_cfg: TfidfConfig) -> None:
    with pytest.raises(ValueError, match="length"):
        TfidfSvm(tfidf_cfg, seed=0).fit(["a", "b"], ["FAVOUR"])


def test_uncalibrated_model_has_no_probabilities(tfidf_cfg: TfidfConfig) -> None:
    texts, labels = _synthetic()
    model = TfidfSvm(tfidf_cfg, seed=0).fit(texts, labels)
    with pytest.raises(RuntimeError, match="calibrat"):
        model.predict_proba(texts)


def test_calibrated_probabilities_are_valid(tfidf_cfg: TfidfConfig) -> None:
    texts, labels = _synthetic(n_per_class=9)  # 3 per class per fold at cv=3
    model = TfidfSvm(tfidf_cfg, seed=0, calibrate=True).fit(texts, labels)
    proba = model.predict_proba(texts[:5])
    assert proba.shape == (5, 3)
    np.testing.assert_allclose(proba.sum(axis=1), 1.0, atol=1e-6)
    assert list(model.classes_) == sorted(LABELS)
    clf = model.pipeline.named_steps["clf"]
    assert clf.cv == 3
    assert clf.estimator.class_weight == "balanced"


def test_calibration_flag_defaults_to_config(tfidf_cfg: TfidfConfig) -> None:
    on = tfidf_cfg.with_overrides(calibrate=True)
    assert TfidfSvm(on, seed=0).calibrated is True
    assert TfidfSvm(tfidf_cfg, seed=0).calibrated is tfidf_cfg.calibrate
