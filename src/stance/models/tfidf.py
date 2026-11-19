"""TF-IDF (word 1-2 grams + char_wb 2-5 grams) + linear SVM baseline; hyperparameters from YAML."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np
import yaml
from sklearn.calibration import CalibratedClassifierCV
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.pipeline import FeatureUnion, Pipeline
from sklearn.svm import LinearSVC


@dataclass(frozen=True)
class TfidfConfig:
    word_ngram: tuple[int, int]
    word_min_df: int
    word_max_features: int | None
    word_token_pattern: str
    char_ngram: tuple[int, int]
    char_min_df: int
    char_max_features: int | None
    lowercase: bool
    sublinear_tf: bool
    C: float
    max_iter: int
    class_weight: str | None
    calibrate: bool
    calibration_cv: int

    def with_overrides(self, **changes: object) -> TfidfConfig:
        """A copy with some fields replaced (e.g. a smaller min_df for tiny test corpora)."""
        return replace(self, **changes)


def _section(raw: dict, key: str, path: Path) -> dict:
    if key not in raw or not isinstance(raw[key], dict):
        raise KeyError(f"tfidf config {path} is missing section '{key}'")
    return raw[key]


def _opt_int(value: object) -> int | None:
    return None if value is None else int(value)


def load_tfidf_config(path: Path) -> TfidfConfig:
    """Load configs/models/tfidf.yaml; raise KeyError naming the first missing section or key."""
    path = Path(path)
    raw = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    word, char = _section(raw, "word", path), _section(raw, "char", path)
    svm, cal = _section(raw, "svm", path), _section(raw, "calibration", path)
    try:
        return TfidfConfig(
            word_ngram=tuple(int(x) for x in word["ngram_range"]),
            word_min_df=int(word["min_df"]),
            word_max_features=_opt_int(word["max_features"]),
            word_token_pattern=str(word["token_pattern"]),
            char_ngram=tuple(int(x) for x in char["ngram_range"]),
            char_min_df=int(char["min_df"]),
            char_max_features=_opt_int(char["max_features"]),
            lowercase=bool(raw["lowercase"]),
            sublinear_tf=bool(raw["sublinear_tf"]),
            C=float(svm["C"]),
            max_iter=int(svm["max_iter"]),
            class_weight=svm["class_weight"],
            calibrate=bool(cal["enabled"]),
            calibration_cv=int(cal["cv"]),
        )
    except KeyError as exc:
        raise KeyError(f"tfidf config {path} is missing key {exc}") from None


def _features(cfg: TfidfConfig) -> FeatureUnion:
    common = {"lowercase": cfg.lowercase, "sublinear_tf": cfg.sublinear_tf}
    word = TfidfVectorizer(
        analyzer="word",
        ngram_range=cfg.word_ngram,
        min_df=cfg.word_min_df,
        max_features=cfg.word_max_features,
        token_pattern=cfg.word_token_pattern,
        **common,
    )
    char = TfidfVectorizer(
        analyzer="char_wb",
        ngram_range=cfg.char_ngram,
        min_df=cfg.char_min_df,
        max_features=cfg.char_max_features,
        **common,
    )
    return FeatureUnion([("word", word), ("char", char)])


def build_pipeline(cfg: TfidfConfig, seed: int, calibrate: bool | None = None) -> Pipeline:
    """features (word + char_wb TF-IDF) -> LinearSVC, optionally wrapped in CalibratedClassifierCV."""
    svm = LinearSVC(C=cfg.C, class_weight=cfg.class_weight, max_iter=cfg.max_iter, random_state=seed)
    use_cal = cfg.calibrate if calibrate is None else calibrate
    clf = CalibratedClassifierCV(estimator=svm, cv=cfg.calibration_cv) if use_cal else svm
    return Pipeline([("features", _features(cfg)), ("clf", clf)])


class TfidfSvm:
    """fit(texts, labels) / predict(texts) wrapper; predict_proba only when calibrated."""

    def __init__(self, cfg: TfidfConfig, seed: int, calibrate: bool | None = None) -> None:
        self.calibrated = cfg.calibrate if calibrate is None else calibrate
        self.pipeline = build_pipeline(cfg, seed, calibrate=self.calibrated)
        self._fitted = False

    def fit(self, texts: Sequence[str], labels: Sequence[str]) -> TfidfSvm:
        if len(texts) != len(labels):
            raise ValueError(f"texts and labels differ in length ({len(texts)} vs {len(labels)})")
        self.pipeline.fit(list(texts), list(labels))
        self._fitted = True
        return self

    def _check_fitted(self) -> None:
        if not self._fitted:
            raise RuntimeError("TfidfSvm: call fit() before predicting")

    @property
    def classes_(self) -> np.ndarray:
        self._check_fitted()
        return self.pipeline.named_steps["clf"].classes_

    def predict(self, texts: Sequence[str]) -> list[str]:
        self._check_fitted()
        return [str(p) for p in self.pipeline.predict(list(texts))]

    def predict_proba(self, texts: Sequence[str]) -> np.ndarray:
        """Class probabilities in `classes_` order; requires calibrate=True."""
        self._check_fitted()
        if not self.calibrated:
            raise RuntimeError("TfidfSvm: probabilities need calibrate=True (LinearSVC has no predict_proba)")
        return self.pipeline.predict_proba(list(texts))
