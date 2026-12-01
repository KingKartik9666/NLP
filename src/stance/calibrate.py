"""Post-hoc calibration of a run's class probabilities: temperature scaling and per-class bias.

Inputs are class probabilities p (n, K) in `labels` order (the p_<label> columns of a run's
dev_*_predictions.csv), so encoder and LLM runs calibrate identically. Logits are taken as
z = log(max(p, prob_floor)); softmax(z) gives back p (up to the floor). Methods:

  temperature        q = softmax(z / T), T > 0 minimising the mean NLL (convex in 1/T, golden-section
                     search). argmax(z / T) = argmax(z), so decisions and Macro-F1 do NOT change;
                     NLL / ECE / Brier do.
  bias               pred = argmax(z + b): b is a per-class additive log-prior correction chosen by
                     coordinate search on a grid to maximise Macro-F1; the reference class keeps b = 0
                     (only differences between class biases matter).
  temperature+bias   T first (by NLL), then b on z / T. Fitting T first puts every run's logits on a
                     comparable scale, so one bias grid suits encoders and the very peaky LLM scores.

Honest estimates: `crossfit` fits on K-1 folds and predicts the held-out fold. Folds are stratified
by label x lang and (by default) grouped by base id, so the en/hi/bn copies of one dev item always
share a fold. Settings live in configs/calibration.yaml; nothing here reads data files.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from sklearn.model_selection import StratifiedGroupKFold, StratifiedKFold

METHODS = ("temperature", "bias", "temperature+bias")
_GOLDEN = (math.sqrt(5.0) - 1.0) / 2.0
_TIE = 1e-12


# ------------------------------------------------------------------------------- settings

@dataclass(frozen=True)
class CalibrationSettings:
    """Everything that defines a calibration fit (configs/calibration.yaml)."""

    methods: tuple[str, ...]
    prob_floor: float
    t_min: float
    t_max: float
    t_tol: float
    bias_grid: tuple[float, ...]
    bias_rounds: int
    bias_reference: str
    n_folds: int
    seed: int
    group_by_base_id: bool
    ece_bins: int
    out_dir: str = "runs/calibrated"
    slices: Mapping[str, str] = field(default_factory=dict)  # slice name -> gold labelled file

    def fit_params(self) -> dict:
        """The settings that change a fitted calibrator or its estimate (not where outputs go)."""
        body = asdict(self)
        for key in ("methods", "out_dir", "slices"):
            body.pop(key)
        body["bias_grid"] = [self.bias_grid[0], self.bias_grid[-1], len(self.bias_grid)]
        # 'seed' is reserved for the parent run's seed in a runlog config; keep the fold seed apart
        body["crossfit_seed"] = body.pop("seed")
        return body


def make_grid(lo: float, hi: float, step: float) -> tuple[float, ...]:
    """lo..hi inclusive in `step`s (rounded to 10 decimals); must contain 0 (= no correction)."""
    if step <= 0 or lo > 0 or hi < 0:
        raise ValueError(f"bias grid needs step > 0 and grid_min <= 0 <= grid_max, got {lo}, {hi}, {step}")
    n = int(round((hi - lo) / step))
    grid = tuple(sorted({round(lo + i * step, 10) for i in range(n + 1)} | {0.0}))
    return grid


def load_settings(path: Path, labels: Sequence[str]) -> CalibrationSettings:
    """Parse configs/calibration.yaml; ValueError/KeyError on anything that would silently mislead."""
    raw = yaml.safe_load(Path(path).read_text(encoding="utf-8")) or {}
    temp, bias, cv = raw["temperature"], raw["bias"], raw["crossfit"]
    methods = tuple(str(m) for m in raw["methods"])
    unknown = [m for m in methods if m not in METHODS]
    if not methods or unknown or len(set(methods)) != len(methods):
        raise ValueError(f"methods must be distinct values from {METHODS}, got {methods}")
    reference = str(bias["reference"]).strip().upper()
    if reference not in labels:
        raise ValueError(f"bias.reference {reference!r} is not one of {list(labels)}")
    settings = CalibrationSettings(
        methods=methods,
        prob_floor=float(raw["prob_floor"]),
        t_min=float(temp["min"]), t_max=float(temp["max"]), t_tol=float(temp["tol"]),
        bias_grid=make_grid(float(bias["grid_min"]), float(bias["grid_max"]), float(bias["grid_step"])),
        bias_rounds=int(bias["rounds"]),
        bias_reference=reference,
        n_folds=int(cv["n_folds"]), seed=int(cv["seed"]), group_by_base_id=bool(cv["group_by_base_id"]),
        ece_bins=int(raw["ece_bins"]),
        out_dir=str(raw.get("out_dir", "runs/calibrated")),
        slices={str(k): str(v) for k, v in (raw.get("slices") or {}).items()},
    )
    if not 0 < settings.prob_floor < 1e-3:
        raise ValueError(f"prob_floor must be in (0, 1e-3), got {settings.prob_floor}")
    if not 0 < settings.t_min < 1 < settings.t_max or settings.t_tol <= 0:
        raise ValueError("temperature needs 0 < min < 1 < max and tol > 0")
    if settings.bias_rounds < 1 or settings.n_folds < 2 or settings.ece_bins < 1:
        raise ValueError("bias.rounds >= 1, crossfit.n_folds >= 2 and ece_bins >= 1 are required")
    return settings


# ------------------------------------------------------------------------------- maths

def log_probs(probs: np.ndarray, floor: float) -> np.ndarray:
    """log(max(p, floor)) as float64; ValueError on a non-2D, negative or non-finite input."""
    p = np.asarray(probs, dtype=np.float64)
    if p.ndim != 2 or p.shape[1] < 2 or p.shape[0] == 0:
        raise ValueError(f"probabilities must be (n>0, K>=2), got shape {p.shape}")
    if not np.isfinite(p).all() or (p < 0).any():
        raise ValueError("probabilities must be finite and non-negative")
    return np.log(np.clip(p, floor, None))


def softmax(z: np.ndarray) -> np.ndarray:
    z = z - z.max(axis=1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=1, keepdims=True)


def _mean_nll(z: np.ndarray, y: np.ndarray, beta: float) -> float:
    s = beta * z
    m = s.max(axis=1)
    lse = m + np.log(np.exp(s - m[:, None]).sum(axis=1))
    return float(np.mean(lse - s[np.arange(len(y)), y]))


def fit_temperature(z: np.ndarray, y: np.ndarray, *, t_min: float, t_max: float, tol: float) -> float:
    """T in [t_min, t_max] minimising mean NLL of softmax(z / T).

    The NLL is convex in beta = 1/T, so a golden-section search over beta finds the global minimum;
    the interval ends are checked too (the optimum can sit on a bound, e.g. separable data).
    """
    lo, hi = 1.0 / t_max, 1.0 / t_min
    a, b = lo, hi
    c, d = b - _GOLDEN * (b - a), a + _GOLDEN * (b - a)
    fc, fd = _mean_nll(z, y, c), _mean_nll(z, y, d)
    while b - a > tol:
        if fc <= fd:
            b, d, fd = d, c, fc
            c = b - _GOLDEN * (b - a)
            fc = _mean_nll(z, y, c)
        else:
            a, c, fc = c, d, fd
            d = a + _GOLDEN * (b - a)
            fd = _mean_nll(z, y, d)
    interior = (fc, c) if fc <= fd else (fd, d)
    beta = min([interior, (_mean_nll(z, y, lo), lo), (_mean_nll(z, y, hi), hi)])[1]
    return float(1.0 / beta)


def macro_f1_idx(y: np.ndarray, pred: np.ndarray, k: int) -> float:
    """Macro-F1 over all k classes from integer labels (absent classes score 0, as in sklearn)."""
    cm = np.bincount(np.asarray(y) * k + np.asarray(pred), minlength=k * k).reshape(k, k)
    tp = np.diag(cm).astype(float)
    denom = 2 * tp + (cm.sum(axis=0) - tp) + (cm.sum(axis=1) - tp)
    f1 = np.divide(2 * tp, denom, out=np.zeros(k), where=denom > 0)
    return float(f1.mean())


def fit_bias(z: np.ndarray, y: np.ndarray, *, grid: Sequence[float], rounds: int, reference: int) -> np.ndarray:
    """Per-class additive bias b maximising Macro-F1 of argmax(z + b); b[reference] = 0.

    Coordinate search: each round sweeps every free class over the whole grid with the others
    fixed. Ties keep the value closest to 0 (least correction). Stops early when a round moves
    nothing. Training-set Macro-F1 never decreases from round to round.
    """
    k = z.shape[1]
    grid_arr = np.asarray(grid, dtype=float)
    b = np.zeros(k)
    for _ in range(rounds):
        moved = False
        for cls in (c for c in range(k) if c != reference):
            scores = np.empty(len(grid_arr))
            for j, g in enumerate(grid_arr):
                trial = b.copy()
                trial[cls] = g
                scores[j] = macro_f1_idx(y, (z + trial).argmax(axis=1), k)
            tied = np.flatnonzero(scores >= scores.max() - _TIE)
            best = float(grid_arr[tied[np.argmin(np.abs(grid_arr[tied]))]])
            if best != b[cls]:
                b[cls], moved = best, True
        if not moved:
            break
    return b


# ------------------------------------------------------------------------------- calibrator

@dataclass(frozen=True)
class Calibrator:
    """A fitted calibration map: q = softmax(log(max(p, floor)) / T + b)."""

    method: str
    labels: tuple[str, ...]
    temperature: float = 1.0
    bias: tuple[float, ...] = ()
    prob_floor: float = 1e-12

    def __post_init__(self) -> None:
        if self.method not in METHODS:
            raise ValueError(f"unknown method {self.method!r}")
        if not self.bias:
            object.__setattr__(self, "bias", tuple(0.0 for _ in self.labels))
        if len(self.bias) != len(self.labels) or self.temperature <= 0:
            raise ValueError("bias must have one value per label and temperature must be > 0")

    def logits(self, probs: np.ndarray) -> np.ndarray:
        return log_probs(probs, self.prob_floor) / self.temperature + np.asarray(self.bias)

    def transform(self, probs: np.ndarray) -> np.ndarray:
        """Calibrated probabilities (rows sum to 1), columns in `labels` order."""
        return softmax(self.logits(probs))

    def predict_idx(self, probs: np.ndarray) -> np.ndarray:
        return self.logits(probs).argmax(axis=1)

    def predict(self, probs: np.ndarray) -> list[str]:
        return [self.labels[i] for i in self.predict_idx(probs)]

    def to_dict(self) -> dict:
        return {"method": self.method, "labels": list(self.labels), "temperature": self.temperature,
                "bias": dict(zip(self.labels, self.bias)), "prob_floor": self.prob_floor}

    @classmethod
    def from_dict(cls, d: Mapping) -> Calibrator:
        labels = tuple(d["labels"])
        return cls(method=d["method"], labels=labels, temperature=float(d["temperature"]),
                   bias=tuple(float(d["bias"][lab]) for lab in labels), prob_floor=float(d["prob_floor"]))


def fit(method: str, probs: np.ndarray, y: np.ndarray, labels: Sequence[str],
        settings: CalibrationSettings) -> Calibrator:
    """Fit one calibrator on (probs, integer labels y)."""
    labels = tuple(labels)
    if method not in METHODS:
        raise ValueError(f"unknown method {method!r}")
    z = log_probs(probs, settings.prob_floor)
    y = np.asarray(y, dtype=int)
    temperature = 1.0
    if method in ("temperature", "temperature+bias"):
        temperature = fit_temperature(z, y, t_min=settings.t_min, t_max=settings.t_max, tol=settings.t_tol)
    bias = np.zeros(len(labels))
    if method in ("bias", "temperature+bias"):
        bias = fit_bias(z / temperature, y, grid=settings.bias_grid, rounds=settings.bias_rounds,
                        reference=labels.index(settings.bias_reference))
    return Calibrator(method, labels, temperature, tuple(float(v) for v in bias), settings.prob_floor)


# ------------------------------------------------------------------------------- scores

def calibration_scores(probs: np.ndarray, y: np.ndarray, *, floor: float, n_bins: int) -> dict[str, float]:
    """Mean NLL, top-label ECE (equal-width bins) and multi-class Brier score of probabilities."""
    p = np.asarray(probs, dtype=np.float64)
    y = np.asarray(y, dtype=int)
    n, k = p.shape
    nll = float(-np.mean(np.log(np.clip(p[np.arange(n), y], floor, None))))
    brier = float(np.mean(((p - np.eye(k)[y]) ** 2).sum(axis=1)))
    conf, correct = p.max(axis=1), (p.argmax(axis=1) == y).astype(float)
    bins = np.minimum((conf * n_bins).astype(int), n_bins - 1)
    ece = 0.0
    for b in range(n_bins):
        mask = bins == b
        if mask.any():
            ece += mask.mean() * abs(correct[mask].mean() - conf[mask].mean())
    return {"nll": nll, "ece": float(ece), "brier": brier}


# ------------------------------------------------------------------------------- cross-fitting

def base_ids(ids: Sequence[str]) -> list[str]:
    """'<id>#hi' -> '<id>': translated copies share their English item's base id."""
    return [str(i).split("#", 1)[0] for i in ids]


def fold_assignment(labels: Sequence[str], langs: Sequence[str], ids: Sequence[str], *,
                    n_folds: int, seed: int, group_by_base_id: bool) -> np.ndarray:
    """Fold index per row: stratified by label x lang, grouped by base id when asked; seeded."""
    strata = [f"{lab}|{lang}" for lab, lang in zip(labels, langs)]
    x = np.zeros(len(strata))
    if group_by_base_id:
        splits = StratifiedGroupKFold(n_splits=n_folds, shuffle=True, random_state=seed).split(
            x, strata, base_ids(ids))
    else:
        splits = StratifiedKFold(n_splits=n_folds, shuffle=True, random_state=seed).split(x, strata)
    fold = np.full(len(strata), -1, dtype=int)
    for f, (_, held) in enumerate(splits):
        fold[held] = f
    if (fold < 0).any():
        raise RuntimeError("fold assignment left rows unassigned")
    return fold


@dataclass
class CrossFit:
    probs: np.ndarray  # out-of-fold calibrated probabilities (n, K)
    pred_idx: np.ndarray  # out-of-fold decisions
    fold: np.ndarray  # fold index per row
    calibrators: list[Calibrator]  # one per fold, fitted on the other folds


def crossfit(method: str, probs: np.ndarray, y: np.ndarray, langs: Sequence[str], ids: Sequence[str],
             labels: Sequence[str], settings: CalibrationSettings) -> CrossFit:
    """K-fold cross-fitted calibration: every row is calibrated by a map that never saw it."""
    probs = np.asarray(probs, dtype=np.float64)
    y = np.asarray(y, dtype=int)
    label_names = [labels[i] for i in y]
    fold = fold_assignment(label_names, langs, ids, n_folds=settings.n_folds, seed=settings.seed,
                           group_by_base_id=settings.group_by_base_id)
    out = np.zeros_like(probs)
    pred = np.zeros(len(y), dtype=int)
    cals = []
    for f in range(settings.n_folds):
        held = fold == f
        cal = fit(method, probs[~held], y[~held], labels, settings)
        out[held] = cal.transform(probs[held])
        pred[held] = cal.predict_idx(probs[held])
        cals.append(cal)
    return CrossFit(out, pred, fold, cals)


def read_predictions(path: Path, labels: Sequence[str]) -> pd.DataFrame:
    """id, lang, label, p_<label>... from a run's dev_*_predictions.csv (extra columns ignored).

    Raises ValueError naming the missing columns (e.g. an old run without class probabilities).
    """
    df = pd.read_csv(path, encoding="utf-8", dtype={"id": str, "lang": str, "label": str}, keep_default_na=False)
    cols = ["id", "lang", "label"] + [f"p_{lab}" for lab in labels]
    missing = [c for c in cols if c not in df.columns]
    if missing:
        raise ValueError(f"{path}: missing columns {missing} (re-score the run to get class probabilities)")
    if df["id"].duplicated().any():
        raise ValueError(f"{path}: duplicate ids")
    return df[cols].reset_index(drop=True)
