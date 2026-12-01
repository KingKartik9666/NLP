"""Bootstrap uncertainty for dev Macro-F1: single-run intervals and paired run-vs-run differences.

The resampling unit is the dev BASE ID. '<id>#hi' and '<id>#bn' are IndicTrans2 copies of the English
item '<id>' (stance.calibrate.base_ids), so the three rows of one item are drawn together; resampling
rows would count translations as independent evidence and make intervals too narrow.

Macro-F1 is computed from per-class counts exactly as stance.metrics.evaluate computes it: the mean
over EVERY label of 2*tp / (n_pred + n_true), 0 when a class is neither predicted nor present
(sklearn zero_division=0). A resample is a vector of draw counts per base id, so each resample's
counts are one matrix product (fast for 10,000 resamples).

What the interval covers: sampling noise of the 185 dev items only. It does not cover seed variance,
the dev having been used for selection (early stopping, kept seeds), or the shift from translated
news/tweets to native YouTube comments.

Settings (n_boot, seed, CI level, acceptance thresholds) come from configs/stats.yaml.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import yaml

from stance.calibrate import base_ids

ALL = "all"  # name of the slice that pools every language


# ------------------------------------------------------------------------------- settings

@dataclass(frozen=True)
class BootstrapSettings:
    n_boot: int
    seed: int
    ci_level: float
    group_by_base_id: bool = True
    # (slice name, langs): Macro-F1 over the rows of these languages pooled, e.g. ("hi+bn", ("hi", "bn"))
    pooled: tuple[tuple[str, tuple[str, ...]], ...] = ()

    def __post_init__(self) -> None:
        if self.n_boot < 2:
            raise ValueError(f"n_boot must be >= 2, got {self.n_boot}")
        if not 0.0 < self.ci_level < 1.0:
            raise ValueError(f"ci_level must be in (0, 1), got {self.ci_level}")
        names = [name for name, _ in self.pooled]
        for name, langs in self.pooled:
            if name == ALL or name in langs or len(set(langs)) != len(langs) or len(langs) < 2:
                raise ValueError(f"pooled slice {name!r}: needs >= 2 distinct languages and a name that is "
                                 f"neither {ALL!r} nor one of them, got {list(langs)}")
        if len(set(names)) != len(names):
            raise ValueError(f"pooled slice names must be unique, got {names}")


@dataclass(frozen=True)
class AcceptanceRule:
    """Single-seed acceptance (CLAUDE.md loop rule 5): gain thresholds and warning-only guards."""

    min_gain_seed_noise: float
    min_gain_abs: float
    warn_class_recall_drop: float
    warn_language_drop: float


@dataclass(frozen=True)
class StatsSettings:
    bootstrap: BootstrapSettings
    acceptance: AcceptanceRule
    run_predictions: str  # predictions file inside runs/<run_id>/
    calibrated_predictions: str  # predictions file inside runs/calibrated/<id>/
    record_tolerance: float  # allowed |recomputed - logged| dev Macro-F1


def load_stats_settings(path: Path) -> StatsSettings:
    """Parse configs/stats.yaml; KeyError names a missing key, ValueError a bad value."""
    raw = yaml.safe_load(Path(path).read_text(encoding="utf-8")) or {}
    boot, acc, pred = raw["bootstrap"], raw["acceptance"], raw["predictions"]
    pooled = tuple((str(name), tuple(str(g) for g in langs))
                   for name, langs in (boot.get("pooled_slices") or {}).items())
    settings = StatsSettings(
        bootstrap=BootstrapSettings(
            n_boot=int(boot["n_boot"]), seed=int(boot["seed"]), ci_level=float(boot["ci_level"]),
            group_by_base_id=bool(boot["group_by_base_id"]), pooled=pooled,
        ),
        acceptance=AcceptanceRule(
            min_gain_seed_noise=float(acc["min_gain_seed_noise"]), min_gain_abs=float(acc["min_gain_abs"]),
            warn_class_recall_drop=float(acc["warn_class_recall_drop"]),
            warn_language_drop=float(acc["warn_language_drop"]),
        ),
        run_predictions=str(pred["run"]),
        calibrated_predictions=str(pred["calibrated"]),
        record_tolerance=float(pred["record_tolerance"]),
    )
    if settings.record_tolerance < 0:
        raise ValueError("predictions.record_tolerance must be >= 0")
    return settings


# ------------------------------------------------------------------------------- counting

def label_index(values: Sequence[str], labels: Sequence[str]) -> np.ndarray:
    """Labels -> integer codes in `labels` order; ValueError on any value outside `labels`."""
    pos = {lab: i for i, lab in enumerate(labels)}
    unknown = sorted({str(v) for v in values if v not in pos})
    if unknown:
        raise ValueError(f"labels {unknown} not in {list(labels)}")
    return np.array([pos[v] for v in values], dtype=int)


def group_codes(ids: Sequence[str], group_by_base_id: bool) -> tuple[np.ndarray, int]:
    """(code per row, number of groups); rows with the same base id (or id) share a code."""
    keys = base_ids(ids) if group_by_base_id else [str(i) for i in ids]
    codes: dict[str, int] = {}
    out = np.array([codes.setdefault(k, len(codes)) for k in keys], dtype=int)
    return out, len(codes)


def count_table(y_true: np.ndarray, y_pred: np.ndarray, groups: np.ndarray, n_groups: int, k: int) -> np.ndarray:
    """(n_groups, 3k) counts per group: [tp per class | predicted per class | true per class]."""
    table = np.zeros((n_groups, 3 * k), dtype=float)
    hit = y_true == y_pred
    np.add.at(table, (groups[hit], y_true[hit]), 1.0)
    np.add.at(table, (groups, k + y_pred), 1.0)
    np.add.at(table, (groups, 2 * k + y_true), 1.0)
    return table


def macro_f1_from_counts(totals: np.ndarray, k: int) -> np.ndarray:
    """Macro-F1 from [..., 3k] totals: mean over classes of 2tp / (n_pred + n_true), 0 if both are 0."""
    tp, n_pred, n_true = totals[..., :k], totals[..., k:2 * k], totals[..., 2 * k:]
    denom = n_pred + n_true
    f1 = np.divide(2.0 * tp, denom, out=np.zeros_like(tp, dtype=float), where=denom > 0)
    return f1.mean(axis=-1)


def resample_counts(n_groups: int, settings: BootstrapSettings) -> np.ndarray:
    """(n_boot, n_groups): how often each group is drawn per resample (n_groups draws with replacement)."""
    if n_groups < 1:
        raise ValueError("need at least one group to resample")
    rng = np.random.default_rng(settings.seed)
    draws = rng.integers(0, n_groups, size=(settings.n_boot, n_groups))
    flat = (draws + np.arange(settings.n_boot)[:, None] * n_groups).ravel()
    return np.bincount(flat, minlength=settings.n_boot * n_groups).reshape(settings.n_boot, n_groups)


# ------------------------------------------------------------------------------- results

@dataclass(frozen=True)
class Interval:
    """Observed statistic plus its bootstrap distribution summary (percentile CI)."""

    observed: float
    boot_mean: float
    boot_sd: float
    ci_low: float
    ci_high: float


@dataclass(frozen=True)
class RunBootstrap:
    """Single-run Macro-F1 interval, overall and per language."""

    n_rows: int
    n_groups: int
    n_boot: int
    seed: int
    ci_level: float
    unit: str
    slices: dict[str, Interval]  # 'all' + one entry per language + pooled slices (settings.pooled)


@dataclass(frozen=True)
class PairedDiff:
    a: float  # observed Macro-F1 of run A
    b: float  # observed Macro-F1 of run B
    diff: Interval  # A - B
    p_le_0: float  # share of resamples with A - B <= 0


@dataclass(frozen=True)
class PairedBootstrap:
    """Paired bootstrap of Macro-F1(A) - Macro-F1(B) on the same rows, same resamples for both runs."""

    n_rows: int
    n_groups: int
    n_boot: int
    seed: int
    ci_level: float
    unit: str
    slices: dict[str, PairedDiff]  # 'all' + one entry per language + pooled slices (settings.pooled)


def _interval(observed: float, samples: np.ndarray, ci_level: float) -> Interval:
    tail = (1.0 - ci_level) / 2.0
    low, high = np.quantile(samples, [tail, 1.0 - tail])
    return Interval(float(observed), float(samples.mean()), float(samples.std(ddof=1)), float(low), float(high))


def _slice_masks(n: int, langs: Sequence[str] | None,
                 pooled: Sequence[tuple[str, tuple[str, ...]]] = ()) -> dict[str, np.ndarray]:
    """'all', one mask per language, and each pooled slice whose languages are ALL present."""
    masks = {ALL: np.ones(n, dtype=bool)}
    if langs is not None:
        arr = np.asarray([str(g) for g in langs], dtype=object)
        for lang in sorted(set(arr)):
            masks[lang] = arr == lang
        present = set(arr)
        for name, group in pooled:
            if set(group) <= present:
                masks[name] = np.isin(arr, list(group))
    return masks


def _check_inputs(y_true: Sequence[str], preds: Sequence[Sequence[str]], ids: Sequence[str],
                  langs: Sequence[str] | None) -> None:
    n = len(y_true)
    if n == 0:
        raise ValueError("need at least one row")
    lengths = {len(p) for p in preds} | {len(ids)} | ({len(langs)} if langs is not None else set())
    if lengths != {n}:
        raise ValueError(f"y_true has {n} rows but preds/ids/langs have lengths {sorted(lengths)}")
    if len(set(map(str, ids))) != n:
        raise ValueError("ids must be unique (one prediction per row)")


def _boot_samples(y_true: np.ndarray, y_pred: np.ndarray, groups: np.ndarray, n_groups: int, k: int,
                  weights: np.ndarray, mask: np.ndarray) -> tuple[float, np.ndarray]:
    table = count_table(y_true[mask], y_pred[mask], groups[mask], n_groups, k)
    observed = float(macro_f1_from_counts(table.sum(axis=0), k))
    return observed, macro_f1_from_counts(weights @ table, k)


def bootstrap_macro_f1(y_true: Sequence[str], y_pred: Sequence[str], ids: Sequence[str], labels: Sequence[str],
                       settings: BootstrapSettings, langs: Sequence[str] | None = None) -> RunBootstrap:
    """Percentile bootstrap interval of one run's Macro-F1 (overall and per language)."""
    _check_inputs(y_true, [y_pred], ids, langs)
    k = len(labels)
    yt, yp = label_index(y_true, labels), label_index(y_pred, labels)
    groups, n_groups = group_codes(ids, settings.group_by_base_id)
    weights = resample_counts(n_groups, settings)
    slices = {}
    for name, mask in _slice_masks(len(yt), langs, settings.pooled).items():
        observed, samples = _boot_samples(yt, yp, groups, n_groups, k, weights, mask)
        slices[name] = _interval(observed, samples, settings.ci_level)
    return RunBootstrap(len(yt), n_groups, settings.n_boot, settings.seed, settings.ci_level,
                        "base id" if settings.group_by_base_id else "row", slices)


def paired_bootstrap(y_true: Sequence[str], pred_a: Sequence[str], pred_b: Sequence[str], ids: Sequence[str],
                     labels: Sequence[str], settings: BootstrapSettings,
                     langs: Sequence[str] | None = None) -> PairedBootstrap:
    """Paired bootstrap of Macro-F1(A) - Macro-F1(B): both runs are scored on every resample.

    Returns the observed difference, the bootstrap mean and sd of the difference, its percentile
    CI at settings.ci_level and P(diff <= 0) = share of resamples where A does not beat B.
    """
    _check_inputs(y_true, [pred_a, pred_b], ids, langs)
    k = len(labels)
    yt = label_index(y_true, labels)
    ya, yb = label_index(pred_a, labels), label_index(pred_b, labels)
    groups, n_groups = group_codes(ids, settings.group_by_base_id)
    weights = resample_counts(n_groups, settings)
    slices = {}
    for name, mask in _slice_masks(len(yt), langs, settings.pooled).items():
        obs_a, samples_a = _boot_samples(yt, ya, groups, n_groups, k, weights, mask)
        obs_b, samples_b = _boot_samples(yt, yb, groups, n_groups, k, weights, mask)
        diffs = samples_a - samples_b
        slices[name] = PairedDiff(obs_a, obs_b, _interval(obs_a - obs_b, diffs, settings.ci_level),
                                  float((diffs <= 0).mean()))
    return PairedBootstrap(len(yt), n_groups, settings.n_boot, settings.seed, settings.ci_level,
                           "base id" if settings.group_by_base_id else "row", slices)


# ------------------------------------------------------------------------------- acceptance

@dataclass(frozen=True)
class AcceptanceCheck:
    gain: float  # observed Macro-F1(A) - Macro-F1(B)
    passes: bool  # gain > min_gain_seed_noise and gain > min_gain_abs
    warnings: tuple[tuple[str, str, float], ...]  # (guard, class or language, signed delta A - B)


def single_seed_check(metrics_a: Mapping, metrics_b: Mapping, rule: AcceptanceRule) -> AcceptanceCheck:
    """Apply the single-seed rule to two stance.metrics.evaluate outputs (A = candidate, B = reference)."""
    gain = float(metrics_a["macro_f1"]) - float(metrics_b["macro_f1"])
    passes = gain > rule.min_gain_seed_noise and gain > rule.min_gain_abs
    warnings: list[tuple[str, str, float]] = []
    for lab, stats_a in metrics_a.get("per_class", {}).items():
        delta = float(stats_a["recall"]) - float(metrics_b["per_class"][lab]["recall"])
        if delta < -rule.warn_class_recall_drop:
            warnings.append(("class recall", lab, delta))
    for lang, stats_a in metrics_a.get("per_language", {}).items():
        if lang not in metrics_b.get("per_language", {}):
            continue
        delta = float(stats_a["macro_f1"]) - float(metrics_b["per_language"][lang]["macro_f1"])
        if delta < -rule.warn_language_drop:
            warnings.append(("language Macro-F1", lang, delta))
    return AcceptanceCheck(gain, passes, tuple(warnings))
