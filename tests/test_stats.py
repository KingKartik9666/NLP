"""stance.stats: grouped (base id) bootstrap of Macro-F1. Every label vector here is SYNTHETIC."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from stance.metrics import evaluate
from stance.stats import (
    ALL,
    AcceptanceRule,
    BootstrapSettings,
    bootstrap_macro_f1,
    count_table,
    group_codes,
    label_index,
    load_stats_settings,
    macro_f1_from_counts,
    paired_bootstrap,
    resample_counts,
    single_seed_check,
)

ROOT = Path(__file__).resolve().parents[1]
LABELS = ["FAVOUR", "AGAINST", "NONE"]
LANGS = ("en", "hi", "bn")


def _synthetic_dev(n_items: int, seed: int, accuracy: float = 0.7) -> dict:
    """SYNTHETIC dev: n_items base ids x (en, hi, bn copies); preds right with prob `accuracy`."""
    rng = np.random.default_rng(seed)
    gold_items = rng.choice(LABELS, size=n_items, p=[0.55, 0.15, 0.30])
    gold_items[:3] = LABELS  # every class present
    ids, langs, gold = [], [], []
    for lang in LANGS:
        for i, lab in enumerate(gold_items):
            ids.append(f"syn:{i}" if lang == "en" else f"syn:{i}#{lang}")
            langs.append(lang)
            gold.append(str(lab))

    def preds(acc: float, s: int) -> list[str]:
        r = np.random.default_rng(s)
        return [g if r.random() < acc else str(r.choice([x for x in LABELS if x != g])) for g in gold]

    return {"ids": ids, "langs": langs, "gold": gold, "a": preds(accuracy, seed + 1), "b": preds(accuracy - 0.1, seed + 2)}


SMALL = BootstrapSettings(n_boot=500, seed=7, ci_level=0.95)


# ------------------------------------------------------------------------------- counting = evaluate()

@pytest.mark.parametrize("seed", [0, 1, 2])
def test_macro_f1_from_counts_equals_evaluate(seed: int) -> None:
    d = _synthetic_dev(40, seed)
    yt, yp = label_index(d["gold"], LABELS), label_index(d["a"], LABELS)
    groups, n_groups = group_codes(d["ids"], True)
    table = count_table(yt, yp, groups, n_groups, len(LABELS))
    expected = evaluate(d["gold"], d["a"], LABELS, langs=d["langs"])
    assert macro_f1_from_counts(table.sum(axis=0), 3) == pytest.approx(expected["macro_f1"], abs=1e-12)


def test_absent_class_scores_zero_like_evaluate() -> None:
    gold = ["FAVOUR", "NONE", "NONE", "FAVOUR"]  # SYNTHETIC: AGAINST neither present nor predicted
    pred = ["FAVOUR", "NONE", "FAVOUR", "FAVOUR"]
    table = count_table(label_index(gold, LABELS), label_index(pred, LABELS), np.arange(4), 4, 3)
    assert macro_f1_from_counts(table.sum(axis=0), 3) == pytest.approx(evaluate(gold, pred, LABELS)["macro_f1"])


def test_vectorised_resamples_equal_explicit_resampling() -> None:
    """Each resample's Macro-F1 equals evaluate() on the explicitly concatenated drawn groups."""
    d = _synthetic_dev(25, 3)
    settings = BootstrapSettings(n_boot=6, seed=11, ci_level=0.9)
    groups, n_groups = group_codes(d["ids"], True)
    draws = np.random.default_rng(settings.seed).integers(0, n_groups, size=(settings.n_boot, n_groups))
    weights = resample_counts(n_groups, settings)
    table = count_table(label_index(d["gold"], LABELS), label_index(d["a"], LABELS), groups, n_groups, 3)
    fast = macro_f1_from_counts(weights @ table, 3)
    for b in range(settings.n_boot):
        rows = [i for g in draws[b] for i in np.flatnonzero(groups == g)]
        slow = evaluate([d["gold"][i] for i in rows], [d["a"][i] for i in rows], LABELS)["macro_f1"]
        assert fast[b] == pytest.approx(slow, abs=1e-12)


def test_resample_counts_shape_sum_and_determinism() -> None:
    w1, w2 = resample_counts(10, SMALL), resample_counts(10, SMALL)
    assert w1.shape == (SMALL.n_boot, 10) and (w1.sum(axis=1) == 10).all()
    assert (w1 == w2).all()
    other = resample_counts(10, BootstrapSettings(n_boot=SMALL.n_boot, seed=8, ci_level=0.95))
    assert not (w1 == other).all()


def test_group_codes_join_translated_copies() -> None:
    codes, n = group_codes(["a", "a#hi", "a#bn", "b", "b#hi"], True)
    assert n == 2 and list(codes) == [0, 0, 0, 1, 1]
    codes, n = group_codes(["a", "a#hi"], False)
    assert n == 2 and list(codes) == [0, 1]


# ------------------------------------------------------------------------------- paired bootstrap

def test_identical_runs_have_zero_difference() -> None:
    d = _synthetic_dev(30, 0)
    res = paired_bootstrap(d["gold"], d["a"], d["a"], d["ids"], LABELS, SMALL, langs=d["langs"])
    for s in res.slices.values():
        assert s.diff.observed == 0 and s.diff.ci_low == 0 and s.diff.ci_high == 0 and s.p_le_0 == 1.0
    assert set(res.slices) == {ALL, *LANGS} and res.n_groups == 30 and res.n_rows == 90


def test_perfect_run_beats_wrong_run_with_certainty() -> None:
    d = _synthetic_dev(30, 1)
    wrong = [LABELS[(LABELS.index(g) + 1) % 3] for g in d["gold"]]
    res = paired_bootstrap(d["gold"], d["gold"], wrong, d["ids"], LABELS, SMALL)
    overall = res.slices[ALL]
    assert overall.a == pytest.approx(1.0) and overall.b == pytest.approx(0.0)
    assert overall.diff.ci_low > 0 and overall.p_le_0 == 0.0


def test_observed_values_match_evaluate_per_language() -> None:
    d = _synthetic_dev(30, 2)
    res = paired_bootstrap(d["gold"], d["a"], d["b"], d["ids"], LABELS, SMALL, langs=d["langs"])
    ma = evaluate(d["gold"], d["a"], LABELS, langs=d["langs"])
    mb = evaluate(d["gold"], d["b"], LABELS, langs=d["langs"])
    assert res.slices[ALL].a == pytest.approx(ma["macro_f1"]) and res.slices[ALL].b == pytest.approx(mb["macro_f1"])
    for lang in LANGS:
        assert res.slices[lang].a == pytest.approx(ma["per_language"][lang]["macro_f1"])
        assert res.slices[lang].diff.observed == pytest.approx(
            ma["per_language"][lang]["macro_f1"] - mb["per_language"][lang]["macro_f1"])


def test_swapping_runs_negates_the_difference() -> None:
    d = _synthetic_dev(30, 4)
    ab = paired_bootstrap(d["gold"], d["a"], d["b"], d["ids"], LABELS, SMALL).slices[ALL]
    ba = paired_bootstrap(d["gold"], d["b"], d["a"], d["ids"], LABELS, SMALL).slices[ALL]
    assert ab.diff.observed == pytest.approx(-ba.diff.observed)
    assert ab.diff.ci_low == pytest.approx(-ba.diff.ci_high) and ab.diff.ci_high == pytest.approx(-ba.diff.ci_low)
    assert ab.diff.boot_sd == pytest.approx(ba.diff.boot_sd)


def test_grouping_widens_interval_when_copies_agree() -> None:
    """SYNTHETIC: the 3 copies of an item always get the same prediction, so they are one observation."""
    d = _synthetic_dev(60, 5)
    by_base = {i.split("#")[0]: p for i, p in zip(d["ids"], d["a"]) if "#" not in i}
    pred = [by_base[i.split("#")[0]] for i in d["ids"]]
    settings_g = BootstrapSettings(n_boot=2000, seed=3, ci_level=0.95, group_by_base_id=True)
    settings_r = BootstrapSettings(n_boot=2000, seed=3, ci_level=0.95, group_by_base_id=False)
    sd_g = bootstrap_macro_f1(d["gold"], pred, d["ids"], LABELS, settings_g).slices[ALL].boot_sd
    sd_r = bootstrap_macro_f1(d["gold"], pred, d["ids"], LABELS, settings_r).slices[ALL].boot_sd
    assert sd_g > 1.4 * sd_r  # ~sqrt(3) for perfectly correlated copies


def test_single_run_interval_contains_observed() -> None:
    d = _synthetic_dev(50, 6)
    res = bootstrap_macro_f1(d["gold"], d["a"], d["ids"], LABELS, SMALL, langs=d["langs"])
    for s in res.slices.values():
        assert s.ci_low <= s.observed <= s.ci_high and s.boot_sd > 0
    assert res.unit == "base id"


@pytest.mark.parametrize("bad", ["dup", "len", "label"])
def test_bad_inputs_raise(bad: str) -> None:
    d = _synthetic_dev(5, 0)
    ids, pred = list(d["ids"]), list(d["a"])
    if bad == "dup":
        ids[1] = ids[0]
    elif bad == "len":
        pred = pred[:-1]
    else:
        pred[0] = "MAYBE"
    with pytest.raises(ValueError):
        paired_bootstrap(d["gold"], pred, d["b"], ids, LABELS, SMALL)


def test_settings_validation() -> None:
    with pytest.raises(ValueError):
        BootstrapSettings(n_boot=1, seed=0, ci_level=0.95)
    with pytest.raises(ValueError):
        BootstrapSettings(n_boot=10, seed=0, ci_level=1.0)
    for bad in [((ALL, ("hi", "bn")),), (("hi", ("hi", "bn")),), (("x", ("hi",)),), (("x", ("hi", "hi")),),
                (("x", ("hi", "bn")), ("x", ("en", "bn")))]:
        with pytest.raises(ValueError, match="pooled"):
            BootstrapSettings(n_boot=10, seed=0, ci_level=0.95, pooled=bad)


POOLED = BootstrapSettings(n_boot=500, seed=7, ci_level=0.95, pooled=(("hi+bn", ("hi", "bn")),))


def test_pooled_slice_scores_only_its_languages_rows() -> None:
    """SYNTHETIC: the 'hi+bn' slice is Macro-F1 over the hi and bn rows pooled (not the mean of the two)."""
    d = _synthetic_dev(30, 8)
    keep = [g in ("hi", "bn") for g in d["langs"]]

    def sub(xs: list[str]) -> list[str]:
        return [x for x, k in zip(xs, keep) if k]

    fa = evaluate(sub(d["gold"]), sub(d["a"]), LABELS)["macro_f1"]
    fb = evaluate(sub(d["gold"]), sub(d["b"]), LABELS)["macro_f1"]
    res = paired_bootstrap(d["gold"], d["a"], d["b"], d["ids"], LABELS, POOLED, langs=d["langs"])
    pooled = res.slices["hi+bn"]
    assert (pooled.a, pooled.b, pooled.diff.observed) == pytest.approx((fa, fb, fa - fb))
    assert pooled.diff.ci_low <= pooled.diff.observed <= pooled.diff.ci_high
    assert bootstrap_macro_f1(d["gold"], d["a"], d["ids"], LABELS, POOLED, langs=d["langs"]).slices[
        "hi+bn"].observed == pytest.approx(fa)
    # the same resamples as the other slices; no slice without its languages, none without langs at all
    assert set(res.slices) == {ALL, "en", "hi", "bn", "hi+bn"}
    en = [i for i, g in enumerate(d["langs"]) if g in ("en", "hi")]
    pick = lambda xs: [xs[i] for i in en]  # noqa: E731
    partial = paired_bootstrap(pick(d["gold"]), pick(d["a"]), pick(d["b"]), pick(d["ids"]), LABELS, POOLED,
                               langs=pick(d["langs"]))
    assert "hi+bn" not in partial.slices
    assert set(paired_bootstrap(d["gold"], d["a"], d["b"], d["ids"], LABELS, POOLED).slices) == {ALL}


def test_shipped_stats_config_loads() -> None:
    s = load_stats_settings(ROOT / "configs" / "stats.yaml")
    assert s.bootstrap.n_boot >= 1000 and 0 < s.bootstrap.ci_level < 1 and s.bootstrap.group_by_base_id
    assert s.acceptance.min_gain_seed_noise > s.acceptance.min_gain_abs > 0
    assert s.run_predictions.endswith(".csv") and s.calibrated_predictions.endswith(".csv")
    assert dict(s.bootstrap.pooled) == {"hi+bn": ("hi", "bn")}  # the switch rule's hi+bn condition


# ------------------------------------------------------------------------------- acceptance rule

RULE = AcceptanceRule(min_gain_seed_noise=0.014, min_gain_abs=0.01, warn_class_recall_drop=0.05,
                      warn_language_drop=0.03)


def _m(f1: float, recalls: tuple[float, float, float], lang_f1: dict[str, float]) -> dict:
    """SYNTHETIC evaluate()-shaped metrics."""
    return {"macro_f1": f1, "per_class": {lab: {"recall": r} for lab, r in zip(LABELS, recalls)},
            "per_language": {g: {"macro_f1": v} for g, v in lang_f1.items()}}


def test_single_seed_rule_needs_gain_above_both_thresholds() -> None:
    base = _m(0.70, (0.8, 0.6, 0.7), {"en": 0.7, "hi": 0.7})
    assert not single_seed_check(_m(0.712, (0.8, 0.6, 0.7), {"en": 0.7, "hi": 0.7}), base, RULE).passes
    ok = single_seed_check(_m(0.72, (0.8, 0.6, 0.7), {"en": 0.7, "hi": 0.7}), base, RULE)
    assert ok.passes and ok.gain == pytest.approx(0.02) and ok.warnings == ()


def test_single_seed_rule_reports_guard_warnings_without_failing() -> None:
    base = _m(0.70, (0.8, 0.6, 0.7), {"en": 0.70, "hi": 0.70})
    cand = _m(0.75, (0.9, 0.5, 0.7), {"en": 0.80, "hi": 0.66})
    check = single_seed_check(cand, base, RULE)
    assert check.passes
    assert [(g, n) for g, n, _ in check.warnings] == [("class recall", "AGAINST"), ("language Macro-F1", "hi")]
    assert check.warnings[0][2] == pytest.approx(-0.1)
