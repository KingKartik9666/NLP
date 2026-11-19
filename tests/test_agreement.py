"""Tests for stance.agreement. All inputs are SYNTHETIC and every expected value is hand-computed.

Nothing here is annotation data or a result; the label sequences exist only to pin the arithmetic.
Tests use cfg.labels from the shared `cfg` fixture: ("FAVOUR", "AGAINST", "NONE").
"""

import json
import math

import pytest

from stance.agreement import agreement


def _pairs(*blocks: tuple[str, str, int]) -> tuple[list[str], list[str]]:
    """Expand (label_a, label_b, count) blocks into two aligned annotator sequences."""
    a: list[str] = []
    b: list[str] = []
    for la, lb, n in blocks:
        a += [la] * n
        b += [lb] * n
    return a, b


def test_perfect_agreement_gives_kappa_one(cfg):
    # SYNTHETIC. Needs >= 2 distinct labels: with one label p_e = 1 and kappa is 0/0.
    # p_o = 1; p_e = (2*2 + 1*1 + 1*1) / 4^2 = 6/16; kappa = (1 - 6/16) / (1 - 6/16) = 1.
    y = ["FAVOUR", "AGAINST", "NONE", "FAVOUR"]
    r = agreement(y, y, cfg.labels)
    assert r["cohen_kappa"] == pytest.approx(1.0)
    assert r["percent_agreement"] == pytest.approx(100.0)
    assert r["expected_agreement"] == pytest.approx(6 / 16)
    assert r["n"] == 4


def test_wikipedia_2x2_example(cfg):
    # SYNTHETIC numbers taken from the worked example at
    # https://en.wikipedia.org/wiki/Cohen%27s_kappa (50 grant applications, readers A and B),
    # with Yes -> FAVOUR and No -> AGAINST. NONE is never used.
    #                B: FAVOUR  B: AGAINST
    #   A: FAVOUR        20          5        (A row total 25)
    #   A: AGAINST       10         15        (A row total 25)
    #   column totals    30         20        n = 50
    # p_o = (20 + 15) / 50 = 0.7
    # p_e = (25/50)(30/50) + (25/50)(20/50) = 0.30 + 0.20 = 0.5
    # kappa = (0.7 - 0.5) / (1 - 0.5) = 0.4
    # The unused NONE label adds an all-zero row and column, which changes neither p_o nor p_e.
    a, b = _pairs(("FAVOUR", "FAVOUR", 20), ("FAVOUR", "AGAINST", 5),
                  ("AGAINST", "FAVOUR", 10), ("AGAINST", "AGAINST", 15))
    r = agreement(a, b, cfg.labels)
    assert r["cohen_kappa"] == pytest.approx(0.4)
    assert r["percent_agreement"] == pytest.approx(70.0)
    assert r["expected_agreement"] == pytest.approx(0.5)
    assert r["label_counts"]["a"] == {"FAVOUR": 25, "AGAINST": 25, "NONE": 0}
    assert r["label_counts"]["b"] == {"FAVOUR": 30, "AGAINST": 20, "NONE": 0}
    assert r["confusion"] == [[20, 5, 0], [10, 15, 0], [0, 0, 0]]
    assert r["labels"] == ["FAVOUR", "AGAINST", "NONE"]


def test_hand_built_3x3_example(cfg):
    # SYNTHETIC, constructed for this test (not from a textbook). Rows = a, columns = b.
    #                B: FAVOUR  B: AGAINST  B: NONE   row total
    #   A: FAVOUR         6          1         1          8
    #   A: AGAINST        1          4         1          6
    #   A: NONE           0          1         5          6
    #   column total      7          6         7       n = 20
    # p_o = (6 + 4 + 5) / 20 = 15/20 = 0.75
    # p_e = (8*7 + 6*6 + 6*7) / 20^2 = (56 + 36 + 42) / 400 = 134/400 = 0.335
    # kappa = (0.75 - 0.335) / (1 - 0.335) = (300 - 134) / (400 - 134) = 166/266 = 83/133 ~= 0.62406
    a, b = _pairs(
        ("FAVOUR", "FAVOUR", 6), ("FAVOUR", "AGAINST", 1), ("FAVOUR", "NONE", 1),
        ("AGAINST", "FAVOUR", 1), ("AGAINST", "AGAINST", 4), ("AGAINST", "NONE", 1),
        ("NONE", "AGAINST", 1), ("NONE", "NONE", 5),
    )
    r = agreement(a, b, cfg.labels)
    assert r["cohen_kappa"] == pytest.approx(83 / 133)
    assert r["percent_agreement"] == pytest.approx(75.0)
    assert r["expected_agreement"] == pytest.approx(134 / 400)
    assert r["confusion"] == [[6, 1, 1], [1, 4, 1], [0, 1, 5]]
    assert r["label_counts"]["a"] == {"FAVOUR": 8, "AGAINST": 6, "NONE": 6}
    assert r["label_counts"]["b"] == {"FAVOUR": 7, "AGAINST": 6, "NONE": 7}


def test_confusion_and_counts_follow_labels_order():
    # SYNTHETIC: a reordered `labels` reorders rows, columns and count keys together.
    labels = ["NONE", "AGAINST", "FAVOUR"]
    a = ["FAVOUR", "FAVOUR", "NONE"]
    b = ["FAVOUR", "AGAINST", "NONE"]
    r = agreement(a, b, labels)
    assert r["confusion"] == [[1, 0, 0], [0, 0, 0], [0, 1, 1]]
    assert list(r["label_counts"]["a"]) == labels
    assert r["labels"] == labels


def test_systematic_disagreement_gives_negative_kappa(cfg):
    # SYNTHETIC: a always says FAVOUR when b says AGAINST and vice versa.
    # p_o = 0; p_e = (2/4)(2/4) + (2/4)(2/4) = 0.5; kappa = (0 - 0.5) / 0.5 = -1.
    a = ["FAVOUR", "FAVOUR", "AGAINST", "AGAINST"]
    b = ["AGAINST", "AGAINST", "FAVOUR", "FAVOUR"]
    r = agreement(a, b, cfg.labels)
    assert r["cohen_kappa"] == pytest.approx(-1.0)
    assert r["percent_agreement"] == 0.0


def test_single_label_used_gives_undefined_kappa(cfg):
    # SYNTHETIC: both annotators say NONE every time. p_o = p_e = 1, so kappa = 0/0.
    # The function reports None (undefined) rather than NaN or a made-up 1.0.
    r = agreement(["NONE"] * 3, ["NONE"] * 3, cfg.labels)
    assert r["cohen_kappa"] is None
    assert r["percent_agreement"] == pytest.approx(100.0)
    assert r["expected_agreement"] == pytest.approx(1.0)


@pytest.mark.parametrize(
    "a, b",
    [
        # p_o = 2/3; p_e = (3*2 + 0*1) / 3^2 = 6/9 = 2/3; kappa = (2/3 - 2/3) / (1 - 2/3) = 0
        (["FAVOUR"] * 3, ["FAVOUR", "AGAINST", "FAVOUR"]),
        # p_o = 0; p_e = (2*0 + 0*2) / 2^2 = 0; kappa = (0 - 0) / (1 - 0) = 0
        (["FAVOUR"] * 2, ["AGAINST"] * 2),
    ],
)
def test_one_annotator_constant_gives_defined_zero_kappa(a, b, cfg):
    # SYNTHETIC: one annotator uses a single label but p_e < 1, so kappa is defined (= 0), not NaN.
    r = agreement(a, b, cfg.labels)
    assert r["cohen_kappa"] == pytest.approx(0.0)


def test_accepts_tuples_and_result_is_json_serializable(cfg):
    # SYNTHETIC: results get logged, so they must be plain Python types (strict JSON, no NaN).
    r = agreement(("FAVOUR", "NONE"), ("FAVOUR", "AGAINST"), cfg.labels)
    json.dumps(r, allow_nan=False)
    assert isinstance(r["confusion"][0][0], int)
    assert isinstance(r["label_counts"]["a"]["FAVOUR"], int)
    undefined = agreement(["NONE"], ["NONE"], cfg.labels)
    json.dumps(undefined, allow_nan=False)


@pytest.mark.parametrize(
    "a, b",
    [
        (["FAVOUR", "NONE"], ["FAVOUR"]),
        ([], []),
    ],
)
def test_bad_lengths_raise(a, b, cfg):
    # SYNTHETIC
    with pytest.raises(ValueError):
        agreement(a, b, cfg.labels)


def test_unknown_label_raises_and_names_it(cfg):
    # SYNTHETIC
    with pytest.raises(ValueError, match="maybe"):
        agreement(["FAVOUR", "maybe"], ["FAVOUR", "NONE"], cfg.labels)


def test_non_canonical_form_raises(cfg):
    # SYNTHETIC: "favour" / "FAVOR" must be passed through stance.labels.canonical first;
    # silently accepting them would split one class into two in the confusion matrix.
    with pytest.raises(ValueError, match="favour"):
        agreement(["favour"], ["FAVOUR"], cfg.labels)
    with pytest.raises(ValueError, match="FAVOR"):
        agreement(["FAVOUR"], ["FAVOR"], cfg.labels)


@pytest.mark.parametrize("missing", [None, float("nan"), ""])
def test_missing_label_mixed_with_str_raises_value_error(missing, cfg):
    # SYNTHETIC: a str/None/NaN mix must give ValueError, not a TypeError from sorting.
    with pytest.raises(ValueError, match="missing"):
        agreement(["FAVOUR", "NONE"], [missing, "bad"], cfg.labels)


@pytest.mark.parametrize("labels", [[], ["FAVOUR", "FAVOUR", "NONE"]])
def test_bad_label_set_raises(labels):
    # SYNTHETIC
    with pytest.raises(ValueError):
        agreement(["FAVOUR"], ["FAVOUR"], labels)
