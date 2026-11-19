"""Tests for stance.metrics. All fixtures are SYNTHETIC and hand-computed."""

import json
import math

import pandas as pd
import pytest

from stance.metrics import evaluate

# Tests below use cfg.labels from the shared `cfg` fixture: ("FAVOUR", "AGAINST", "NONE").


def _all_finite(result: dict) -> bool:
    """True if every float anywhere in the result is finite."""
    values = [result["macro_f1"], result["balanced_accuracy"], result["accuracy"]]
    for stats in result["per_class"].values():
        values += [stats["precision"], stats["recall"], stats["f1"]]
    for sub in result.get("per_language", {}).values():
        values += [sub["macro_f1"], sub["balanced_accuracy"], sub["accuracy"]]
    return all(math.isfinite(v) for v in values)


def test_perfect_predictions(cfg):
    # SYNTHETIC
    y = ["FAVOUR", "AGAINST", "NONE", "NONE"]
    r = evaluate(y, y, cfg.labels)
    assert r["macro_f1"] == 1.0
    assert r["balanced_accuracy"] == 1.0
    assert r["accuracy"] == 1.0
    assert r["per_class"]["NONE"]["support"] == 2


def test_all_wrong(cfg):
    # SYNTHETIC
    r = evaluate(["FAVOUR", "AGAINST", "NONE"], ["AGAINST", "NONE", "FAVOUR"], cfg.labels)
    assert r["macro_f1"] == 0.0
    assert r["balanced_accuracy"] == 0.0
    assert r["accuracy"] == 0.0


def test_y_true_missing_class_is_finite(cfg):
    # SYNTHETIC: NONE never occurs in y_true but is predicted once.
    # FAVOUR P=1 R=1/2 F1=2/3; AGAINST P=R=F1=1; NONE P=R=F1=0 (zero_division=0).
    y_true = ["FAVOUR", "AGAINST", "FAVOUR", "AGAINST"]
    y_pred = ["FAVOUR", "AGAINST", "NONE", "AGAINST"]
    r = evaluate(y_true, y_pred, cfg.labels)
    assert _all_finite(r)
    assert r["macro_f1"] == pytest.approx(5 / 9)
    assert r["balanced_accuracy"] == pytest.approx(0.5)  # macro recall over all labels
    assert r["accuracy"] == pytest.approx(0.75)
    assert r["per_class"]["NONE"] == {"precision": 0.0, "recall": 0.0, "f1": 0.0, "support": 0}
    assert r["per_class"]["FAVOUR"]["recall"] == pytest.approx(0.5)


def test_per_language_keys_and_single_class_slice(cfg):
    # SYNTHETIC: the "bn" slice has only NONE in y_true.
    y_true = ["FAVOUR", "AGAINST", "NONE", "NONE"]
    y_pred = ["FAVOUR", "NONE", "NONE", "AGAINST"]
    r = evaluate(y_true, y_pred, cfg.labels, langs=["hi", "hi", "bn", "bn"])
    assert set(r["per_language"]) == {"hi", "bn"}
    assert _all_finite(r)
    bn = r["per_language"]["bn"]
    assert bn["accuracy"] == pytest.approx(0.5)
    assert bn["macro_f1"] == pytest.approx(2 / 9)  # only NONE scores: F1 = 2/3
    assert bn["support"] == 2
    assert r["per_language"]["hi"]["accuracy"] == pytest.approx(0.5)


def test_no_langs_gives_empty_per_language(cfg):
    # SYNTHETIC
    r = evaluate(["NONE"], ["NONE"], cfg.labels)
    assert r["per_language"] == {}


def test_confusion_rows_follow_labels_order():
    # SYNTHETIC: rows = true label, columns = predicted label, both in `labels` order.
    labels = ["NONE", "AGAINST", "FAVOUR"]
    y_true = ["FAVOUR", "FAVOUR", "NONE"]
    y_pred = ["FAVOUR", "AGAINST", "NONE"]
    r = evaluate(y_true, y_pred, labels)
    assert r["confusion"] == [[1, 0, 0], [0, 0, 0], [0, 1, 1]]
    assert list(r["per_class"]) == labels


def test_accepts_pandas_series(cfg):
    # SYNTHETIC: callers will pass DataFrame columns straight from load_comments.
    df = pd.DataFrame({"y": ["FAVOUR", "NONE", "AGAINST"], "lang": ["hi", "bn", "bn"]})
    r = evaluate(df["y"], df["y"], cfg.labels, langs=df["lang"])
    assert set(r["per_language"]) == {"hi", "bn"}
    assert r["macro_f1"] == 1.0


def test_result_is_json_serializable(cfg):
    # SYNTHETIC: results get logged, so they must be plain Python types.
    r = evaluate(["FAVOUR", "NONE"], ["FAVOUR", "AGAINST"], cfg.labels, langs=["hi", "bn"])
    json.dumps(r)


@pytest.mark.parametrize(
    "y_true, y_pred, langs",
    [
        (["FAVOUR", "NONE"], ["FAVOUR"], None),
        (["FAVOUR", "NONE"], ["FAVOUR", "NONE"], ["hi"]),
        ([], [], None),
    ],
)
def test_bad_lengths_raise(y_true, y_pred, langs, cfg):
    # SYNTHETIC
    with pytest.raises(ValueError):
        evaluate(y_true, y_pred, cfg.labels, langs=langs)


def test_unknown_label_raises(cfg):
    # SYNTHETIC: an unmapped label would silently vanish from the confusion matrix.
    with pytest.raises(ValueError, match="favor"):
        evaluate(["FAVOUR"], ["favor"], cfg.labels)


def test_unknown_label_mixed_with_nan_raises_value_error(cfg):
    # SYNTHETIC: a str/NaN mix must still give the ValueError, not a TypeError from sorting.
    with pytest.raises(ValueError, match="favor"):
        evaluate(["FAVOUR", "NONE"], ["favor", float("nan")], cfg.labels)


def test_missing_lang_raises_value_error(cfg):
    # SYNTHETIC: a NaN language would otherwise form an empty slice or crash sorting.
    with pytest.raises(ValueError, match="nan"):
        evaluate(["FAVOUR", "NONE"], ["FAVOUR", "NONE"], cfg.labels, langs=["hi", float("nan")])
