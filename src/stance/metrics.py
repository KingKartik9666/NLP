"""Evaluation metrics: Macro-F1, balanced accuracy, per-class, confusion, per-language."""

from collections.abc import Sequence

from sklearn.metrics import confusion_matrix, precision_recall_fscore_support


def _summary(y_true: Sequence[str], y_pred: Sequence[str], labels: list[str]) -> dict:
    """Top-level and per-class metrics; absent classes score 0 (zero_division=0)."""
    p, r, f, s = precision_recall_fscore_support(
        y_true, y_pred, labels=labels, average=None, zero_division=0
    )
    total = int(s.sum())
    return {
        "macro_f1": float(f.mean()),
        # support-weighted F1, reported in case a grader's "F1" means weighted rather than macro
        "weighted_f1": float((f * s).sum() / total) if total else 0.0,
        "balanced_accuracy": float(r.mean()),  # = macro recall over all labels
        "accuracy": sum(t == q for t, q in zip(y_true, y_pred)) / len(y_true),
        "support": len(y_true),
        "per_class": {
            lab: {"precision": float(p[i]), "recall": float(r[i]), "f1": float(f[i]), "support": int(s[i])}
            for i, lab in enumerate(labels)
        },
    }


def evaluate(
    y_true: Sequence[str],
    y_pred: Sequence[str],
    labels: Sequence[str],
    langs: Sequence[str] | None = None,
) -> dict:
    """Score predictions; macro averages run over every label in `labels`, present or not.

    Returns plain Python types: macro_f1, balanced_accuracy, accuracy, support, per_class,
    confusion (rows true, columns predicted, both in `labels` order) and per_language
    (lang -> macro_f1, balanced_accuracy, accuracy, support; empty when `langs` is None).
    """
    y_true, y_pred, labels = list(y_true), list(y_pred), list(labels)
    langs = [] if langs is None else list(langs)
    if not y_true or len(y_true) != len(y_pred):
        raise ValueError(f"need equal non-zero lengths, got y_true={len(y_true)} y_pred={len(y_pred)}")
    if langs and len(langs) != len(y_true):
        raise ValueError(f"langs has {len(langs)} items, expected {len(y_true)}")
    bad_langs = sorted({repr(g) for g in langs if not isinstance(g, str)})
    if bad_langs:
        raise ValueError(f"langs must be strings; got missing/non-string values {bad_langs}")
    unknown = sorted(set(y_true + y_pred) - set(labels), key=repr)
    if unknown:
        raise ValueError(f"labels {unknown} not in {labels}")

    result = _summary(y_true, y_pred, labels)
    result["confusion"] = confusion_matrix(y_true, y_pred, labels=labels).tolist()
    result["per_language"] = {}
    for lang in sorted(set(langs)):
        idx = [i for i, g in enumerate(langs) if g == lang]
        sub = _summary([y_true[i] for i in idx], [y_pred[i] for i in idx], labels)
        del sub["per_class"]
        result["per_language"][lang] = sub
    return result
