"""Inter-annotator agreement between two annotators: Cohen's kappa, raw agreement, confusion."""

from __future__ import annotations

import math
import warnings
from collections import Counter
from collections.abc import Sequence

from sklearn.exceptions import UndefinedMetricWarning
from sklearn.metrics import cohen_kappa_score, confusion_matrix


def _is_missing(value: object) -> bool:
    """True for None, NaN, non-strings and blank strings (what canonical() calls a missing label)."""
    if isinstance(value, float) and math.isnan(value):
        return True
    return not isinstance(value, str) or not value.strip()


def _validate(a: list, b: list, labels: list) -> None:
    """Raise one ValueError describing every problem with the inputs."""
    if not labels or len(set(labels)) != len(labels) or any(_is_missing(x) for x in labels):
        raise ValueError(f"labels must be non-empty, unique strings; got {labels!r}")
    if not a or len(a) != len(b):
        raise ValueError(f"need equal non-zero lengths, got a={len(a)} b={len(b)}")
    values = a + b
    problems = []
    missing = sorted({repr(v) for v in values if _is_missing(v)})
    if missing:
        problems.append(f"missing labels {missing}")
    unknown = sorted({repr(v) for v in values if not _is_missing(v) and v not in labels})
    if unknown:
        problems.append(
            f"unknown labels {unknown} (pass raw labels through stance.labels.canonical first)"
        )
    if problems:
        raise ValueError(f"{'; '.join(problems)}; allowed: {', '.join(labels)}")


def agreement(a: Sequence[str], b: Sequence[str], labels: Sequence[str]) -> dict:
    """Compare two annotators' labels for the same items, aligned by position.

    Values must already be canonical, i.e. exactly one of `labels` (as returned by
    stance.labels.canonical); missing, aliased or differently-cased labels raise ValueError
    rather than being folded in silently.

    Returns plain Python types:
      n                   number of items
      cohen_kappa         sklearn cohen_kappa_score(a, b, labels=labels); None when undefined
                          (p_e == 1, i.e. both annotators used one and the same label throughout)
      percent_agreement   raw agreement p_o, in percent (0-100)
      expected_agreement  chance agreement p_e from the two annotators' marginals, as a 0-1 proportion
      label_counts        {"a": {label: count}, "b": {label: count}}, every label present (zeros kept)
      confusion           rows = annotator a, columns = annotator b, both in `labels` order
      labels              the label order used above
    """
    a, b, labels = list(a), list(b), list(labels)
    _validate(a, b, labels)
    n = len(a)
    counts_a, counts_b = Counter(a), Counter(b)
    expected = sum(counts_a[lab] * counts_b[lab] for lab in labels) / n**2

    kappa: float | None = None
    if expected < 1:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", UndefinedMetricWarning)
            kappa = float(cohen_kappa_score(a, b, labels=labels))
        if math.isnan(kappa):  # p_e < 1 means kappa is defined; never hand back a silent NaN
            raise RuntimeError(f"cohen_kappa_score returned NaN although p_e={expected} < 1")

    return {
        "n": n,
        "cohen_kappa": kappa,
        "percent_agreement": 100.0 * sum(x == y for x, y in zip(a, b)) / n,
        "expected_agreement": expected,
        "label_counts": {
            "a": {lab: counts_a[lab] for lab in labels},
            "b": {lab: counts_b[lab] for lab in labels},
        },
        "confusion": confusion_matrix(a, b, labels=labels).tolist(),
        "labels": labels,
    }
