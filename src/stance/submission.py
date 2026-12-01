"""Write predictions in the competition submission format."""

from __future__ import annotations

import csv
import math
from collections import Counter
from collections.abc import Sequence
from pathlib import Path

from stance.config import Config
from stance.labels import canonical



def _is_missing(value: object) -> bool:
    """True for None, NaN (float or numpy float) and blank strings."""
    if value is None:
        return True
    if isinstance(value, float) and math.isnan(value):
        return True
    return isinstance(value, str) and not value.strip()


def _check_ids(ids: Sequence[object], *, allow_duplicates: bool = False) -> None:
    """Raise ValueError naming missing ids (by position) or duplicate ids (after str().strip())."""
    missing = [(pos, i) for pos, i in enumerate(ids) if _is_missing(i)]
    if missing:
        shown = ", ".join(f"{pos}: {i!r}" for pos, i in missing[:20])
        raise ValueError(f"{len(missing)} missing ids at positions {{{shown}}}")
    if allow_duplicates:
        return
    counts = Counter(str(i).strip() for i in ids)
    dupes = [key for key, n in counts.items() if n > 1]
    if dupes:
        shown = ", ".join(repr(d) for d in dupes[:20])
        raise ValueError(f"{len(dupes)} duplicate ids (after str().strip()): {shown}")


def write_submission(ids: Sequence[str], labels: Sequence[str], path: Path, cfg: Config, *,
                     allow_duplicate_ids: bool = False) -> None:
    """Write `cfg.submission_header` then (id, label) rows in input order as UTF-8 without BOM.

    Ids are written stripped, matching how `data.load_comments` loads them.

    Labels are canonicalised via the config scheme; a length mismatch, a missing
    (None/NaN/blank) id, a duplicate id (compared after str().strip(); allowed only with
    allow_duplicate_ids, for the hosted app's row-order output) or a label outside the
    scheme raises ValueError before anything is written.
    """
    if len(ids) != len(labels):
        raise ValueError(f"ids and labels differ in length: {len(ids)} != {len(labels)}")
    _check_ids(ids, allow_duplicates=allow_duplicate_ids)
    rows = [(str(i).strip(), canonical(lab, cfg)) for i, lab in zip(ids, labels)]
    with Path(path).open("w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(cfg.submission_header)
        writer.writerows(rows)
