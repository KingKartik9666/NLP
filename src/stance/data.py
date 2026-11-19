"""Schema-validated loading of comment CSVs into a normalized DataFrame."""

from __future__ import annotations

import logging
from pathlib import Path

import pandas as pd

from stance.config import Config
from stance.labels import canonical
from stance.normalize import detect_script, normalize

log = logging.getLogger(__name__)


def _canonical_labels(raw: pd.Series, cfg: Config) -> pd.Series:
    """Map raw labels to canonical ones; raise one ValueError carrying every distinct error.

    canonical()'s own messages are kept, so a config/scheme mismatch or a blank label is
    reported as such rather than as a generic "unknown label".
    """
    mapping: dict[str, str] = {}
    errors: dict[str, None] = {}  # ordered set of distinct messages
    for value in raw.unique():
        try:
            mapping[value] = canonical(value, cfg)
        except ValueError as exc:
            errors[str(exc)] = None
    if errors:
        raise ValueError("; ".join(errors))
    return raw.map(mapping)


def load_comments(path: Path, cfg: Config, labelled: bool = True) -> pd.DataFrame:
    """Load a comment CSV as columns id, text, [label,] script, [lang].

    Raw column names come from `cfg.columns` (logical name -> file column). Cells are
    read as strings with NA parsing off, so "None"/"NA" stay literal and ids keep
    leading zeros. Ids are whitespace-stripped. Empty texts are kept as "" and counted
    in `df.attrs["n_empty"]`. "lang" is kept (stripped, lowercased) only when the file
    has the configured lang column; it is never inferred from script.
    Raises ValueError on a missing column, unknown label, empty id or duplicate id.
    """
    raw = pd.read_csv(path, encoding="utf-8-sig", dtype=str, keep_default_na=False)
    wanted = ["id", "text"] + (["label"] if labelled else [])
    missing = [f"{key} (column {cfg.columns[key]!r})" for key in wanted if cfg.columns[key] not in raw.columns]
    if missing:
        raise ValueError(f"{path}: missing required columns {', '.join(missing)}")
    df = raw[[cfg.columns[key] for key in wanted]].set_axis(wanted, axis=1).reset_index(drop=True)

    df["id"] = df["id"].str.strip()
    empty_rows = (df.index[df["id"] == ""] + 1).tolist()
    if empty_rows:
        raise ValueError(f"{path}: empty id in data rows {empty_rows} (1-based, header excluded)")
    dupes = df.loc[df["id"].duplicated(), "id"].unique().tolist()
    if dupes:
        raise ValueError(f"{path}: duplicate ids (after stripping whitespace) {dupes}")

    if labelled:
        df["label"] = _canonical_labels(df["label"], cfg)
    df["text"] = df["text"].map(normalize)
    df["script"] = df["text"].map(detect_script)
    lang_col = cfg.columns.get("lang")
    if lang_col is not None and lang_col in raw.columns:
        df["lang"] = raw[lang_col].reset_index(drop=True).str.strip().str.lower()

    n_empty = int((df["text"] == "").sum())
    if n_empty:
        log.warning("%s: %d rows have empty text after normalization", path, n_empty)
    df.attrs["n_empty"] = n_empty
    return df
