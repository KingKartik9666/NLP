"""Read labelled train/dev split files and their machine-translated copies for baselines.

Text is used exactly as stored in data/processed (already cleaned by stance.normalize.clean_text);
nothing here re-normalizes. Holdout and test files are refused outright: step 14 has its own
guarded loader (stance.split.load_split_frame + guard.final_test).
"""

from __future__ import annotations

import hashlib
from pathlib import Path

import pandas as pd

from stance.config import Config
from stance.labels import canonical

FORBIDDEN_PREFIXES = ("holdout", "test")
OUT_COLUMNS = ["id", "text", "label", "lang"]


def assert_allowed(path: Path) -> None:
    """Raise PermissionError for any holdout* or test* file name."""
    name = Path(path).name.lower()
    if name.startswith(FORBIDDEN_PREFIXES):
        raise PermissionError(f"{path}: holdout/test files are not read outside step 14")


def file_sha256(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _read(path: Path, cfg: Config) -> pd.DataFrame:
    assert_allowed(path)
    df = pd.read_csv(path, encoding="utf-8", dtype=str, keep_default_na=False)
    cols = cfg.columns
    missing = [cols[k] for k in ("id", "text") if cols[k] not in df.columns]
    if missing:
        raise ValueError(f"{path}: missing columns {missing}")
    rename = {cols[k]: k for k in ("id", "text", "label", "lang") if cols.get(k) in df.columns}
    return df.rename(columns=rename)


def load_labelled_split(path: Path, cfg: Config, lang: str = "en") -> pd.DataFrame:
    """id, text, label (canonical), lang; lang is filled with `lang` when the file has none."""
    df = _read(path, cfg)
    if "label" not in df.columns:
        raise ValueError(f"{path}: no label column")
    if df["id"].duplicated().any():
        raise ValueError(f"{path}: duplicate ids")
    df["label"] = [canonical(x, cfg) for x in df["label"]]
    if "lang" not in df.columns:
        df["lang"] = lang
    return df[OUT_COLUMNS].reset_index(drop=True)


def load_translated_split(
    path: Path, parent: pd.DataFrame, lang: str, cfg: Config
) -> tuple[pd.DataFrame | None, str]:
    """Load a translated copy of `parent` (ids '<parent id>#<lang>'), or (None, reason) if not usable.

    The translation process may still be writing the file, so it is used only when its base ids are
    exactly the parent's ids (same count, no duplicates) and no translated text is empty. Labels come
    from the parent; a label column in the file that disagrees raises, as does a wrong lang column.
    """
    path = Path(path)
    assert_allowed(path)
    if not path.exists():
        return None, f"{path.name}: missing"
    try:
        df = _read(path, cfg)
    except pd.errors.ParserError:  # writer stopped inside a quoted field
        return None, f"{path.name}: incomplete (unparseable, still being written?)"
    suffix = f"#{lang}"
    if "lang" in df.columns:
        langs = df["lang"].str.strip().str.lower()
        if (langs == "").any():  # a row cut short by the writer reads its trailing fields as ''
            return None, f"{path.name}: incomplete ({int((langs == '').sum())} rows without lang)"
        if set(langs) - {lang}:
            raise ValueError(f"{path}: lang column holds values other than {lang!r}")
    base = df["id"].str.removesuffix(suffix)
    expected = set(parent["id"])
    complete = (
        df["id"].str.endswith(suffix).all()
        and not base.duplicated().any()
        and len(df) == len(parent)
        and set(base) == expected
    )
    if not complete:
        found = len(set(base) & expected)
        return None, f"{path.name}: incomplete ({found} of {len(parent)} parent ids, {len(df)} rows)"
    n_empty = int((df["text"].str.strip() == "").sum())
    if n_empty:
        return None, f"{path.name}: incomplete ({n_empty} empty translations)"
    gold = parent.set_index("id")["label"]
    labels = base.map(gold)
    if "label" in df.columns:
        own = pd.Series([canonical(x, cfg) for x in df["label"]], index=df.index)
        bad = int((own != labels).sum())
        if bad:
            raise ValueError(f"{path}: {bad} rows have a label that disagrees with the parent split")
    out = pd.DataFrame({"id": df["id"], "text": df["text"], "label": labels, "lang": lang})
    return out.reset_index(drop=True), "ok"
