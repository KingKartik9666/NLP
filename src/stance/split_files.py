"""Read labelled train/dev split files, their machine-translated copies and train-only extra files.

Text is used exactly as stored in data/processed (already cleaned by stance.normalize.clean_text);
nothing here re-normalizes. Holdout and test files are refused outright: step 14 has its own
guarded loader (stance.split.load_split_frame + guard.final_test).
"""

from __future__ import annotations

import hashlib
import json
import logging
from collections.abc import Sequence
from pathlib import Path

import pandas as pd

from stance.config import TRAIN_LANGS, Config
from stance.labels import canonical

FORBIDDEN_PREFIXES = ("holdout", "test")
# Extra TRAIN files must not come from any evaluation split or directory.
TRAIN_ONLY_FORBIDDEN = ("dev", "holdout", "test")
TEST_DIRS = ("aisome2026_test",)
OUT_COLUMNS = ["id", "text", "label", "lang"]


def assert_allowed(path: Path) -> None:
    """Raise PermissionError for any holdout* or test* file name."""
    name = Path(path).name.lower()
    if name.startswith(FORBIDDEN_PREFIXES):
        raise PermissionError(f"{path}: holdout/test files are not read outside step 14")


def assert_eval_slice(path: str | Path) -> None:
    """Raise PermissionError for a reporting slice that is a holdout*/test* file or in the AISoMe test dir."""
    assert_allowed(path)
    if {x.lower() for x in Path(path).parts} & set(TEST_DIRS):
        raise PermissionError(f"{path}: test-set files are never scored as a dev slice")


def assert_train_only(path: str | Path) -> None:
    """Raise PermissionError unless `path` may feed TRAINING (config key extra_train).

    Every component of the path as written (directories and file name, case-insensitive; drive and
    root excluded) is checked: none may start with dev/holdout/test, have a stem ending in '_test',
    or be the AISoMe test directory. Write project-relative paths: an absolute path is checked
    component by component as well, so it is refused if any parent directory looks like an eval split.
    """
    p = Path(path)
    for part in (x.lower() for x in p.parts if x != p.anchor):
        if part.startswith(TRAIN_ONLY_FORBIDDEN) or Path(part).stem.endswith("_test") or part in TEST_DIRS:
            raise PermissionError(
                f"{path}: '{part}' names an evaluation split/directory; extra_train takes train-only files")


def file_sha256(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def frame_fingerprint(df: pd.DataFrame) -> str:
    """sha256 over sorted (id, lang, label, text) rows: exactly which data a run saw (order-free)."""
    rows = sorted(zip(df["id"].astype(str), df["lang"].astype(str), df["label"].astype(str), df["text"].astype(str)))
    return hashlib.sha256(json.dumps(rows, ensure_ascii=False).encode("utf-8")).hexdigest()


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


def load_split_frames(data_dir: Path, split: str, langs: Sequence[str], cfg: Config, *,
                      required: bool) -> tuple[pd.DataFrame, dict[str, str]]:
    """English `<split>.csv` plus `<split>_<lang>.csv` for each other lang; ({frame}, {file name: sha256}).

    `required=True` raises FileNotFoundError when a requested translation is not usable;
    otherwise it is skipped with a warning.
    """
    data_dir = Path(data_dir)
    parent_path = data_dir / f"{split}.csv"
    parent = load_labelled_split(parent_path, cfg, lang="en")
    frames, files = [parent], {parent_path.name: file_sha256(parent_path)}
    for lang in langs:
        if lang == "en":
            continue
        path = data_dir / f"{split}_{lang}.csv"
        df, note = load_translated_split(path, parent, lang, cfg)
        if df is None:
            if required:
                raise FileNotFoundError(f"{split} translation for {lang!r} not usable: {note}")
            logging.getLogger(__name__).warning("skipping %s (%s)", path.name, note)
            continue
        frames.append(df)
        files[path.name] = file_sha256(path)
    return pd.concat(frames, ignore_index=True), files


def load_extra_labelled(path: Path, cfg: Config) -> pd.DataFrame:
    """id, text, label (canonical), lang from one extra labelled file with its OWN lang column.

    For train-only extras (synthetic rows): every row needs a non-empty text and a lang in
    TRAIN_LANGS; no lang is ever guessed. Raises ValueError otherwise (and on duplicate ids).
    """
    df = load_labelled_split(path, cfg, lang="")
    df["lang"] = df["lang"].astype(str).str.strip().str.lower()
    if (df["lang"] == "").any():
        raise ValueError(f"{path}: needs a lang column with a value on every row")
    bad = sorted(set(df["lang"]) - set(TRAIN_LANGS))
    if bad:
        raise ValueError(f"{path}: lang values {bad} outside {TRAIN_LANGS}")
    if (df["text"].str.strip() == "").any():
        raise ValueError(f"{path}: {int((df['text'].str.strip() == '').sum())} rows have empty text")
    return df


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
