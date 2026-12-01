"""Inputs for a prediction run: the processed test table or any id,text CSV.

The processed table (data/processed, columns id, raw_id, lang, text; built by build_tables.py) is
used as it is: its text is already cleaned and lang / raw_id are given. An arbitrary CSV only needs
an id and a text column (names configurable). Then:
  - raw_id (the id written to submission files) defaults to id;
  - lang, when absent, is detected from the script with stance.normalize.detect_script:
    Devanagari -> hi, Bengali -> bn, and a mixed-script text whose only Indic script is one of
    those maps to that language (e.g. a Hindi comment with English words). Latin-only (Romanized or
    English), other, empty or two-Indic-script texts are left undetermined (lang = the configured
    fallback, 'und' by default). Each row records lang_source given / detected / undetected;
  - text is cleaned with stance.normalize.clean_text (the training cleaning), because such a file
    has not been through build_tables.py. clean_text can be forced on or off.
The language only groups rows for reporting and per-language submission files; the prompt does
not use it, so a wrong or undetermined language cannot change a prediction.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import pandas as pd

from stance.normalize import clean_text, detect_script

# The scripts that name a language here (stance.normalize.detect_script values). Romanized text
# ('latin') names no language: Hindi, Bengali and English are all written in it.
SCRIPT_LANGS = {"devanagari": "hi", "bengali": "bn"}
LANG_GIVEN, LANG_DETECTED, LANG_UNDETECTED = "given", "detected", "undetected"
OUTPUT_COLUMNS = ("id", "raw_id", "lang", "lang_source", "text")


@dataclass(frozen=True)
class InputOptions:
    id_column: str = "id"
    text_column: str = "text"
    undetected_lang: str = "und"  # ISO 639-2 'undetermined'
    clean_text: bool | None = None  # None: clean unless the file is the processed table (has lang and raw_id)
    # True only for the hosted app's input.on_duplicate_ids 'warn' (stance.serve), whose outputs keep
    # the input row order; predict_llm.py and everything keyed by id keep the default (refused).
    allow_duplicate_ids: bool = False


def lang_from_script(text: str) -> tuple[str | None, str]:
    """(language or None, script) for one text; script is stance.normalize.detect_script(text)."""
    script = detect_script(text)
    if script in SCRIPT_LANGS:
        return SCRIPT_LANGS[script], script
    if script == "mixed":
        indic = {detect_script(ch) for ch in text} & set(SCRIPT_LANGS)
        if len(indic) == 1:
            return SCRIPT_LANGS[indic.pop()], script
    return None, script


def _check_ids(ids: pd.Series, name: str, *, allow_duplicates: bool = False) -> None:
    blank = ids.str.strip() == ""
    if blank.any():
        raise ValueError(f"{name}: {int(blank.sum())} rows have no id (first at row {int(blank.idxmax())})")
    if allow_duplicates:
        return
    dupes = ids[ids.duplicated()]
    if len(dupes):
        raise ValueError(f"{name}: {len(dupes)} duplicate ids, e.g. {dupes.iat[0]!r}")


def _counts(series: pd.Series) -> dict[str, int]:
    return {str(k): int(v) for k, v in series.value_counts().sort_index().items()}


def load_prediction_inputs(path: Path, options: InputOptions = InputOptions()) -> tuple[pd.DataFrame, dict]:
    """(frame with OUTPUT_COLUMNS in file order, provenance info) for one input CSV.

    ValueError when the id or text column is missing, an id is blank or duplicated (after stripping;
    unless options.allow_duplicate_ids), or a given lang is blank. Info: rows, which columns were given, whether text was cleaned and how
    many rows cleaning changed, empty texts, lang and lang_source counts, detected scripts.
    """
    path = Path(path)
    raw = pd.read_csv(path, encoding="utf-8", dtype=str, keep_default_na=False)
    return prepare_prediction_inputs(raw, options, path.name)


def prepare_prediction_inputs(raw: pd.DataFrame, options: InputOptions, name: str) -> tuple[pd.DataFrame, dict]:
    """load_prediction_inputs for a frame already read as strings (dtype=str, keep_default_na=False).

    `name` labels error messages. The hosted app (stance.serve) passes an uploaded file through here,
    so an upload is checked, language-tagged and cleaned exactly like a file given to predict_llm.py.
    """
    missing = [c for c in (options.id_column, options.text_column) if c not in raw.columns]
    if missing:
        raise ValueError(f"{name}: missing columns {missing} (have {list(raw.columns)})")
    ids = raw[options.id_column].str.strip()
    _check_ids(ids, name, allow_duplicates=options.allow_duplicate_ids)
    has_lang, has_raw = "lang" in raw.columns, "raw_id" in raw.columns
    clean = options.clean_text if options.clean_text is not None else not (has_lang and has_raw)
    text = raw[options.text_column]
    cleaned = text.map(clean_text) if clean else text
    info = {"n_rows": len(raw), "columns": list(raw.columns), "id_column": options.id_column,
            "text_column": options.text_column, "lang_given": has_lang, "raw_id_given": has_raw,
            "text_cleaned": bool(clean), "n_text_changed_by_cleaning": int((cleaned != text).sum()),
            "n_empty_text": int((cleaned.str.strip() == "").sum())}
    if has_lang:
        lang = raw["lang"].str.strip().str.lower()
        if (lang == "").any():
            raise ValueError(f"{name}: {int((lang == '').sum())} rows have a blank lang")
        source = pd.Series(LANG_GIVEN, index=raw.index)
    else:
        found = [lang_from_script(t) for t in cleaned]
        lang = pd.Series([g or options.undetected_lang for g, _ in found], index=raw.index)
        source = pd.Series([LANG_DETECTED if g else LANG_UNDETECTED for g, _ in found], index=raw.index)
        info["scripts"] = _counts(pd.Series([s for _, s in found]))
        info["undetected_lang"] = options.undetected_lang
    raw_id = raw["raw_id"].str.strip() if has_raw else ids
    if has_raw:  # submission files are keyed by raw_id: per given language, or one file for detected ones
        groups = raw_id.groupby(lang, sort=True) if has_lang else [("all", raw_id)]
        for group, part in groups:
            _check_ids(part, f"{name} raw_id (lang {group})")
    frame = pd.DataFrame({"id": ids, "raw_id": raw_id, "lang": lang, "lang_source": source, "text": cleaned})
    info.update(lang_counts=_counts(frame["lang"]), lang_source_counts=_counts(frame["lang_source"]))
    return frame.reset_index(drop=True), info
