"""Build data/interim/aisome_test_inputs.csv: the 1,000 AISoMe 2026 test INPUTS (no labels exist).

Run:
    k:\\NLP\\.venv\\Scripts\\python.exe -I -X utf8 k:\\NLP\\scripts\\prepare_test_manifest.py

Inputs only: id, text, lang, script, n_chars, n_words (+ raw_id, the organisers' ID needed for the
submission CSV). Nothing here labels, scores or tunes on these rows. The xlsx files are parsed with
the stdlib reader in scripts/inspect_external.py (openpyxl is not a project dependency) and are
never modified.

Rules:
- lang comes from the file name: "Hindi_500_test data.xlsx" -> hi, "Bangla_500_test data.xlsx" -> bn.
- Fully blank rows (no ID and empty COMMENT) are dropped; any other row with a missing ID or an
  empty comment is an error.
- id = "<lang>-<ID>" because both files number their rows 1..500; raw_id keeps the bare ID.
- text = stance.normalize.normalize(COMMENT); script = stance.normalize.detect_script(text);
  n_chars = len(text); n_words = number of whitespace-separated tokens in text.
"""
from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import pandas as pd

from stance.normalize import detect_script, normalize

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "external" / "aisome2026_test" / "raw"
FILES = {"Hindi_500_test data.xlsx": "hi", "Bangla_500_test data.xlsx": "bn"}
OUT = ROOT / "data" / "interim" / "aisome_test_inputs.csv"
COLUMNS = ["id", "text", "lang", "script", "n_chars", "n_words", "raw_id"]


def _xlsx_reader():
    spec = importlib.util.spec_from_file_location("inspect_external", ROOT / "scripts" / "inspect_external.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.read_xlsx, module.xlsx_frame


def load_file(path: Path, lang: str, stats: dict) -> pd.DataFrame:
    read_xlsx, xlsx_frame = _xlsx_reader()
    sheets = read_xlsx(path)["sheets"]
    if len(sheets) != 1:
        raise AssertionError(f"{path.name}: expected 1 sheet, found {len(sheets)}")
    df = xlsx_frame(sheets[0])
    id_col = next(c for c in df.columns if c.strip().upper() == "ID")
    text_col = next(c for c in df.columns if c.strip().upper() == "COMMENT")
    comment = df[text_col].fillna("").astype(str)
    blank = df[id_col].isna() & (comment.str.strip() == "")
    df = df.loc[~blank].reset_index(drop=True)
    comment = df[text_col].fillna("").astype(str)
    if df[id_col].isna().any() or (comment.str.strip() == "").any():
        raise AssertionError(f"{path.name}: a non-blank row has a missing ID or an empty comment")
    raw_id = df[id_col].map(lambda v: str(int(float(v))))
    if raw_id.duplicated().any():
        raise AssertionError(f"{path.name}: duplicate IDs")
    text = comment.map(normalize)
    stats[lang] = {"file": path.name, "blank_rows_dropped": int(blank.sum()), "rows": int(len(df))}
    return pd.DataFrame({
        "id": lang + "-" + raw_id,
        "text": text,
        "lang": lang,
        "script": text.map(detect_script),
        "n_chars": text.str.len().astype(int),
        "n_words": text.str.split().str.len().astype(int),
        "raw_id": raw_id,
    })


def main() -> int:
    stats: dict = {}
    frames = [load_file(RAW / name, lang, stats) for name, lang in FILES.items()]
    out = pd.concat(frames, ignore_index=True)[COLUMNS]
    if out["id"].duplicated().any():
        raise AssertionError("duplicate ids")
    for lang, g in out.groupby("lang", sort=False):
        stats[lang]["script"] = {k: int(v) for k, v in g["script"].value_counts().items()}
        stats[lang]["n_chars_min_median_max"] = [int(g.n_chars.min()), float(g.n_chars.median()), int(g.n_chars.max())]
        stats[lang]["n_words_min_median_max"] = [int(g.n_words.min()), float(g.n_words.median()), int(g.n_words.max())]
        stats[lang]["empty_after_normalize"] = int((g["text"] == "").sum())
    OUT.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(OUT, index=False, encoding="utf-8")
    print(json.dumps(stats, indent=1, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
