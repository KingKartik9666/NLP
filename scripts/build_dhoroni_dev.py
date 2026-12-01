"""Build the Bengali real-domain proxy dev slice `dhoroni_bn` from Dhoroni (Wasi et al., 2024).

Run:
    k:\\NLP\\.venv\\Scripts\\python.exe -I -X utf8 k:\\NLP\\scripts\\build_dhoroni_dev.py

Reads (never writes) data/external/dhoroni/extracted/dataset.csv and dataset_files/ID-*.txt.
Writes data/processed/dev_dhoroni_bn.csv (id, text, label, lang) and dev_dhoroni_bn.stats.json.

Columns used (verified against the table): `Focus` = article topic, `Stance Detection` = stance,
`File` = article file name. Rules, in order (row counts after each rule are in the stats file):
  1. keep Focus in {Climate Change, Global Warming} (whitespace-collapsed exact match);
  2. drop Stance `Problematic`; map Positive -> FAVOUR, Negative -> AGAINST, Neutral -> NONE
     (the label mapping is only defensible inside the climate Focus; see data/external/dhoroni/SOURCE.md);
  3. drop articles whose raw file is empty or whitespace-only;
  4. apply stance.normalize.clean_text, drop rows that are empty after cleaning;
  5. drop exact duplicate cleaned texts with the same label; raise if a duplicate disagrees on label.
Full article text is kept (no truncation; downstream truncates). The stats file reports the
character-length distribution of the cleaned text, overall and per label, so the truncation choice
can be made knowingly. ids are 'dhoroni:<n>' where `File` is 'ID-<n>.txt'.

This slice is reported separately as `dhoroni_bn` and is never merged into the selection dev or train.
Articles are news, not comments, and Bengali only; AGAINST is tiny, so its per-class metrics are noisy.
"""
from __future__ import annotations

import hashlib
import json
import re
import sys
import unicodedata
from collections.abc import Callable
from pathlib import Path

import pandas as pd

from stance.labels import AGAINST, FAVOUR, NONE
from stance.normalize import clean_text

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "data" / "external" / "dhoroni" / "extracted"
TABLE = SRC / "dataset.csv"
ARTICLES = SRC / "dataset_files"
OUT_CSV = ROOT / "data" / "processed" / "dev_dhoroni_bn.csv"
OUT_STATS = OUT_CSV.with_suffix(".stats.json")

OUT_COLUMNS = ["id", "text", "label", "lang"]
LABELS = (FAVOUR, AGAINST, NONE)
LANG = "bn"
ID_PREFIX = "dhoroni:"
FILE_COL = "File"
FOCUS_COL = "Focus"
STANCE_COL = "Stance Detection"
CLIMATE_FOCUS = ("Climate Change", "Global Warming")
STANCE_MAP = {"Positive": FAVOUR, "Negative": AGAINST, "Neutral": NONE}
STANCE_DROP = ("Problematic",)
FILE_RE = re.compile(r"ID-(\d+)\.txt")

QUANTILES = (0.10, 0.25, 0.50, 0.75, 0.90, 0.95, 0.99)
LENGTH_THRESHOLDS = (500, 1000, 2000, 4000)
# Sentence end for the prefix-length report only: danda, '?' or '!' followed by whitespace or the end.
SENTENCE_END = re.compile(r"[\u0964?!](?=\s|$)")
PREFIX_SENTENCES = 3


def norm_category(value: str) -> str:
    """Strip and collapse inner whitespace of a category value ('Environmental  Protection')."""
    return " ".join(str(value).split())


def article_id(file_name: str) -> str:
    """'ID-3451.txt' -> 'dhoroni:3451'; ValueError for any other shape."""
    match = FILE_RE.fullmatch(file_name)
    if not match:
        raise ValueError(f"unexpected {FILE_COL} value {file_name!r}; expected ID-<digits>.txt")
    return ID_PREFIX + match.group(1)


def read_article(file_name: str, root: Path = ARTICLES) -> str:
    """Strict UTF-8 text of one article; the name is validated before it touches the file system."""
    article_id(file_name)
    path = (root / file_name).resolve()
    if path.parent != root.resolve():
        raise ValueError(f"{file_name!r} resolves outside {root}")
    return path.read_text(encoding="utf-8")


def map_stance(value: str) -> str | None:
    """Dhoroni stance -> project label; None for a dropped value; ValueError for an unknown one."""
    key = norm_category(value)
    if key in STANCE_DROP:
        return None
    if key not in STANCE_MAP:
        raise ValueError(f"unknown {STANCE_COL} value {value!r}; known: {sorted(STANCE_MAP) + list(STANCE_DROP)}")
    return STANCE_MAP[key]


def length_stats(lengths: pd.Series) -> dict:
    """Character-length summary: n, min, quantiles, max, mean, share of rows above each threshold."""
    if lengths.empty:
        return {"n": 0}
    stats = {"n": int(len(lengths)), "min": int(lengths.min())}
    stats.update({f"p{round(q * 100)}": round(float(lengths.quantile(q)), 1) for q in QUANTILES})
    stats.update({"max": int(lengths.max()), "mean": round(float(lengths.mean()), 1)})
    stats["share_over_chars"] = {str(t): round(float((lengths > t).mean()), 4) for t in LENGTH_THRESHOLDS}
    return stats


def chars_to_sentence_end(text: str, k: int) -> int | None:
    """Characters up to and including the k-th sentence end, or None if the text has fewer than k."""
    for i, match in enumerate(SENTENCE_END.finditer(text), start=1):
        if i == k:
            return match.end()
    return None


def _counts(values: pd.Series) -> dict[str, int]:
    return {str(k): int(v) for k, v in values.value_counts().items()}


def _label_counts(labels: pd.Series) -> dict[str, int]:
    return {lab: int((labels == lab).sum()) for lab in LABELS}


def build(table: pd.DataFrame, read: Callable[[str], str] = read_article) -> tuple[pd.DataFrame, dict]:
    """Apply the five rules to the Dhoroni table; return (id,text,label,lang frame, stats)."""
    missing = [c for c in (FILE_COL, FOCUS_COL, STANCE_COL) if c not in table.columns]
    if missing:
        raise ValueError(f"Dhoroni table lacks columns {missing}; has {list(table.columns)}")
    if table[FILE_COL].duplicated().any():
        raise ValueError(f"duplicate {FILE_COL} values in the Dhoroni table")

    df = table[[FILE_COL, FOCUS_COL, STANCE_COL]].copy()
    df["id"] = df[FILE_COL].map(article_id)
    df["focus"] = df[FOCUS_COL].map(norm_category)
    df["stance"] = df[STANCE_COL].map(norm_category)
    df["label"] = df["stance"].map(map_stance)  # raises on an unknown stance anywhere in the table
    df["raw"] = df[FILE_COL].map(read)
    df["raw_empty"] = df["raw"].str.strip() == ""

    in_focus = df["focus"].isin(CLIMATE_FOCUS)
    stats: dict = {
        "columns_used": {"file": FILE_COL, "focus": FOCUS_COL, "stance": STANCE_COL},
        "climate_focus_values": list(CLIMATE_FOCUS),
        "stance_map": dict(STANCE_MAP),
        "stance_dropped": list(STANCE_DROP),
        "value_counts_used": {
            "focus_all_rows": _counts(df[FOCUS_COL]),
            "stance_all_rows": _counts(df[STANCE_COL]),
            "stance_in_climate_focus": _counts(df.loc[in_focus, "stance"]),
            "focus_in_climate_focus": _counts(df.loc[in_focus, "focus"]),
        },
        "empty_articles": {
            "all_rows": int(df["raw_empty"].sum()),
            "all_rows_by_stance": _counts(df.loc[df["raw_empty"], "stance"]),
            "in_climate_focus": int((df["raw_empty"] & in_focus).sum()),
            "in_climate_focus_ids": df.loc[df["raw_empty"] & in_focus, "id"].tolist(),
        },
    }

    rules: list[dict] = [{"rule": "0 all rows", "rows_after": int(len(df)), "stance_counts": _counts(df["stance"])}]

    def apply(name: str, frame: pd.DataFrame, keep: pd.Series, list_removed: bool = True) -> pd.DataFrame:
        kept = frame.loc[keep]
        entry = {"rule": name, "rows_before": int(len(frame)), "rows_after": int(len(kept)),
                 "removed": int(len(frame) - len(kept)), "stance_counts": _counts(kept["stance"])}
        if list_removed:
            entry["removed_ids"] = frame.loc[~keep, "id"].tolist()
        rules.append(entry)
        return kept

    df = apply("1 Focus in climate_focus_values", df, df["focus"].isin(CLIMATE_FOCUS), list_removed=False)
    df = apply("2 drop stance_dropped (Problematic)", df, df["label"].notna())
    df = apply("3 drop empty raw article", df, ~df["raw_empty"])
    df = df.assign(text=df["raw"].map(clean_text))
    collapsed = df["raw"].map(lambda s: " ".join(s.split()))
    nfc = collapsed.map(lambda s: unicodedata.normalize("NFC", s))
    stats["clean_text_changes"] = {
        "note": "Bengali nukta letters (e.g. U+09DF) are NFC composition exclusions, so NFC rewrites most articles",
        "rows_changed_beyond_whitespace": int((df["text"] != collapsed).sum()),
        "rows_changed_by_nfc": int((nfc != collapsed).sum()),
        "rows_changed_beyond_nfc_and_whitespace": int((df["text"] != nfc).sum()),
    }
    df = apply("4 drop empty after clean_text", df, df["text"] != "")

    dup = df["text"].duplicated(keep=False)
    conflicts = df.loc[dup].groupby("text")["label"].nunique()
    if (conflicts > 1).any():
        bad = df.loc[df["text"].isin(conflicts[conflicts > 1].index), "id"].tolist()
        raise ValueError(f"identical cleaned text with different labels: {bad}")
    df = apply("5 drop exact duplicate cleaned text (same label)", df, ~df["text"].duplicated(keep="first"))

    out = pd.DataFrame({"id": df["id"], "text": df["text"], "label": df["label"], "lang": LANG})
    out = out.reset_index(drop=True)[OUT_COLUMNS]

    lengths = out["text"].str.len()
    prefix = out["text"].map(lambda t: chars_to_sentence_end(t, PREFIX_SENTENCES))
    stats["rules"] = rules
    stats["rows"] = int(len(out))
    stats["label_counts"] = _label_counts(out["label"])
    stats["char_length"] = {
        "unit": "Unicode code points of the cleaned text (what downstream sees), not tokens",
        "all": length_stats(lengths),
        "by_label": {lab: length_stats(lengths[out["label"] == lab]) for lab in LABELS},
    }
    stats["chars_to_end_of_sentence"] = {
        "k": PREFIX_SENTENCES,
        "definition": "chars up to and including the k-th danda (U+0964), '?' or '!' followed by whitespace or end",
        "rows_with_fewer_than_k_sentence_ends": int(prefix.isna().sum()),
        "rows_with_k_sentence_ends": length_stats(prefix.dropna().astype(int)),
    }
    return out, stats


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _rel(path: Path) -> str:
    return path.relative_to(ROOT).as_posix()


def _print_summary(stats: dict) -> None:
    used = stats["value_counts_used"]
    print(f"Value counts used ({FOCUS_COL!r}, all rows): {json.dumps(used['focus_all_rows'])}")
    print(f"Value counts used ({STANCE_COL!r}, all rows): {json.dumps(used['stance_all_rows'])}")
    print(f"Value counts used ({STANCE_COL!r}, Focus in {list(CLIMATE_FOCUS)}): {json.dumps(used['stance_in_climate_focus'])}")
    print(f"Focus split inside the climate subset: {json.dumps(used['focus_in_climate_focus'])}")
    emp = stats["empty_articles"]
    print(f"Empty articles: {emp['all_rows']} in all rows {json.dumps(emp['all_rows_by_stance'])}; "
          f"{emp['in_climate_focus']} in the climate subset {emp['in_climate_focus_ids']}")
    for r in stats["rules"]:
        before = f"{r['rows_before']} -> " if "rows_before" in r else ""
        print(f"  rule {r['rule']}: {before}{r['rows_after']} rows; stance {json.dumps(r['stance_counts'])}")
    print(f"Final rows {stats['rows']}; labels {json.dumps(stats['label_counts'])}")
    allc = stats["char_length"]["all"]
    print("Chars (cleaned): " + ", ".join(f"{k} {allc[k]}" for k in ("min", "p25", "p50", "p75", "p90", "p95", "max", "mean"))
          + f"; share over {json.dumps(allc['share_over_chars'])}")
    for lab, s in stats["char_length"]["by_label"].items():
        print(f"  {lab}: n {s['n']}, median {s.get('p50')}, p90 {s.get('p90')}")


def main() -> int:
    table = pd.read_csv(TABLE, encoding="utf-8", dtype=str, keep_default_na=False)
    out, stats = build(table)
    OUT_CSV.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(OUT_CSV, index=False, encoding="utf-8")
    stats = {
        "source": {
            "dataset": "Dhoroni (Wasi et al., 2024), MIT; Zenodo 10.5281/zenodo.13695110",
            "table": _rel(TABLE),
            "table_sha256": _sha256(TABLE),
            "articles_dir": _rel(ARTICLES),
            "table_rows": int(len(table)),
        },
        "built_by": "scripts/build_dhoroni_dev.py",
        "use": "separate real-domain slice dhoroni_bn; never merged into train or the selection dev",
        **stats,
        "output": {"csv": _rel(OUT_CSV), "csv_sha256": _sha256(OUT_CSV), "columns": OUT_COLUMNS},
    }
    OUT_STATS.write_text(json.dumps(stats, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    _print_summary(stats)
    print(f"Wrote {_rel(OUT_CSV)} and {_rel(OUT_STATS)}")
    return 0


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    raise SystemExit(main())
