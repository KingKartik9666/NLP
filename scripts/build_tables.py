"""Pipeline steps 4 (cleaning) and 5 (engineering): build the model-ready tables.

Run:
    k:\\NLP\\.venv\\Scripts\\python.exe -X utf8 k:\\NLP\\scripts\\build_tables.py

Deterministic, no fitting, no randomness. Raw files are only read. Inputs:
    data/interim/train_en.csv             row set, labels, flags and groups from step 1 (kept as is)
    raw GWSD / SemEval text               re-read with scripts/prepare_train.py's loaders, because
                                          mojibake must be repaired BEFORE normalize (see below)
    raw AISoMe xlsx                       read with scripts/inspect_external.py's stdlib reader
Writes (data/processed/):
    en_model.csv      id,text,label,source,group,pool    (the only table models may read)
    en_audit.csv      target-derived and bookkeeping columns, joined by id; NEVER a feature source
    test_inputs.csv   id,raw_id,lang,text,is_blank        (AISoMe inputs; no labels exist)
    cleaning_log.csv  every row whose text the cleaning changed: before / after
    build_tables.stats.json  every count printed below

Cleaning (step 4) = stance.normalize.clean_text, the same function for train and test:
unescape_ooxml -> repair_mojibake -> strip_mojibake_residue -> normalize. SemEval rows get '#SemST' removed before it,
as in step 1. The repair must see the raw text: normalize collapses whitespace, and NBSP (byte
0xA0) is both whitespace and a UTF-8 continuation byte, so 'Â\\xa0' would be split first.
Rows are deleted only if the cleaned text is empty.
"""
from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import pandas as pd

from stance.normalize import (clean_text, has_mojibake, normalize, repair_mojibake, strip_mojibake_residue,
                              unescape_ooxml)

ROOT = Path(__file__).resolve().parents[1]
INTERIM = ROOT / "data" / "interim" / "train_en.csv"
OUT = ROOT / "data" / "processed"
MODEL_COLUMNS = ["id", "text", "label", "source", "group", "pool"]
AUDIT_COLUMNS = ["id", "raw_id", "label_argmax", "label_majority", "gwsd_p_favour", "gwsd_p_against",
                 "gwsd_p_none", "gwsd_heldout", "semeval_split", "gwsd_round_batch", "group_step1"]
TEST_COLUMNS = ["id", "raw_id", "lang", "text", "is_blank"]


def _module(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _stages(before: pd.Series) -> tuple[pd.Series, pd.Series, pd.Series, pd.Series]:
    """clean_text's stages, kept apart so each one's effect can be counted."""
    unescaped = before.map(unescape_ooxml)
    repaired = unescaped.map(repair_mojibake)
    stripped = repaired.map(strip_mojibake_residue)
    cleaned = stripped.map(normalize)
    if not (cleaned == before.map(clean_text)).all():
        raise AssertionError("clean_text is not unescape -> repair -> strip -> normalize")
    return unescaped, repaired, stripped, cleaned


def _needs_cleaning(before: pd.Series) -> pd.Series:
    return before.map(has_mojibake) | (before.map(unescape_ooxml) != before)


def _counts(frame: pd.DataFrame, by: str, before: pd.Series, unescaped: pd.Series, after_repair: pd.Series,
            after_strip: pd.Series, cleaned: pd.Series) -> dict:
    out = {}
    for key, idx in frame.groupby(by).groups.items():
        out[str(key)] = {
            "rows": int(len(idx)),
            "rows_with_mojibake_before": int(before[idx].map(has_mojibake).sum()),
            "rows_changed_by_ooxml_unescape": int((unescaped[idx] != before[idx]).sum()),
            "rows_changed_by_repair": int((after_repair[idx] != unescaped[idx]).sum()),
            "rows_changed_by_residue_strip": int((after_strip[idx] != after_repair[idx]).sum()),
            "rows_with_mojibake_after": int(cleaned[idx].map(has_mojibake).sum()),
            "rows_text_changed_vs_plain_normalize": int((cleaned[idx] != before[idx].map(normalize)).sum()),
            "rows_empty_after_cleaning": int((cleaned[idx] == "").sum()),
        }
    return out


# ------------------------------------------------------------------ train (English)
def raw_train_text() -> pd.DataFrame:
    """id -> raw text as step 1 read it (SemEval: '#SemST' already replaced by a space)."""
    pt = _module("prepare_train", ROOT / "scripts" / "prepare_train.py")
    from stance.config import load_config
    cfg = load_config(pt.CONFIG)
    gwsd = pt.load_gwsd({})
    sem = pt.load_semeval({}, cfg)
    sem["text_raw"] = sem["text_raw"].map(lambda t: pt.SEMST.sub(" ", t))
    return pd.concat([gwsd, sem], ignore_index=True)[["id", "text_raw"]]


def build_train(stats: dict, log_rows: list) -> pd.DataFrame:
    interim = pd.read_csv(INTERIM, encoding="utf-8", dtype=str, keep_default_na=False)
    raw = raw_train_text().set_index("id")["text_raw"]
    missing = sorted(set(interim["id"]) - set(raw.index))
    if missing:
        raise AssertionError(f"{len(missing)} interim ids not found in the raw sources: {missing[:5]}")
    before = interim["id"].map(raw)
    # Step 1's text must be exactly normalize(raw): proves the join is right before anything changes.
    if not (before.map(normalize) == interim["text"]).all():
        raise AssertionError("interim text != normalize(raw text) for some rows")
    unescaped, after_repair, after_strip, cleaned = _stages(before)
    clean_rows = ~_needs_cleaning(before)
    if not (cleaned[clean_rows] == interim.loc[clean_rows, "text"]).all():
        raise AssertionError("cleaning changed a row that had no mojibake or OOXML escape")
    stats["train_cleaning"] = _counts(interim, "source", before, unescaped, after_repair, after_strip, cleaned)
    changed = cleaned != interim["text"]
    for i in interim.index[changed]:
        log_rows.append({"id": interim.at[i, "id"], "table": "en", "text_before": interim.at[i, "text"],
                         "text_after": cleaned[i]})

    df = interim.assign(text=cleaned)
    empty = df["text"] == ""
    stats["train_rows_deleted_empty_after_cleaning"] = df.loc[empty, "id"].tolist()
    df = df.loc[~empty].reset_index(drop=True)

    # Groups: recompute step 1's near-duplicate key on the CLEANED text and compare partitions.
    near_dup_key = _module("eda01", ROOT / "ml_pipeline" / "01_eda.py").near_dup_key
    keys = df["text"].map(near_dup_key)
    keys = keys.where(keys != "", "__row__" + df["id"])
    new_codes = pd.Series(pd.factorize(keys)[0], index=df.index)
    old_codes = pd.Series(pd.factorize(df["group"])[0], index=df.index)
    same_partition = bool((new_codes.groupby(old_codes).nunique() == 1).all()
                          and (old_codes.groupby(new_codes).nunique() == 1).all())
    stats["groups_same_partition_after_cleaning"] = same_partition
    df["group_step1"] = df["group"]
    if not same_partition:  # repair surfaced new near-duplicates: use the recomputed clusters
        df["group"] = [f"c{c:05d}" for c in new_codes]
    casefold = df["text"].str.casefold()
    dup = casefold.duplicated(keep=False)
    stats["normalized_text_duplicate_rows_after_cleaning"] = df.loc[dup, ["id", "source"]].to_dict("records")

    heldout = (df["gwsd_heldout"] == "True") | (df["semeval_split"] == "test")
    df["pool"] = heldout.map({True: "heldout_pool", False: "train_pool"})
    stats["pool_x_source_x_label"] = {
        f"{p}|{s}": {k: int(v) for k, v in g["label"].value_counts().items()}
        for (p, s), g in df.groupby(["pool", "source"])}
    stats["pool_rows"] = {k: int(v) for k, v in df["pool"].value_counts().items()}
    return df


# ------------------------------------------------------------------ test inputs (AISoMe hi/bn)
def build_test(stats: dict, log_rows: list) -> pd.DataFrame:
    pm = _module("prepare_test_manifest", ROOT / "scripts" / "prepare_test_manifest.py")
    read_xlsx, xlsx_frame = pm._xlsx_reader()
    frames, raws = [], []
    stats["test_trailing_rows_without_id_or_comment"] = {}
    for name, lang in pm.FILES.items():
        sheet = read_xlsx(pm.RAW / name)["sheets"]
        if len(sheet) != 1:
            raise AssertionError(f"{name}: expected 1 sheet")
        df = xlsx_frame(sheet[0])
        id_col = next(c for c in df.columns if c.strip().upper() == "ID")
        text_col = next(c for c in df.columns if c.strip().upper() == "COMMENT")
        comment = df[text_col].fillna("").astype(str)
        no_item = df[id_col].isna() & (comment.str.strip() == "")
        # These are spreadsheet rows after the last item: no ID, no comment, nothing to predict.
        if no_item.any() and df.index[no_item].min() <= df.index[~no_item].max():
            raise AssertionError(f"{name}: a row without ID/comment sits between items")
        stats["test_trailing_rows_without_id_or_comment"][lang] = int(no_item.sum())
        df, comment = df.loc[~no_item].reset_index(drop=True), comment[~no_item].reset_index(drop=True)
        if df[id_col].isna().any():
            raise AssertionError(f"{name}: an item has no ID")
        raw_id = df[id_col].map(lambda v: str(int(float(v))))
        frames.append(pd.DataFrame({"id": lang + "-" + raw_id, "raw_id": raw_id, "lang": lang}))
        raws.append(comment)
    out = pd.concat(frames, ignore_index=True)
    before = pd.concat(raws, ignore_index=True)
    unescaped, after_repair, after_strip, out["text"] = _stages(before)
    out["is_blank"] = out["text"] == ""
    if out["id"].duplicated().any():
        raise AssertionError("duplicate test ids")
    stats["test_cleaning"] = _counts(out, "lang", before, unescaped, after_repair, after_strip, out["text"])
    stats["test_rows"] = {k: int(v) for k, v in out["lang"].value_counts().items()}
    stats["test_is_blank"] = {k: int(v) for k, v in out.groupby("lang")["is_blank"].sum().items()}

    # Same item set as step 1's manifest, and only damaged rows changed.
    manifest = pd.read_csv(ROOT / "data" / "interim" / "aisome_test_inputs.csv", dtype=str, keep_default_na=False)
    if sorted(manifest["id"]) != sorted(out["id"]):
        raise AssertionError("test ids differ from data/interim/aisome_test_inputs.csv")
    old = out["id"].map(manifest.set_index("id")["text"])
    changed = out["text"] != old
    if (changed & ~_needs_cleaning(before)).any():
        raise AssertionError("cleaning changed a test row that had no mojibake or OOXML escape")
    for i in out.index[changed]:
        log_rows.append({"id": out.at[i, "id"], "table": "test", "text_before": old[i], "text_after": out.at[i, "text"]})
    return out[TEST_COLUMNS]


def main() -> int:
    stats: dict = {}
    log_rows: list = []
    train = build_train(stats, log_rows)
    test = build_test(stats, log_rows)
    leak = {"label_argmax", "label_majority", "gwsd_p_favour", "gwsd_p_against", "gwsd_p_none"}
    if leak & set(MODEL_COLUMNS):
        raise AssertionError("target-derived column in the model table")
    if train["id"].duplicated().any():
        raise AssertionError("duplicate ids in en_model")
    OUT.mkdir(parents=True, exist_ok=True)
    train[MODEL_COLUMNS].to_csv(OUT / "en_model.csv", index=False, encoding="utf-8")
    train[AUDIT_COLUMNS].to_csv(OUT / "en_audit.csv", index=False, encoding="utf-8")
    test.to_csv(OUT / "test_inputs.csv", index=False, encoding="utf-8")
    pd.DataFrame(log_rows, columns=["id", "table", "text_before", "text_after"]).to_csv(
        OUT / "cleaning_log.csv", index=False, encoding="utf-8")
    (OUT / "build_tables.stats.json").write_text(json.dumps(stats, indent=1, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(stats, indent=1, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
