"""Checks on data/processed/dev_dhoroni_bn.csv (built by scripts/build_dhoroni_dev.py).

Two kinds of test:
- integrity checks on the REAL output file, skipped until the builder has been run;
- unit tests of the builder on a tiny SYNTHETIC table (made-up rows, never reported as results).
"""

import hashlib
import importlib.util
import json
import re
from pathlib import Path

import pandas as pd
import pytest

from stance.labels import AGAINST, FAVOUR, NONE
from stance.normalize import clean_text
from stance.split_files import load_labelled_split

ROOT = Path(__file__).resolve().parents[1]
CSV = ROOT / "data" / "processed" / "dev_dhoroni_bn.csv"
STATS = ROOT / "data" / "processed" / "dev_dhoroni_bn.stats.json"
ID_PATTERN = re.compile(r"dhoroni:\d+")
real_file = pytest.mark.skipif(not (CSV.is_file() and STATS.is_file()),
                               reason="run scripts/build_dhoroni_dev.py first")


def _builder():
    spec = importlib.util.spec_from_file_location("build_dhoroni_dev", ROOT / "scripts" / "build_dhoroni_dev.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _read() -> pd.DataFrame:
    return pd.read_csv(CSV, encoding="utf-8", dtype=str, keep_default_na=False)


def _stats() -> dict:
    return json.loads(STATS.read_text(encoding="utf-8"))


# ------------------------------------------------------------------ real output file


@real_file
def test_schema_is_exactly_id_text_label_lang_and_lang_is_bn():
    df = _read()
    assert list(df.columns) == ["id", "text", "label", "lang"]
    assert (df["lang"] == "bn").all()


@real_file
def test_labels_are_canonical():
    assert set(_read()["label"]) <= {FAVOUR, AGAINST, NONE}


@real_file
def test_ids_are_unique_and_well_formed():
    ids = _read()["id"]
    assert not ids.duplicated().any()
    assert ids.map(lambda s: bool(ID_PATTERN.fullmatch(s))).all()  # also excludes '#', the translation suffix


@real_file
def test_no_empty_text():
    assert (_read()["text"].str.strip() != "").all()


@real_file
def test_label_counts_and_rows_match_stats():
    df, stats = _read(), _stats()
    assert len(df) == stats["rows"] == stats["rules"][-1]["rows_after"]
    counts = {lab: int((df["label"] == lab).sum()) for lab in (FAVOUR, AGAINST, NONE)}
    assert counts == stats["label_counts"]
    assert stats["output"]["csv_sha256"] == hashlib.sha256(CSV.read_bytes()).hexdigest()


@real_file
def test_text_is_a_fixed_point_of_clean_text():
    text = _read()["text"]
    assert (text.map(clean_text) == text).all()


@real_file
def test_loads_through_the_data_contract_loader(cfg):
    df = load_labelled_split(CSV, cfg, lang="bn")
    assert len(df) == len(_read())
    assert (df["lang"] == "bn").all()


# ------------------------------------------------------------------ builder on a SYNTHETIC table


def _synthetic_table() -> tuple[pd.DataFrame, dict[str, str]]:
    rows = [
        ("ID-1.txt", "Climate Change", "Positive", "synthetic climate article one"),
        ("ID-2.txt", "Global Warming", "Negative", "synthetic article two"),
        ("ID-3.txt", " Climate  Change ", "Neutral", "synthetic article three"),
        ("ID-4.txt", "Climate Change", "Problematic", "synthetic article four"),
        ("ID-5.txt", "Air Pollution", "Positive", "synthetic off-focus article"),
        ("ID-6.txt", "Climate Change", "Positive", "   \n "),
        ("ID-7.txt", "Climate Change", "Positive", "synthetic   climate article one"),  # dup after cleaning
    ]
    table = pd.DataFrame([r[:3] for r in rows], columns=["File", "Focus", "Stance Detection"])
    return table, {r[0]: r[3] for r in rows}


def test_build_applies_focus_stance_empty_and_duplicate_rules():
    b = _builder()
    table, texts = _synthetic_table()
    out, stats = b.build(table, read=texts.__getitem__)
    assert list(out.columns) == ["id", "text", "label", "lang"]
    assert out["id"].tolist() == ["dhoroni:1", "dhoroni:2", "dhoroni:3"]
    assert out["label"].tolist() == [FAVOUR, AGAINST, NONE]
    assert [r["rows_after"] for r in stats["rules"]] == [7, 6, 5, 4, 4, 3]
    assert stats["rules"][2]["removed_ids"] == ["dhoroni:4"]
    assert stats["rules"][3]["removed_ids"] == ["dhoroni:6"]
    assert stats["rules"][5]["removed_ids"] == ["dhoroni:7"]
    assert stats["label_counts"] == {FAVOUR: 1, AGAINST: 1, NONE: 1}
    assert stats["empty_articles"] == {"all_rows": 1, "all_rows_by_stance": {"Positive": 1},
                                       "in_climate_focus": 1, "in_climate_focus_ids": ["dhoroni:6"]}


def test_build_raises_on_unknown_stance_value():
    b = _builder()
    table, texts = _synthetic_table()
    table.loc[0, "Stance Detection"] = "Supportive"
    with pytest.raises(ValueError, match="unknown"):
        b.build(table, read=texts.__getitem__)


def test_build_raises_when_a_duplicate_text_disagrees_on_label():
    b = _builder()
    table, texts = _synthetic_table()
    table.loc[6, "Stance Detection"] = "Negative"
    with pytest.raises(ValueError, match="different labels"):
        b.build(table, read=texts.__getitem__)


@pytest.mark.parametrize("name", ["../secret.txt", "ID-1.csv", "ID-x.txt", "dataset_files/ID-1.txt"])
def test_article_names_are_validated_before_any_file_access(name):
    b = _builder()
    with pytest.raises(ValueError):
        b.read_article(name)


def test_chars_to_sentence_end_counts_through_the_kth_danda():
    b = _builder()
    text = "ab। cd? ef! gh"
    assert b.chars_to_sentence_end(text, 1) == 3
    assert b.chars_to_sentence_end(text, 3) == 11
    assert b.chars_to_sentence_end(text, 4) is None
