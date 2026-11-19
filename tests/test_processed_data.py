"""Integrity checks on the REAL step 4-6 outputs (data/processed). Skipped until they exist.

These are invariants, not results: no labels of the AISoMe test inputs exist or are read, and the
holdout is only fingerprinted (guard.final_test is never called here, so its touch count stays 0).
"""

import importlib.util
import json
from pathlib import Path

import pandas as pd
import pytest

from stance.normalize import has_mojibake
from stance.split import SPLIT_COLUMNS, load_split_frame

ROOT = Path(__file__).resolve().parents[1]
PROC = ROOT / "data" / "processed"
SPLITS = ["train", "dev", "holdout"]
pytestmark = pytest.mark.skipif(not (PROC / "holdout.csv").is_file(), reason="run scripts/make_splits.py first")


def _read(name: str) -> pd.DataFrame:
    return pd.read_csv(PROC / name, encoding="utf-8", dtype=str, keep_default_na=False)


def test_model_table_has_exactly_the_model_columns():
    assert list(_read("en_model.csv").columns) == ["id", "text", "label", "source", "group", "pool"]


def test_audit_columns_never_reach_split_files():
    for name in SPLITS:
        cols = set(_read(f"{name}.csv").columns)
        assert cols == set(SPLIT_COLUMNS)
        assert not cols & {"label_argmax", "label_majority", "gwsd_p_favour", "gwsd_p_against", "gwsd_p_none"}


def test_splits_are_disjoint_by_id_group_and_text():
    frames = {n: load_split_frame(PROC / f"{n}.csv") for n in SPLITS}
    for col in ("id", "group"):
        for i, a in enumerate(SPLITS):
            for b in SPLITS[i + 1:]:
                assert not set(frames[a][col]) & set(frames[b][col]), (col, a, b)
    texts = [set(f["text"].str.casefold()) for f in frames.values()]
    assert not (texts[0] & texts[1] or texts[0] & texts[2] or texts[1] & texts[2])


def test_dev_and_holdout_come_only_from_heldout_pool():
    model = _read("en_model.csv").set_index("id")
    for name in ("dev", "holdout"):
        assert (model.loc[load_split_frame(PROC / f"{name}.csv")["id"], "pool"] == "heldout_pool").all()
    assert (model.loc[load_split_frame(PROC / "train.csv")["id"], "pool"] == "train_pool").all()


def test_holdout_matches_the_guard_fingerprint_and_is_untouched():
    spec = importlib.util.spec_from_file_location("guard", ROOT / "ml_pipeline" / "guard.py")
    guard = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(guard)
    state = json.loads((ROOT / "ml_pipeline" / guard.STATE_FILE).read_text(encoding="utf-8"))
    holdout = load_split_frame(PROC / "holdout.csv")
    assert guard._fingerprint(holdout) == state["test_fingerprint"]
    assert state["n_test"] == len(holdout)


def test_cleaned_text_has_no_mojibake_and_no_empty_training_text():
    model = _read("en_model.csv")
    test = _read("test_inputs.csv")
    assert not model["text"].map(has_mojibake).any()
    assert not test["text"].map(has_mojibake).any()
    assert (model["text"] != "").all()
    assert list(test.columns) == ["id", "raw_id", "lang", "text", "is_blank"]
    assert (test["is_blank"] == (test["text"] == "").astype(str)).all()
    assert test.groupby("lang").size().to_dict() == {"bn": 500, "hi": 500}


def test_cleaned_tables_are_fixed_points_of_clean_text():
    # Downstream code may re-clean already-cleaned text; that must be a no-op on the real data.
    from stance.normalize import clean_text

    for name in ("en_model.csv", "test_inputs.csv"):
        text = _read(name)["text"]
        assert (text.map(clean_text) == text).all(), name
