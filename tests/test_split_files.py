"""Loading English splits and (possibly half-written) translated copies. SYNTHETIC files only."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest

from stance.config import Config
from stance.split_files import (
    assert_allowed,
    file_sha256,
    load_labelled_split,
    load_translated_split,
)


def _write(path: Path, rows: list[dict]) -> Path:
    pd.DataFrame(rows).to_csv(path, index=False, encoding="utf-8")
    return path


@pytest.fixture
def parent_csv(tmp_path: Path) -> Path:
    return _write(
        tmp_path / "dev.csv",
        [
            {"id": "s:1", "text": "warming is real", "label": "FAVOUR", "source": "s", "group": "g1"},
            {"id": "s:2", "text": "hoax", "label": "AGAINST", "source": "s", "group": "g2"},
            {"id": "s:3", "text": "None", "label": "none", "source": "s", "group": "g3"},
        ],
    )


def test_english_split_gets_lang_en_and_canonical_labels(parent_csv: Path, cfg: Config) -> None:
    df = load_labelled_split(parent_csv, cfg)
    assert list(df.columns) == ["id", "text", "label", "lang"]
    assert df["lang"].tolist() == ["en"] * 3
    assert df["label"].tolist() == ["FAVOUR", "AGAINST", "NONE"]
    assert df.loc[2, "text"] == "None"  # no NA parsing


def test_text_is_used_as_is(tmp_path: Path, cfg: Config) -> None:
    p = _write(tmp_path / "train.csv", [{"id": "a", "text": "Sooooo  hot http://x.y", "label": "FAVOUR"}])
    assert load_labelled_split(p, cfg).loc[0, "text"] == "Sooooo  hot http://x.y"


@pytest.mark.parametrize("name", ["holdout.csv", "holdout_hi.csv", "test_en.csv", "test_inputs.csv"])
def test_holdout_and_test_files_are_refused(tmp_path: Path, name: str, cfg: Config) -> None:
    with pytest.raises(PermissionError):
        assert_allowed(tmp_path / name)
    with pytest.raises(PermissionError):
        load_labelled_split(tmp_path / name, cfg)


def test_complete_translation_is_accepted_with_parent_labels(parent_csv: Path, tmp_path: Path, cfg: Config) -> None:
    parent = load_labelled_split(parent_csv, cfg)
    tr = _write(
        tmp_path / "dev_hi.csv",
        [{"id": f"s:{i}#hi", "text": f"hi text {i}", "lang": "hi"} for i in (3, 1, 2)],
    )
    df, note = load_translated_split(tr, parent, "hi", cfg)
    assert note == "ok"
    assert df is not None
    assert df["id"].tolist() == ["s:3#hi", "s:1#hi", "s:2#hi"]
    assert df["label"].tolist() == ["NONE", "FAVOUR", "AGAINST"]
    assert set(df["lang"]) == {"hi"}


def test_missing_translation_is_skipped(parent_csv: Path, tmp_path: Path, cfg: Config) -> None:
    parent = load_labelled_split(parent_csv, cfg)
    df, note = load_translated_split(tmp_path / "dev_bn.csv", parent, "bn", cfg)
    assert df is None and "missing" in note


def test_partial_translation_is_skipped(parent_csv: Path, tmp_path: Path, cfg: Config) -> None:
    parent = load_labelled_split(parent_csv, cfg)
    tr = _write(tmp_path / "dev_hi.csv", [{"id": "s:1#hi", "text": "x", "lang": "hi"}])
    df, note = load_translated_split(tr, parent, "hi", cfg)
    assert df is None and "incomplete" in note and "1 of 3" in note


@pytest.mark.parametrize(
    "tail",
    [
        's:3#hi,"unterminated',  # writer stopped inside a quoted field -> pandas ParserError
        "s:3#hi,c,NONE,s",  # writer stopped mid-row -> trailing fields (lang) read as ''
    ],
)
def test_half_written_row_is_skipped_not_raised(parent_csv: Path, tmp_path: Path, cfg: Config, tail: str) -> None:
    parent = load_labelled_split(parent_csv, cfg)
    tr = tmp_path / "dev_hi.csv"
    tr.write_text(
        "id,text,label,source,group,lang\ns:1#hi,a,FAVOUR,s,g1,hi\ns:2#hi,b,AGAINST,s,g2,hi\n" + tail,
        encoding="utf-8",
    )
    df, note = load_translated_split(tr, parent, "hi", cfg)
    assert df is None and "incomplete" in note


def test_foreign_ids_or_blank_text_are_skipped(parent_csv: Path, tmp_path: Path, cfg: Config) -> None:
    parent = load_labelled_split(parent_csv, cfg)
    foreign = _write(
        tmp_path / "dev_hi.csv",
        [{"id": f"s:{i}#hi", "text": "x", "lang": "hi"} for i in (1, 2, 9)],
    )
    df, note = load_translated_split(foreign, parent, "hi", cfg)
    assert df is None and "incomplete" in note
    blank = _write(
        tmp_path / "dev_bn.csv",
        [{"id": f"s:{i}#bn", "text": "" if i == 2 else "x", "lang": "bn"} for i in (1, 2, 3)],
    )
    df, note = load_translated_split(blank, parent, "bn", cfg)
    assert df is None and "empty" in note


def test_label_disagreeing_with_parent_raises(parent_csv: Path, tmp_path: Path, cfg: Config) -> None:
    parent = load_labelled_split(parent_csv, cfg)
    tr = _write(
        tmp_path / "dev_hi.csv",
        [{"id": f"s:{i}#hi", "text": "x", "lang": "hi", "label": "FAVOUR"} for i in (1, 2, 3)],
    )
    with pytest.raises(ValueError, match="label"):
        load_translated_split(tr, parent, "hi", cfg)


def test_wrong_lang_column_raises(parent_csv: Path, tmp_path: Path, cfg: Config) -> None:
    parent = load_labelled_split(parent_csv, cfg)
    tr = _write(tmp_path / "dev_hi.csv", [{"id": f"s:{i}#hi", "text": "x", "lang": "bn"} for i in (1, 2, 3)])
    with pytest.raises(ValueError, match="lang"):
        load_translated_split(tr, parent, "hi", cfg)


def test_file_sha256_is_stable(parent_csv: Path) -> None:
    assert file_sha256(parent_csv) == file_sha256(parent_csv)
    assert len(file_sha256(parent_csv)) == 64
