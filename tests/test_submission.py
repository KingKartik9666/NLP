"""Tests for the submission writer. All fixtures are SYNTHETIC."""

import csv
from pathlib import Path

import pytest

from stance.submission import write_submission


def _rows(path: Path) -> list[list[str]]:
    with path.open(encoding="utf-8", newline="") as f:
        return list(csv.reader(f))


def test_header_is_exact(tmp_path, cfg):
    out = tmp_path / "sub.csv"
    write_submission(["a1"], ["FAVOUR"], out, cfg)
    assert _rows(out)[0] == list(cfg.submission_header) == ["ID", "Label"]


def test_header_comes_from_config(tmp_path, cfg):
    from dataclasses import replace

    out = tmp_path / "sub.csv"
    write_submission(["a1"], ["FAVOUR"], out, replace(cfg, submission_header=("Id", "Predicted Label")))
    assert _rows(out)[0] == ["Id", "Predicted Label"]


def test_row_order_preserved(tmp_path, cfg):
    out = tmp_path / "sub.csv"
    ids = ["z9", "a1", "m5", "10", "2"]
    labels = ["NONE", "FAVOUR", "AGAINST", "FAVOUR", "NONE"]
    write_submission(ids, labels, out, cfg)
    assert _rows(out)[1:] == [[i, lab] for i, lab in zip(ids, labels)]


def test_no_bom(tmp_path, cfg):
    out = tmp_path / "sub.csv"
    write_submission(["a1"], ["NONE"], out, cfg)
    assert out.read_bytes().startswith(b"ID")


def test_non_ascii_ids_roundtrip_utf8(tmp_path, cfg):
    out = tmp_path / "sub.csv"
    write_submission(["নমস্কার-1"], ["AGAINST"], out, cfg)
    assert _rows(out)[1] == ["নমস্কার-1", "AGAINST"]


def test_length_mismatch_raises(tmp_path, cfg):
    with pytest.raises(ValueError):
        write_submission(["a1", "a2"], ["FAVOUR"], tmp_path / "sub.csv", cfg)


def test_label_outside_scheme_raises(tmp_path, cfg):
    with pytest.raises(ValueError, match="FAVOUR"):
        write_submission(["a1"], ["maybe"], tmp_path / "sub.csv", cfg)


def test_invalid_input_writes_no_file(tmp_path, cfg):
    out = tmp_path / "sub.csv"
    with pytest.raises(ValueError):
        write_submission(["a1", "a2"], ["FAVOUR", "maybe"], out, cfg)
    assert not out.exists()


@pytest.mark.parametrize("bad", [None, float("nan"), "", "   "])
def test_missing_id_raises_and_writes_nothing(tmp_path, cfg, bad):
    out = tmp_path / "sub.csv"
    with pytest.raises(ValueError, match=r"missing ids.*\b1\b"):
        write_submission(["a1", bad], ["FAVOUR", "NONE"], out, cfg)
    assert not out.exists()


def test_duplicate_ids_raise_naming_them(tmp_path, cfg):
    out = tmp_path / "sub.csv"
    with pytest.raises(ValueError, match="duplicate ids") as exc:
        write_submission(["a1", "b2", " a1 ", "c3", "c3"], ["NONE"] * 5, out, cfg)
    assert "'a1'" in str(exc.value) and "'c3'" in str(exc.value)
    assert "'b2'" not in str(exc.value)
    assert not out.exists()


def test_repeated_ids_only_with_the_explicit_switch_and_in_row_order(tmp_path, cfg):
    """The hosted app's warn mode (hi and bn both numbered from 1): one row per input row, input order."""
    out = tmp_path / "sub.csv"
    write_submission(["1", "2", "1", "2"], ["FAVOUR", "NONE", "AGAINST", "NONE"], out, cfg, allow_duplicate_ids=True)
    assert _rows(out)[1:] == [["1", "FAVOUR"], ["2", "NONE"], ["1", "AGAINST"], ["2", "NONE"]]
    with pytest.raises(ValueError, match="missing ids"):  # blank ids are still refused
        write_submission(["1", " "], ["NONE", "NONE"], tmp_path / "b.csv", cfg, allow_duplicate_ids=True)
    with pytest.raises(ValueError, match="duplicate ids"):  # the default stays strict
        write_submission(["1", "1"], ["NONE", "NONE"], tmp_path / "c.csv", cfg)


def test_int_and_str_ids_collide_after_str(tmp_path, cfg):
    with pytest.raises(ValueError, match="'7'"):
        write_submission([7, "7"], ["NONE", "NONE"], tmp_path / "sub.csv", cfg)


def test_ids_written_stripped(tmp_path, cfg):
    out = tmp_path / "s.csv"
    write_submission([" a1", "b2 "], ["FAVOUR", "NONE"], out, cfg)
    assert _rows(out)[1:] == [["a1", "FAVOUR"], ["b2", "NONE"]]


def test_aliases_written_canonical(tmp_path, cfg):
    out = tmp_path / "sub.csv"
    write_submission(["a1", "a2"], [" favor ", "neutral"], out, cfg)
    assert _rows(out)[1:] == [["a1", "FAVOUR"], ["a2", "NONE"]]
