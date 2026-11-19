"""Tests for the label scheme and two-stage mapping. All inputs are SYNTHETIC."""

import pytest

from stance.config import load_config
from stance.labels import canonical, decode, to_stage1, to_stage2


def test_canonical_strips_and_uppercases(cfg):
    assert canonical(" favour ", cfg) == "FAVOUR"


def test_canonical_applies_alias(cfg):
    assert canonical("Favor", cfg) == "FAVOUR"


@pytest.mark.parametrize(
    ("raw", "expected"),
    [("Favour ", "FAVOUR"), ("favor", "FAVOUR"), ("against", "AGAINST"), ("neutral", "NONE"), ("none", "NONE")],
)
def test_canonical_variants(raw, expected, cfg):
    assert canonical(raw, cfg) == expected


def test_canonical_unknown_lists_allowed_labels(cfg):
    with pytest.raises(ValueError, match="FAVOUR") as exc:
        canonical("maybe", cfg)
    assert "maybe" in str(exc.value)


@pytest.mark.parametrize("raw", [None, float("nan"), "", "   "])
def test_canonical_rejects_missing(raw, cfg):
    with pytest.raises(ValueError, match="missing label.*FAVOUR"):
        canonical(raw, cfg)


def test_canonical_rejects_config_scheme_mismatch(tmp_path):
    renamed = tmp_path / "renamed.yaml"
    renamed.write_text(
        "labels: [PRO, AGAINST, NONE]\nlabel_aliases: {}\n"
        "columns: {text: text}\nmax_len: 8\nseed: 0\n",
        encoding="utf-8",
    )
    cfg = load_config(renamed)
    with pytest.raises(ValueError, match="PRO.*FAVOUR"):
        canonical("PRO", cfg)


def test_to_stage1():
    assert to_stage1("NONE") == 0
    assert to_stage1("AGAINST") == 1
    assert to_stage1("FAVOUR") == 1


def test_to_stage2():
    assert to_stage2("NONE") is None
    assert to_stage2("FAVOUR") == 1
    assert to_stage2("AGAINST") == 0


@pytest.mark.parametrize("fn", [to_stage1, to_stage2])
def test_stage_mapping_rejects_non_canonical(fn):
    with pytest.raises(ValueError):
        fn("favour")


def test_decode():
    assert decode(False, True) == "NONE"
    assert decode(False, False) == "NONE"
    assert decode(True, False) == "AGAINST"
    assert decode(True, True) == "FAVOUR"


@pytest.mark.parametrize("label", ["FAVOUR", "AGAINST", "NONE"])
def test_round_trip(label):
    stage2 = to_stage2(label)
    assert decode(bool(to_stage1(label)), bool(stage2)) == label
