"""Tests for the comment loader. All fixtures are SYNTHETIC."""

from dataclasses import replace
from pathlib import Path

import pytest

from stance.data import load_comments

HI = "यह नीति अच्छी है"  # SYNTHETIC
BN = "এই নীতি খারাপ"  # SYNTHETIC


def _csv(path: Path, text: str, encoding: str = "utf-8") -> Path:
    path.write_text(text, encoding=encoding)
    return path


def test_normal_file_loads_with_canonical_labels(tmp_path, cfg):
    path = _csv(tmp_path / "train.csv", f"id,text,label\n1,{HI},favour\n2,{BN},AGAINST\n3,hello there,NONE\n")
    df = load_comments(path, cfg)
    assert list(df.columns) == ["id", "text", "label", "script"]
    assert df["label"].tolist() == ["FAVOUR", "AGAINST", "NONE"]
    assert df["script"].tolist() == ["devanagari", "bengali", "latin"]
    assert df["text"].tolist() == [HI, BN, "hello there"]
    assert df.attrs["n_empty"] == 0


def test_bom_file_reads_column_names(tmp_path, cfg):
    path = _csv(tmp_path / "bom.csv", f"id,text,label\n1,{HI},FAVOUR\n", encoding="utf-8-sig")
    assert path.read_bytes().startswith(b"\xef\xbb\xbf")
    df = load_comments(path, cfg)
    assert list(df.columns) == ["id", "text", "label", "script"]
    assert df.loc[0, "id"] == "1"


def test_label_variants_map_via_aliases(tmp_path, cfg):
    path = _csv(tmp_path / "v.csv", "id,text,label\n1,a,Favour \n2,b,favor\n3,c,None\n4,d,neutral\n")
    df = load_comments(path, cfg)
    assert df["label"].tolist() == ["FAVOUR", "FAVOUR", "NONE", "NONE"]


def test_unknown_label_raises_listing_values(tmp_path, cfg):
    path = _csv(tmp_path / "bad.csv", "id,text,label\n1,a,FAVOUR\n2,b,maybe\n3,c,sorta\n")
    with pytest.raises(ValueError) as err:
        load_comments(path, cfg)
    msg = str(err.value)
    assert "maybe" in msg and "sorta" in msg and "FAVOUR" in msg


def test_missing_label_cell_raises(tmp_path, cfg):
    path = _csv(tmp_path / "gap.csv", "id,text,label\n1,a,FAVOUR\n2,b,\n")
    with pytest.raises(ValueError, match="missing label"):
        load_comments(path, cfg)


def test_config_scheme_mismatch_is_reported_once(tmp_path, cfg):
    bad_cfg = replace(cfg, labels=("PRO", "AGAINST", "NONE"))
    path = _csv(tmp_path / "s.csv", "id,text,label\n1,a,FAVOUR\n2,b,NONE\n")
    with pytest.raises(ValueError) as err:
        load_comments(path, bad_cfg)
    msg = str(err.value)
    assert "do not match the label scheme" in msg
    assert msg.count("do not match") == 1


def test_duplicate_id_raises(tmp_path, cfg):
    path = _csv(tmp_path / "dup.csv", "id,text,label\n1,a,FAVOUR\n1,b,NONE\n")
    with pytest.raises(ValueError, match="1"):
        load_comments(path, cfg)


def test_empty_text_rows_kept_and_counted(tmp_path, cfg):
    path = _csv(tmp_path / "empty.csv", 'id,text,label\n1,,NONE\n2,"   ",AGAINST\n3,ok,FAVOUR\n4,NA,NONE\n')
    df = load_comments(path, cfg)
    assert len(df) == 4
    assert df["text"].tolist() == ["", "", "ok", "NA"]
    assert df["script"].tolist()[:2] == ["empty", "empty"]
    assert df.attrs["n_empty"] == 2


def test_unlabelled_file_has_no_label_column(tmp_path, cfg):
    path = _csv(tmp_path / "test.csv", f"id,text\n10,{HI}\n11,{BN}\n")
    df = load_comments(path, cfg, labelled=False)
    assert list(df.columns) == ["id", "text", "script"]
    assert df["id"].tolist() == ["10", "11"]


def test_ids_stay_strings_and_order_is_preserved(tmp_path, cfg):
    path = _csv(tmp_path / "ids.csv", "id,text,label\n007,a,NONE\n002,b,NONE\n010,c,NONE\n")
    df = load_comments(path, cfg)
    assert df["id"].tolist() == ["007", "002", "010"]


def test_column_names_come_from_config(tmp_path, cfg):
    custom = replace(cfg, columns={"id": "ID", "text": "Comment", "label": "Stance", "lang": "Language"})
    path = _csv(tmp_path / "raw.csv", f"ID,Comment,Stance,Language\n1,{HI},AGAINST,hi\n")
    df = load_comments(path, custom)
    assert list(df.columns) == ["id", "text", "label", "script", "lang"]
    assert df.loc[0, "label"] == "AGAINST"
    assert df.loc[0, "lang"] == "hi"


def test_lang_column_kept_stripped_and_lowercased(tmp_path, cfg):
    path = _csv(tmp_path / "lang.csv", f"id,text,label,lang\n1,{HI},FAVOUR, HI \n2,{BN},NONE,bn\n3,hi there,NONE,\n")
    df = load_comments(path, cfg)
    assert list(df.columns) == ["id", "text", "label", "script", "lang"]
    assert df["lang"].tolist() == ["hi", "bn", ""]


def test_lang_column_kept_when_unlabelled(tmp_path, cfg):
    path = _csv(tmp_path / "lang_test.csv", f"id,text,lang\n1,{HI},Hi\n")
    df = load_comments(path, cfg, labelled=False)
    assert list(df.columns) == ["id", "text", "script", "lang"]
    assert df.loc[0, "lang"] == "hi"


def test_absent_lang_column_is_not_inferred(tmp_path, cfg):
    path = _csv(tmp_path / "nolang.csv", f"id,text,label\n1,{HI},FAVOUR\n")
    df = load_comments(path, cfg)
    assert "lang" not in df.columns


def test_lang_absent_from_config_columns_is_ok(tmp_path, cfg):
    custom = replace(cfg, columns={k: v for k, v in cfg.columns.items() if k != "lang"})
    path = _csv(tmp_path / "x.csv", f"id,text,label,lang\n1,{HI},FAVOUR,hi\n")
    df = load_comments(path, custom)
    assert "lang" not in df.columns


def test_ids_are_stripped(tmp_path, cfg):
    path = _csv(tmp_path / "ws.csv", 'id,text,label\n" 7 ",a,NONE\n8\t,b,NONE\n')
    df = load_comments(path, cfg)
    assert df["id"].tolist() == ["7", "8"]


def test_duplicate_ids_after_stripping_raise(tmp_path, cfg):
    path = _csv(tmp_path / "wsdup.csv", 'id,text,label\n" 1",a,FAVOUR\n1,b,NONE\n')
    with pytest.raises(ValueError, match="duplicate"):
        load_comments(path, cfg)


@pytest.mark.parametrize("bad_id", ['""', '"   "'])
def test_empty_id_raises(tmp_path, cfg, bad_id):
    path = _csv(tmp_path / "noid.csv", f"id,text,label\n1,a,FAVOUR\n{bad_id},b,NONE\n")
    with pytest.raises(ValueError, match="empty id"):
        load_comments(path, cfg)


def test_missing_required_column_raises(tmp_path, cfg):
    path = _csv(tmp_path / "nolabel.csv", "id,text\n1,a\n")
    with pytest.raises(ValueError, match="label"):
        load_comments(path, cfg)
