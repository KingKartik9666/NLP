from dataclasses import FrozenInstanceError

import pytest

from stance.config import load_config


def test_load_default_config(default_config_path):
    cfg = load_config(default_config_path)
    assert cfg.labels == ("FAVOUR", "AGAINST", "NONE")
    assert cfg.max_len == 128
    assert cfg.seed == 42


def test_missing_key_raises(tmp_path):
    bad = tmp_path / "bad.yaml"
    bad.write_text("max_len: 128\nseed: 1\n", encoding="utf-8")
    with pytest.raises(KeyError, match="labels"):
        load_config(bad)


def test_labels_and_aliases_are_normalised(tmp_path):
    messy = tmp_path / "messy.yaml"
    messy.write_text(
        "labels: [' favour', 'Against ', none]\n"
        "label_aliases: {' favor ': ' Favour', neutral: ' none '}\n"
        "columns: {text: text}\nmax_len: 8\nseed: 0\n",
        encoding="utf-8",
    )
    cfg = load_config(messy)
    assert cfg.labels == ("FAVOUR", "AGAINST", "NONE")
    assert cfg.label_aliases == {"FAVOR": "FAVOUR", "NEUTRAL": "NONE"}


def test_config_is_frozen(default_config_path):
    cfg = load_config(default_config_path)
    with pytest.raises(FrozenInstanceError):
        cfg.seed = 0
