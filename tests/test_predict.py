"""Round-trip a saved tiny run through stance.predict. All data and models are SYNTHETIC."""

from __future__ import annotations

import csv
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from _tiny import make_tiny_model_dir, synthetic_frame, tiny_train_config

from stance.predict import predict, write_test_predictions
from stance.train import train_encoder

PCOLS = ["p_FAVOUR", "p_AGAINST", "p_NONE"]


@pytest.fixture(scope="module")
def run_dir(tmp_path_factory) -> Path:
    tmp = tmp_path_factory.mktemp("predict")
    model_dir = make_tiny_model_dir(tmp / "tiny_bert")
    cfg = tiny_train_config(model_dir, tmp, epochs=2)
    res = train_encoder(cfg, synthetic_frame(30, ["en"], "tr"), synthetic_frame(12, ["en", "hi", "bn"], "dv"))
    return res.run_dir


def test_predict_matches_saved_dev_predictions(run_dir: Path) -> None:
    dev = synthetic_frame(12, ["en", "hi", "bn"], "dv")
    saved = pd.read_csv(run_dir / "dev_predictions.csv")
    labels, probs = predict(run_dir, dev["text"].tolist(), max_len=32, batch_size=5, device="cpu")
    assert probs.shape == (12, 3)
    np.testing.assert_allclose(probs, saved[PCOLS].to_numpy(), atol=1e-5)
    assert labels == saved["pred"].tolist()


def test_sorted_batching_keeps_input_order(run_dir: Path) -> None:
    texts = ["hoax", "the warming is very real so serious crisis", "", "movie song", "a lie fake myth scam"]
    _, one = predict(run_dir, texts, max_len=32, batch_size=1, device="cpu")
    _, many = predict(run_dir, texts, max_len=32, batch_size=4, device="cpu")
    np.testing.assert_allclose(one, many, atol=1e-5)
    _, rev = predict(run_dir, texts[::-1], max_len=32, batch_size=4, device="cpu")
    np.testing.assert_allclose(rev[::-1], many, atol=1e-5)
    np.testing.assert_allclose(many.sum(axis=1), 1.0, atol=1e-5)


def test_empty_input(run_dir: Path) -> None:
    labels, probs = predict(run_dir, [], max_len=32, batch_size=4, device="cpu")
    assert labels == [] and probs.shape == (0, 3)


def _inputs() -> pd.DataFrame:
    rows = [("hi-1", "1", "hi", "warming real"), ("bn-1", "1", "bn", "hoax lie"), ("hi-2", "2", "hi", "movie"),
            ("bn-2", "2", "bn", "")]
    return pd.DataFrame(rows, columns=["id", "raw_id", "lang", "text"])


def test_write_test_predictions(run_dir: Path, tmp_path: Path, cfg) -> None:
    paths = write_test_predictions(run_dir, _inputs(), tmp_path, cfg, max_len=32, batch_size=3, device="cpu")
    table = pd.read_csv(paths["predictions"], dtype={"raw_id": str})
    assert paths["predictions"].name == f"{run_dir.name}_test.csv"
    assert list(table.columns) == ["id", "raw_id", "lang", "label"] + PCOLS
    assert table["id"].tolist() == ["hi-1", "bn-1", "hi-2", "bn-2"]
    assert set(table["label"]) <= set(cfg.labels)
    for lang in ("hi", "bn"):
        with paths[f"submission_{lang}"].open(encoding="utf-8", newline="") as f:
            rows = list(csv.reader(f))
        assert rows[0] == ["ID", "Label"]
        part = table[table["lang"] == lang]
        assert rows[1:] == [[r, lab] for r, lab in zip(part["raw_id"], part["label"])]


def test_write_test_predictions_rejects_label_mismatch(run_dir: Path, tmp_path: Path, cfg) -> None:
    bad = replace(cfg, labels=("PRO", "ANTI", "NONE"))
    with pytest.raises(ValueError, match="labels"):
        write_test_predictions(run_dir, _inputs(), tmp_path, bad, max_len=32, batch_size=3, device="cpu")
    with pytest.raises(ValueError, match="raw_id"):
        write_test_predictions(run_dir, _inputs().drop(columns="raw_id"), tmp_path, cfg, max_len=32,
                               batch_size=3, device="cpu")
