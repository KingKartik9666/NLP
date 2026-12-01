"""Encoder training loop on a tiny random BERT, CPU only. All data and models are SYNTHETIC."""

from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch
from _tiny import make_tiny_model_dir, synthetic_frame, tiny_train_config

from stance.models.encoder import build_model, label_maps, model_labels
from stance.runlog import read_runs
from stance.train import EarlyStopping, class_weights, train_encoder

LABELS = ["FAVOUR", "AGAINST", "NONE"]


@pytest.fixture(scope="module")
def tiny_dir(tmp_path_factory) -> Path:
    return make_tiny_model_dir(tmp_path_factory.mktemp("tiny_bert"))


@pytest.fixture
def frames() -> tuple[pd.DataFrame, pd.DataFrame]:
    train = synthetic_frame(30, ["en"], "tr")
    dev = synthetic_frame(12, ["en", "hi", "bn"], "dv")
    return train, dev


# ---- pure helpers ------------------------------------------------------------------------

def test_label_maps_follow_config_order() -> None:
    l2i, i2l = label_maps(LABELS)
    assert l2i == {"FAVOUR": 0, "AGAINST": 1, "NONE": 2} and i2l == {0: "FAVOUR", 1: "AGAINST", 2: "NONE"}
    with pytest.raises(ValueError):
        label_maps(["A", "A"])


def test_build_model_sets_label_maps(tiny_dir: Path) -> None:
    model = build_model(str(tiny_dir), 3, labels=LABELS)
    assert model.config.num_labels == 3
    assert model_labels(model) == LABELS
    with pytest.raises(ValueError, match="num_labels"):
        build_model(str(tiny_dir), 2, labels=LABELS)


def test_class_weights_inverse_frequency() -> None:
    w = class_weights(["FAVOUR"] * 6 + ["AGAINST"] * 2 + ["NONE"] * 4, LABELS)
    assert torch.allclose(w, torch.tensor([12 / 18, 12 / 6, 12 / 12]))


def test_class_weights_missing_class_raises() -> None:
    with pytest.raises(ValueError, match="AGAINST"):
        class_weights(["FAVOUR", "NONE"], LABELS)


def test_early_stopping_patience() -> None:
    stop = EarlyStopping(patience=2)
    assert stop.update(0.5, 1) and not stop.should_stop
    assert not stop.update(0.5, 2) and not stop.should_stop  # ties are not improvements
    assert stop.update(0.6, 3) and stop.best_epoch == 3
    assert not stop.update(0.1, 4)
    assert not stop.update(0.2, 5) and stop.should_stop


# ---- the loop ----------------------------------------------------------------------------

def test_one_epoch_saves_checkpoint_and_logs(tiny_dir: Path, frames, tmp_path: Path) -> None:
    train, dev = frames
    cfg = tiny_train_config(tiny_dir, tmp_path)
    res = train_encoder(cfg, train, dev, data_files={"train": {"train.csv": "abc"}})

    assert res.best_epoch == 1 and len(res.history) == 1
    assert res.peak_gpu_mib is None  # CPU run never touches CUDA
    for name in ("config.json", "model.safetensors", "tokenizer_config.json", "train_config.yaml",
                 "dev_predictions.csv", "run.json"):
        assert (res.run_dir / name).exists(), name

    preds = pd.read_csv(res.run_dir / "dev_predictions.csv")
    assert list(preds.columns) == ["id", "lang", "label", "pred", "p_FAVOUR", "p_AGAINST", "p_NONE"]
    assert len(preds) == len(dev)
    np.testing.assert_allclose(preds[["p_FAVOUR", "p_AGAINST", "p_NONE"]].sum(axis=1), 1.0, atol=1e-5)

    runs = read_runs(Path(cfg.runs_log))
    assert len(runs) == 1
    rec = runs[0]
    assert rec["run_id"] == res.run_id == res.run_dir.name
    assert rec["seed"] == 7 and rec["config"]["seed"] == 7
    assert rec["train"]["langs"] == {"en": 30}
    assert rec["dev"]["langs"] == {"bn": 4, "en": 4, "hi": 4}
    assert rec["name"] == "tiny | train=en | dev=en+hi+bn"  # languages in project order, not alphabetical
    assert rec["train"]["files"] == {"train.csv": "abc"}
    assert rec["best_epoch"] == 1
    assert rec["peak_gpu_mib"] is None and rec["wall_time_s"] > 0
    metrics = rec["dev"]["metrics"]
    assert set(metrics["per_language"]) == {"en", "hi", "bn"}
    assert metrics["macro_f1"] == pytest.approx(res.dev_metrics["macro_f1"])
    assert rec["config"]["model_name"] == str(tiny_dir)
    assert "runs_log" not in rec["config"] and "device" not in rec["config"]


def test_same_seed_reproduces_and_seeds_group(tiny_dir: Path, frames, tmp_path: Path) -> None:
    train, dev = frames
    cfg = tiny_train_config(tiny_dir, tmp_path, epochs=2)
    a = train_encoder(cfg, train, dev, seed=11)
    b = train_encoder(cfg, train, dev, seed=11)
    c = train_encoder(cfg, train, dev, seed=12)
    pa, pb, pc = (pd.read_csv(r.run_dir / "dev_predictions.csv") for r in (a, b, c))
    cols = ["p_FAVOUR", "p_AGAINST", "p_NONE"]
    np.testing.assert_allclose(pa[cols].to_numpy(), pb[cols].to_numpy(), atol=1e-6)
    assert [h["train_loss"] for h in a.history] == pytest.approx([h["train_loss"] for h in b.history])
    assert not np.allclose(pa[cols].to_numpy(), pc[cols].to_numpy(), atol=1e-6)
    assert a.run_id != b.run_id
    ids = {r["config_id"] for r in read_runs(Path(cfg.runs_log))}
    assert len(ids) == 1  # seeds differ only in seed -> one config_id


def test_class_weights_come_from_train_only(tiny_dir: Path, frames, tmp_path: Path) -> None:
    train, _ = frames
    train = pd.concat([train, synthetic_frame(9, ["en"], "extra", ["FAVOUR"])], ignore_index=True)
    dev = synthetic_frame(12, ["en"], "dv", ["NONE"])  # dev distribution is very different
    res = train_encoder(tiny_train_config(tiny_dir, tmp_path), train, dev)
    expected = class_weights(train["label"], LABELS).tolist()
    assert list(res.record["class_weights"].values()) == pytest.approx(expected)
    assert res.record["train"]["label_counts"] == {"FAVOUR": 19, "AGAINST": 10, "NONE": 10}


def test_unweighted_logs_no_weights(tiny_dir: Path, frames, tmp_path: Path) -> None:
    train, dev = frames
    res = train_encoder(tiny_train_config(tiny_dir, tmp_path, class_weighted=False), train, dev)
    assert res.record["class_weights"] is None


def test_early_stopping_bounds_epochs(tiny_dir: Path, frames, tmp_path: Path) -> None:
    train, dev = frames
    res = train_encoder(tiny_train_config(tiny_dir, tmp_path, epochs=6, patience=1, lr=1e-9), train, dev)
    # with a negligible learning rate dev Macro-F1 cannot strictly improve after epoch 1
    assert res.best_epoch == 1 and len(res.history) == 2


def test_bad_frames_raise(tiny_dir: Path, frames, tmp_path: Path) -> None:
    train, dev = frames
    cfg = tiny_train_config(tiny_dir, tmp_path)
    with pytest.raises(ValueError, match="outside"):
        train_encoder(cfg, train.assign(label="favor"), dev)
    with pytest.raises(ValueError, match="lang"):
        train_encoder(cfg, train.drop(columns="lang"), dev)
    with pytest.raises(ValueError, match="duplicate"):
        train_encoder(cfg, train, pd.concat([dev, dev.head(1)], ignore_index=True))
    assert not Path(cfg.runs_log).exists()


def test_train_dev_overlap_raises_even_through_translations(tiny_dir: Path, frames, tmp_path: Path) -> None:
    train, dev = frames
    cfg = tiny_train_config(tiny_dir, tmp_path)
    leaked = train.head(1).assign(id=train["id"].iat[0] + "#hi", lang="hi")  # a translated copy of a train row
    with pytest.raises(ValueError, match="share"):
        train_encoder(cfg, train, pd.concat([dev, leaked], ignore_index=True))
    with pytest.raises(ValueError, match="share"):
        train_encoder(cfg, train, pd.concat([dev, train.head(1)], ignore_index=True))
    assert not Path(cfg.runs_log).exists() and not Path(cfg.runs_dir).exists()


def test_unloadable_model_leaves_no_run_dir(tiny_dir: Path, frames, tmp_path: Path) -> None:
    train, dev = frames
    cfg = tiny_train_config(tmp_path / "no_such_model", tmp_path)
    with pytest.raises((OSError, ValueError)):  # exact type depends on hub/offline mode
        train_encoder(cfg, train, dev)
    assert not Path(cfg.runs_dir).exists() and not Path(cfg.runs_log).exists()


def test_frozen_embeddings_are_not_updated(tiny_dir: Path, frames, tmp_path: Path) -> None:
    from transformers import AutoModelForSequenceClassification

    train, dev = frames
    res = train_encoder(tiny_train_config(tiny_dir, tmp_path, freeze_embeddings=True, lr=1e-2), train, dev)
    assert res.record["frozen_params"] > 0
    before = build_model(str(tiny_dir), 3, labels=LABELS).bert.embeddings.word_embeddings.weight
    after = AutoModelForSequenceClassification.from_pretrained(res.run_dir).bert.embeddings.word_embeddings.weight
    assert torch.equal(before, after)


def test_runs_log_is_appended(tiny_dir: Path, frames, tmp_path: Path) -> None:
    train, dev = frames
    cfg = tiny_train_config(tiny_dir, tmp_path)
    train_encoder(cfg, train, dev)
    train_encoder(cfg, train, dev, tags={"limit": 30})
    lines = Path(cfg.runs_log).read_text(encoding="utf-8").splitlines()
    assert len(lines) == 2
    recs = [json.loads(x) for x in lines]
    assert recs[1]["config"]["limit"] == 30
    assert recs[0]["config_id"] != recs[1]["config_id"]  # smoke runs never pool with real ones


# ---- reporting-only eval slices (e.g. Dhoroni) and extra_train logging ---------------------

def test_eval_slice_scored_once_with_best_checkpoint(tiny_dir: Path, frames, tmp_path: Path) -> None:
    from stance.predict import predict

    train, dev = frames
    slice_df = synthetic_frame(9, ["bn"], "dh:")
    cfg = tiny_train_config(tiny_dir, tmp_path, epochs=3, patience=3)
    res = train_encoder(cfg, train, dev, seed=5, eval_slices={"dhoroni_bn": slice_df},
                        data_files={"dhoroni_bn": {"dev_dhoroni_bn.csv": "abc"}})
    table = pd.read_csv(res.run_dir / "dev_dhoroni_bn_predictions.csv")
    cols = ["p_FAVOUR", "p_AGAINST", "p_NONE"]
    assert list(table.columns) == ["id", "lang", "label", "pred", *cols] and len(table) == 9
    _, probs = predict(res.run_dir, slice_df["text"].tolist(), max_len=cfg.max_len_infer, batch_size=4, device="cpu")
    np.testing.assert_allclose(table[cols].to_numpy(), probs, atol=1e-5)  # = the saved (best) checkpoint
    sl = res.record["dev_slices"]["dhoroni_bn"]
    assert sl["n_rows"] == 9 and sl["langs"] == {"bn": 9} and sl["files"] == {"dev_dhoroni_bn.csv": "abc"}
    assert sl["max_len_infer"] == cfg.max_len_infer and sl["truncated"] == 0
    assert sl["metrics"]["macro_f1"] == pytest.approx(res.slice_metrics["dhoroni_bn"]["macro_f1"])
    assert read_runs(Path(cfg.runs_log))[0]["dev_slices"]["dhoroni_bn"]["n_rows"] == 9


def test_eval_slice_never_influences_training_or_config_id(tiny_dir: Path, frames, tmp_path: Path) -> None:
    train, dev = frames
    slice_df = synthetic_frame(9, ["bn"], "dh:")
    plain = tiny_train_config(tiny_dir, tmp_path, epochs=2)
    a = train_encoder(plain, train, dev, seed=8)
    b = train_encoder(replace(plain, eval_dhoroni=True), train, dev, seed=8, eval_slices={"dhoroni_bn": slice_df})
    assert [h["dev_macro_f1"] for h in a.history] == pytest.approx([h["dev_macro_f1"] for h in b.history])
    assert a.best_epoch == b.best_epoch and a.record["config_id"] == b.record["config_id"]
    assert a.record["dev_slices"] == {} and "eval_dhoroni" not in b.record["config"]


def test_eval_slice_guards(tiny_dir: Path, frames, tmp_path: Path) -> None:
    train, dev = frames
    cfg = tiny_train_config(tiny_dir, tmp_path)
    with pytest.raises(ValueError, match="share"):
        train_encoder(cfg, train, dev, eval_slices={"dhoroni_bn": train.head(3)})
    with pytest.raises(ValueError, match="reserved"):
        train_encoder(cfg, train, dev, eval_slices={"dev": synthetic_frame(3, ["bn"], "x")})
    assert not Path(cfg.runs_log).exists()


def test_extra_train_is_logged_only_when_set(tiny_dir: Path, frames, tmp_path: Path) -> None:
    train, dev = frames
    cfg = tiny_train_config(tiny_dir, tmp_path)
    plain = train_encoder(cfg, train, dev)
    extra = train_encoder(replace(cfg, extra_train=("data/synthetic/synth_hi.csv",)), train, dev)
    assert "extra_train" not in plain.record["config"]  # configs that predate the key keep their config_id
    assert extra.record["config"]["extra_train"] == ["data/synthetic/synth_hi.csv"]
    assert plain.record["config_id"] != extra.record["config_id"]


def test_failed_slice_scoring_still_logs_the_run(tiny_dir: Path, frames, tmp_path: Path, monkeypatch) -> None:
    import stance.train as train_mod

    def boom(*args, **kwargs):
        raise RuntimeError("CUDA out of memory (simulated)")

    monkeypatch.setattr(train_mod, "_score_slices", boom)
    train, dev = frames
    cfg = tiny_train_config(tiny_dir, tmp_path)
    res = train_encoder(cfg, train, dev, eval_slices={"dhoroni_bn": synthetic_frame(3, ["bn"], "dh:")})
    (rec,) = read_runs(Path(cfg.runs_log))
    assert rec["dev_slices"] == {} and "simulated" in rec["dev_slices_error"]
    assert rec["peak_gpu_mib_slices"] is None and (res.run_dir / "model.safetensors").exists()
