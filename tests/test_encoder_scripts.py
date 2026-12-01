"""scripts/train_encoder.py and scripts/predict_test.py on SYNTHETIC files with a tiny CPU model."""

from __future__ import annotations

import importlib.util
import logging
from pathlib import Path

import pandas as pd
import pytest
import yaml
from _tiny import make_tiny_model_dir, synthetic_frame

from stance.runlog import read_runs

ROOT = Path(__file__).resolve().parents[1]


def _script(name: str):
    spec = importlib.util.spec_from_file_location(f"script_{name}", ROOT / "scripts" / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


@pytest.fixture(scope="module")
def tiny_dir(tmp_path_factory) -> Path:
    return make_tiny_model_dir(tmp_path_factory.mktemp("tiny_bert"))


def _write_split(data_dir: Path, split: str, df: pd.DataFrame, langs: dict[str, int | None]) -> None:
    """English file plus translations; langs maps lang -> rows to write (None = all, 0 = no file)."""
    df.assign(source="syn", group=df["id"]).drop(columns="lang").to_csv(data_dir / f"{split}.csv", index=False)
    for lang, n in langs.items():
        if n == 0:
            continue
        tr = df.assign(id=df["id"] + f"#{lang}", lang=lang).head(n if n else len(df))
        tr.to_csv(data_dir / f"{split}_{lang}.csv", index=False)


def _config(tmp: Path, model_dir: Path, langs: list[str]) -> Path:
    body = yaml.safe_load((ROOT / "configs" / "models" / "muril_en_only.yaml").read_text(encoding="utf-8"))
    body.update(model_name=str(model_dir), train_langs=langs, max_len_train=16, max_len_infer=32, batch_size=4,
                grad_accum=1, epochs=1, seeds=[3, 4], device="cpu")
    path = tmp / f"tiny_{'_'.join(langs)}.yaml"
    path.write_text(yaml.safe_dump(body), encoding="utf-8")
    return path


@pytest.fixture
def data_dir(tmp_path: Path) -> Path:
    d = tmp_path / "data"
    d.mkdir()
    _write_split(d, "train", synthetic_frame(24, ["en"], "tr"), {"hi": None, "bn": 0})
    _write_split(d, "dev", synthetic_frame(9, ["en"], "dv"), {"hi": None, "bn": 4})  # dev_bn half-written
    pd.DataFrame({"id": ["x"], "text": ["secret"], "label": ["FAVOUR"]}).to_csv(d / "holdout.csv", index=False)
    return d


def _args(cfg_path: Path, data_dir: Path, tmp: Path, *extra: str) -> list[str]:
    return ["--config", str(cfg_path), "--data-dir", str(data_dir), "--runs-dir", str(tmp / "runs"),
            "--runs-log", str(tmp / "runs.jsonl"), *extra]


def test_train_script_en_hi_runs_each_seed(tiny_dir, data_dir, tmp_path, caplog) -> None:
    mod = _script("train_encoder")
    with caplog.at_level(logging.WARNING):
        assert mod.main(_args(_config(tmp_path, tiny_dir, ["en", "hi"]), data_dir, tmp_path)) == 0
    assert "dev_bn.csv" in caplog.text and "incomplete" in caplog.text
    runs = read_runs(tmp_path / "runs.jsonl")
    assert [r["seed"] for r in runs] == [3, 4]
    assert runs[0]["train"]["langs"] == {"en": 24, "hi": 24}
    assert runs[0]["dev"]["langs"] == {"en": 9, "hi": 9}
    assert set(runs[0]["train"]["files"]) == {"train.csv", "train_hi.csv"}
    assert set(runs[0]["dev"]["files"]) == {"dev.csv", "dev_hi.csv"}
    assert not any("holdout" in f for r in runs for f in {**r["train"]["files"], **r["dev"]["files"]})


def test_train_script_missing_train_translation_is_an_error(tiny_dir, data_dir, tmp_path) -> None:
    mod = _script("train_encoder")
    with pytest.raises(FileNotFoundError, match="bn"):
        mod.main(_args(_config(tmp_path, tiny_dir, ["en", "hi", "bn"]), data_dir, tmp_path))
    assert not (tmp_path / "runs.jsonl").exists()


def test_train_script_limit_keeps_every_class(tiny_dir, data_dir, tmp_path) -> None:
    mod = _script("train_encoder")
    assert mod.main(_args(_config(tmp_path, tiny_dir, ["en"]), data_dir, tmp_path, "--limit", "6", "--seeds", "5")) == 0
    (rec,) = read_runs(tmp_path / "runs.jsonl")
    assert rec["train"]["n_rows"] == 6 and rec["dev"]["n_rows"] == 6
    assert all(n >= 1 for n in rec["train"]["label_counts"].values())
    assert rec["config"]["limit"] == 6 and rec["seed"] == 5


def test_limit_defaults_to_smoke_log(tiny_dir, tmp_path) -> None:
    mod = _script("train_encoder")
    cfg_path = _config(tmp_path, tiny_dir, ["en"])
    base = mod.load_config(ROOT / "configs" / "default.yaml")
    smoke = mod.build_train_config(mod.parse_args(["--config", str(cfg_path), "--limit", "5"]), base)
    assert Path(smoke.runs_log) == ROOT / "ml_pipeline" / "runs_smoke.jsonl"
    assert Path(smoke.runs_dir) == ROOT / "runs" / "smoke"
    real = mod.build_train_config(mod.parse_args(["--config", str(cfg_path)]), base)
    assert Path(real.runs_log) == ROOT / "ml_pipeline" / "runs.jsonl"
    explicit = mod.build_train_config(
        mod.parse_args(["--config", str(cfg_path), "--limit", "5", "--runs-log", str(tmp_path / "x.jsonl")]), base)
    assert Path(explicit.runs_log) == tmp_path / "x.jsonl"


def test_limit_rows_round_robin() -> None:
    mod = _script("train_encoder")
    df = synthetic_frame(30, ["en", "hi"], "r")
    out = mod.limit_rows(df, 6, seed=0)
    assert len(out) == 6
    assert out.groupby(["lang", "label"]).size().tolist() == [1] * 6


def test_predict_script_requires_final(tmp_path, capsys) -> None:
    mod = _script("predict_test")
    assert mod.main(["--run-dir", str(tmp_path)]) == 2
    assert "--final" in capsys.readouterr().err


def test_predict_script_writes_files(tiny_dir, data_dir, tmp_path) -> None:
    train_mod = _script("train_encoder")
    train_mod.main(_args(_config(tmp_path, tiny_dir, ["en"]), data_dir, tmp_path, "--seeds", "3"))
    (rec,) = read_runs(tmp_path / "runs.jsonl")
    inputs = tmp_path / "inputs.csv"  # synthetic stand-in for test_inputs.csv
    pd.DataFrame({"id": ["hi-1", "bn-1"], "raw_id": ["1", "1"], "lang": ["hi", "bn"], "text": ["hoax", "warming"],
                  "is_blank": ["False", "False"]}).to_csv(inputs, index=False)
    out = tmp_path / "pred"
    assert _script("predict_test").main(["--run-dir", rec["run_dir"], "--inputs", str(inputs), "--out-dir",
                                         str(out), "--device", "cpu", "--final"]) == 0
    names = sorted(p.name for p in out.iterdir())
    run_id = rec["run_id"]
    assert names == sorted([f"{run_id}_test.csv", f"{run_id}_submission_bn.csv", f"{run_id}_submission_hi.csv"])


# ---- Round E1: extra_train (TRAIN only) + eval_dhoroni through the script ----------------------

def _synth_setup(tmp: Path, model_dir: Path, monkeypatch, extra: pd.DataFrame, extra_paths: list[str]) -> tuple:
    """SYNTHETIC extra file + Dhoroni-like slice under tmp; the script resolves them against tmp."""
    mod = _script("train_encoder")
    monkeypatch.setattr(mod, "ROOT", tmp)
    (tmp / "synth").mkdir(exist_ok=True)
    extra.assign(source="synthetic", style="short").to_csv(tmp / "synth" / "synth.csv", index=False)
    (tmp / "slices").mkdir(exist_ok=True)
    synthetic_frame(6, ["bn"], "dh:").to_csv(tmp / "slices" / "dev_dhoroni_bn.csv", index=False)
    body = yaml.safe_load((ROOT / "configs" / "models" / "muril_en_hi_bn_synth.yaml").read_text(encoding="utf-8"))
    body.update(model_name=str(model_dir), train_langs=["en"], max_len_train=16, max_len_infer=32, batch_size=4,
                grad_accum=1, epochs=1, seeds=[3], device="cpu", extra_train=extra_paths,
                dhoroni_dev="slices/dev_dhoroni_bn.csv")
    cfg = tmp / "tiny_synth.yaml"
    cfg.write_text(yaml.safe_dump(body), encoding="utf-8")
    return mod, cfg


def _distinct(df: pd.DataFrame) -> pd.DataFrame:
    return df.assign(text=df["text"] + " very very")  # never equal to a toy dev text


def test_train_script_adds_extra_train_and_scores_dhoroni(tiny_dir, data_dir, tmp_path, monkeypatch) -> None:
    from stance.split_files import file_sha256

    extra = _distinct(synthetic_frame(6, ["hi", "bn"], "synth_"))
    mod, cfg = _synth_setup(tmp_path, tiny_dir, monkeypatch, extra, ["synth/synth.csv"])
    base_cfg = str(ROOT / "configs" / "default.yaml")
    assert mod.main(_args(cfg, data_dir, tmp_path, "--base-config", base_cfg)) == 0
    (rec,) = read_runs(tmp_path / "runs.jsonl")
    assert rec["train"]["n_rows"] == 24 + 6 and rec["train"]["langs"] == {"bn": 3, "en": 24, "hi": 3}
    assert rec["train"]["files"]["synth/synth.csv"] == file_sha256(tmp_path / "synth" / "synth.csv")
    assert rec["config"]["extra_train"] == ["synth/synth.csv"] and "eval_dhoroni" not in rec["config"]
    assert set(rec["dev"]["files"]) == {"dev.csv", "dev_hi.csv"}  # the slice never joins the selection dev
    assert rec["dev"]["n_rows"] == 18
    sl = rec["dev_slices"]["dhoroni_bn"]
    assert sl["n_rows"] == 6 and set(sl["files"]) == {"dev_dhoroni_bn.csv"} and "macro_f1" in sl["metrics"]
    assert (Path(rec["run_dir"]) / "dev_dhoroni_bn_predictions.csv").exists()


def test_train_script_refuses_extra_rows_that_repeat_dev_text(tiny_dir, data_dir, tmp_path, monkeypatch) -> None:
    leaky = synthetic_frame(6, ["hi"], "synth_")  # same toy texts as dev rows dv0..dv5
    mod, cfg = _synth_setup(tmp_path, tiny_dir, monkeypatch, leaky, ["synth/synth.csv"])
    with pytest.raises(ValueError, match="repeat"):
        mod.main(_args(cfg, data_dir, tmp_path, "--base-config", str(ROOT / "configs" / "default.yaml")))
    assert not (tmp_path / "runs.jsonl").exists()


def test_train_script_refuses_eval_files_as_extra_train(tiny_dir, data_dir, tmp_path, monkeypatch) -> None:
    extra = _distinct(synthetic_frame(3, ["hi"], "synth_"))
    mod, cfg = _synth_setup(tmp_path, tiny_dir, monkeypatch, extra, ["data/dev_hi.csv"])
    with pytest.raises(PermissionError):
        mod.main(_args(cfg, data_dir, tmp_path, "--base-config", str(ROOT / "configs" / "default.yaml")))
    mod, cfg = _synth_setup(tmp_path, tiny_dir, monkeypatch, extra, ["synth/missing.csv"])
    with pytest.raises(FileNotFoundError, match="missing"):
        mod.main(_args(cfg, data_dir, tmp_path, "--base-config", str(ROOT / "configs" / "default.yaml")))
    assert not (tmp_path / "runs.jsonl").exists()


def test_train_script_refuses_extra_rows_that_repeat_a_slice_text(tiny_dir, data_dir, tmp_path, monkeypatch) -> None:
    extra = _distinct(synthetic_frame(3, ["hi"], "synth_"))
    mod, cfg = _synth_setup(tmp_path, tiny_dir, monkeypatch, extra, ["synth/synth.csv"])
    slice_text = pd.read_csv(tmp_path / "slices" / "dev_dhoroni_bn.csv")["text"].iat[0]
    extra.assign(text=[slice_text, *extra["text"].iloc[1:]], source="synthetic", style="short").to_csv(
        tmp_path / "synth" / "synth.csv", index=False)
    with pytest.raises(ValueError, match="repeat"):
        mod.main(_args(cfg, data_dir, tmp_path, "--base-config", str(ROOT / "configs" / "default.yaml")))
    assert not (tmp_path / "runs.jsonl").exists()
