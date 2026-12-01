"""scripts/calibrate_runs.py and scripts/score_encoder_dev.py on SYNTHETIC files (tiny CPU model).

Every frame, probability and model here is synthetic; numbers produced are never results.
"""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import yaml
from _tiny import make_tiny_model_dir, synthetic_frame

from stance.report import aggregate
from stance.runlog import read_runs
from stance.split_files import frame_fingerprint

ROOT = Path(__file__).resolve().parents[1]
LABELS = ["FAVOUR", "AGAINST", "NONE"]
PCOLS = [f"p_{lab}" for lab in LABELS]


def _script(name: str):
    spec = importlib.util.spec_from_file_location(f"script_{name}", ROOT / "scripts" / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


# ------------------------------------------------------------------------------- fixtures

def _write_dev(data_dir: Path, n: int = 30) -> pd.DataFrame:
    """SYNTHETIC dev.csv + dev_hi.csv + dev_bn.csv (translations = same text, ids '<id>#<lang>')."""
    data_dir.mkdir(parents=True, exist_ok=True)
    en = synthetic_frame(n, ["en"], "dv")
    en.assign(source="syn", group=en["id"]).drop(columns="lang").to_csv(data_dir / "dev.csv", index=False)
    frames = [en]
    for lang in ("hi", "bn"):
        tr = en.assign(id=en["id"] + f"#{lang}", lang=lang)
        tr.to_csv(data_dir / f"dev_{lang}.csv", index=False)
        frames.append(tr)
    pd.DataFrame({"id": ["h1"], "text": ["secret"], "label": ["FAVOUR"]}).to_csv(data_dir / "holdout.csv", index=False)
    return pd.concat(frames, ignore_index=True)


def _write_slice(path: Path, n: int = 12) -> pd.DataFrame:
    path.parent.mkdir(parents=True, exist_ok=True)
    df = synthetic_frame(n, ["bn"], "dh:")
    df.to_csv(path, index=False)
    return df


def _fake_probs(df: pd.DataFrame, seed: int) -> np.ndarray:
    """SYNTHETIC over-confident scores that are right most of the time."""
    rng = np.random.default_rng(seed)
    z = rng.normal(size=(len(df), 3))
    z[np.arange(len(df)), [LABELS.index(x) for x in df["label"]]] += 1.5
    z = 4.0 * z
    e = np.exp(z - z.max(axis=1, keepdims=True))
    return e / e.sum(axis=1, keepdims=True)


def _pred_file(df: pd.DataFrame, probs: np.ndarray, path: Path) -> None:
    table = df[["id", "lang", "label"]].reset_index(drop=True).copy()
    table["pred"] = [LABELS[i] for i in probs.argmax(axis=1)]
    table[PCOLS] = probs
    table.to_csv(path, index=False)


def _fake_run(runs: Path, name: str, seed: int, dev: pd.DataFrame, slice_df: pd.DataFrame | None,
              *, kind: str = "llm-zeroshot", config_id: str = "cfg000000001") -> Path:
    """A SYNTHETIC parent run dir: run.json + dev_predictions.csv (+ dev_dhoroni_bn_predictions.csv)."""
    run_dir = runs / f"{name}_s{seed}_x"
    run_dir.mkdir(parents=True)
    rec = {"run_id": run_dir.name, "config_id": config_id, "seed": seed, "model": "fake", "kind": kind,
           "name": f"{name} | train=en | dev=en+hi+bn", "dev": {"fingerprint": frame_fingerprint(dev)}}
    if slice_df is not None:
        rec["dev_slices"] = {"dhoroni_bn": {"fingerprint": frame_fingerprint(slice_df)}}
        _pred_file(slice_df, _fake_probs(slice_df, seed + 100), run_dir / "dev_dhoroni_bn_predictions.csv")
    (run_dir / "run.json").write_text(json.dumps(rec), encoding="utf-8")
    _pred_file(dev, _fake_probs(dev, seed), run_dir / "dev_predictions.csv")
    return run_dir


@pytest.fixture
def world(tmp_path: Path) -> dict:
    data = tmp_path / "data"
    dev = _write_dev(data)
    slice_path = tmp_path / "slices" / "dev_dhoroni_bn.csv"
    slice_df = _write_slice(slice_path)
    raw = yaml.safe_load((ROOT / "configs" / "calibration.yaml").read_text(encoding="utf-8"))
    raw["crossfit"]["n_folds"] = 3
    raw["slices"] = {"dhoroni_bn": str(slice_path)}
    raw["out_dir"] = str(tmp_path / "calibrated")
    cal_cfg = tmp_path / "calibration.yaml"
    cal_cfg.write_text(yaml.safe_dump(raw), encoding="utf-8")
    runs = tmp_path / "runs"
    parents = [_fake_run(runs, "fake", s, dev, slice_df) for s in (1, 2)]
    return {"tmp": tmp_path, "data": data, "dev": dev, "slice": slice_df, "cfg": cal_cfg, "parents": parents,
            "log": tmp_path / "runs.jsonl"}


def _cal_args(w: dict, *extra: str, runs: list[Path] | None = None) -> list[str]:
    return ["--run-dir", *[str(p) for p in (runs or w["parents"])], "--config", str(w["cfg"]),
            "--data-dir", str(w["data"]), "--runs-log", str(w["log"]), *extra]


# ------------------------------------------------------------------------------- calibrate_runs

def test_calibrate_logs_one_record_per_run_and_method(world) -> None:
    assert _script("calibrate_runs").main(_cal_args(world)) == 0
    recs = read_runs(world["log"])
    assert len(recs) == 4  # 2 parents x 2 methods
    assert {r["method"] for r in recs} == {"temperature", "temperature+bias"}
    for rec in recs:
        assert rec["kind"] == "calibrated" and "run_dir" not in rec  # final_test.py can never select it
        assert rec["parent_run_id"] in {p.name for p in world["parents"]}
        fp = rec["fitted_params"]
        assert fp["temperature"] > 0 and set(fp["bias"]) == set(LABELS) and fp["bias"]["FAVOUR"] == 0.0
        m = rec["dev"]["metrics"]
        assert set(m["per_language"]) == {"en", "hi", "bn"} and "weighted_f1" in m and m["support"] == 90
        assert rec["crossfit"]["n_folds"] == 3 and sum(rec["crossfit"]["fold_sizes"]) == 90
        assert len(rec["crossfit"]["fold_params"]) == 3
        sl = rec["dev_slices"]["dhoroni_bn"]
        assert sl["n_rows"] == 12 and "macro_f1" in sl["metrics"] and "macro_f1" in sl["uncalibrated_metrics"]
        assert set(rec["calibration_scores"]["dev"]) == {"uncalibrated", "crossfit"}
        out = Path(rec["calib_dir"])
        cross = pd.read_csv(out / "dev_crossfit_predictions.csv")
        assert sorted(cross["id"]) == sorted(world["dev"]["id"]) and set(cross["fold"]) == {0, 1, 2}
        np.testing.assert_allclose(cross[PCOLS].sum(axis=1), 1.0, atol=1e-9)
        assert len(pd.read_csv(out / "dev_dhoroni_bn_predictions.csv")) == 12
        body = json.loads((out / "calibrator.json").read_text(encoding="utf-8"))
        assert body["calibrator"] == fp and body["fitted_on"]["n_rows"] == 90
    temp = [r for r in recs if r["method"] == "temperature"]
    for rec in temp:  # temperature never changes decisions
        assert rec["dev"]["metrics"]["macro_f1"] == pytest.approx(rec["uncalibrated"]["dev"]["macro_f1"])
    by_method = {}
    for rec in recs:
        by_method.setdefault(rec["method"], set()).add(rec["config_id"])
    assert all(len(ids) == 1 for ids in by_method.values())  # the two seeds group under one config_id
    assert by_method["temperature"] != by_method["temperature+bias"]
    table = aggregate(recs)
    assert sorted(table["n_seeds"]) == [2, 2]


def test_dry_run_writes_nothing(world, capsys) -> None:
    assert _script("calibrate_runs").main(_cal_args(world, "--dry-run", "--methods", "bias")) == 0
    assert not world["log"].exists() and not (world["tmp"] / "calibrated").exists()
    assert "DRY RUN" in capsys.readouterr().out


def test_missing_slice_predictions_only_skip_the_slice(world) -> None:
    run = _fake_run(world["tmp"] / "runs2", "enc", 3, world["dev"], None, kind="encoder")
    _script("calibrate_runs").main(_cal_args(world, "--methods", "temperature", runs=[run]))
    (rec,) = read_runs(world["log"])
    assert rec["dev_slices"] == {}
    assert rec["config"]["parent_kind"] == "encoder"


def test_stale_or_partial_predictions_are_refused(world) -> None:
    mod = _script("calibrate_runs")
    run = world["parents"][0]
    path = run / "dev_predictions.csv"
    good = pd.read_csv(path)
    good.iloc[1:].to_csv(path, index=False)
    with pytest.raises(ValueError, match="ids differ"):
        mod.main(_cal_args(world, runs=[run]))
    flipped = good.copy()
    flipped.loc[0, "label"] = "AGAINST" if flipped.loc[0, "label"] != "AGAINST" else "NONE"
    flipped.to_csv(path, index=False)
    with pytest.raises(ValueError, match="gold label"):
        mod.main(_cal_args(world, runs=[run]))
    good.to_csv(path, index=False)
    rec = json.loads((run / "run.json").read_text(encoding="utf-8"))
    rec["dev"]["fingerprint"] = "0" * 64
    (run / "run.json").write_text(json.dumps(rec), encoding="utf-8")
    with pytest.raises(ValueError, match="fingerprint"):
        mod.main(_cal_args(world, runs=[run]))
    good.drop(columns=["p_NONE"]).to_csv(path, index=False)
    with pytest.raises(ValueError, match="p_NONE"):
        mod.main(_cal_args(world, runs=[run]))
    assert not world["log"].exists()


def test_holdout_slice_and_calibrated_parent_are_refused(world) -> None:
    mod = _script("calibrate_runs")
    raw = yaml.safe_load(world["cfg"].read_text(encoding="utf-8"))
    raw["slices"] = {"dhoroni_bn": str(world["data"] / "holdout.csv")}
    world["cfg"].write_text(yaml.safe_dump(raw), encoding="utf-8")
    with pytest.raises(PermissionError):
        mod.main(_cal_args(world))
    run = world["parents"][0]
    rec = json.loads((run / "run.json").read_text(encoding="utf-8"))
    (run / "run.json").write_text(json.dumps({**rec, "kind": "calibrated"}), encoding="utf-8")
    with pytest.raises(ValueError, match="calibrated output"):
        _script("calibrate_runs").load_parent(run, world["log"])


def test_crossfit_seed_is_part_of_the_config_id(world) -> None:
    mod = _script("calibrate_runs")
    mod.main(_cal_args(world, "--methods", "bias", runs=world["parents"][:1]))
    raw = yaml.safe_load(world["cfg"].read_text(encoding="utf-8"))
    raw["crossfit"]["seed"] = 7
    world["cfg"].write_text(yaml.safe_dump(raw), encoding="utf-8")
    mod.main(_cal_args(world, "--methods", "bias", runs=world["parents"][:1]))
    a, b = read_runs(world["log"])
    assert a["config"]["crossfit_seed"] == 42 and b["config"]["crossfit_seed"] == 7
    assert a["seed"] == b["seed"] == 1  # the parent's seed
    assert a["config_id"] != b["config_id"]  # so report.latest_per_seed never collapses them


def test_calibrated_records_never_win_final_selection(world) -> None:
    """scripts/final_test.py ranks only records with a checkpoint (run_dir); calibrated ones have none."""
    _script("calibrate_runs").main(_cal_args(world, "--methods", "bias"))
    cal = read_runs(world["log"])
    cal.append({**cal[0], "seed": 3, "run_id": "third"})  # 3 seeds so it would be eligible
    for rec in cal:
        rec["dev"]["metrics"]["macro_f1"] = 0.99
    trained = [{"run_id": f"A_s{s}", "config_id": "A", "name": "A", "seed": s, "run_dir": f"runs/A_{s}",
                "timestamp": "2026-11-19T05:00:00+00:00",
                "dev": {"metrics": {"macro_f1": 0.5, "per_language": {g: {"macro_f1": 0.5} for g in ("en", "hi", "bn")}}}}
               for s in (42, 43, 44)]
    path = world["tmp"] / "mixed.jsonl"
    path.write_text("\n".join(json.dumps(r) for r in trained + cal) + "\n", encoding="utf-8")
    best, ranking = _script("final_test").select_winner(path)
    assert best["config_id"] == "A" and [g["config_id"] for g in ranking] == ["A"]


def test_unknown_method_override_is_refused(world) -> None:
    with pytest.raises(ValueError, match="unknown methods"):
        _script("calibrate_runs").main(_cal_args(world, "--methods", "platt"))


# ------------------------------------------------------------------------------- score_encoder_dev

@pytest.fixture(scope="module")
def tiny_dir(tmp_path_factory) -> Path:
    return make_tiny_model_dir(tmp_path_factory.mktemp("tiny_bert"))


@pytest.fixture
def encoder_run(tiny_dir: Path, tmp_path: Path) -> dict:
    """A real (tiny, CPU, SYNTHETIC) encoder run trained by scripts/train_encoder.py."""
    data = tmp_path / "data"
    dev = _write_dev(data, n=9)
    train = synthetic_frame(24, ["en"], "tr")
    train.assign(source="syn", group=train["id"]).drop(columns="lang").to_csv(data / "train.csv", index=False)
    body = yaml.safe_load((ROOT / "configs" / "models" / "muril_en_only.yaml").read_text(encoding="utf-8"))
    body.update(model_name=str(tiny_dir), max_len_train=16, max_len_infer=32, batch_size=4, grad_accum=1,
                epochs=1, seeds=[3], device="cpu")
    cfg = tmp_path / "tiny.yaml"
    cfg.write_text(yaml.safe_dump(body), encoding="utf-8")
    log = tmp_path / "runs.jsonl"
    _script("train_encoder").main(["--config", str(cfg), "--data-dir", str(data), "--runs-dir",
                                   str(tmp_path / "runs"), "--runs-log", str(log)])
    (rec,) = read_runs(log)
    slice_path = tmp_path / "slices" / "dev_dhoroni_bn.csv"
    return {"run": Path(rec["run_dir"]), "data": data, "dev": dev, "slice_path": slice_path,
            "slice": _write_slice(slice_path), "log": log, "tmp": tmp_path}


def _score_args(e: dict, *extra: str) -> list[str]:
    return ["--run-dir", str(e["run"]), "--slice", f"dhoroni_bn={e['slice_path']}", "--data-dir", str(e["data"]),
            "--device", "cpu", *extra]


def test_score_encoder_writes_slice_and_checks_dev_reproduction(encoder_run) -> None:
    run = encoder_run["run"]
    stored = (run / "dev_predictions.csv").read_bytes()
    assert _script("score_encoder_dev").main(_score_args(encoder_run, "--rescore-dev")) == 0
    sl = pd.read_csv(run / "dev_dhoroni_bn_predictions.csv")
    assert list(sl.columns) == ["id", "lang", "label", "pred", *PCOLS] and len(sl) == 12
    np.testing.assert_allclose(sl[PCOLS].sum(axis=1), 1.0, atol=1e-5)
    scoring = json.loads((run / "scoring.json").read_text(encoding="utf-8"))
    assert scoring["dhoroni_bn"]["fingerprint"] == frame_fingerprint(encoder_run["slice"])
    assert scoring["dhoroni_bn"]["max_len_infer"] == 32 and scoring["dhoroni_bn"]["truncated"] == 0
    assert scoring["dev"]["vs_stored"]["argmax_agreement"] == 1.0
    assert scoring["dev"]["vs_stored"]["max_abs_prob_diff"] < 1e-5
    assert (run / "dev_predictions.csv").read_bytes() == stored  # the stored dev file is never touched
    assert len(read_runs(encoder_run["log"])) == 1  # nothing appended to runs.jsonl


def test_score_encoder_keeps_existing_slice_and_fills_missing_dev(encoder_run) -> None:
    mod = _script("score_encoder_dev")
    run = encoder_run["run"]
    mod.main(_score_args(encoder_run))
    first = (run / "dev_dhoroni_bn_predictions.csv").read_bytes()
    pd.read_csv(run / "dev_predictions.csv").drop(columns=PCOLS).to_csv(run / "dev_predictions.csv", index=False)
    mod.main(_score_args(encoder_run))
    assert (run / "dev_dhoroni_bn_predictions.csv").read_bytes() == first  # kept without --overwrite
    dev = pd.read_csv(run / "dev_predictions.csv")
    assert set(PCOLS) <= set(dev.columns) and len(dev) == 27
    assert (run / "dev_predictions.noprobs.csv").exists()  # the original is kept, never silently lost
    scoring = json.loads((run / "scoring.json").read_text(encoding="utf-8"))
    assert scoring["dev"]["vs_stored_pred"]["argmax_agreement"] == 1.0


def test_scored_encoder_run_calibrates_end_to_end(encoder_run) -> None:
    _script("score_encoder_dev").main(_score_args(encoder_run))
    raw = yaml.safe_load((ROOT / "configs" / "calibration.yaml").read_text(encoding="utf-8"))
    raw.update(slices={"dhoroni_bn": str(encoder_run["slice_path"])}, out_dir=str(encoder_run["tmp"] / "cal"))
    raw["crossfit"]["n_folds"] = 3
    cfg = encoder_run["tmp"] / "cal.yaml"
    cfg.write_text(yaml.safe_dump(raw), encoding="utf-8")
    assert _script("calibrate_runs").main(["--run-dir", str(encoder_run["run"]), "--config", str(cfg),
                                           "--data-dir", str(encoder_run["data"]),
                                           "--runs-log", str(encoder_run["log"]), "--methods", "bias"]) == 0
    recs = read_runs(encoder_run["log"])
    assert [r.get("kind") for r in recs] == ["encoder", "calibrated"]
    assert recs[1]["parent_run_id"] == recs[0]["run_id"] and "dhoroni_bn" in recs[1]["dev_slices"]


def test_score_encoder_refuses_llm_runs_and_bad_slices(world, tmp_path: Path) -> None:
    mod = _script("score_encoder_dev")
    with pytest.raises(FileNotFoundError, match="train_config"):
        mod.main(["--run-dir", str(world["parents"][0]), "--device", "cpu"])
    for spec in ("noequals", "dev=x.csv", "bad name=x.csv"):
        with pytest.raises(ValueError):
            mod.parse_slices([spec])
    assert mod.parse_slices(None) == {"dhoroni_bn": "data/processed/dev_dhoroni_bn.csv"}
    with pytest.raises(PermissionError):
        mod.load_slice(str(world["data"] / "holdout.csv"), mod.load_config(ROOT / "configs" / "default.yaml"))
