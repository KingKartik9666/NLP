"""scripts/rescore_llm_dev.py and stance.llm.rescore on SYNTHETIC data with a tiny RANDOM in-process
Qwen3 on CPU (tests/_tiny_llm.py). Prediction frames below are hand-made; numbers here are never results.

The one test that loads the real Qwen3-8B run is marked slow (GPU) and is skipped by default.
"""

from __future__ import annotations

import importlib.util
import json
import shutil
from pathlib import Path

import pandas as pd
import pytest
import yaml
from _tiny import synthetic_frame
from _tiny_llm import base_mapping, make_tiny_llm_dir, write_yaml

from stance.llm.rescore import (
    RESCORE_KIND, RescoreSettings, compare_predictions, load_rescore_settings, read_scored, rescore_record,
    within_tolerance,
)
from stance.report import aggregate, usable_runs
from stance.runlog import read_runs

ROOT = Path(__file__).resolve().parents[1]
LABELS = ["FAVOUR", "AGAINST", "NONE"]
NEW_CODE = [ROOT / "scripts" / "rescore_llm_dev.py", ROOT / "src" / "stance" / "llm" / "rescore.py",
            ROOT / "src" / "stance" / "llm" / "overrides.py", ROOT / "src" / "stance" / "prediction_inputs.py"]
REAL_8B = ROOT / "runs" / "qwen3_8b_qlora_en_hi_bn_s42_20261129-234205_53e061"


def _load(path: Path, name: str | None = None):
    spec = importlib.util.spec_from_file_location(name or f"mod_{path.stem}", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


@pytest.mark.parametrize("path", NEW_CODE, ids=lambda p: p.name)
def test_new_code_never_names_holdout_or_test_inputs(path: Path) -> None:
    text = path.read_text(encoding="utf-8")
    for needle in ("holdout.csv", "test_inputs", "test_en.csv", "aisome2026_test/"):
        assert needle not in text, f"{path.name} mentions {needle}"


# ---- comparison math on hand-made prediction frames (SYNTHETIC) -----------------------------------

def _frame(rows: list[tuple]) -> pd.DataFrame:
    """rows: (id, lang, gold, pred, p_FAVOUR, p_AGAINST, p_NONE)."""
    df = pd.DataFrame(rows, columns=["id", "lang", "label", "pred", "p_FAVOUR", "p_AGAINST", "p_NONE"])
    return df.assign(label_mass=0.99, truncated=False)


SAVED = _frame([
    ("e0", "en", "FAVOUR", "FAVOUR", 0.8, 0.1, 0.1), ("e1", "en", "AGAINST", "AGAINST", 0.1, 0.8, 0.1),
    ("e2", "en", "NONE", "NONE", 0.1, 0.1, 0.8), ("h0", "hi", "FAVOUR", "FAVOUR", 0.8, 0.1, 0.1),
    ("h1", "hi", "AGAINST", "AGAINST", 0.1, 0.8, 0.1), ("h2", "hi", "NONE", "NONE", 0.1, 0.1, 0.8),
])


def _new() -> pd.DataFrame:
    """SAVED with h0 flipped FAVOUR -> NONE (|dp| F .5, N .5) and e1 shifted (|dp| A .1, N .1); rows reordered."""
    new = SAVED.copy()
    new.loc[new["id"] == "h0", ["pred", "p_FAVOUR", "p_NONE"]] = ["NONE", 0.3, 0.6]
    new.loc[new["id"] == "e1", ["p_AGAINST", "p_NONE"]] = [0.7, 0.2]
    return new.iloc[::-1].reset_index(drop=True).assign(label_mass=1.0)


def test_identical_predictions_compare_as_equal() -> None:
    c = compare_predictions(SAVED, SAVED.copy(), LABELS)
    assert c["label_agreement"] == 1.0 and c["n_disagree"] == 0 and c["disagreements"] == []
    assert c["macro_f1"] == {"saved": 1.0, "new": 1.0, "delta": 0.0}
    assert all(v == {"mean_abs_delta": 0.0, "max_abs_delta": 0.0} for v in c["prob_abs_delta"].values())
    assert c["truncated_mismatch"] == 0 and not c["subset"]


def test_comparison_math_on_a_hand_computed_case() -> None:
    c = compare_predictions(SAVED, _new(), LABELS)
    assert c["n_rows"] == 6 and c["n_disagree"] == 1 and c["label_agreement"] == pytest.approx(5 / 6)
    assert c["disagreements"] == [{"id": "h0", "lang": "hi", "label": "FAVOUR", "saved": "FAVOUR", "new": "NONE"}]
    # new: FAVOUR P 1 R .5 F1 2/3; AGAINST 1; NONE P 2/3 R 1 F1 .8 -> macro (2/3 + 1 + .8) / 3
    new_f1 = (2 / 3 + 1 + 0.8) / 3
    assert c["macro_f1"]["saved"] == 1.0 and c["macro_f1"]["new"] == pytest.approx(new_f1)
    assert c["macro_f1"]["delta"] == pytest.approx(new_f1 - 1)
    # hi only: FAVOUR F1 0, AGAINST 1, NONE P .5 R 1 F1 2/3; en unchanged
    assert c["per_language"]["hi"]["macro_f1"]["new"] == pytest.approx((0 + 1 + 2 / 3) / 3)
    assert c["per_language"]["en"]["macro_f1"] == {"saved": 1.0, "new": 1.0, "delta": 0.0}
    assert c["per_language"]["hi"]["label_agreement"] == pytest.approx(2 / 3)
    assert c["per_language"]["en"]["label_agreement"] == 1.0
    assert c["per_class"]["FAVOUR"]["recall"] == pytest.approx({"saved": 1.0, "new": 0.5, "delta": -0.5})
    dp = c["prob_abs_delta"]
    assert dp["FAVOUR"]["mean_abs_delta"] == pytest.approx(0.5 / 6) and dp["FAVOUR"]["max_abs_delta"] == pytest.approx(0.5)
    assert dp["AGAINST"]["mean_abs_delta"] == pytest.approx(0.1 / 6) and dp["AGAINST"]["max_abs_delta"] == pytest.approx(0.1)
    assert dp["NONE"]["mean_abs_delta"] == pytest.approx(0.6 / 6) and dp["NONE"]["max_abs_delta"] == pytest.approx(0.5)
    assert c["label_mass_mean"] == pytest.approx({"saved": 0.99, "new": 1.0, "delta": 0.01})


def test_comparison_refuses_mismatched_rows_and_allows_a_subset() -> None:
    new = _new()
    with pytest.raises(ValueError, match="ids differ"):
        compare_predictions(SAVED, new.iloc[:4], LABELS)
    extra = pd.concat([new, new.iloc[[0]].assign(id="x9")], ignore_index=True)
    with pytest.raises(ValueError, match="ids differ"):
        compare_predictions(SAVED, extra, LABELS, subset=True)
    sub = compare_predictions(SAVED, new[new["lang"] == "hi"], LABELS, subset=True)
    assert sub["subset"] and sub["n_rows"] == 3 and sub["n_saved_rows"] == 6 and set(sub["per_language"]) == {"hi"}
    gold = new.copy()
    gold.loc[gold["id"] == "e0", "label"] = "NONE"
    with pytest.raises(ValueError, match="gold label"):
        compare_predictions(SAVED, gold, LABELS)
    with pytest.raises(ValueError, match="outside the labels"):
        compare_predictions(SAVED, new.assign(pred="MAYBE"), LABELS)
    with pytest.raises(ValueError, match="missing columns"):
        compare_predictions(SAVED, new.drop(columns="p_NONE"), LABELS)


def test_read_scored_parses_flags_and_checks_columns(tmp_path: Path) -> None:
    path = tmp_path / "dev_predictions.csv"
    SAVED.assign(truncated=[True, False] * 3).to_csv(path, index=False)
    df = read_scored(path, LABELS)
    assert df["truncated"].dtype == bool and df["truncated"].tolist() == [True, False] * 3
    SAVED.drop(columns="pred").to_csv(path, index=False)
    with pytest.raises(ValueError, match="missing columns"):
        read_scored(path, LABELS)
    pd.concat([SAVED, SAVED.iloc[[0]]]).to_csv(path, index=False)
    with pytest.raises(ValueError, match="duplicate ids"):
        read_scored(path, LABELS)


def test_tolerance_boundaries() -> None:
    s = RescoreSettings(min_label_agreement=0.99, max_abs_macro_f1_delta=0.01, dir_prefix="rescore_",
                        runs_log="a", smoke_runs_log="b")

    def verdict(agree: float, delta: float) -> bool:
        return within_tolerance({"label_agreement": agree, "macro_f1": {"delta": delta}}, s)["reproduced"]

    assert verdict(0.99, 0.01) and verdict(1.0, -0.01) and verdict(0.995, 0.0)
    assert not verdict(0.989, 0.0) and not verdict(1.0, 0.0101) and not verdict(1.0, -0.0101)


def test_shipped_rescore_settings_and_validation(tmp_path: Path) -> None:
    s = load_rescore_settings(ROOT / "configs" / "rescore.yaml")
    assert (s.min_label_agreement, s.max_abs_macro_f1_delta) == (0.99, 0.01)
    assert s.runs_log == "ml_pipeline/runs.jsonl" and s.smoke_runs_log == "ml_pipeline/runs_smoke.jsonl"
    raw = yaml.safe_load((ROOT / "configs" / "rescore.yaml").read_text(encoding="utf-8"))
    for bad, error in [({**raw, "extra": 1}, KeyError), ({k: v for k, v in raw.items() if k != "dir_prefix"}, KeyError),
                       ({**raw, "min_label_agreement": 1.5}, ValueError)]:
        path = write_yaml(tmp_path / "bad.yaml", bad)
        with pytest.raises(error):
            load_rescore_settings(path)


# ---- the record can never be mistaken for a training run (SYNTHETIC records) ----------------------

def _parent() -> dict:
    return {"run_id": "llm_s42_x", "kind": "llm-qlora", "config_id": "abc", "seed": 42, "name": "llm",
            "model": "qwen3-8b", "timestamp": "2026-11-30T01:00:00+00:00", "run_dir": "runs/llm_s42_x",
            "config": {"platform": "colab"}, "versions": {"torch": "x"},
            "dev": {"metrics": {"macro_f1": 0.7, "per_language": {g: {"macro_f1": 0.7} for g in ("en", "hi", "bn")}}}}


def _rescore_rec(parent: dict, tmp: Path) -> dict:
    comparison = compare_predictions(SAVED, SAVED.copy(), LABELS)
    return rescore_record(parent, tag="local", limit=None, overrides={"eval_batch_size": {"run": 4, "local": 1}},
                          inference={"eval_batch_size": 1}, slices={"dev": {"comparison": comparison}},
                          verdict={"reproduced": True}, environment={"device": "cuda"}, rescore_dir=tmp)


def test_rescore_record_is_invisible_to_tables_and_selection(tmp_path: Path) -> None:
    parent = _parent()
    rec = _rescore_rec(parent, tmp_path)
    assert rec["kind"] == RESCORE_KIND and rec["parent_run_id"] == parent["run_id"]
    assert rec["run_id"].startswith(f"{parent['run_id']}__rescore-local_") and rec["run_id"] != parent["run_id"]
    assert not {"dev", "run_dir", "config_id", "seed"} & set(rec)
    assert rec["parent_platform"] == "colab" and rec["parent_seed"] == 42
    assert usable_runs([parent, rec]) == ([parent], 1)
    assert len(aggregate([parent, rec])) == 1

    final_test = _load(ROOT / "scripts" / "final_test.py", "final_test_for_rescore")
    seeds = [{**_parent(), "run_id": f"llm_s{s}", "seed": s} for s in (42, 43, 44)]
    log = tmp_path / "runs.jsonl"
    log.write_text("\n".join(json.dumps(r) for r in [*seeds, *(_rescore_rec(r, tmp_path) for r in seeds)]) + "\n",
                   encoding="utf-8")
    best, ranking = final_test.select_winner(log)
    assert best["kind"] == "llm-qlora" and [g["n_seeds"] for g in ranking] == [3]

    calibrate = _load(ROOT / "scripts" / "calibrate_runs.py", "calibrate_for_rescore")
    out = tmp_path / "runs" / "llm_s42" / "rescore_local"
    out.mkdir(parents=True)
    (out / "rescore.json").write_text(json.dumps(rec), encoding="utf-8")
    with pytest.raises(FileNotFoundError):
        calibrate.load_parent(out, log)


# ---- scripts/rescore_llm_dev.py end to end (tiny RANDOM model on CPU, SYNTHETIC files) ------------

def _write_data(data_dir: Path) -> Path:
    data_dir.mkdir(parents=True, exist_ok=True)
    for split, n, prefix in (("train", 12, "tr"), ("dev", 6, "dv")):
        df = synthetic_frame(n, ["en"], prefix)
        df.drop(columns="lang").to_csv(data_dir / f"{split}.csv", index=False)
        for lang in ("hi", "bn"):
            df.assign(id=df["id"] + f"#{lang}", lang=lang).to_csv(data_dir / f"{split}_{lang}.csv", index=False)
    synthetic_frame(4, ["bn"], "dh").to_csv(data_dir / "dev_dhoroni_bn.csv", index=False)
    return data_dir


@pytest.fixture(scope="module")
def world(tmp_path_factory) -> dict:
    """One tiny QLoRA run (train_qlora.py, CPU) with saved dev + Dhoroni predictions, and a rescore config."""
    tmp = tmp_path_factory.mktemp("rescore")
    model = make_tiny_llm_dir(tmp / "tiny_qwen3")
    data = _write_data(tmp / "data")
    cfg = write_yaml(tmp / "q.yaml", base_mapping(model, tmp, kind="llm-qlora", train_langs=["en", "hi", "bn"],
                                                  dhoroni_dev=str(data / "dev_dhoroni_bn.csv"), eval_dhoroni=True))
    assert _load(ROOT / "scripts" / "train_qlora.py").main(["--config", str(cfg), "--data-dir", str(data)]) == 0
    run_dir = Path(read_runs(tmp / "runs.jsonl")[-1]["run_dir"])
    raw = yaml.safe_load((ROOT / "configs" / "rescore.yaml").read_text(encoding="utf-8"))
    settings = write_yaml(tmp / "rescore.yaml", {**raw, "runs_log": str(tmp / "rescore.jsonl"),
                                                 "smoke_runs_log": str(tmp / "rescore_smoke.jsonl")})
    return {"tmp": tmp, "data": data, "run_dir": run_dir, "settings": settings}


def _rescore(world: dict, run_dir: Path, *extra: str, data: Path | None = None) -> int:
    mod = _load(ROOT / "scripts" / "rescore_llm_dev.py")
    return mod.main(["--run-dir", str(run_dir), "--config", str(world["settings"]),
                     "--data-dir", str(data or world["data"]), *extra])


def _records(world: dict, smoke: bool = False) -> list[dict]:
    return read_runs(world["tmp"] / ("rescore_smoke.jsonl" if smoke else "rescore.jsonl"))


def test_rescore_without_overrides_reproduces_exactly(world: dict) -> None:
    run_dir = world["run_dir"]
    assert _rescore(world, run_dir, "--dhoroni", "--tag", "same") == 0
    out = run_dir / "rescore_same"
    assert sorted(p.name for p in out.iterdir()) == ["dev_dhoroni_bn_predictions.csv", "dev_predictions.csv",
                                                     "rescore.json"]
    rec = _records(world)[-1]
    assert rec == json.loads((out / "rescore.json").read_text(encoding="utf-8"))
    assert rec["kind"] == "rescore" and rec["overrides"] == {} and rec["limit"] is None
    assert rec["parent_run_id"] == run_dir.name and rec["prompt_sha"] and rec["versions"]["transformers"]
    for name in ("dev", "dhoroni_bn"):
        c = rec["slices"][name]["comparison"]
        assert c["label_agreement"] == 1.0 and c["n_disagree"] == 0 and c["truncated_mismatch"] == 0
        assert abs(c["macro_f1"]["delta"]) < 1e-12
        assert max(v["max_abs_delta"] for v in c["prob_abs_delta"].values()) < 1e-6
    assert rec["slices"]["dev"]["n_rows"] == 18 and rec["slices"]["dhoroni_bn"]["n_rows"] == 4
    assert rec["reproduction"]["reproduced"] is True


def test_label_rows_head_and_batch_one_give_the_same_label_probabilities(world: dict) -> None:
    """The local 8B setting (3-row head, batch 1) must not change predictions: shown on the tiny model."""
    assert _rescore(world, world["run_dir"], "--label-head", "label_rows", "--eval-batch-size", "1",
                    "--tag", "rows") == 0
    rec = _records(world)[-1]
    assert rec["overrides"] == {"label_head": {"run": "full", "local": "label_rows"},
                                "eval_batch_size": {"run": 3, "local": 1}}
    assert rec["inference"]["label_head"] == "label_rows" and rec["inference"]["eval_batch_size"] == 1
    c = rec["slices"]["dev"]["comparison"]
    assert c["label_agreement"] == 1.0 and max(v["max_abs_delta"] for v in c["prob_abs_delta"].values()) < 1e-4
    assert c["label_mass_mean"]["new"] == pytest.approx(1.0) and c["label_mass_mean"]["saved"] < 1.0
    assert set(rec["slices"]) == {"dev"}  # no --dhoroni


def test_limit_goes_to_the_smoke_log_and_check_only_writes_nothing(world: dict, capsys) -> None:
    run_dir = world["run_dir"]
    before = len(_records(world))
    assert _rescore(world, run_dir, "--limit", "4", "--tag", "quick") == 0
    smoke = _records(world, smoke=True)[-1]
    assert smoke["limit"] == 4 and (run_dir / "rescore_quick_limit4").is_dir()
    c = smoke["slices"]["dev"]["comparison"]
    assert c["subset"] and c["n_rows"] == 4 and c["n_saved_rows"] == 18
    assert len(_records(world)) == before

    assert _rescore(world, run_dir, "--dhoroni", "--tag", "plan", "--check-only") == 0
    assert "checks passed" in capsys.readouterr().out
    assert not (run_dir / "rescore_plan").exists() and len(_records(world)) == before


def _copy(run_dir: Path, suffix: str, *, record: dict | None = None, config: dict | None = None,
          top: dict | None = None) -> Path:
    """A copy of `run_dir` with run.json['config'] / run.json top-level / llm_config.yaml entries changed."""
    copy = run_dir.with_name(f"{run_dir.name}_{suffix}")
    shutil.copytree(run_dir, copy, ignore=shutil.ignore_patterns("rescore_*"))
    rec = json.loads((copy / "run.json").read_text(encoding="utf-8"))
    rec["config"].update(record or {})
    rec.update(top or {})
    (copy / "run.json").write_text(json.dumps(rec), encoding="utf-8")
    saved = yaml.safe_load((copy / "llm_config.yaml").read_text(encoding="utf-8"))
    saved.update(config or {})
    (copy / "llm_config.yaml").write_text(yaml.safe_dump(saved), encoding="utf-8")
    return copy


def test_refusals_write_nothing(world: dict) -> None:
    run_dir, before = world["run_dir"], len(_records(world))
    flipped = _copy(run_dir, "flipped")  # saved predictions that no longer give the logged Macro-F1
    preds = pd.read_csv(flipped / "dev_predictions.csv")
    logged = json.loads((run_dir / "run.json").read_text(encoding="utf-8"))["dev"]["metrics"]["macro_f1"]
    wrong = preds["label"].map(lambda lab: LABELS[(LABELS.index(lab) + 1) % 3])
    preds["pred"] = wrong if logged == 1.0 else preds["label"]  # Macro-F1 0 or 1, never the logged value
    preds.to_csv(flipped / "dev_predictions.csv", index=False)
    no_dhoroni = _copy(run_dir, "nodh")
    (no_dhoroni / "dev_dhoroni_bn_predictions.csv").unlink()
    (run_dir / "rescore_exists").mkdir(exist_ok=True)
    cases = [
        (_copy(run_dir, "smoke", record={"limit": 6}), [], "smoke"),
        (_copy(run_dir, "prompt", record={"prompt_sha": "000000000000"}), [], "prompt"),
        (_copy(run_dir, "rev", config={"revision": "f" * 40}), [], "revision"),
        (_copy(run_dir, "cal", top={"kind": "calibrated"}), [], "not an LLM run"),
        (flipped, [], "not the logged result"),
        (no_dhoroni, ["--dhoroni"], "missing"),
        (run_dir, ["--embed-on-cpu"], "refused"),
        (run_dir, ["--tag", "bad tag"], "--tag"),
        (run_dir, ["--tag", "exists"], "already exists"),
    ]
    for bad_dir, extra, match in cases:
        tag = [] if "--tag" in extra else ["--tag", "refused"]
        with pytest.raises(SystemExit, match=match):
            _rescore(world, bad_dir, *extra, *tag)
        assert not (bad_dir / "rescore_refused").exists(), (bad_dir.name, match)
    changed = world["tmp"] / "data_changed"
    shutil.copytree(world["data"], changed)
    dev_hi = pd.read_csv(changed / "dev_hi.csv")
    dev_hi.loc[0, "text"] = "a changed dev comment"
    dev_hi.to_csv(changed / "dev_hi.csv", index=False)
    with pytest.raises(SystemExit, match="fingerprint"):
        _rescore(world, run_dir, "--tag", "refused", data=changed)
    resolved = _copy(run_dir, "resolved", top={"resolved_revision": "e" * 40})
    with pytest.raises(SystemExit, match="resolve"):  # checked after loading, before any output
        _rescore(world, resolved, "--tag", "refused")
    assert not (resolved / "rescore_refused").exists() and not (run_dir / "rescore_refused").exists()
    assert len(_records(world)) == before


# ---- real model (GPU, slow; never run in the default suite) ----------------------------------------

@pytest.mark.slow
def test_real_8b_run_rescores_locally_on_a_few_rows(tmp_path: Path) -> None:
    """Loads Qwen3-8B (cached, NF4) on the local GPU with the shipped preset; a quick reproduction check."""
    import torch

    if not torch.cuda.is_available() or not REAL_8B.is_dir():
        pytest.skip("needs the RTX 4050 and the merged Qwen3-8B run")
    mod = _load(ROOT / "scripts" / "rescore_llm_dev.py")
    out, log = tmp_path / "rescore", tmp_path / "rescore_smoke.jsonl"
    assert mod.main(["--run-dir", str(REAL_8B), "--overrides", "configs/local_rtx4050.yaml", "--limit", "6",
                     "--out-dir", str(out), "--runs-log", str(log), "--tag", "pytest"]) == 0
    rec = read_runs(log)[-1]
    assert rec["inference"]["embed_on_cpu"] and rec["inference"]["label_head"] == "label_rows"
    assert rec["slices"]["dev"]["comparison"]["n_rows"] == 6
