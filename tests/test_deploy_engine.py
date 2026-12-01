"""deploy/engine.py (the hosted app's model side) on CPU with a tiny RANDOM QLoRA run.

SYNTHETIC everything: the model is a 2-layer random Qwen3 (tests/_tiny_llm.py) trained for a few steps on
synthetic rows; uploads are synthetic CSVs. Labels and scores here are never results. The point: the serving
path (upload parse -> clean -> prompts -> score_labels) gives exactly the run's own saved dev predictions,
and the run checks refuse anything the deployment could not reproduce.
"""

from __future__ import annotations

import copy
import importlib.util
import io
import json
import shutil
import sys
import unicodedata
from pathlib import Path

import pandas as pd
import pytest
import yaml
from _tiny import synthetic_frame
from _tiny_llm import base_mapping, make_tiny_llm_dir, write_yaml

from stance.config import load_config
from stance.llm.rescore import load_rescore_settings
from stance.runlog import read_runs
from stance.serve import demo_result, parse_demo, parse_upload
from stance.serve_config import deploy_settings_from_mapping
from stance.split_files import file_sha256

ROOT = Path(__file__).resolve().parents[1]
HI = unicodedata.normalize("NFC", "जलवायु परिवर्तन गंभीर है")
BN = unicodedata.normalize("NFC", "জলবায়ু পরিবর্তন একটি গুরুতর উদ্বেগ")
RUN_FILES = ["adapter/adapter_config.json", "adapter/adapter_model.safetensors", "llm_config.yaml", "run.json",
             "dev_predictions.csv"]


def _load(path: Path):
    spec = importlib.util.spec_from_file_location(f"mod_{path.stem}", path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod  # dataclasses resolve string annotations through sys.modules
    spec.loader.exec_module(mod)
    return mod


engine = _load(ROOT / "deploy" / "engine.py")


def _write_data(data_dir: Path) -> Path:
    """SYNTHETIC train/dev (+hi/bn copies) with the real '<id>#<lang>' id scheme."""
    data_dir.mkdir(parents=True, exist_ok=True)
    for split, n, prefix in (("train", 12, "tr"), ("dev", 6, "dv")):
        df = synthetic_frame(n, ["en"], prefix)
        df.drop(columns="lang").to_csv(data_dir / f"{split}.csv", index=False)
        for lang in ("hi", "bn"):
            df.assign(id=df["id"] + f"#{lang}", lang=lang).to_csv(data_dir / f"{split}_{lang}.csv", index=False)
    return data_dir


def settings_for(run_dir: Path, **run_changes):
    raw = copy.deepcopy(yaml.safe_load((ROOT / "deploy" / "config.yaml").read_text(encoding="utf-8")))
    raw["run"].update(run_id=run_dir.name, files=list(RUN_FILES),
                      adapter_sha256=file_sha256(run_dir / "adapter" / "adapter_model.safetensors"))
    raw["run"].update(run_changes)
    return deploy_settings_from_mapping(raw, "<test>")


@pytest.fixture(scope="module")
def world(tmp_path_factory) -> dict:
    """One tiny QLoRA run (scripts/train_qlora.py on CPU) with saved dev predictions, plus a loaded engine."""
    tmp = tmp_path_factory.mktemp("deploy_engine")
    model = make_tiny_llm_dir(tmp / "tiny_qwen3")
    data = _write_data(tmp / "data")
    cfg = write_yaml(tmp / "q.yaml", base_mapping(model, tmp, kind="llm-qlora", train_langs=["en", "hi", "bn"]))
    assert _load(ROOT / "scripts" / "train_qlora.py").main(["--config", str(cfg), "--data-dir", str(data)]) == 0
    run_dir = Path(read_runs(tmp / "runs.jsonl")[-1]["run_dir"])
    settings = settings_for(run_dir)
    base = load_config(ROOT / "configs" / "default.yaml")
    run = engine.check_serving_run(run_dir, settings)
    eng = engine.load_engine(run, base, data)
    return {"tmp": tmp, "data": data, "run_dir": run_dir, "settings": settings, "base": base, "engine": eng}


def test_serving_checks_pass_on_the_untouched_run(world) -> None:
    run = engine.check_serving_run(world["run_dir"], world["settings"])
    assert run.adapter == world["run_dir"] / "adapter" and run.cfg.kind == "llm-qlora"
    assert run.record["run_id"] == world["run_dir"].name


def _copy(run_dir: Path, suffix: str) -> Path:
    copy_dir = run_dir.with_name(f"{run_dir.name}_{suffix}")
    shutil.copytree(run_dir, copy_dir)
    return copy_dir


def test_serving_checks_refuse_what_the_deployment_could_not_reproduce(world) -> None:
    run_dir, settings = world["run_dir"], world["settings"]
    with pytest.raises(RuntimeError, match="not the configured run"):
        engine.check_serving_run(_copy(run_dir, "other"), settings)
    with pytest.raises(RuntimeError, match="sha256"):
        engine.check_serving_run(run_dir, settings_for(run_dir, adapter_sha256="0" * 64))
    missing = _copy(run_dir, "missing")
    (missing / "dev_predictions.csv").unlink()
    with pytest.raises(RuntimeError, match="missing"):
        engine.check_serving_run(missing, settings_for(missing))
    prompt = _copy(run_dir, "prompt")
    rec = json.loads((prompt / "run.json").read_text(encoding="utf-8"))
    rec["run_id"] = prompt.name
    rec["config"]["prompt_sha"] = "000000000000"
    (prompt / "run.json").write_text(json.dumps(rec), encoding="utf-8")
    with pytest.raises(RuntimeError, match="prompt wording changed"):
        engine.check_serving_run(prompt, settings_for(prompt))
    smoke = _copy(run_dir, "smoke")
    rec = json.loads((smoke / "run.json").read_text(encoding="utf-8"))
    rec["run_id"] = smoke.name
    rec["config"]["limit"] = 6
    (smoke / "run.json").write_text(json.dumps(rec), encoding="utf-8")
    with pytest.raises(RuntimeError, match="smoke run"):
        engine.check_serving_run(smoke, settings_for(smoke))
    with pytest.raises(KeyError, match="unknown override"):
        engine.check_serving_run(run_dir, settings_for(run_dir, inference_overrides={"temperature": 2}))


def test_predict_upload_end_to_end(world) -> None:
    eng, settings = world["engine"], world["settings"]
    upload = ("﻿ID,Text,label\n"  # BOM, mixed-case header, a gold column that must be ignored
              f"z9,{HI},AGAINST\n"
              "a1,climate change is real serious crisis act,FAVOUR\n"
              "e0,   ,NONE\n"
              f"07,{BN},NONE\n").encode("utf-8")
    parsed = parse_upload(upload, settings)
    counted: list[int] = []
    out = engine.predict_upload(eng, parsed.frame, parsed.info, settings, world["base"], on_rows=counted.append)
    labels = pd.read_csv(io.StringIO(out.labels_csv), dtype=str, keep_default_na=False)
    assert list(labels.columns) == ["id", "label"] and labels["id"].tolist() == ["z9", "a1", "e0", "07"]
    assert set(labels["label"]) <= {"FAVOUR", "AGAINST", "NONE"} and labels["label"].iat[2] == "NONE"
    details = out.details
    assert details["empty_text"].tolist() == [False, False, True, False]
    assert details["lang"].tolist() == ["hi", "und", "und", "bn"]
    probs = details.loc[~details["empty_text"], ["p_FAVOUR", "p_AGAINST", "p_NONE"]].sum(axis=1)
    assert probs.round(6).eq(1.0).all()
    assert sum(counted) == 3  # progress counted every scored row once (forward hook), empty row not scored
    assert out.summary["n_rows"] == 4 and out.summary["n_empty_text"] == 1 and out.summary["prompt_tokens"] > 0
    payload = out.payload()
    assert set(payload) == {"labels_csv", "details_csv", "summary"} and HI not in json.dumps(payload)


def test_scores_do_not_depend_on_batching_or_upload_order(world) -> None:
    eng, settings = world["engine"], world["settings"]
    rows = [{"id": f"r{i}", "text": t} for i, t in enumerate([HI, BN, "warming hoax scam", "cricket movie song"])]
    one = engine.predict_upload(eng, parse_upload(pd.DataFrame(rows).to_csv(index=False).encode(), settings).frame,
                                {}, settings, world["base"]).details.set_index("id")
    rev = engine.predict_upload(eng, parse_upload(pd.DataFrame(rows[::-1]).to_csv(index=False).encode(),
                                                  settings).frame, {}, settings, world["base"]).details
    assert rev["id"].tolist() == ["r3", "r2", "r1", "r0"]  # output follows the upload order
    rev = rev.set_index("id").loc[one.index]
    assert (rev["label"] == one["label"]).all()
    assert (rev["p_FAVOUR"] - one["p_FAVOUR"]).abs().max() < 1e-5


def test_repeated_ids_go_through_the_real_scorer_in_upload_order(world) -> None:
    """The teacher-like file (hi and bn both numbered 1..n, ONE upload, an empty row between): accepted,
    and output row k is input row k. Each row's scores equal those of the same text under a unique id,
    so scores are placed by position, never by id."""
    eng, settings = world["engine"], world["settings"]
    assert settings.input.on_duplicate_ids == "warn"
    ids = ["1", "2", "3", "1", "2", "3"]
    texts = [HI, f"{HI} warming hoax", "", BN, f"{BN} cricket movie", "climate change is real"]  # SYNTHETIC
    upload = pd.DataFrame({"id": ids, "text": texts}).to_csv(index=False).encode("utf-8")
    parsed = parse_upload(upload, settings)
    out = engine.predict_upload(eng, parsed.frame, parsed.info, settings, world["base"])
    labels = pd.read_csv(io.StringIO(out.labels_csv), dtype=str, keep_default_na=False)
    details = pd.read_csv(io.StringIO(out.details_csv), dtype=str, keep_default_na=False)
    assert list(labels.columns) == ["id", "label"] and labels["id"].tolist() == ids
    assert details["row"].tolist() == ["1", "2", "3", "4", "5", "6"] and details["id"].tolist() == ids
    assert details["label"].tolist() == labels["label"].tolist() and labels["label"].iat[2] == "NONE"
    assert details["lang"].tolist() == ["hi", "hi", "und", "bn", "bn", "und"]
    assert out.summary["n_repeated_ids"] == 3
    assert out.summary["warnings"][0].startswith("3 ids repeat; output keeps your row order.")
    unique = pd.DataFrame({"id": [f"u{k}" for k in range(6)], "text": texts}).to_csv(index=False).encode("utf-8")
    ref = engine.predict_upload(eng, parse_upload(unique, settings).frame, {}, settings, world["base"]).details
    assert ref["p_FAVOUR"].dropna().round(6).nunique() > 1  # the texts score differently, so a swap would show
    assert out.details["label"].tolist() == ref["label"].tolist()
    for col in ("p_FAVOUR", "p_AGAINST", "p_NONE"):
        assert (out.details[col].fillna(-1.0) - ref[col].fillna(-1.0)).abs().max() < 1e-5, col


def test_a_sentence_check_scores_exactly_like_the_same_text_in_a_file(world) -> None:
    """POST /demo's one-row upload (stance.serve.parse_demo) through the real scorer: the same label and
    probabilities as the same text inside a multi-row file, read back by demo_result. SYNTHETIC text and model."""
    eng, settings = world["engine"], world["settings"]
    sentence = f"{BN} warming hoax"
    parsed = parse_demo(json.dumps({"text": f"  {sentence} "}).encode("utf-8"), "application/json", settings)
    out = engine.predict_upload(eng, parsed.frame, parsed.info, settings, world["base"])
    got = demo_result(out.details_csv)
    upload = pd.DataFrame({"id": ["a", "b", "c"], "text": [HI, sentence, "cricket movie song"]}).to_csv(index=False)
    ref = engine.predict_upload(eng, parse_upload(upload.encode("utf-8"), settings).frame, {}, settings,
                                world["base"]).details.iloc[1]
    probs = [c for c in got if c.startswith("p_")]
    assert probs == [f"p_{lab}" for lab in eng.run.cfg.labels]
    assert got["label"] == ref["label"] and got["lang"] == ref["lang"] == "bn" and got["empty_text"] is False
    assert max(abs(got[c] - ref[c]) for c in probs) < 2e-5  # 6-decimal file + batch padding noise
    assert sentence not in json.dumps(out.payload())  # the result entry holds no text
    blank = parse_demo(json.dumps({"text": "_x000D_"}).encode("utf-8"), "application/json", settings)
    empty = demo_result(engine.predict_upload(eng, blank.frame, blank.info, settings, world["base"]).details_csv)
    assert empty["empty_text"] is True and empty["label"] == settings.input.empty_text_label
    assert all(empty[c] is None for c in probs)


def test_rescore_dev_reproduces_the_runs_saved_predictions(world) -> None:
    settings = world["settings"]
    report = engine.rescore_dev(world["engine"], settings, world["base"], world["data"],
                                load_rescore_settings(ROOT / "configs" / "rescore.yaml"),
                                local_out_dir="runs/x/rescore_modal")
    record = report["record"]
    c = record["slices"]["dev"]["comparison"]
    assert c["n_rows"] == 18 and c["label_agreement"] == 1.0 and abs(c["macro_f1"]["delta"]) < 1e-12
    assert max(v["max_abs_delta"] for v in c["prob_abs_delta"].values()) < 1e-5
    assert report["reproduction"]["reproduced"] is True
    assert record["kind"] == "rescore" and "dev" not in record and "run_dir" not in record and "seed" not in record
    assert record["parent_run_id"] == world["run_dir"].name and record["tag"] == engine.RESCORE_TAG
    assert record["rescore_dir"] == str(Path("runs/x/rescore_modal"))
    assert report["upload_info"]["n_rows"] == 18 and report["upload_info"]["n_text_changed_by_cleaning"] == 0
    preds = pd.read_csv(io.StringIO(report["predictions_csv"]))
    assert len(preds) == 18 and {"lang", "detected_lang", "label", "pred"} <= set(preds.columns)
    again = json.loads(engine.to_json({k: v for k, v in report.items() if k != "predictions_csv"}))
    assert again["record"]["run_id"] == record["run_id"]


def test_rescore_dev_refuses_changed_dev_files(world, tmp_path: Path) -> None:
    data = tmp_path / "data"
    shutil.copytree(world["data"], data)
    dev = pd.read_csv(data / "dev.csv")
    dev.loc[0, "text"] = dev.loc[0, "text"] + " changed"
    dev.to_csv(data / "dev.csv", index=False)
    with pytest.raises(RuntimeError, match="fingerprint"):
        engine.rescore_dev(world["engine"], world["settings"], world["base"], data,
                           load_rescore_settings(ROOT / "configs" / "rescore.yaml"), local_out_dir="x")
