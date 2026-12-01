"""scripts/{train_qlora,llm_eval,vram_probe,predict_llm}.py and kaggle/train_qlora_kaggle.py on
SYNTHETIC files (tmp_path) with a tiny RANDOM in-process Qwen3 on CPU. Numbers here are never results.
predict_llm.py runs only on SYNTHETIC tmp inputs (never the AISoMe test data): its gate, its refusals
of runs it cannot reproduce, and its outputs.
"""

from __future__ import annotations

import importlib.util
import json
import os
import shutil
import sys
from pathlib import Path

import pandas as pd
import pytest
import yaml
from _tiny import synthetic_frame
from _tiny_llm import TINY_REVISION, base_mapping, make_tiny_llm_dir, write_yaml

from stance.runlog import read_runs
from stance.split_files import file_sha256

ROOT = Path(__file__).resolve().parents[1]
LLM_CODE = [*sorted((ROOT / "src" / "stance" / "llm").glob("*.py")), ROOT / "scripts" / "train_qlora.py",
            ROOT / "scripts" / "llm_eval.py", ROOT / "scripts" / "vram_probe.py", ROOT / "kaggle" / "train_qlora_kaggle.py",
            ROOT / "scripts" / "check_llm_tokenizer.py"]


def _load(path: Path):
    spec = importlib.util.spec_from_file_location(f"mod_{path.stem}", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


@pytest.fixture(scope="module")
def tiny_dir(tmp_path_factory) -> Path:
    return make_tiny_llm_dir(tmp_path_factory.mktemp("tiny_qwen3"))


def _write_data(data_dir: Path) -> Path:
    """train/dev (+hi/bn copies) and a Dhoroni-like slice; ids follow the real '<id>#<lang>' scheme."""
    data_dir.mkdir(parents=True, exist_ok=True)
    for split, n, prefix in (("train", 12, "tr"), ("dev", 6, "dv")):
        df = synthetic_frame(n, ["en"], prefix)
        df.drop(columns="lang").to_csv(data_dir / f"{split}.csv", index=False)
        for lang in ("hi", "bn"):
            df.assign(id=df["id"] + f"#{lang}", lang=lang).to_csv(data_dir / f"{split}_{lang}.csv", index=False)
    synthetic_frame(4, ["bn"], "dh").to_csv(data_dir / "dev_dhoroni_bn.csv", index=False)
    return data_dir


def _final_records(runs: list[dict]) -> list[dict]:
    """The last line per run_id, in first-seen order: a run with extra slices logs a 'selection' line
    and then the superseding 'final' line."""
    last: dict[str, dict] = {}
    for rec in runs:
        last[rec["run_id"]] = rec
    return list(last.values())


def _config(path: Path, tiny_dir: Path, tmp: Path, kind: str, **overrides) -> Path:
    raw = base_mapping(tiny_dir, tmp, kind=kind, dhoroni_dev=str(tmp / "data" / "dev_dhoroni_bn.csv"),
                       eval_dhoroni=True, **overrides)
    return write_yaml(path, raw)


# ---- static guard: training/selection code never names holdout or test files -------------------

@pytest.mark.parametrize("path", LLM_CODE, ids=lambda p: p.name)
def test_llm_code_never_names_holdout_or_test_inputs(path: Path) -> None:
    text = path.read_text(encoding="utf-8")
    for needle in ("holdout.csv", "test_inputs", "test_en.csv", "aisome2026_test/"):
        assert needle not in text, f"{path.name} mentions {needle}"


# ---- predict_llm.py: gated -----------------------------------------------------------------------

def test_predict_llm_refuses_without_gate_flag(tmp_path: Path, capsys) -> None:
    mod = _load(ROOT / "scripts" / "predict_llm.py")
    out_dir = tmp_path / "pred"
    rc = mod.main(["--run-dir", str(tmp_path / "no_run"), "--inputs", str(tmp_path / "absent.csv"),
                   "--out-dir", str(out_dir)])
    assert rc == 2 and "--i-have-gate-c" in capsys.readouterr().err
    assert not out_dir.exists()


def test_predict_llm_gate_flag_is_opt_in() -> None:
    mod = _load(ROOT / "scripts" / "predict_llm.py")
    assert mod.parse_args(["--run-dir", "x"]).gate_c is False
    assert mod.parse_args(["--run-dir", "x", "--i-have-gate-c"]).gate_c is True


def _synthetic_inputs(path: Path) -> Path:
    """SYNTHETIC stand-in for the test inputs (id, raw_id, lang, text); never real test data."""
    df = synthetic_frame(6, ["hi", "bn"], "x").drop(columns="label")
    df.assign(raw_id=[f"r{i}" for i in range(len(df))])[["id", "raw_id", "lang", "text"]].to_csv(path, index=False)
    return path


def _predict(run_dir: Path, tmp: Path, data: Path) -> int:
    mod = _load(ROOT / "scripts" / "predict_llm.py")
    return mod.main(["--run-dir", str(run_dir), "--inputs", str(tmp / "inputs.csv"), "--out-dir", str(tmp / "pred"),
                     "--data-dir", str(data), "--i-have-gate-c"])


def _outputs(tmp: Path, run_dir: Path) -> list[str]:
    return sorted(p.name for p in (tmp / "pred").glob(f"{run_dir.name}_*")) if (tmp / "pred").exists() else []


def _tampered(run_dir: Path, suffix: str, *, record: dict | None = None, config: dict | None = None,
              drop: str | None = None) -> Path:
    """A copy of `run_dir` with run.json['config'] / llm_config.yaml entries changed (or one config key dropped)."""
    copy = run_dir.with_name(f"{run_dir.name}_{suffix}")
    shutil.copytree(run_dir, copy)
    rec = json.loads((copy / "run.json").read_text(encoding="utf-8"))
    rec["config"].update(record or {})
    (copy / "run.json").write_text(json.dumps(rec), encoding="utf-8")
    saved = yaml.safe_load((copy / "llm_config.yaml").read_text(encoding="utf-8"))
    saved.update(config or {})
    if drop:
        del saved[drop]
    (copy / "llm_config.yaml").write_text(yaml.safe_dump(saved), encoding="utf-8")
    return copy


def test_predict_llm_writes_outputs_and_provenance(tiny_dir: Path, tmp_path: Path) -> None:
    data = _write_data(tmp_path / "data")
    zs = _config(tmp_path / "zs.yaml", tiny_dir, tmp_path, "llm-zeroshot")
    q = _config(tmp_path / "q.yaml", tiny_dir, tmp_path, "llm-qlora", train_langs=["en", "hi", "bn"])
    assert _load(ROOT / "scripts" / "llm_eval.py").main(["--config", str(zs), "--data-dir", str(data)]) == 0
    assert _load(ROOT / "scripts" / "train_qlora.py").main(["--config", str(q), "--data-dir", str(data)]) == 0
    inputs = _synthetic_inputs(tmp_path / "inputs.csv")
    records = _final_records(read_runs(tmp_path / "runs.jsonl"))
    assert [r["kind"] for r in records] == ["llm-zeroshot", "llm-qlora"]
    assert all(r["record_stage"] == "final" for r in records)
    for rec in records:
        run_dir = Path(rec["run_dir"])
        assert _predict(run_dir, tmp_path, data) == 0
        assert _outputs(tmp_path, run_dir) == [f"{run_dir.name}_{s}" for s in
                                               ("submission_bn.csv", "submission_hi.csv", "test.csv", "test_meta.json")]
        meta = json.loads((tmp_path / "pred" / f"{run_dir.name}_test_meta.json").read_text(encoding="utf-8"))
        assert meta["config_id"] == rec["config_id"] and meta["prompt_sha"] == rec["config"]["prompt_sha"]
        assert meta["revision"] == TINY_REVISION and meta["resolved_revision"] is None  # local model dir
        assert meta["fingerprints"]["dev"] == rec["config"]["dev_fingerprint"]
        assert meta["fingerprints"]["train"] == rec["config"].get("train_fingerprint")
        assert meta["fingerprints"]["inputs_file_sha256"] == file_sha256(inputs)
        assert meta["versions"]["transformers"] and meta["versions"]["peft"] and meta["n_rows"] == 6
    assert records[1]["config"]["train_fingerprint"]  # the QLoRA run logged its train data


def test_predict_llm_refuses_runs_it_cannot_reproduce(tiny_dir: Path, tmp_path: Path) -> None:
    data = _write_data(tmp_path / "data")
    zs = _config(tmp_path / "zs.yaml", tiny_dir, tmp_path, "llm-zeroshot")
    assert _load(ROOT / "scripts" / "llm_eval.py").main(["--config", str(zs), "--data-dir", str(data)]) == 0
    run_dir = Path(read_runs(tmp_path / "runs.jsonl")[0]["run_dir"])
    _synthetic_inputs(tmp_path / "inputs.csv")
    cases = [
        (_tampered(run_dir, "smoke", record={"limit": 6}), "smoke"),
        (_tampered(run_dir, "prompt", record={"prompt_sha": "000000000000"}), "prompt"),
        (_tampered(run_dir, "rev", config={"revision": "f" * 40}), "revision"),
        (_tampered(run_dir, "legacy", drop="revision"), "pinned"),
    ]
    for bad_dir, match in cases:
        with pytest.raises(SystemExit, match=match):
            _predict(bad_dir, tmp_path, data)
        assert _outputs(tmp_path, bad_dir) == [], bad_dir.name  # refused before writing anything
    resolved = _tampered(run_dir, "resolved")
    rec = json.loads((resolved / "run.json").read_text(encoding="utf-8"))
    (resolved / "run.json").write_text(json.dumps({**rec, "resolved_revision": "e" * 40}), encoding="utf-8")
    with pytest.raises(SystemExit, match="resolve"):
        _predict(resolved, tmp_path, data)
    assert _outputs(tmp_path, resolved) == []
    assert _predict(run_dir, tmp_path, data) == 0  # the untouched run still predicts


def test_predict_llm_few_shot_needs_the_same_train_pool(tiny_dir: Path, tmp_path: Path) -> None:
    data = _write_data(tmp_path / "data")
    fs = _config(tmp_path / "fs.yaml", tiny_dir, tmp_path, "llm-fewshot", train_langs=["en", "hi", "bn"])
    assert _load(ROOT / "scripts" / "llm_eval.py").main(["--config", str(fs), "--data-dir", str(data)]) == 0
    rec = read_runs(tmp_path / "runs.jsonl")[-1]
    run_dir = Path(rec["run_dir"])
    _synthetic_inputs(tmp_path / "inputs.csv")
    assert _predict(run_dir, tmp_path, data) == 0
    meta = json.loads((tmp_path / "pred" / f"{run_dir.name}_test_meta.json").read_text(encoding="utf-8"))
    assert meta["fingerprints"]["few_shot_pool"] == rec["config"]["train_fingerprint"]
    assert meta["few_shot_ids"] == rec["few_shot_ids"] and len(meta["few_shot_ids"]) == 3

    shutil.rmtree(tmp_path / "pred")
    train = pd.read_csv(data / "train.csv")
    train.loc[len(train) - 1, "text"] = "a changed train comment"  # same ids, different pool
    train.to_csv(data / "train.csv", index=False)
    with pytest.raises(SystemExit, match="fingerprint"):
        _predict(run_dir, tmp_path, data)
    assert _outputs(tmp_path, run_dir) == []


# ---- train_qlora.py / llm_eval.py ------------------------------------------------------------------

def test_train_qlora_script_end_to_end(tiny_dir: Path, tmp_path: Path) -> None:
    data = _write_data(tmp_path / "data")
    cfg = _config(tmp_path / "tiny_qlora.yaml", tiny_dir, tmp_path, "llm-qlora", train_langs=["en", "hi", "bn"])
    mod = _load(ROOT / "scripts" / "train_qlora.py")
    assert mod.main(["--config", str(cfg), "--data-dir", str(data)]) == 0
    runs = read_runs(tmp_path / "runs.jsonl")
    assert [r["record_stage"] for r in runs] == ["selection", "final"] and runs[0]["run_id"] == runs[1]["run_id"]
    rec = runs[-1]
    assert rec["kind"] == "llm-qlora" and rec["train"]["langs"] == {"bn": 12, "en": 12, "hi": 12}
    assert rec["dev"]["n_rows"] == 18 and rec["dev_slices"]["dhoroni_bn"]["n_rows"] == 4
    assert set(rec["dev"]["files"]) == {"dev.csv", "dev_hi.csv", "dev_bn.csv"}
    assert (Path(rec["run_dir"]) / "adapter" / "adapter_config.json").exists()
    assert Path(rec["run_dir"]).parent == tmp_path / "runs"


def test_train_qlora_script_records_an_oom_slice_and_still_runs_every_seed(tiny_dir: Path, tmp_path: Path,
                                                                          monkeypatch) -> None:
    """A CUDA OOM while scoring the Dhoroni slice (the long-context pass after training) used to abort the
    run before any record and stop the remaining seeds."""
    import torch

    import stance.llm.train as llm_train

    real = llm_train.score_slice

    def fake(m, t, v, df, *a, **kw):
        if str(df["id"].iat[0]).startswith("dh"):
            raise torch.cuda.OutOfMemoryError("CUDA out of memory (synthetic)")
        return real(m, t, v, df, *a, **kw)

    monkeypatch.setattr(llm_train, "score_slice", fake)
    data = _write_data(tmp_path / "data")
    cfg = _config(tmp_path / "q.yaml", tiny_dir, tmp_path, "llm-qlora", train_langs=["en", "hi", "bn"])
    assert _load(ROOT / "scripts" / "train_qlora.py").main(["--config", str(cfg), "--data-dir", str(data),
                                                           "--seeds", "1", "2"]) == 0
    finals = _final_records(read_runs(tmp_path / "runs.jsonl"))
    assert [r["seed"] for r in finals] == [1, 2]
    assert all(r["dev_slices"]["dhoroni_bn"]["oom"] and r["dev"]["metrics"]["macro_f1"] >= 0 for r in finals)


def test_train_qlora_script_rejects_prompting_configs(tiny_dir: Path, tmp_path: Path) -> None:
    data = _write_data(tmp_path / "data")
    cfg = _config(tmp_path / "zs.yaml", tiny_dir, tmp_path, "llm-zeroshot")
    with pytest.raises(SystemExit, match="llm_eval"):
        _load(ROOT / "scripts" / "train_qlora.py").main(["--config", str(cfg), "--data-dir", str(data)])


def test_llm_eval_script_zero_and_few_shot(tiny_dir: Path, tmp_path: Path) -> None:
    data = _write_data(tmp_path / "data")
    mod = _load(ROOT / "scripts" / "llm_eval.py")
    zs = _config(tmp_path / "zs.yaml", tiny_dir, tmp_path, "llm-zeroshot")
    fs = _config(tmp_path / "fs.yaml", tiny_dir, tmp_path, "llm-fewshot", train_langs=["en", "hi", "bn"])
    assert mod.main(["--config", str(zs), "--data-dir", str(data)]) == 0
    assert mod.main(["--config", str(fs), "--data-dir", str(data), "--seeds", "1", "2"]) == 0
    runs = _final_records(read_runs(tmp_path / "runs.jsonl"))
    assert [r["kind"] for r in runs] == ["llm-zeroshot", "llm-fewshot", "llm-fewshot"]
    assert runs[1]["config_id"] == runs[2]["config_id"] and runs[1]["seed"] != runs[2]["seed"]
    assert all(len(r["few_shot_ids"]) == 3 for r in runs[1:]) and runs[0]["few_shot_ids"] == []
    assert all("dhoroni_bn" in r["dev_slices"] for r in runs)
    with pytest.raises(SystemExit, match="train_qlora"):
        mod.main(["--config", str(_config(tmp_path / "q.yaml", tiny_dir, tmp_path, "llm-qlora")), "--data-dir", str(data)])


def test_smoke_limit_goes_to_the_smoke_log(tiny_dir: Path, tmp_path: Path, monkeypatch) -> None:
    data = _write_data(tmp_path / "data")
    raw = base_mapping(tiny_dir, tmp_path, kind="llm-zeroshot")
    del raw["runs_dir"], raw["runs_log"]  # use the defaults, redirected to the smoke log by --limit
    cfg = write_yaml(tmp_path / "zs.yaml", raw)
    mod = _load(ROOT / "scripts" / "llm_eval.py")
    monkeypatch.setattr(mod, "ROOT", tmp_path)  # relative runs paths resolve under tmp, never the repo
    assert mod.main(["--config", str(cfg), "--data-dir", str(data), "--limit", "6",
                     "--base-config", str(ROOT / "configs" / "default.yaml")]) == 0
    rec = read_runs(tmp_path / "ml_pipeline" / "runs_smoke.jsonl")[0]
    assert rec["config"]["limit"] == 6 and rec["dev"]["n_rows"] == 6
    assert not (tmp_path / "ml_pipeline" / "runs.jsonl").exists()


# ---- vram_probe.py ----------------------------------------------------------------------------------

def test_vram_probe_reports_and_logs_nothing(tiny_dir: Path, tmp_path: Path, capsys) -> None:
    data = _write_data(tmp_path / "data")
    cfg = _config(tmp_path / "q.yaml", tiny_dir, tmp_path, "llm-qlora", train_langs=["en", "hi", "bn"],
                  gradient_checkpointing=True)
    mod = _load(ROOT / "scripts" / "vram_probe.py")
    assert mod.main(["--config", str(cfg), "--data-dir", str(data), "--steps", "2"]) == 0
    out = json.loads(capsys.readouterr().out)
    assert {"load", "train", "worst", "infer", "dev", "estimate"} <= set(out)
    assert out["train"]["steps"] == 2 and out["train"]["tokens_per_s"] > 0
    assert out["infer"]["prompt_tokens"] <= base_mapping(tiny_dir, tmp_path)["max_len_infer"]
    assert out["estimate"]["train_rows"] == 36 and out["estimate"]["steps_per_epoch"] == 9
    assert out["load"]["peak_gpu_mib"] is None  # CPU
    assert not (tmp_path / "runs.jsonl").exists() and not (tmp_path / "runs").exists()


def _probe_setup(tiny_dir: Path, tmp_path: Path):
    data = _write_data(tmp_path / "data")
    cfg = _config(tmp_path / "q.yaml", tiny_dir, tmp_path, "llm-qlora", train_langs=["en", "hi", "bn"])
    return data, cfg, _load(ROOT / "scripts" / "vram_probe.py")


def test_vram_probe_prints_partial_json_when_scoring_runs_out_of_memory(tiny_dir: Path, tmp_path: Path, capsys,
                                                                      monkeypatch) -> None:
    import torch

    data, cfg, mod = _probe_setup(tiny_dir, tmp_path)
    asked = []

    def oom(*a, **kw):
        asked.append((a[4], kw.get("min_batch")))
        raise torch.cuda.OutOfMemoryError("CUDA out of memory. Tried to allocate 1.20 GiB (synthetic)")

    monkeypatch.setattr(mod, "score_labels", oom)
    assert mod.main(["--config", str(cfg), "--data-dir", str(data), "--steps", "2"]) == 1
    out = json.loads(capsys.readouterr().out)  # printed although two phases failed
    assert out["train"]["steps"] == 2 and out["worst"]["rows"] >= 1 and out["load"]["trainable_params"] > 0
    assert out["infer"]["oom"] is True and "CUDA out of memory" in out["infer"]["error"] and out["dev"]["oom"] is True
    assert "estimate" not in out
    eval_batch = base_mapping(tiny_dir, tmp_path)["eval_batch_size"]
    assert asked[0] == (eval_batch, eval_batch)  # measured at exactly eval_batch_size, never halved


def test_vram_probe_keeps_measuring_after_a_training_oom(tiny_dir: Path, tmp_path: Path, capsys,
                                                         monkeypatch) -> None:
    import torch

    data, cfg, mod = _probe_setup(tiny_dir, tmp_path)

    def oom(*a, **kw):
        raise torch.cuda.OutOfMemoryError("CUDA out of memory (synthetic)")

    monkeypatch.setattr(mod, "micro_step", oom)
    assert mod.main(["--config", str(cfg), "--data-dir", str(data), "--steps", "2"]) == 1
    out = json.loads(capsys.readouterr().out)
    assert out["train"]["oom"] and out["worst"]["oom"] and "estimate" not in out
    assert out["infer"]["batch"] == base_mapping(tiny_dir, tmp_path)["eval_batch_size"] and out["dev"]["rows"] > 0


# ---- kaggle runner ------------------------------------------------------------------------------------

def _kaggle_dataset(root: Path, tiny_dir: Path, tmp: Path) -> Path:
    """The upload layout from kaggle/README.md, with the real package and a tiny CPU config."""
    shutil.copytree(ROOT / "src" / "stance", root / "src" / "stance", ignore=shutil.ignore_patterns("__pycache__"))
    (root / "configs" / "llm").mkdir(parents=True)
    shutil.copy(ROOT / "configs" / "default.yaml", root / "configs" / "default.yaml")
    raw = base_mapping(tiny_dir, tmp, kind="llm-qlora", train_langs=["en", "hi", "bn"],
                       dhoroni_dev="data/processed/dev_dhoroni_bn.csv", eval_dhoroni=True)
    write_yaml(root / "configs" / "llm" / "tiny.yaml", raw)
    _write_data(root / "data" / "processed")
    return root


def test_kaggle_dataset_check(tmp_path: Path, tiny_dir: Path) -> None:
    mod = _load(ROOT / "kaggle" / "train_qlora_kaggle.py")
    root = _kaggle_dataset(tmp_path / "input" / "stance-qlora", tiny_dir, tmp_path)
    csvs = mod.check_dataset(root)
    assert all(Path(c).name.startswith(("train", "dev")) for c in csvs) and len(csvs) == 7
    assert mod.find_dataset_root(tmp_path / "input") == root
    for bad in ("data/processed/holdout.csv", "data/processed/test_inputs.csv", "data/processed/holdout_hi.csv",
                "data/external/aisome2026_test/x.txt", "data/processed/other.csv", "extra/train.csv",
                # allowlist: anything not explicitly allowed, whatever its type
                "src/stance/notes.txt", "src/stance/__pycache__/x.cpython-311.pyc", "configs/other.yaml",
                "configs/llm/sub/x.yaml", "kaggle/helper.py", "pyproject.toml", "README.md", "notebook.ipynb",
                "data/processed/dev.parquet", "data/processed/sub/train.csv", "data.zip",
                # test data under an otherwise allowed name, or with any suffix
                "src/stance/test_helpers.py", "configs/llm/holdout_eval.yaml", "data/processed/train_aisome.csv",
                "data/processed/dev_holdout_bn.csv", "data/processed/TEST_inputs.parquet", "data/x/Holdout_notes.md",
                "data/AISoMe/readme.txt", "test"):
        path = root / bad
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("id,text\n", encoding="utf-8")
        with pytest.raises(PermissionError):
            mod.check_dataset(root)
        path.unlink()


def test_kaggle_runner_end_to_end_on_cpu(tmp_path: Path, tiny_dir: Path, monkeypatch) -> None:
    monkeypatch.setattr(sys, "path", list(sys.path))  # the runner prepends <dataset>/src
    monkeypatch.setenv("HF_HOME", os.environ.get("HF_HOME", str(tmp_path / "hf")))
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", os.environ.get("CUDA_VISIBLE_DEVICES", "0"))
    root = _kaggle_dataset(tmp_path / "input" / "stance-qlora", tiny_dir, tmp_path)
    work = tmp_path / "working"
    work.mkdir()
    mod = _load(ROOT / "kaggle" / "train_qlora_kaggle.py")
    assert mod.main(["--input-dir", str(tmp_path / "input"), "--work-dir", str(work),
                     "--config", "configs/llm/tiny.yaml", "--seeds", "5"]) == 0
    rec = read_runs(work / "runs.jsonl")[-1]
    assert rec["seed"] == 5 and rec["config"]["platform"] == "kaggle" and rec["record_stage"] == "final"
    assert rec["dev_slices"]["dhoroni_bn"]["n_rows"] == 4
    assert (work / "runs" / rec["run_id"] / "adapter" / "adapter_model.safetensors").exists()
    assert (work / "runs.zip").exists() and not (tmp_path / "runs.jsonl").exists()


def test_kaggle_runner_refuses_bf16_without_support(monkeypatch) -> None:
    """A T4 (sm75) has no native bf16, yet torch.cuda.is_bf16_supported() (emulation counted, the
    default) says True there; the runner must refuse by compute capability."""
    import torch

    mod = _load(ROOT / "kaggle" / "train_qlora_kaggle.py")
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "get_device_name", lambda *_: "Tesla T4")
    monkeypatch.setattr(torch.cuda, "is_bf16_supported", lambda *_, **__: True)  # what a T4 reports by default
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda *_: (7, 5))
    with pytest.raises(SystemExit, match="bf16"):
        mod.check_gpu("bfloat16")
    assert mod.check_gpu("float16") == "Tesla T4"
    monkeypatch.setattr(torch.cuda, "get_device_name", lambda *_: "NVIDIA A100")
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda *_: (8, 0))
    assert mod.check_gpu("bfloat16") == "NVIDIA A100"
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    with pytest.raises(SystemExit, match="GPU"):
        mod.check_gpu("float16")


def test_kaggle_config_is_fp16() -> None:
    from stance.llm.config import load_llm_config

    mod = _load(ROOT / "kaggle" / "train_qlora_kaggle.py")
    cfg = load_llm_config(ROOT / mod.DEFAULT_CONFIG)
    assert cfg.compute_dtype == "float16" and cfg.model_name == "Qwen/Qwen3-8B"
    assert pd.api.types.is_list_like(cfg.seeds)


@pytest.mark.parametrize("rel,allowed", [
    ("src/stance/__init__.py", True), ("src/stance/llm/model.py", True), ("configs/default.yaml", True),
    ("configs/llm/qwen3_8b_qlora_en_hi_bn.yaml", True), ("kaggle/train_qlora_kaggle.py", True),
    ("kaggle/README.md", True), ("data/processed/train_bn.csv", True), ("data/processed/dev_dhoroni_bn.csv", True),
    ("src/stance/llm/model.pyc", False), ("src/stance/py.typed", False), ("configs/default.yml", False),
    ("data/processed/train.csv.bak", False), ("data/processed/test.csv", False), ("src/testing.py", False),
    ("data/processed/dev_aisome.csv", False), ("kaggle/README.txt", False),
])
def test_kaggle_allowlist_per_file(rel: str, allowed: bool) -> None:
    mod = _load(ROOT / "kaggle" / "train_qlora_kaggle.py")
    if allowed:
        mod.check_file(rel)
    else:
        with pytest.raises(PermissionError):
            mod.check_file(rel)
