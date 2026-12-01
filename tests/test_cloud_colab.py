"""scripts/make_cloud_bundle.py, colab/train_qlora_colab.py, colab/train_qlora_8b.ipynb and
scripts/merge_cloud_runs.py on SYNTHETIC files in tmp_path, with a tiny RANDOM in-process Qwen3 on CPU.
Nothing here touches the real runs/, ml_pipeline/runs.jsonl or the GPU; numbers are never results.
"""

from __future__ import annotations

import importlib.util
import json
import os
import re
import shutil
import sys
import zipfile
from pathlib import Path
from types import SimpleNamespace

import pytest
import yaml
from _tiny import synthetic_frame
from _tiny_llm import base_mapping, make_tiny_llm_dir, write_yaml

ROOT = Path(__file__).resolve().parents[1]
RUNNER_PATH = ROOT / "colab" / "train_qlora_colab.py"
NOTEBOOK = ROOT / "colab" / "train_qlora_8b.ipynb"
CORE = ["data/processed/train.csv", "data/processed/train_hi.csv", "data/processed/train_bn.csv",
        "data/processed/dev.csv", "data/processed/dev_hi.csv", "data/processed/dev_bn.csv"]


def _load(path: Path):
    """Import a script by path; registered in sys.modules so its dataclasses resolve their annotations."""
    name = f"cloud_test_{path.stem}"
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


@pytest.fixture(scope="module")
def builder():
    return _load(ROOT / "scripts" / "make_cloud_bundle.py")


@pytest.fixture(scope="module")
def runner():
    return _load(RUNNER_PATH)


@pytest.fixture(scope="module")
def merger():
    return _load(ROOT / "scripts" / "merge_cloud_runs.py")


@pytest.fixture(scope="module")
def tiny_dir(tmp_path_factory) -> Path:
    return make_tiny_llm_dir(tmp_path_factory.mktemp("tiny_qwen3"))


def _write_data(data_dir: Path) -> None:
    """SYNTHETIC train/dev (+hi/bn copies with '<id>#<lang>' ids) and a Dhoroni-like slice."""
    data_dir.mkdir(parents=True, exist_ok=True)
    for split, n, prefix in (("train", 12, "tr"), ("dev", 6, "dv")):
        df = synthetic_frame(n, ["en"], prefix)
        df.drop(columns="lang").to_csv(data_dir / f"{split}.csv", index=False)
        for lang in ("hi", "bn"):
            df.assign(id=df["id"] + f"#{lang}", lang=lang).to_csv(data_dir / f"{split}_{lang}.csv", index=False)
    synthetic_frame(4, ["bn"], "dh").to_csv(data_dir / "dev_dhoroni_bn.csv", index=False)


def _fake_repo(root: Path, tiny_dir: Path) -> Path:
    """A project copy: the real package, configs and runner, a tiny CPU config, SYNTHETIC data, plus
    files that must never be bundled (holdout/test files, back-translations, notes)."""
    shutil.copytree(ROOT / "src" / "stance", root / "src" / "stance", ignore=shutil.ignore_patterns("__pycache__"))
    (root / "configs" / "llm").mkdir(parents=True)
    shutil.copy(ROOT / "configs" / "default.yaml", root / "configs" / "default.yaml")
    shutil.copy(ROOT / "configs" / "llm" / "qwen3_8b_qlora_en_hi_bn.yaml", root / "configs" / "llm")
    raw = base_mapping(tiny_dir, root, kind="llm-qlora", train_langs=["en", "hi", "bn"],
                       dhoroni_dev="data/processed/dev_dhoroni_bn.csv", eval_dhoroni=True)
    write_yaml(root / "configs" / "llm" / "tiny.yaml", raw)
    _write_data(root / "data" / "processed")
    (root / "data" / "synthetic").mkdir(parents=True)
    for lang in ("hi", "bn"):
        synthetic_frame(3, [lang], f"sy{lang}").to_csv(root / "data" / "synthetic" / f"synth_{lang}.csv", index=False)
    for junk in ("data/processed/holdout.csv", "data/processed/test_inputs.csv", "data/processed/test_en.csv",
                 "data/processed/dev_hi_en.csv", "data/external/aisome2026_test/comments.csv", "src/stance/notes.txt"):
        (root / junk).parent.mkdir(parents=True, exist_ok=True)
        (root / junk).write_text("id,text\n1,never bundle me\n", encoding="utf-8")
    (root / "colab").mkdir()
    shutil.copy(RUNNER_PATH, root / "colab" / "train_qlora_colab.py")
    return root


def _build(builder, repo: Path, out_dir: Path, *flags: str, name: str = "bundle.zip") -> Path:
    assert builder.main(["--root", str(repo), "--out-dir", str(out_dir), "--name", name, *flags]) == 0
    return out_dir / name


def _expected_files(repo: Path, *extra: str) -> set[str]:
    code = {p.relative_to(repo).as_posix() for p in (repo / "src" / "stance").rglob("*.py")}
    return code | {"configs/default.yaml", "configs/llm/tiny.yaml", "configs/llm/qwen3_8b_qlora_en_hi_bn.yaml",
                   "colab/train_qlora_colab.py", *CORE, *extra}


# ---- bundle: allowlist, refusals, manifest ---------------------------------------------------------------

def test_bundle_holds_only_allowlisted_files_and_a_manifest(builder, runner, tiny_dir, tmp_path, capsys) -> None:
    repo = _fake_repo(tmp_path / "repo", tiny_dir)
    zpath = _build(builder, repo, tmp_path / "dist")
    out = capsys.readouterr().out
    assert "size" in out and "MiB" in out and "configs/llm/tiny.yaml" in out
    with zipfile.ZipFile(zpath) as zf:
        names = set(zf.namelist())
        manifest = json.loads(zf.read("MANIFEST.json"))
        assert names == _expected_files(repo) | {"MANIFEST.json"}
        for rel, entry in manifest["files"].items():
            data = zf.read(rel)
            assert entry["bytes"] == len(data) and entry["sha256"] == runner.sha256_bytes(data)
    assert set(manifest["files"]) == names - {"MANIFEST.json"}
    assert manifest["format"] == runner.MANIFEST_FORMAT and "git_commit" in manifest
    assert manifest["options"] == {"with_dhoroni": False, "with_synthetic": False}
    q8 = manifest["llm_configs"]["configs/llm/qwen3_8b_qlora_en_hi_bn.yaml"]
    assert q8["revision"] == "b968826d9c46dd6066d109eabc6255188de91218" and q8["compute_dtype"] == "float16"
    assert not any(re.search(r"holdout|test_|aisome|_en\.csv|notes|__pycache__", n) for n in names)


def test_optional_files_only_behind_flags(builder, tiny_dir, tmp_path) -> None:
    repo = _fake_repo(tmp_path / "repo", tiny_dir)
    zpath = _build(builder, repo, tmp_path / "dist", "--with-dhoroni", "--with-synthetic")
    with zipfile.ZipFile(zpath) as zf:
        assert set(zf.namelist()) == _expected_files(
            repo, "data/processed/dev_dhoroni_bn.csv", "data/synthetic/synth_hi.csv", "data/synthetic/synth_bn.csv",
        ) | {"MANIFEST.json"}
        assert json.loads(zf.read("MANIFEST.json"))["options"] == {"with_dhoroni": True, "with_synthetic": True}


@pytest.mark.parametrize("rel", [
    "data/processed/holdout.csv", "data/processed/holdout_hi.csv", "data/processed/HOLDOUT_bn.csv",
    "data/processed/test_inputs.csv", "data/processed/test_en.csv", "data/processed/test.csv",
    "data/external/aisome2026_test/comments.csv", "data/AISoMe/train.csv", "data/processed/dev_aisome.csv",
    "data/test_inputs/train.csv", "data/processed/train_test_inputs.csv", "src/stance/test_helpers.py",
    "src/stance/tests/x.py", "configs/llm/holdout_eval.yaml", "configs/llm/test_8b.yaml",
    "data/processed/dev_heldout.csv", "data/gwsd/in_held_out_test.csv", "src/stance/gold.py",
    "data/processed/dev_gold.csv",
    # not on the allowlist at all
    "data/processed/dev_hi_en.csv", "data/processed/train.csv.bak", "data/processed/sub/train.csv",
    "kaggle/train_qlora_kaggle.py", "src/other/x.py", "src/stance/x.pyc", "configs/other.yaml", "README.md",
    "MANIFEST.json", "data/synthetic/synth_en.csv", "colab/README.md", "colab/train_qlora_8b.ipynb",
    # unsafe names
    "../src/stance/x.py", "src/stance/../../evil.py", "/src/stance/x.py", "src\\stance\\x.py", "C:/src/stance/x.py",
])
def test_bundle_check_refuses(builder, runner, rel: str) -> None:
    with pytest.raises(PermissionError):
        builder.check_bundle_file(rel)
    with pytest.raises(PermissionError):
        runner.check_file(rel)  # the same check runs again on Colab


@pytest.mark.parametrize("rel", [
    "src/stance/__init__.py", "src/stance/llm/train.py", "configs/default.yaml",
    "configs/llm/qwen3_8b_qlora_en_hi_bn.yaml", "colab/train_qlora_colab.py", *CORE,
    "data/processed/dev_dhoroni_bn.csv", "data/synthetic/synth_hi.csv", "data/synthetic/synth_bn.csv",
])
def test_bundle_check_allows(builder, runner, rel: str) -> None:
    builder.check_bundle_file(rel)
    runner.check_file(rel)


def test_colab_rules_are_a_superset_of_kaggle(builder, runner) -> None:
    kaggle = builder.kaggle_rules()
    assert set(kaggle.FORBIDDEN_IN_PATH) <= set(runner.FORBIDDEN_IN_PATH)
    assert kaggle.FORBIDDEN_NAME_PREFIX == runner.FORBIDDEN_PART_PREFIX
    for rel in ("data/processed/holdout.csv", "data/processed/test_inputs.csv", "data/processed/TEST_inputs.parquet",
                "data/x/Holdout_notes.md", "data/AISoMe/readme.txt", "src/stance/test_helpers.py"):
        with pytest.raises(PermissionError):
            kaggle.check_file(rel)
        with pytest.raises(PermissionError):
            runner.check_file(rel)


@pytest.mark.parametrize("leak", ["src/stance/test_leak.py", "src/stance/holdout_tools.py", "configs/llm/holdout_eval.yaml",
                                  "src/stance/aisome/loader.py", "configs/llm/test_inputs.yaml"])
def test_build_refuses_a_forbidden_file_and_writes_nothing(builder, tiny_dir, tmp_path, leak: str) -> None:
    repo = _fake_repo(tmp_path / "repo", tiny_dir)
    (repo / leak).parent.mkdir(parents=True, exist_ok=True)
    (repo / leak).write_text("x = 1\n", encoding="utf-8")
    with pytest.raises(PermissionError):
        _build(builder, repo, tmp_path / "dist")
    assert not (tmp_path / "dist").exists() or not list((tmp_path / "dist").iterdir())


def test_build_needs_every_core_file_and_refuses_overwrite(builder, tiny_dir, tmp_path) -> None:
    repo = _fake_repo(tmp_path / "repo", tiny_dir)
    _build(builder, repo, tmp_path / "dist")
    with pytest.raises(SystemExit, match="exists"):
        _build(builder, repo, tmp_path / "dist")
    _build(builder, repo, tmp_path / "dist", "--overwrite")
    (repo / "data" / "processed" / "dev_bn.csv").unlink()
    with pytest.raises(FileNotFoundError, match="dev_bn"):
        _build(builder, repo, tmp_path / "dist", "--overwrite")
    with pytest.raises(FileNotFoundError, match="dev_dhoroni_bn"):
        (repo / "data" / "processed" / "dev_dhoroni_bn.csv").unlink()
        shutil.copy(repo / "data" / "processed" / "dev_hi.csv", repo / "data" / "processed" / "dev_bn.csv")
        _build(builder, repo, tmp_path / "dist", "--overwrite", "--with-dhoroni")


# ---- runner: manifest verification and refusals ------------------------------------------------------------

def _rezip(src: Path, dest: Path, *, replace: dict[str, bytes] | None = None, drop: tuple[str, ...] = (),
           add: dict[str, bytes] | None = None) -> Path:
    """A copy of bundle `src` with entries replaced, dropped or added (MANIFEST.json kept as it was)."""
    with zipfile.ZipFile(src) as zin, zipfile.ZipFile(dest, "w") as zout:
        for name in zin.namelist():
            if name not in drop:
                zout.writestr(name, (replace or {}).get(name, zin.read(name)))
        for name, data in (add or {}).items():
            zout.writestr(name, data)
    return dest


def test_runner_extracts_and_verifies(builder, runner, tiny_dir, tmp_path) -> None:
    zpath = _build(builder, _fake_repo(tmp_path / "repo", tiny_dir), tmp_path / "dist")
    dest = tmp_path / "work" / "bundle"
    dest.mkdir(parents=True)
    (dest / "stale.txt").write_text("left over", encoding="utf-8")  # a fresh extraction removes it
    manifest = runner.extract_bundle(zpath, dest)
    runner.verify_tree(dest, manifest)
    assert not (dest / "stale.txt").exists() and (dest / "src" / "stance" / "llm" / "train.py").is_file()
    runner.check_runner_matches(manifest, RUNNER_PATH)
    with pytest.raises(SystemExit, match="differs"):
        runner.check_runner_matches(manifest, ROOT / "scripts" / "make_cloud_bundle.py")
    (dest / "data" / "processed" / "train.csv").write_text("id,text,label\n", encoding="utf-8")
    with pytest.raises(ValueError, match="sha256"):
        runner.verify_tree(dest, manifest)


@pytest.mark.parametrize("case,error,match", [
    ("tampered", ValueError, "sha256"),
    ("missing", ValueError, "missing"),
    ("extra_allowed", ValueError, "not in manifest"),
    ("holdout", PermissionError, "never be uploaded"),
    ("test_inputs", PermissionError, "never be uploaded"),
    ("aisome", PermissionError, "never be uploaded"),
    ("zip_slip", PermissionError, "unsafe"),
    ("no_manifest", ValueError, "MANIFEST"),
])
def test_runner_refuses_bad_bundles_before_extracting(builder, runner, tiny_dir, tmp_path, case, error, match) -> None:
    good = _build(builder, _fake_repo(tmp_path / "repo", tiny_dir), tmp_path / "dist")
    bad = tmp_path / f"{case}.zip"
    edits = {
        "tampered": dict(replace={"data/processed/train.csv": b"id,text,label\nx,leak,FAVOUR\n"}),
        "missing": dict(drop=("data/processed/dev_hi.csv",)),
        "extra_allowed": dict(add={"src/stance/extra.py": b"x = 1\n"}),
        "holdout": dict(add={"data/processed/holdout.csv": b"id,text\n"}),
        "test_inputs": dict(add={"data/processed/test_inputs.csv": b"id,text\n"}),
        "aisome": dict(add={"data/external/aisome2026_test/x.csv": b"id,text\n"}),
        "zip_slip": dict(add={"../evil.py": b"x = 1\n"}),
        "no_manifest": dict(drop=("MANIFEST.json",)),
    }[case]
    _rezip(good, bad, **edits)
    dest = tmp_path / "work" / "bundle"
    with pytest.raises(error, match=match):
        runner.extract_bundle(bad, dest)
    assert not dest.exists()  # nothing left behind (refused before writing, or removed)


def _mock_gpu(monkeypatch, *, name: str, capability: tuple[int, int], emulated_bf16: bool = True,
              has_keyword: bool = True, available: bool = True) -> None:
    import torch

    def is_bf16_supported(including_emulation: bool = True) -> bool:
        return capability[0] >= 8 or (including_emulation and emulated_bf16)

    def old_is_bf16_supported() -> bool:  # torch without the including_emulation keyword
        return True

    monkeypatch.setattr(torch.cuda, "is_available", lambda: available)
    monkeypatch.setattr(torch.cuda, "get_device_name", lambda *_: name)
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda *_: capability)
    monkeypatch.setattr(torch.cuda, "is_bf16_supported", is_bf16_supported if has_keyword else old_is_bf16_supported)
    monkeypatch.setattr(torch.cuda, "get_device_properties", lambda *_: SimpleNamespace(total_memory=15 * 2**30))


def test_runner_dtype_guard(runner, monkeypatch) -> None:
    _mock_gpu(monkeypatch, name="Tesla T4", capability=(7, 5))  # emulated bf16 says True by default
    with pytest.raises(SystemExit, match="no native bf16"):
        runner.check_gpu("bfloat16")
    info = runner.check_gpu("float16")
    assert info == {"name": "Tesla T4", "capability": "7.5", "native_bf16": False, "total_mib": 15360}
    _mock_gpu(monkeypatch, name="Tesla T4", capability=(7, 5), has_keyword=False)
    with pytest.raises(SystemExit, match="no native bf16"):
        runner.check_gpu("bfloat16")
    _mock_gpu(monkeypatch, name="NVIDIA A100", capability=(8, 0))
    assert runner.check_gpu("bfloat16")["native_bf16"] is True
    assert runner.check_gpu("float16")["native_bf16"] is True
    _mock_gpu(monkeypatch, name="none", capability=(7, 5), available=False)
    with pytest.raises(SystemExit, match="T4 GPU"):
        runner.check_gpu("float16")


def test_runner_keeps_hf_cache_off_drive(runner, monkeypatch, tmp_path) -> None:
    monkeypatch.setenv("HF_HOME", "unchanged")
    for path in ("/content/drive/MyDrive/hf", "/content/drive"):
        with pytest.raises(SystemExit, match="Drive"):
            runner.set_hf_home(path)
    assert os.environ["HF_HOME"] == "unchanged"
    runner.set_hf_home(str(tmp_path / "hf"))
    assert os.environ["HF_HOME"] == str(tmp_path / "hf")
    assert runner.on_drive("/content/drive/MyDrive/x") and not runner.on_drive("/content/driveX/y")


# ---- runner end to end on CPU, then merge ---------------------------------------------------------------------

@pytest.fixture(scope="module")
def cloud(builder, runner, tiny_dir, tmp_path_factory):
    """One tiny CPU training run through the Colab runner (bundle -> work -> fake Drive)."""
    base = tmp_path_factory.mktemp("cloud")
    repo = _fake_repo(base / "repo", tiny_dir)
    zpath = _build(builder, repo, base / "dist", "--with-dhoroni")
    work, drive = base / "work", base / "drive" / "runs"
    argv = ["--bundle", str(zpath), "--workdir", str(work), "--drive-out", str(drive), "--config",
            "configs/llm/tiny.yaml", "--seed", "5", "--hf-home", str(base / "hf")]
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(sys, "path", list(sys.path))  # the runner prepends <bundle>/src
        mp.setenv("HF_HOME", os.environ.get("HF_HOME", str(base / "hf")))
        mp.setenv("CUDA_VISIBLE_DEVICES", os.environ.get("CUDA_VISIBLE_DEVICES", ""))
        assert runner.main(argv) == 0
    return SimpleNamespace(base=base, repo=repo, bundle=zpath, work=work, drive=drive, argv=argv)


def _drive_records(drive: Path, log: str = "runs.jsonl") -> list[dict]:
    return [json.loads(line) for line in (drive / log).read_text(encoding="utf-8").splitlines() if line.strip()]


def test_runner_trains_one_seed_and_copies_it_to_drive(cloud, runner) -> None:
    recs = _drive_records(cloud.drive)
    assert [r["record_stage"] for r in recs] == ["selection", "final"]  # Dhoroni scored after selection
    final = recs[-1]
    assert final["seed"] == 5 and final["config"]["platform"] == "colab" and "limit" not in final["config"]
    assert final["dev_slices"]["dhoroni_bn"]["n_rows"] == 4
    run = cloud.drive / final["run_id"]
    assert (run / "adapter" / "adapter_model.safetensors").exists() and (run / "llm_config.yaml").exists()
    assert json.loads((run / "run.json").read_text(encoding="utf-8")) == final
    prov = json.loads((run / runner.PROVENANCE_FILE).read_text(encoding="utf-8"))
    assert prov["status"] == "finished" and prov["platform"] == "colab" and prov["seed"] == 5
    assert prov["bundle_sha256"] == runner.sha256_file(cloud.bundle)
    runner.verify_copy(cloud.work / "runs" / final["run_id"], run)


def test_runner_refuses_or_skips_a_seed_already_on_drive(cloud, runner) -> None:
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(sys, "path", list(sys.path))
        mp.setenv("HF_HOME", os.environ.get("HF_HOME", str(cloud.base / "hf")))
        mp.setenv("CUDA_VISIBLE_DEVICES", os.environ.get("CUDA_VISIBLE_DEVICES", ""))
        with pytest.raises(SystemExit, match="already has a record"):
            runner.main(cloud.argv)
        before = sorted(p.name for p in (cloud.work / "runs").iterdir())
        assert runner.main([*cloud.argv, "--resume"]) == 0
        assert sorted(p.name for p in (cloud.work / "runs").iterdir()) == before  # nothing trained
        with pytest.raises(SystemExit, match="not a configs/llm"):
            runner.main([*cloud.argv[:-4], "--seed", "6", "--config", "configs/llm/absent.yaml"])


def test_resume_publishes_a_run_finished_in_this_vm(cloud, runner, tmp_path) -> None:
    """A seed that finished on the VM but never reached Drive (copy interrupted) is published by --resume."""
    drive = tmp_path / "drive2" / "runs"
    run_id = _drive_records(cloud.drive)[-1]["run_id"]
    (drive / run_id).mkdir(parents=True)  # a partial copy without records is replaced
    (drive / run_id / "partial.bin").write_bytes(b"x")
    dest = runner.publish_run(cloud.work / "runs" / run_id, cloud.work / "runs.jsonl", drive, "runs.jsonl")
    assert not (dest / "partial.bin").exists() and len(_drive_records(drive)) == 2
    runner.publish_run(cloud.work / "runs" / run_id, cloud.work / "runs.jsonl", drive, "runs.jsonl")
    assert len(_drive_records(drive)) == 2  # idempotent


def test_merge_dry_run_then_merge_then_skip(cloud, merger, tmp_path, capsys) -> None:
    local_log, local_runs = tmp_path / "ml_pipeline" / "runs.jsonl", tmp_path / "runs"
    argv = ["--cloud-dir", str(cloud.drive), "--config", str(cloud.repo / "configs" / "llm" / "tiny.yaml"),
            "--runs-log", str(local_log), "--runs-dir", str(local_runs),
            "--data-dir", str(cloud.repo / "data" / "processed"), "--synthetic-dir", str(cloud.repo / "data" / "synthetic")]
    assert merger.main([*argv, "--dry-run"]) == 0
    assert "dry run" in capsys.readouterr().out and not local_log.exists() and not local_runs.exists()
    assert merger.main(argv) == 0
    run_id = _drive_records(cloud.drive)[-1]["run_id"]
    assert local_log.read_text(encoding="utf-8").splitlines() == \
        (cloud.drive / "runs.jsonl").read_text(encoding="utf-8").splitlines()
    assert (local_runs / run_id / "adapter" / "adapter_config.json").exists()
    assert merger.main(argv) == 0 and "SKIP" in capsys.readouterr().out  # merged before: skipped, not duplicated
    assert len(local_log.read_text(encoding="utf-8").splitlines()) == 2


def _cloud_copy(cloud, dest: Path, edit=None) -> Path:
    """A copy of the fake Drive folder; `edit(record) -> record` rewrites every line and run.json."""
    shutil.copytree(cloud.drive, dest)
    if edit is not None:
        lines = [json.dumps(edit(json.loads(line))) for line in (dest / "runs.jsonl").read_text(encoding="utf-8").splitlines()]
        (dest / "runs.jsonl").write_text("\n".join(lines) + "\n", encoding="utf-8")
        run_id = json.loads(lines[-1])["run_id"]
        (dest / run_id / "run.json").write_text(json.dumps(json.loads(lines[-1]), indent=2), encoding="utf-8")
    return dest


def _with_config(**changes):
    from stance.runlog import config_id

    def edit(rec: dict) -> dict:
        rec["config"].update(changes)
        rec["config_id"] = config_id(rec["config"])  # a consistent record, refused on content
        return rec
    return edit


@pytest.mark.parametrize("case,match", [
    ("smoke", "smoke run"),
    ("revision", "revision"),
    ("prompt", "prompt_sha"),
    ("other_config", "differs from the expected"),
    ("edited_id", "config_id does not match"),
    ("run_json", "run.json differs"),
    ("no_adapter", "adapter/adapter_config.json"),
    ("invalid", "run_invalid.json"),
    ("data", "sha256 differs"),
    ("duplicate", "already in the local log"),
    ("stages", "record stages"),
])
def test_merge_refuses_and_writes_nothing(cloud, merger, tmp_path, capsys, case, match) -> None:
    local_log, local_runs = tmp_path / "local" / "runs.jsonl", tmp_path / "local" / "runs"
    data = tmp_path / "data"
    shutil.copytree(cloud.repo / "data" / "processed", data)
    run_id = _drive_records(cloud.drive)[-1]["run_id"]
    edits = {
        "smoke": _with_config(limit=8), "revision": _with_config(revision="f" * 40),
        "prompt": _with_config(prompt_sha="000000000000"), "other_config": _with_config(lr=0.1),
        "edited_id": lambda rec: {**rec, "config": {**rec["config"], "lora_r": 64}},
    }
    cloud_dir = _cloud_copy(cloud, tmp_path / "cloud", edits.get(case))
    if case == "run_json":
        (cloud_dir / run_id / "run.json").write_text("{}", encoding="utf-8")
    elif case == "no_adapter":
        shutil.rmtree(cloud_dir / run_id / "adapter")
    elif case == "invalid":
        (cloud_dir / run_id / "run_invalid.json").write_text("{}", encoding="utf-8")
    elif case == "data":
        with (data / "dev_bn.csv").open("a", encoding="utf-8") as fh:
            fh.write("extra,row,NONE,bn\n")
    elif case == "duplicate":
        local_log.parent.mkdir(parents=True)
        local_log.write_text(json.dumps({"run_id": run_id, "seed": 5, "note": "a different record"}) + "\n",
                             encoding="utf-8")
    elif case == "stages":
        lines = (cloud_dir / "runs.jsonl").read_text(encoding="utf-8").splitlines()
        (cloud_dir / "runs.jsonl").write_text("\n".join([lines[1], lines[0]]) + "\n", encoding="utf-8")
    before = local_log.read_text(encoding="utf-8") if local_log.exists() else None
    rc = merger.main(["--cloud-dir", str(cloud_dir), "--config", str(cloud.repo / "configs" / "llm" / "tiny.yaml"),
                      "--runs-log", str(local_log), "--runs-dir", str(local_runs), "--data-dir", str(data),
                      "--synthetic-dir", str(cloud.repo / "data" / "synthetic")])
    out = capsys.readouterr()
    assert rc == 1 and match in out.out and "nothing written" in out.err
    assert (local_log.read_text(encoding="utf-8") if local_log.exists() else None) == before
    assert not local_runs.exists()


def test_merge_refuses_a_smoke_folder_and_a_config_it_does_not_expect(cloud, merger, tmp_path, capsys) -> None:
    smoke = tmp_path / "smoke"
    smoke.mkdir()
    (smoke / "runs_smoke.jsonl").write_text("{}\n", encoding="utf-8")
    with pytest.raises(SystemExit, match="smoke runs are never merged"):
        merger.main(["--cloud-dir", str(smoke), "--runs-log", str(tmp_path / "l.jsonl"), "--runs-dir", str(tmp_path / "r")])
    rc = merger.main(["--cloud-dir", str(cloud.drive), "--config", str(ROOT / "configs" / "llm" / "qwen3_8b_qlora_en_hi_bn.yaml"),
                      "--runs-log", str(tmp_path / "l.jsonl"), "--runs-dir", str(tmp_path / "r"),
                      "--data-dir", str(cloud.repo / "data" / "processed")])
    assert rc == 1 and "no expected config named 'tiny'" in capsys.readouterr().out
    assert not (tmp_path / "l.jsonl").exists()


def test_runner_smoke_run_goes_to_the_smoke_log(cloud, runner, merger, tmp_path) -> None:
    drive = tmp_path / "drive" / "runs"
    argv = ["--bundle", str(cloud.bundle), "--workdir", str(tmp_path / "work"), "--drive-out", str(drive),
            "--config", "configs/llm/tiny.yaml", "--seed", "5", "--limit", "6", "--hf-home", str(tmp_path / "hf")]
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(sys, "path", list(sys.path))
        mp.setenv("HF_HOME", os.environ.get("HF_HOME", str(tmp_path / "hf")))
        mp.setenv("CUDA_VISIBLE_DEVICES", os.environ.get("CUDA_VISIBLE_DEVICES", ""))
        assert runner.main(argv) == 0
    recs = _drive_records(drive / "smoke", "runs_smoke.jsonl")
    assert recs and all(r["config"]["limit"] == 6 for r in recs) and not (drive / "runs.jsonl").exists()
    with pytest.raises(SystemExit, match="smoke"):
        merger.main(["--cloud-dir", str(drive / "smoke"), "--runs-log", str(tmp_path / "l.jsonl"),
                     "--runs-dir", str(tmp_path / "r")])


# ---- notebook ------------------------------------------------------------------------------------------------

def _source(cell: dict) -> str:
    return "".join(cell["source"])


def test_notebook_is_valid_nbformat4_with_the_expected_cells() -> None:
    nb = json.loads(NOTEBOOK.read_text(encoding="utf-8"))
    assert nb["nbformat"] == 4 and nb["nbformat_minor"] >= 4
    assert nb["metadata"]["kernelspec"]["name"] == "python3" and nb["metadata"]["colab"]["gpuType"] == "T4"
    ids = [cell.get("id") for cell in nb["cells"]]
    assert all(isinstance(i, str) and re.fullmatch(r"[A-Za-z0-9_-]{1,64}", i) for i in ids) and len(set(ids)) == len(ids)
    for cell in nb["cells"]:
        assert cell["cell_type"] in ("markdown", "code") and isinstance(cell["source"], list)
        assert isinstance(cell["metadata"], dict)
        if cell["cell_type"] == "code":
            assert cell["outputs"] == [] and cell["execution_count"] is None
            # valid Python once IPython '!' shell lines are blanked
            compile("\n".join("pass" if ln.lstrip().startswith("!") else ln
                              for ln in _source(cell).splitlines()), "<cell>", "exec")
    code = [_source(c) for c in nb["cells"] if c["cell_type"] == "code"]
    order = [
        next(i for i, s in enumerate(code) if "!nvidia-smi" in s),
        next(i for i, s in enumerate(code) if 'drive.mount("/content/drive")' in s),
        next(i for i, s in enumerate(code) if "!pip install" in s and all(
            pin in s for pin in ('"transformers==5.23.0"', '"peft==0.22.0"', '"bitsandbytes==0.50.2"',
                                 '"accelerate==1.16.0"'))),
        next(i for i, s in enumerate(code) if "train_qlora_colab.py" in s and "--seed {SEED}" in s),
        next(i for i, s in enumerate(code) if "runs.jsonl" in s and "macro_f1" in s),
    ]
    assert order == sorted(order)
    pip = next(s for s in code if "!pip install" in s)
    assert "-c /content/torch_constraint.txt" in pip and "torch==" in pip  # Colab's torch is kept
    settings = next(s for s in code if "SEED =" in s)
    assert re.search(r"^SEED = \d+\b", settings, re.M)  # one seed, not a list


def test_notebook_holds_no_secrets() -> None:
    text = NOTEBOOK.read_text(encoding="utf-8")
    for pattern in (r"hf_[A-Za-z0-9]{20,}", r"HF_TOKEN", r"login\(", r"token\s*=", r"api[_-]?key", r"password"):
        assert not re.search(pattern, text, re.I), pattern


def test_new_files_never_name_real_test_files_as_inputs() -> None:
    """The runner/builder name forbidden words only to refuse them; no code path opens such a file."""
    for path in (ROOT / "scripts" / "make_cloud_bundle.py", ROOT / "scripts" / "merge_cloud_runs.py", RUNNER_PATH):
        text = path.read_text(encoding="utf-8")
        for needle in ("holdout.csv", "test_en.csv", "aisome2026_test/"):
            assert needle not in text, f"{path.name} mentions {needle}"
    assert yaml.safe_load((ROOT / "configs" / "llm" / "qwen3_8b_qlora_en_hi_bn.yaml").read_text(encoding="utf-8"))[
        "compute_dtype"] == "float16"


# ---- round L3: configs that list synthetic TRAIN files ------------------------------------------------------
# SYNTHETIC toy files in a project copy; the last test reads only the REAL project's file list and configs.

SYNTHETIC = ["data/synthetic/synth_hi.csv", "data/synthetic/synth_bn.csv"]
NEVER_IN_BUNDLE = re.compile(r"holdout|held_?out|aisome|test_inputs|gold|_en\.csv|notes|__pycache__", re.I)


def _add_synth_config(repo: Path, tiny_dir: Path, listed=tuple(SYNTHETIC), name: str = "tiny_synth.yaml") -> str:
    raw = base_mapping(tiny_dir, repo, kind="llm-qlora", train_langs=["en", "hi", "bn"], synthetic_files=list(listed))
    write_yaml(repo / "configs" / "llm" / name, raw)
    return f"configs/llm/{name}"


def _distinct_synthetic(repo: Path) -> None:
    """Synthetic toy rows whose texts no dev row uses (train_qlora refuses a synthetic text equal to a dev text)."""
    for lang in ("hi", "bn"):
        df = synthetic_frame(3, [lang], f"sy{lang}")
        df["text"] = [f"{t} synthetic {lang} {i}" for i, t in enumerate(df["text"])]
        df.to_csv(repo / "data" / "synthetic" / f"synth_{lang}.csv", index=False)


def _runner_env(mp, base: Path) -> None:
    mp.setattr(sys, "path", list(sys.path))  # the runner prepends <bundle>/src
    mp.setenv("HF_HOME", os.environ.get("HF_HOME", str(base / "hf")))
    mp.setenv("CUDA_VISIBLE_DEVICES", os.environ.get("CUDA_VISIBLE_DEVICES", ""))


def test_configs_listing_synthetic_files_pull_them_into_the_bundle(builder, tiny_dir, tmp_path, capsys) -> None:
    repo = _fake_repo(tmp_path / "repo", tiny_dir)
    synth_cfg = _add_synth_config(repo, tiny_dir)
    zpath = _build(builder, repo, tmp_path / "dist")  # no --with-synthetic flag
    assert "synthetic TRAIN-only file data/synthetic/synth_hi.csv (bundled: True)" in capsys.readouterr().out
    with zipfile.ZipFile(zpath) as zf:
        names = set(zf.namelist())
        manifest = json.loads(zf.read("MANIFEST.json"))
    assert names == _expected_files(repo, synth_cfg, *SYNTHETIC) | {"MANIFEST.json"}
    assert manifest["options"] == {"with_dhoroni": False, "with_synthetic": False}
    assert manifest["synthetic_named_by_configs"] == {path: [synth_cfg] for path in SYNTHETIC}
    assert manifest["llm_configs"][synth_cfg]["synthetic_files"] == SYNTHETIC
    assert not any(NEVER_IN_BUNDLE.search(n) for n in names)
    assert not any(part.startswith("test") for n in names for part in n.lower().split("/"))


@pytest.mark.parametrize("listed", [
    "data/processed/test_inputs.csv", "data/external/aisome2026_test/comments.csv", "data/processed/holdout.csv",
    "data/processed/dev_gold.csv", "data/processed/dev_hi.csv", "data/processed/train.csv",
    "data/synthetic/synth_en.csv", "data/synthetic/../processed/holdout.csv",
])
def test_a_config_listing_any_other_synthetic_file_is_refused_and_nothing_is_written(builder, tiny_dir, tmp_path,
                                                                                     listed: str) -> None:
    repo = _fake_repo(tmp_path / "repo", tiny_dir)
    _add_synth_config(repo, tiny_dir, listed=[listed])
    with pytest.raises(PermissionError, match="may be bundled"):
        _build(builder, repo, tmp_path / "dist")
    assert not (tmp_path / "dist").exists() or not list((tmp_path / "dist").iterdir())


def test_runner_refuses_a_synthetic_config_whose_files_are_not_bundled(builder, runner, tiny_dir, tmp_path) -> None:
    repo = _fake_repo(tmp_path / "repo", tiny_dir)
    synth_cfg = _add_synth_config(repo, tiny_dir)
    rels = [r for r in builder.collect(repo, with_dhoroni=False, with_synthetic=False) if not r.startswith("data/synthetic/")]
    zpath = tmp_path / "dist" / "no_synthetic.zip"
    builder.write_bundle(repo, rels, builder.build_manifest(repo, rels, {"with_dhoroni": False, "with_synthetic": False}),
                         zpath)
    drive = tmp_path / "drive" / "runs"
    argv = ["--bundle", str(zpath), "--workdir", str(tmp_path / "work"), "--drive-out", str(drive),
            "--config", synth_cfg, "--seed", "5", "--hf-home", str(tmp_path / "hf")]
    with pytest.MonkeyPatch.context() as mp:
        _runner_env(mp, tmp_path)
        with pytest.raises(SystemExit, match="bundle lacks"):
            runner.main(argv)
    assert not drive.exists() and not (tmp_path / "work" / "runs").exists()


def test_runner_trains_a_synthetic_config_and_merge_verifies_its_files(builder, runner, merger, tiny_dir, tmp_path,
                                                                       capsys) -> None:
    repo = _fake_repo(tmp_path / "repo", tiny_dir)
    _distinct_synthetic(repo)
    synth_cfg = _add_synth_config(repo, tiny_dir)
    zpath = _build(builder, repo, tmp_path / "dist")
    drive = tmp_path / "drive" / "runs"
    argv = ["--bundle", str(zpath), "--workdir", str(tmp_path / "work"), "--drive-out", str(drive),
            "--config", synth_cfg, "--seed", "5", "--hf-home", str(tmp_path / "hf")]
    with pytest.MonkeyPatch.context() as mp:
        _runner_env(mp, tmp_path)
        assert runner.main(argv) == 0
    rec = _drive_records(drive)[-1]
    assert rec["config"]["synthetic_files"] == SYNTHETIC and rec["config"]["platform"] == "colab"
    per_file = rec["train"]["per_file"]
    assert {k: v["n_rows"] for k, v in per_file.items() if k.startswith("synth_")} == {"synth_hi.csv": 3, "synth_bn.csv": 3}
    assert per_file["synth_hi.csv"]["sha256"] == runner.sha256_file(repo / SYNTHETIC[0])
    merge = ["--cloud-dir", str(drive), "--config", str(repo / synth_cfg), "--data-dir", str(repo / "data" / "processed"),
             "--synthetic-dir", str(repo / "data" / "synthetic")]
    assert merger.main([*merge, "--runs-log", str(tmp_path / "a" / "runs.jsonl"), "--runs-dir", str(tmp_path / "a" / "runs")]) == 0
    with (repo / "data" / "synthetic" / "synth_bn.csv").open("a", encoding="utf-8") as fh:
        fh.write("synbn9,edited after the cloud run,NONE,bn,x,y\n")
    capsys.readouterr()
    assert merger.main([*merge, "--runs-log", str(tmp_path / "b" / "runs.jsonl"), "--runs-dir", str(tmp_path / "b" / "runs")]) == 1
    assert "synth_bn.csv: local sha256 differs" in capsys.readouterr().out and not (tmp_path / "b").exists()


def test_real_project_bundle_has_the_synthetic_files_and_no_test_holdout_or_gold_file(builder) -> None:
    """Reads only the REAL project's file list and config YAMLs (no data content)."""
    if not all((ROOT / rel).is_file() for rel in [*CORE, *SYNTHETIC, "data/processed/dev_dhoroni_bn.csv"]):
        pytest.skip("gitignored train/dev/synthetic files are not in this checkout")
    rels = builder.collect(ROOT, with_dhoroni=True, with_synthetic=False)
    configs = [r for r in rels if r.startswith("configs/llm/")]
    assert builder.synthetic_named(ROOT, configs) == {
        path: ["configs/llm/qwen3_4b_qlora_en_hi_bn_synth.yaml", "configs/llm/qwen3_8b_qlora_en_hi_bn_synth.yaml"]
        for path in SYNTHETIC}
    assert {r for r in rels if r.startswith("data/")} == {*CORE, "data/processed/dev_dhoroni_bn.csv", *SYNTHETIC}
    for rel in rels:
        assert not NEVER_IN_BUNDLE.search(rel), rel
        assert not any(part.startswith("test") for part in rel.lower().split("/")), rel
        assert rel.startswith(("src/stance/", "configs/", "data/processed/", "data/synthetic/", "colab/")), rel
