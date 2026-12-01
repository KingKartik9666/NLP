"""Colab runner: QLoRA-train Qwen/Qwen3-8B on a free Colab T4 (fp16 compute) from a cloud bundle zip.

    !python /content/runner/colab/train_qlora_colab.py --bundle /content/drive/MyDrive/nlp_stance/<bundle>.zip \
        --drive-out /content/drive/MyDrive/nlp_stance/runs --seed 42 --resume
    ... --seed 42 --limit 64      # smoke run: <drive-out>/smoke/runs_smoke.jsonl, never a result

The bundle is built locally by scripts/make_cloud_bundle.py (steps: colab/README.md). This runner
1. checks every zip entry BEFORE extracting anything: safe relative names only (no absolute path,
   '..', backslash or symlink), each file on ALLOWED_FILES, none on the forbidden-path rules
   (holdout / held-out / test* / test_inputs / AISoMe / gold), entries == MANIFEST.json; then
   extracts into a fresh <workdir>/bundle, checking each file's sha256 and size against the manifest;
2. refuses to run without a CUDA GPU, and refuses a bfloat16 config on a GPU without NATIVE bf16
   (a T4 is compute capability 7.5: compute_dtype float16 with loss scaling);
3. sets HF_HOME under /content (never on Drive: the ~16 GB checkpoint would fill a free Drive)
   and trains ONE seed with stance.llm.train.train_qlora; the model is pinned by the config's
   `revision` (a Hub commit SHA), exactly as in the local scripts/train_qlora.py. A config that lists
   synthetic_files (e.g. configs/llm/qwen3_8b_qlora_en_hi_bn_synth.yaml, round L3) is refused before
   the GPU check unless every one of those train-only files is in the bundle;
4. copies runs/<run_id>/ to <drive-out>/<run_id>/, re-checks every copied file's sha256, and only
   then appends the run's runs.jsonl line(s) to <drive-out>/runs.jsonl.

Disconnects: train_qlora exposes no periodic-checkpoint hook, so a disconnect, an idle timeout or the
session limit LOSES THE SEED IN PROGRESS; nothing reaches Drive before the seed finishes. Run one seed
per session. --resume skips a seed that already has a record on Drive and publishes a seed that
finished in this VM but was not copied (e.g. the copy was interrupted); an unfinished seed restarts
from step 0. A run that fails after its run directory exists is copied to <drive-out>/failed/ for
diagnosis (never merged); one whose selection record was already logged is published normally.

Records carry config.platform = "colab", so their config_id differs from local and Kaggle runs of
the same YAML. The directory <drive-out> is meant to be downloaded and merged locally with
scripts/merge_cloud_runs.py. Imports at module level are stdlib only (the bundle builder imports
this file for its allowlist); torch and the project package are imported after the checks.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import os
import platform
import re
import shutil
import stat
import sys
import zipfile
from dataclasses import replace
from datetime import datetime, timezone
from pathlib import Path, PurePosixPath

DEFAULT_CONFIG = "configs/llm/qwen3_8b_qlora_en_hi_bn.yaml"
BASE_CONFIG = "configs/default.yaml"
DATA_DIR = "data/processed"
RUNNER = "colab/train_qlora_colab.py"
MANIFEST_NAME = "MANIFEST.json"  # at the bundle root
MANIFEST_FORMAT = 1
RUNS_LOG = "runs.jsonl"
SMOKE_LOG = "runs_smoke.jsonl"
SMOKE_DIR = "smoke"
FAILED_DIR = "failed"
PROVENANCE_FILE = "cloud_provenance.json"
PLATFORM = "colab"
DRIVE_MOUNT = PurePosixPath("/content/drive")
DEFAULT_WORKDIR = "/content/work"
DEFAULT_DRIVE_OUT = "/content/drive/MyDrive/nlp_stance/runs"
DEFAULT_HF_HOME = "/content/hf_cache"

# Every bundle file must match one of these (POSIX path relative to the bundle root). Narrower than the
# Kaggle runner's ALLOWED_FILES: the exact train/dev file names, the two synthetic train files, this runner.
ALLOWED_FILES = (
    re.compile(r"src/stance/(?:[^/]+/)*[^/]+\.py"),
    re.compile(r"configs/default\.yaml"),
    re.compile(r"configs/llm/[^/]+\.yaml"),
    re.compile(r"colab/train_qlora_colab\.py"),
    re.compile(r"data/processed/(?:train|train_hi|train_bn|dev|dev_hi|dev_bn|dev_dhoroni_bn)\.csv"),
    re.compile(r"data/synthetic/synth_(?:hi|bn)\.csv"),
)
# A superset of the Kaggle runner's rules (FORBIDDEN_IN_PATH = holdout, aisome; file names starting with
# 'test'): the same words plus held-out / test_inputs / gold anywhere, and 'test' on EVERY path component.
FORBIDDEN_IN_PATH = ("holdout", "heldout", "held_out", "aisome", "test_inputs", "gold")
FORBIDDEN_PART_PREFIX = "test"
BF16_MIN_CAPABILITY = 8  # native bf16 needs Ampere (sm80) or newer; a T4 is sm75
CHUNK = 1 << 20
log = logging.getLogger("train_qlora_colab")


# ------------------------------------------------------------------------------- bundle checks

def check_file(rel: str) -> None:
    """PermissionError unless `rel` (POSIX, relative to the bundle root) is safe, allowlisted and not test data."""
    parts = rel.split("/")
    if not rel or rel.startswith("/") or "\\" in rel or ":" in rel or any(p in ("", ".", "..") for p in parts):
        raise PermissionError(f"{rel!r}: unsafe bundle path (absolute, '..', empty part, backslash or drive)")
    lowered = rel.lower()
    if any(word in lowered for word in FORBIDDEN_IN_PATH) or any(
            p.startswith(FORBIDDEN_PART_PREFIX) for p in lowered.split("/")):
        raise PermissionError(f"{rel}: holdout/test/AISoMe/gold files must never be uploaded")
    if not any(pattern.fullmatch(rel) for pattern in ALLOWED_FILES):
        raise PermissionError(f"{rel}: not an allowed bundle file (src/stance/**/*.py, {BASE_CONFIG}, "
                              f"configs/llm/*.yaml, {RUNNER}, {DATA_DIR}/{{train,dev}}[_hi|_bn].csv, "
                              f"{DATA_DIR}/dev_dhoroni_bn.csv, data/synthetic/synth_{{hi,bn}}.csv)")


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as fh:
        for block in iter(lambda: fh.read(CHUNK), b""):
            digest.update(block)
    return digest.hexdigest()


def _check_manifest(manifest: object, files: list[str]) -> dict:
    """ValueError unless the manifest has the expected format and lists exactly `files`."""
    if not isinstance(manifest, dict) or manifest.get("format") != MANIFEST_FORMAT:
        raise ValueError(f"{MANIFEST_NAME}: unknown format (expected format {MANIFEST_FORMAT})")
    listed = manifest.get("files")
    if not isinstance(listed, dict):
        raise ValueError(f"{MANIFEST_NAME}: 'files' must map path -> {{sha256, bytes}}")
    missing, extra = sorted(set(listed) - set(files)), sorted(set(files) - set(listed))
    if missing or extra:
        raise ValueError(f"bundle entries differ from {MANIFEST_NAME}: missing {missing}, not in manifest {extra}")
    for rel, entry in listed.items():
        if not isinstance(entry, dict) or not isinstance(entry.get("sha256"), str) or not isinstance(entry.get("bytes"), int):
            raise ValueError(f"{MANIFEST_NAME}: entry {rel} needs sha256 (str) and bytes (int)")
    return manifest


def inspect_bundle(zf: zipfile.ZipFile) -> dict:
    """Check every entry of an open bundle WITHOUT extracting; return its manifest.

    Refuses (PermissionError) unsafe names, symlinks, files that are forbidden or not allowlisted;
    ValueError for duplicate entries, a missing manifest, or entries that differ from the manifest.
    """
    infos = [info for info in zf.infolist() if not info.is_dir()]
    names = [info.filename for info in infos]
    if len(set(names)) != len(names):
        raise ValueError("bundle has duplicate entries")
    for info in infos:
        if stat.S_ISLNK(info.external_attr >> 16):
            raise PermissionError(f"{info.filename}: symlinks are not allowed in a bundle")
    files = sorted(name for name in names if name != MANIFEST_NAME)
    for rel in files:
        check_file(rel)
    if MANIFEST_NAME not in names:
        raise ValueError(f"bundle has no {MANIFEST_NAME}")
    try:
        manifest = json.loads(zf.read(MANIFEST_NAME).decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as err:
        raise ValueError(f"{MANIFEST_NAME} is not valid JSON: {err}") from None
    return _check_manifest(manifest, files)


def verify_tree(root: Path, manifest: dict) -> None:
    """ValueError unless `root` holds exactly the manifest's files (+ MANIFEST.json) with matching sha256/size."""
    root = Path(root)
    present = sorted(p.relative_to(root).as_posix() for p in root.rglob("*") if p.is_file())
    expected = sorted([*manifest["files"], MANIFEST_NAME])
    if present != expected:
        raise ValueError(f"{root}: files differ from the manifest: missing {sorted(set(expected) - set(present))}, "
                         f"extra {sorted(set(present) - set(expected))}")
    for rel, entry in manifest["files"].items():
        path = root / rel
        if path.stat().st_size != entry["bytes"] or sha256_file(path) != entry["sha256"]:
            raise ValueError(f"{rel}: sha256/size differ from {MANIFEST_NAME}")


def extract_bundle(bundle: Path, dest: Path) -> dict:
    """inspect_bundle, then extract into a FRESH `dest` (removed first), each file checked against its
    manifest sha256/size before it is written; returns the manifest. Any failure removes `dest`."""
    dest = Path(dest)
    with zipfile.ZipFile(bundle) as zf:
        manifest = inspect_bundle(zf)
        if dest.exists():
            shutil.rmtree(dest)
        dest.mkdir(parents=True)
        try:
            for rel, entry in sorted(manifest["files"].items()):
                data = zf.read(rel)
                if len(data) != entry["bytes"] or sha256_bytes(data) != entry["sha256"]:
                    raise ValueError(f"{rel}: sha256/size differ from {MANIFEST_NAME} (bundle corrupted or edited)")
                target = dest.joinpath(*rel.split("/"))
                target.parent.mkdir(parents=True, exist_ok=True)
                target.write_bytes(data)
            (dest / MANIFEST_NAME).write_bytes(zf.read(MANIFEST_NAME))
            verify_tree(dest, manifest)
        except BaseException:
            shutil.rmtree(dest, ignore_errors=True)
            raise
    return manifest


def check_runner_matches(manifest: dict, runner: Path | None = None) -> None:
    """SystemExit unless this runner file is byte-identical to the one recorded in the bundle."""
    runner = Path(runner or __file__)
    expected = manifest["files"].get(RUNNER, {}).get("sha256")
    if expected != sha256_file(runner):
        raise SystemExit(f"{runner} differs from the {RUNNER} recorded in the bundle: extract the runner "
                         "from the same bundle (notebook cell 'run one seed')")


# ------------------------------------------------------------------------------- environment checks

def _posix(path: str | Path) -> PurePosixPath:
    return PurePosixPath(str(path).replace("\\", "/"))


def on_drive(path: str | Path) -> bool:
    p = _posix(path)
    return p == DRIVE_MOUNT or DRIVE_MOUNT in p.parents


def set_hf_home(path: str) -> str:
    """Point HF_HOME at `path` (before transformers is imported); refuse a path on Google Drive."""
    if on_drive(path):
        raise SystemExit(f"HF_HOME {path} is on Google Drive: the ~16 GB Qwen3-8B checkpoint would fill a free "
                         f"Drive; keep the cache on the VM disk (default {DEFAULT_HF_HOME})")
    os.environ["HF_HOME"] = str(path)
    return str(path)


def native_bf16(torch) -> bool:
    """True only for NATIVE bf16 compute (capability >= 8.0 and, where torch can tell, no emulation)."""
    major, _ = torch.cuda.get_device_capability(0)
    if major < BF16_MIN_CAPABILITY:
        return False
    try:
        return bool(torch.cuda.is_bf16_supported(including_emulation=False))
    except TypeError:  # a torch without the keyword: the capability check above decides
        return True


def check_gpu(compute_dtype: str) -> dict:
    """GPU facts for the record; SystemExit without CUDA, or for bfloat16 on a GPU without native bf16.

    torch.cuda.is_bf16_supported() alone is not enough: by default it counts emulation and says True on
    a T4, where bf16 training would be slow or fail inside cuBLAS instead of being refused here.
    """
    import torch

    if not torch.cuda.is_available():
        raise SystemExit("no CUDA GPU: Runtime > Change runtime type > T4 GPU, then restart the notebook "
                         "(if no GPU is offered, see 'No GPU available' in colab/README.md)")
    name = torch.cuda.get_device_name(0)
    major, minor = torch.cuda.get_device_capability(0)
    bf16 = native_bf16(torch)
    if compute_dtype == "bfloat16" and not bf16:
        raise SystemExit(f"{name} (compute capability {major}.{minor}) has no native bf16: "
                         "use a config with compute_dtype float16 (T4)")
    total = torch.cuda.get_device_properties(0).total_memory / 2**20
    return {"name": name, "capability": f"{major}.{minor}", "native_bf16": bf16, "total_mib": round(total)}


# ------------------------------------------------------------------------------- runs on Drive

def read_jsonl(path: Path) -> list[tuple[str, dict]]:
    """(raw line, record) per non-empty line; [] if the file is absent; malformed lines are skipped."""
    path = Path(path)
    if not path.exists():
        return []
    out = []
    for n, line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        if not line.strip():
            continue
        try:
            rec = json.loads(line)
        except json.JSONDecodeError:
            rec = None
        if not isinstance(rec, dict):
            log.warning("%s line %d: malformed record skipped", path, n)
            continue
        out.append((line, rec))
    return out


def finished_run_ids(runs_log: Path, name: str, seed: int) -> list[str]:
    """Run ids of non-smoke records of config `name` and `seed` in `runs_log`."""
    prefix = f"{name}_s{seed}_"
    return sorted({str(rec["run_id"]) for _, rec in read_jsonl(runs_log)
                   if str(rec.get("run_id", "")).startswith(prefix) and rec.get("seed") == seed
                   and "limit" not in (rec.get("config") or {})})


def append_lines(path: Path, lines: list[str]) -> None:
    """Append raw JSON lines, starting on a fresh line, and fsync (Drive syncs lazily)."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    needs_newline = path.exists() and path.stat().st_size > 0 and not path.read_bytes().endswith(b"\n")
    with path.open("a", encoding="utf-8") as fh:
        fh.write(("\n" if needs_newline else "") + "".join(line + "\n" for line in lines))
        fh.flush()
        os.fsync(fh.fileno())


def verify_copy(src: Path, dest: Path) -> None:
    """RuntimeError unless `dest` holds the same files as `src` with the same sha256."""
    files = sorted(p.relative_to(src).as_posix() for p in Path(src).rglob("*") if p.is_file())
    copied = sorted(p.relative_to(dest).as_posix() for p in Path(dest).rglob("*") if p.is_file())
    if files != copied:
        raise RuntimeError(f"copy {dest} is incomplete: missing {sorted(set(files) - set(copied))}")
    for rel in files:
        if sha256_file(Path(src) / rel) != sha256_file(Path(dest) / rel):
            raise RuntimeError(f"copy {dest / rel} differs from the original")


def publish_run(run_dir: Path, local_log: Path, out_dir: Path, log_name: str) -> Path:
    """Copy `run_dir` to out_dir/<run_id> (verified), then append its records to out_dir/<log_name>.

    Idempotent: a run whose records are already in out_dir/<log_name> is left as it is. A leftover copy
    without records (an interrupted earlier publish) is replaced.
    """
    run_dir, out_dir = Path(run_dir), Path(out_dir)
    dest = out_dir / run_dir.name
    drive_log = out_dir / log_name
    if any(rec.get("run_id") == run_dir.name for _, rec in read_jsonl(drive_log)):
        log.info("%s is already on Drive", run_dir.name)
        return dest
    lines = [line for line, rec in read_jsonl(local_log) if rec.get("run_id") == run_dir.name]
    if not lines:
        raise RuntimeError(f"{local_log} has no record of {run_dir.name}; nothing to publish")
    out_dir.mkdir(parents=True, exist_ok=True)
    if dest.exists():
        shutil.rmtree(dest)
    shutil.copytree(run_dir, dest)
    verify_copy(run_dir, dest)
    append_lines(drive_log, lines)
    log.info("published %s (%d record line(s)) to %s", run_dir.name, len(lines), out_dir)
    return dest


def write_provenance(run_dir: Path, info: dict) -> None:
    (Path(run_dir) / PROVENANCE_FILE).write_text(json.dumps(info, indent=2), encoding="utf-8")


def salvage(run_dir: Path, local_log: Path, out_dir: Path, log_name: str, info: dict) -> Path | None:
    """After a failure: publish a run whose selection record exists; else copy the directory to
    out_dir/failed/ for diagnosis (never a result). Never raises (the original error matters more)."""
    try:
        run_dir = Path(run_dir)
        if not run_dir.exists():
            return None
        write_provenance(run_dir, info)
        logged = any(rec.get("run_id") == run_dir.name for _, rec in read_jsonl(local_log))
        if (run_dir / "run.json").exists() and logged:
            return publish_run(run_dir, local_log, out_dir, log_name)
        dest = Path(out_dir) / FAILED_DIR / run_dir.name
        shutil.copytree(run_dir, dest, dirs_exist_ok=True)
        log.warning("failed run copied to %s for diagnosis (not a result, never merged)", dest)
        return dest
    except Exception as err:  # noqa: BLE001 - salvage must not hide the training error
        log.error("could not salvage %s: %s", run_dir, err)
        return None


def summary(record: dict, dest: Path | None) -> dict:
    metrics = record["dev"]["metrics"]
    slices = {name: "oom" if s.get("oom") else round(s["metrics"]["macro_f1"], 4)
              for name, s in (record.get("dev_slices") or {}).items()}
    return {
        "run_id": record["run_id"], "seed": record["seed"], "record_stage": record.get("record_stage"),
        "smoke": "limit" in record.get("config", {}),
        "selection_dev_macro_f1": round(metrics["macro_f1"], 4),
        "selection_dev_macro_f1_per_lang": {g: round(m["macro_f1"], 4) for g, m in metrics["per_language"].items()},
        "other_slices_macro_f1": slices, "best_step": record.get("best_step"), "total_steps": record.get("total_steps"),
        "skipped_updates": record.get("skipped_updates"), "peak_gpu_mib": record.get("peak_gpu_mib"),
        "wall_time_s": record.get("wall_time_s"), "tokens_per_s": record.get("tokens_per_s"),
        "drive_dir": None if dest is None else str(dest),
    }


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


# ------------------------------------------------------------------------------- main

def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--bundle", required=True, help="cloud_bundle_<date>.zip on Drive (scripts/make_cloud_bundle.py)")
    p.add_argument("--workdir", default=DEFAULT_WORKDIR, help="VM scratch: bundle/, runs/, local runs.jsonl")
    p.add_argument("--drive-out", default=DEFAULT_DRIVE_OUT, help="finished runs + runs.jsonl are copied here")
    p.add_argument("--config", default=DEFAULT_CONFIG, help="config path inside the bundle (configs/llm/*.yaml)")
    p.add_argument("--seed", type=int, required=True, help="ONE seed per invocation (and per session)")
    p.add_argument("--resume", action="store_true",
                   help="skip a seed already on Drive; publish a seed that finished in this VM but was not copied")
    p.add_argument("--limit", type=int, help="smoke run: at most N train rows and N rows per dev slice")
    p.add_argument("--hf-home", default=DEFAULT_HF_HOME, help="Hugging Face cache on the VM disk (not Drive)")
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    args = parse_args(argv)
    started = _utc_now()
    # Before torch/transformers load. One GPU: an NF4 8B model fits on one 16 GB T4 (device_map {"": 0}).
    os.environ.setdefault("CUDA_VISIBLE_DEVICES", "0")
    set_hf_home(args.hf_home)
    bundle, work, drive_out = Path(args.bundle), Path(args.workdir), Path(args.drive_out)
    if not bundle.is_file():
        raise SystemExit(f"bundle {bundle} not found: upload it to Drive and run the drive.mount cell")
    if on_drive(drive_out) and not Path(DRIVE_MOUNT, "MyDrive").is_dir():
        raise SystemExit(f"{drive_out} is on Drive but Drive is not mounted: run the drive.mount cell")
    if not on_drive(drive_out):
        log.warning("--drive-out %s is not on Google Drive: outputs are lost when the VM is deleted", drive_out)

    bundle_sha = sha256_file(bundle)
    root = work / "bundle"
    manifest = extract_bundle(bundle, root)
    check_runner_matches(manifest)
    log.info("bundle %s (sha256 %s, git %s, dirty files %s): %d files verified", bundle.name, bundle_sha[:12],
             manifest.get("git_commit"), len(manifest.get("git_dirty_files") or []), len(manifest["files"]))
    config_rel = _posix(args.config).as_posix()
    if config_rel not in manifest["files"] or not config_rel.startswith("configs/llm/"):
        raise SystemExit(f"{config_rel} is not a configs/llm/*.yaml file of this bundle")

    src = str(root / "src")
    if src not in sys.path:
        sys.path.insert(0, src)
    import stance
    from stance.config import load_config
    from stance.llm.config import load_llm_config, with_overrides
    from stance.llm.data import limit_rows, load_dev_data, load_train_data
    from stance.llm.train import new_run_dir, train_qlora

    if Path(src).resolve() not in Path(stance.__file__).resolve().parents:
        log.warning("package 'stance' was imported from %s, not from the bundle", stance.__file__)

    smoke = args.limit is not None
    out_dir = drive_out / SMOKE_DIR if smoke else drive_out
    log_name = SMOKE_LOG if smoke else RUNS_LOG
    runs_dir, local_log = work / ("runs_smoke" if smoke else "runs"), work / log_name
    base = load_config(root / BASE_CONFIG)
    cfg = load_llm_config(root / config_rel)
    if not cfg.is_training:
        raise SystemExit(f"{config_rel}: kind {cfg.kind} is not a QLoRA config")
    cfg = with_overrides(cfg, root, seeds=[args.seed], runs_dir=str(runs_dir), runs_log=str(local_log))
    if cfg.eval_dhoroni and not (root / cfg.dhoroni_dev).exists():
        log.warning("%s is not in the bundle (build it with --with-dhoroni): the Dhoroni slice is skipped",
                    cfg.dhoroni_dev)
        cfg = replace(cfg, eval_dhoroni=False)
    missing_synthetic = [p for p in cfg.synthetic_files if not (root / _posix(p)).is_file()]
    if missing_synthetic:  # refused before the GPU check and the ~16 GB model download
        raise SystemExit(f"{config_rel} trains on {missing_synthetic}, which this bundle lacks: rebuild it with "
                         "scripts/make_cloud_bundle.py (it bundles every synthetic file a bundled config names)")
    if cfg.synthetic_files:
        log.info("synthetic TRAIN-only files (never dev or selection): %s", list(cfg.synthetic_files))

    if not smoke:
        done = finished_run_ids(out_dir / log_name, cfg.name, args.seed)
        if done and not args.resume:
            raise SystemExit(f"seed {args.seed} of {cfg.name} already has a record on Drive ({', '.join(done)}); "
                             f"pass --resume to skip it, or remove that run from {out_dir} to train it again")
        if done:
            last = [rec for _, rec in read_jsonl(out_dir / log_name) if rec.get("run_id") == done[-1]][-1]
            log.info("--resume: seed %d is already on Drive; nothing to train", args.seed)
            print(json.dumps(summary(last, out_dir / done[-1]), indent=2))
            return 0
        if args.resume:
            pending = [runs_dir / rid for rid in finished_run_ids(local_log, cfg.name, args.seed)
                       if (runs_dir / rid / "run.json").exists()]
            if pending:
                dest = publish_run(pending[-1], local_log, out_dir, log_name)
                last = [rec for _, rec in read_jsonl(local_log) if rec.get("run_id") == pending[-1].name][-1]
                log.info("--resume: seed %d had finished in this VM; published it instead of training", args.seed)
                print(json.dumps(summary(last, dest), indent=2))
                return 0

    gpu = check_gpu(cfg.compute_dtype) if cfg.device != "cpu" else None
    log.info("model %s @ revision %s, compute dtype %s, GPU %s", cfg.model_name, cfg.revision, cfg.compute_dtype, gpu)
    data_dir = root / DATA_DIR
    train, train_files = load_train_data(cfg, base, data_dir, root)
    dev_frames, dev_files = load_dev_data(cfg, base, data_dir, root)
    tags = {}
    if smoke:
        train = limit_rows(train, args.limit, 0)
        dev_frames = {name: limit_rows(df, args.limit, 0) for name, df in dev_frames.items()}
        tags = {"limit": args.limit}
        log.warning("SMOKE RUN: --limit %d; its scores are not results", args.limit)
    log.info("train rows per lang %s; dev slices %s", train["lang"].value_counts().to_dict(),
             {name: len(df) for name, df in dev_frames.items()})

    import torch

    info = {"platform": PLATFORM, "bundle": bundle.name, "bundle_sha256": bundle_sha,
            "bundle_created_utc": manifest.get("created_utc"), "git_commit": manifest.get("git_commit"),
            "git_dirty_files": manifest.get("git_dirty_files"), "config": config_rel, "seed": args.seed,
            "limit": args.limit, "revision": cfg.revision, "gpu": gpu, "python": platform.python_version(),
            "torch": torch.__version__, "torch_cuda": torch.version.cuda, "hf_home": os.environ["HF_HOME"],
            "started_utc": started}
    run_dir = new_run_dir(Path(cfg.runs_dir), cfg.name, args.seed)
    try:
        record = train_qlora(cfg, train, dev_frames, args.seed, run_dir,
                             data_files={"train": train_files, **dev_files}, tags={**tags, "platform": PLATFORM},
                             notes=PLATFORM + (" smoke run (--limit)" if smoke else ""))
    except BaseException as err:
        salvage(run_dir, local_log, out_dir, log_name,
                {**info, "status": "failed", "error": repr(err)[:500], "finished_utc": _utc_now()})
        raise
    write_provenance(run_dir, {**info, "status": "finished", "finished_utc": _utc_now()})
    dest = publish_run(run_dir, local_log, out_dir, log_name)
    print(json.dumps(summary(record, dest), indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
