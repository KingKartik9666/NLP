"""Kaggle runner: QLoRA-train Qwen/Qwen3-8B on a Kaggle GPU (T4, fp16 compute) from an uploaded dataset.

    !python /kaggle/input/<dataset-slug>/kaggle/train_qlora_kaggle.py --seeds 42
    !python /kaggle/input/<dataset-slug>/kaggle/train_qlora_kaggle.py --seeds 42 --limit 64   # smoke

The uploaded dataset mirrors the repository layout and holds ONLY:
  src/stance/...                                   the project package (code)
  configs/default.yaml, configs/llm/qwen3_8b_qlora_en_hi_bn.yaml
  data/processed/train.csv, train_hi.csv, train_bn.csv, dev.csv, dev_hi.csv, dev_bn.csv
  data/processed/dev_dhoroni_bn.csv                (optional; scored once per run after training)
  kaggle/train_qlora_kaggle.py, kaggle/README.md
The runner checks EVERY file against a strict allowlist (ALLOWED_FILES: src/**/*.py, the two
config locations, the two kaggle files, data/processed/train*.csv and dev*.csv) and refuses to
start on anything else, and on any path containing 'holdout' or 'aisome' or a file name starting
with 'test', whatever its suffix. Each seed writes /kaggle/working/runs/<run_id>/ (best adapter, predictions, run.json)
and appends one record to /kaggle/working/runs.jsonl; runs.zip bundles runs/ for download.
Training uses the same code as scripts/train_qlora.py (stance.llm.train.train_qlora).
"""

from __future__ import annotations

import argparse
import logging
import os
import re
import shutil
import sys
from dataclasses import replace
from pathlib import Path

KAGGLE_INPUT = Path("/kaggle/input")
KAGGLE_WORKING = Path("/kaggle/working")
DEFAULT_CONFIG = "configs/llm/qwen3_8b_qlora_en_hi_bn.yaml"
BASE_CONFIG = "configs/default.yaml"
DATA_DIR = "data/processed"
PACKAGE_MARKER = Path("src") / "stance" / "__init__.py"
# Every file of the uploaded dataset must match one of these (POSIX path relative to the dataset root).
ALLOWED_FILES = (
    re.compile(r"src/(?:[^/]+/)*[^/]+\.py"),
    re.compile(r"configs/default\.yaml"),
    re.compile(r"configs/llm/[^/]+\.yaml"),
    re.compile(r"kaggle/train_qlora_kaggle\.py"),
    re.compile(r"kaggle/README\.md"),
    re.compile(r"data/processed/(?:train|dev)[^/]*\.csv"),
)
FORBIDDEN_IN_PATH = ("holdout", "aisome")  # anywhere in the path, any case, any suffix
FORBIDDEN_NAME_PREFIX = "test"             # file names only, any case, any suffix
SMOKE_LOG = "runs_smoke.jsonl"
log = logging.getLogger("train_qlora_kaggle")


def find_dataset_root(input_dir: Path) -> Path:
    """The single directory 1-3 levels under `input_dir` that holds src/stance/__init__.py."""
    candidates = [p for pattern in ("*", "*/*", "*/*/*") for p in Path(input_dir).glob(pattern) if p.is_dir()]
    hits = sorted(p for p in candidates if (p / PACKAGE_MARKER).is_file())
    if len(hits) != 1:
        raise SystemExit(f"expected one uploaded dataset with {PACKAGE_MARKER} under {input_dir}, found {hits}")
    return hits[0]


def check_file(rel: str) -> None:
    """PermissionError unless `rel` (POSIX, relative to the dataset root) is allowlisted and not test data."""
    lowered = rel.lower()
    if any(word in lowered for word in FORBIDDEN_IN_PATH) or lowered.rsplit("/", 1)[-1].startswith(FORBIDDEN_NAME_PREFIX):
        raise PermissionError(f"{rel}: holdout/test/AISoMe files must never be uploaded")
    if not any(pattern.fullmatch(rel) for pattern in ALLOWED_FILES):
        raise PermissionError(f"{rel}: not an allowed upload (src/**/*.py, {BASE_CONFIG}, configs/llm/*.yaml, "
                              f"kaggle/train_qlora_kaggle.py, kaggle/README.md, {DATA_DIR}/train*.csv, dev*.csv)")


def check_dataset(root: Path) -> list[str]:
    """Check every file of the uploaded dataset (check_file); return the CSVs it holds."""
    root = Path(root)
    files = sorted(p.relative_to(root).as_posix() for p in root.rglob("*") if p.is_file())
    for rel in files:
        check_file(rel)
    return [rel for rel in files if rel.endswith(".csv")]


BF16_MIN_CAPABILITY = 8  # native bf16 compute needs Ampere (sm80) or newer; a T4 is sm75


def check_gpu(compute_dtype: str) -> str:
    """Name of the CUDA device; refuse bf16 on GPUs without NATIVE bf16 (T4) and refuse to run without a GPU.

    torch.cuda.is_bf16_supported() is not used: by default it counts emulation and returns True on
    a T4, where bf16 training would be slow or fail inside cuBLAS instead of being refused here.
    """
    import torch

    if not torch.cuda.is_available():
        raise SystemExit("no CUDA GPU: set Accelerator to GPU T4 in the notebook settings")
    name = torch.cuda.get_device_name(0)
    major, minor = torch.cuda.get_device_capability(0)
    if compute_dtype == "bfloat16" and major < BF16_MIN_CAPABILITY:
        raise SystemExit(f"{name} (compute capability {major}.{minor}) has no native bf16: "
                         "use a config with compute_dtype float16 (T4)")
    return name


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--dataset-root", help="uploaded dataset directory (default: found under /kaggle/input)")
    p.add_argument("--input-dir", default=str(KAGGLE_INPUT))
    p.add_argument("--work-dir", default=str(KAGGLE_WORKING), help="outputs: runs/, runs.jsonl, runs.zip")
    p.add_argument("--config", default=DEFAULT_CONFIG, help="config path relative to the dataset root")
    p.add_argument("--seeds", type=int, nargs="+", help="override the config's seeds (one per session is safest)")
    p.add_argument("--limit", type=int, help="smoke run: at most N train rows and N rows per dev slice")
    p.add_argument("--hf-home", default="/tmp/hf_cache", help="HF cache if HF_HOME is unset (keep it out of work-dir)")
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    args = parse_args(argv)
    # Set before torch/transformers load. One GPU: an NF4 8B model fits on one 16 GB T4 (device_map {"": 0}).
    os.environ.setdefault("CUDA_VISIBLE_DEVICES", "0")
    os.environ.setdefault("HF_HOME", args.hf_home)
    root = Path(args.dataset_root) if args.dataset_root else find_dataset_root(Path(args.input_dir))
    csvs = check_dataset(root)
    log.info("dataset %s: %s", root, csvs)
    src = str(root / "src")
    if src not in sys.path:
        sys.path.insert(0, src)

    from stance.config import load_config
    from stance.llm.config import load_llm_config, with_overrides
    from stance.llm.data import limit_rows, load_dev_data, load_train_data
    from stance.llm.train import new_run_dir, train_qlora

    work = Path(args.work_dir)
    base = load_config(root / BASE_CONFIG)
    cfg = load_llm_config(root / args.config)
    if not cfg.is_training:
        raise SystemExit(f"{args.config}: kind {cfg.kind} is not a QLoRA config")
    cfg = with_overrides(cfg, root, seeds=args.seeds, runs_dir=str(work / "runs"),
                         runs_log=str(work / (SMOKE_LOG if args.limit else "runs.jsonl")))
    if cfg.eval_dhoroni and not (root / cfg.dhoroni_dev).exists():
        log.warning("%s not uploaded: the Dhoroni slice is skipped", cfg.dhoroni_dev)
        cfg = replace(cfg, eval_dhoroni=False)
    if cfg.device != "cpu":
        log.info("GPU %s, compute dtype %s", check_gpu(cfg.compute_dtype), cfg.compute_dtype)

    data_dir = root / DATA_DIR
    train, train_files = load_train_data(cfg, base, data_dir, root)
    dev_frames, dev_files = load_dev_data(cfg, base, data_dir, root)
    tags = {}
    if args.limit:
        train = limit_rows(train, args.limit, 0)
        dev_frames = {name: limit_rows(df, args.limit, 0) for name, df in dev_frames.items()}
        tags = {"limit": args.limit}
        log.warning("SMOKE RUN: --limit %d; its scores are not results", args.limit)
    for seed in cfg.seeds:
        record = train_qlora(cfg, train, dev_frames, seed, new_run_dir(Path(cfg.runs_dir), cfg.name, seed),
                             data_files={"train": train_files, **dev_files}, tags={**tags, "platform": "kaggle"},
                             notes="kaggle" + (" smoke run (--limit)" if args.limit else ""))
        log.info("seed %d: best step %s/%s, dev Macro-F1 %.4f, skipped updates %s, peak GPU MiB %s, %.0fs -> %s",
                 seed, record["best_step"], record["total_steps"], record["dev"]["metrics"]["macro_f1"],
                 record["skipped_updates"], record["peak_gpu_mib"], record["wall_time_s"], record["run_dir"])
    archive = shutil.make_archive(str(work / "runs"), "zip", root_dir=str(work), base_dir="runs")
    log.info("download %s and %s", archive, cfg.runs_log)
    return 0


if __name__ == "__main__":
    sys.exit(main())
