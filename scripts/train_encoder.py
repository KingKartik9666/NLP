"""Fine-tune one encoder config (configs/models/<name>.yaml) for each seed and log to runs.jsonl.

    python -X utf8 scripts/train_encoder.py --config configs/models/muril_en_only.yaml
    python -X utf8 scripts/train_encoder.py --config ... --seeds 42 --limit 60 --device cpu   # smoke

Train = data/processed/train.csv (+ train_<lang>.csv for each non-English lang in train_langs)
(+ every file in the config's extra_train, e.g. data/synthetic/synth_hi.csv: TRAIN ONLY, refused
if it is a dev*/holdout*/test* file or directory, if it lacks a lang column, or if any of its texts
repeats a dev or eval-slice text).
A requested train translation that is missing or incomplete is an ERROR: an en_hi_bn run that
silently trained on English only would corrupt the comparison. Dev = dev.csv + dev_hi.csv +
dev_bn.csv when present; a missing or incomplete dev translation is skipped with a warning.
With eval_dhoroni: true the Dhoroni Bengali proxy (dhoroni_dev) is scored ONCE after training with
the best checkpoint (record dev_slices.dhoroni_bn); it never enters early stopping or selection.
Holdout and test files are never read here (stance.split_files refuses them).
With --limit (smoke), runs go to runs/smoke and ml_pipeline/runs_smoke.jsonl unless overridden.
"""

from __future__ import annotations

import argparse
import logging
import sys
from dataclasses import replace
from pathlib import Path

import pandas as pd

from stance.config import TRAIN_LANGS, Config, TrainConfig, load_config, load_train_config
from stance.split_files import (
    assert_eval_slice,
    assert_train_only,
    file_sha256,
    load_extra_labelled,
    load_labelled_split,
    load_split_frames,
)
from stance.train import train_encoder

ROOT = Path(__file__).resolve().parents[1]
SMOKE_RUNS_DIR = "runs/smoke"
SMOKE_RUNS_LOG = "ml_pipeline/runs_smoke.jsonl"
DHORONI_SLICE = "dhoroni_bn"  # same slice name as the LLM runs (stance.llm.data.DHORONI_SLICE)
log = logging.getLogger("train_encoder")


def _abs(path: str | Path) -> Path:
    path = Path(path)
    return path if path.is_absolute() else ROOT / path


def load_frames(data_dir: Path, split: str, langs: tuple[str, ...], cfg: Config, *,
                required: bool) -> tuple[pd.DataFrame, dict[str, str]]:
    """English `split` plus its translations in `langs`; returns (frame, {file name: sha256}).

    `required=True` raises FileNotFoundError when a requested translation is not usable;
    otherwise it is skipped with a warning (stance.split_files.load_split_frames).
    """
    return load_split_frames(data_dir, split, langs, cfg, required=required)


def load_extra_train(paths: tuple[str, ...], cfg: Config, eval_frames: list[pd.DataFrame], *,
                     root: Path = ROOT) -> tuple[pd.DataFrame | None, dict[str, str]]:
    """Train-only extra files (config extra_train); ({rows} or None, {path as written: sha256}).

    Raises PermissionError for an evaluation path, FileNotFoundError for a missing file, and
    ValueError if a file lacks lang or any extra text equals a dev/eval-slice text (whitespace-stripped).
    The path guard is name-based and the overlap check is exact-string only: a train-only copy of
    eval text under a neutral name, or a near-duplicate, is NOT detected.
    """
    if not paths:
        return None, {}
    frames, files = [], {}
    for raw in paths:
        assert_train_only(raw)
        path = Path(raw) if Path(raw).is_absolute() else root / raw
        if not path.exists():
            raise FileNotFoundError(f"extra_train file {raw} does not exist")
        frames.append(load_extra_labelled(path, cfg))
        files[str(raw)] = file_sha256(path)
    extra = pd.concat(frames, ignore_index=True)
    eval_texts = set(pd.concat([f["text"] for f in eval_frames]).astype(str).str.strip()) if eval_frames else set()
    leaked = extra["text"].astype(str).str.strip().isin(eval_texts)
    if leaked.any():
        raise ValueError(f"{int(leaked.sum())} extra_train rows repeat a dev/eval-slice text, "
                         f"e.g. id {extra.loc[leaked, 'id'].iat[0]!r}")
    return extra, files


def load_eval_slice(path_str: str, cfg: Config) -> tuple[pd.DataFrame, dict[str, str]]:
    """The Dhoroni-style reporting slice (lang column kept, else 'bn'); ({frame}, {file name: sha256})."""
    assert_eval_slice(path_str)
    path = _abs(path_str)
    if not path.exists():
        raise FileNotFoundError(f"eval slice {path_str} does not exist")
    return load_labelled_split(path, cfg, lang="bn"), {path.name: file_sha256(path)}


def limit_rows(df: pd.DataFrame, n: int, seed: int) -> pd.DataFrame:
    """At most n rows, spread round-robin over (lang, label) cells so no class drops out (smoke runs)."""
    shuffled = df.sample(frac=1.0, random_state=seed)
    rank = shuffled.groupby(["lang", "label"], sort=True).cumcount()
    return shuffled.assign(_r=rank).sort_values("_r", kind="stable").head(n).drop(columns="_r").reset_index(drop=True)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--config", required=True, help="configs/models/<name>.yaml")
    p.add_argument("--base-config", default="configs/default.yaml")
    p.add_argument("--data-dir", default="data/processed")
    p.add_argument("--seeds", type=int, nargs="+", help="override the config's seeds")
    p.add_argument("--limit", type=int, help="smoke run: at most N train and N dev rows (logged as limit)")
    p.add_argument("--device", help="override the config's device (auto/cpu/cuda)")
    p.add_argument("--runs-dir", help="override the config's runs_dir")
    p.add_argument("--runs-log", help="override the config's runs_log")
    return p.parse_args(argv)


def build_train_config(args: argparse.Namespace, base: Config) -> TrainConfig:
    cfg = load_train_config(_abs(args.config), base)
    overrides = {k: v for k, v in {"device": args.device, "runs_dir": args.runs_dir,
                                   "runs_log": args.runs_log}.items() if v is not None}
    if args.seeds:
        overrides["seeds"] = tuple(args.seeds)
    if args.limit:  # smoke runs never land in the real experiment log that report.py aggregates
        overrides.setdefault("runs_dir", SMOKE_RUNS_DIR)
        overrides.setdefault("runs_log", SMOKE_RUNS_LOG)
    cfg = replace(cfg, **overrides)
    return replace(cfg, runs_dir=str(_abs(cfg.runs_dir)), runs_log=str(_abs(cfg.runs_log)))


def main(argv: list[str] | None = None) -> int:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    args = parse_args(argv)
    base = load_config(_abs(args.base_config))
    cfg = build_train_config(args, base)
    data_dir = _abs(args.data_dir)
    train, train_files = load_frames(data_dir, "train", cfg.train_langs, base, required=True)
    dev, dev_files = load_frames(data_dir, "dev", TRAIN_LANGS, base, required=False)
    slices, files = {}, {"train": train_files, "dev": dev_files}
    if cfg.eval_dhoroni:
        slices[DHORONI_SLICE], files[DHORONI_SLICE] = load_eval_slice(cfg.dhoroni_dev, base)
    extra, extra_files = load_extra_train(cfg.extra_train, base, [dev, *slices.values()], root=ROOT)
    if extra is not None:
        log.info("extra_train (TRAIN ONLY): %d rows %s", len(extra), extra.groupby(["lang", "label"]).size().to_dict())
        train = pd.concat([train, extra], ignore_index=True)
        train_files.update(extra_files)
    tags = {}
    if args.limit:
        train, dev = limit_rows(train, args.limit, 0), limit_rows(dev, args.limit, 0)
        slices = {name: limit_rows(df, args.limit, 0) for name, df in slices.items()}
        tags = {"limit": args.limit}
        log.warning("SMOKE RUN: --limit %d; its scores are not results", args.limit)
    log.info("train rows per lang %s; dev rows per lang %s; slices %s",
             train["lang"].value_counts().to_dict(), dev["lang"].value_counts().to_dict(),
             {name: len(df) for name, df in slices.items()})
    for seed in cfg.seeds:
        res = train_encoder(cfg, train, dev, seed=seed, tags=tags, data_files=files, eval_slices=slices,
                            notes="smoke run (--limit)" if args.limit else "")
        per_lang = {g: round(m["macro_f1"], 4) for g, m in res.dev_metrics["per_language"].items()}
        log.info("%s seed %d: best epoch %d, dev Macro-F1 %.4f %s, peak GPU MiB %s, %.0fs -> %s",
                 cfg.name, seed, res.best_epoch, res.dev_metrics["macro_f1"], per_lang,
                 res.peak_gpu_mib, res.wall_time_s, res.run_dir)
        for name, m in res.slice_metrics.items():
            log.info("  slice %s (reporting only, best checkpoint): Macro-F1 %.4f, bal. acc %.4f, n=%d",
                     name, m["macro_f1"], m["balanced_accuracy"], m["support"])
    return 0


if __name__ == "__main__":
    sys.exit(main())
