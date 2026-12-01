"""QLoRA-train one LLM config (configs/llm/<name>.yaml, kind llm-qlora) for each seed.

    python -X utf8 scripts/train_qlora.py --config configs/llm/qwen3_4b_qlora_en_hi_bn.yaml
    python -X utf8 scripts/train_qlora.py --config ... --seeds 42 --limit 48     # smoke run

Train = data/processed/train.csv + train_<lang>.csv for cfg.train_langs (+ cfg.synthetic_files:
TRAIN ONLY, cleaned with clean_text, refused if a path names an eval split or a text repeats a dev
text; e.g. configs/llm/qwen3_4b_qlora_en_hi_bn_synth.yaml); every requested file is REQUIRED. Selection dev = dev.csv + dev_<lang>.csv for cfg.dev_langs
(required). With cfg.eval_dhoroni the Dhoroni proxy is scored once per run after training.
Each run writes runs/<run_id>/ (best adapter, predictions, run.json) and appends one record to
cfg.runs_log. Holdout and test files are never read (stance.llm.data refuses them).
With --limit (smoke), runs go to runs/smoke and ml_pipeline/runs_smoke.jsonl unless overridden.
Set HF_HOME=K:\\hf_cache before running (C: is nearly full).
"""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

from stance.config import load_config
from stance.llm.config import load_llm_config, with_overrides
from stance.llm.data import SELECTION_SLICE, limit_rows, load_dev_data, load_train_data
from stance.llm.train import new_run_dir, slice_macro_f1, train_qlora

ROOT = Path(__file__).resolve().parents[1]
SMOKE_RUNS_DIR = "runs/smoke"
SMOKE_RUNS_LOG = "ml_pipeline/runs_smoke.jsonl"
log = logging.getLogger("train_qlora")


def _abs(path: str | Path) -> Path:
    path = Path(path)
    return path if path.is_absolute() else ROOT / path


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--config", required=True, help="configs/llm/<name>.yaml (kind llm-qlora)")
    p.add_argument("--base-config", default="configs/default.yaml")
    p.add_argument("--data-dir", default="data/processed")
    p.add_argument("--seeds", type=int, nargs="+", help="override the config's seeds")
    p.add_argument("--limit", type=int, help="smoke run: at most N train rows and N rows per dev slice")
    p.add_argument("--device", help="override the config's device (auto/cpu/cuda)")
    p.add_argument("--runs-dir", help="override the config's runs_dir")
    p.add_argument("--runs-log", help="override the config's runs_log")
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    args = parse_args(argv)
    base = load_config(_abs(args.base_config))
    cfg = load_llm_config(_abs(args.config))
    if not cfg.is_training:
        raise SystemExit(f"{args.config}: kind {cfg.kind}; use scripts/llm_eval.py for prompting configs")
    smoke = {"runs_dir": SMOKE_RUNS_DIR, "runs_log": SMOKE_RUNS_LOG} if args.limit else {}
    cfg = with_overrides(cfg, ROOT, seeds=args.seeds, device=args.device,
                         runs_dir=args.runs_dir or smoke.get("runs_dir"),
                         runs_log=args.runs_log or smoke.get("runs_log"))
    data_dir = _abs(args.data_dir)
    train, train_files = load_train_data(cfg, base, data_dir, ROOT)
    dev_frames, dev_files = load_dev_data(cfg, base, data_dir, ROOT)
    tags = {}
    if args.limit:
        train = limit_rows(train, args.limit, 0)
        dev_frames = {name: limit_rows(df, args.limit, 0) for name, df in dev_frames.items()}
        tags = {"limit": args.limit}
        log.warning("SMOKE RUN: --limit %d; its scores are not results", args.limit)
    log.info("train rows per lang %s; dev slices %s", train["lang"].value_counts().to_dict(),
             {name: len(df) for name, df in dev_frames.items()})
    for seed in cfg.seeds:
        record = train_qlora(cfg, train, dev_frames, seed, new_run_dir(Path(cfg.runs_dir), cfg.name, seed),
                             data_files={"train": train_files, **dev_files}, tags=tags,
                             notes="smoke run (--limit)" if args.limit else "")
        metrics = record["dev"]["metrics"]
        per_lang = {g: round(m["macro_f1"], 4) for g, m in metrics["per_language"].items()}
        log.info("%s seed %d: best step %s/%s, %s Macro-F1 %.4f %s, other slices %s, skipped updates %s, "
                 "peak GPU MiB %s, %.0fs -> %s", cfg.name, seed, record["best_step"], record["total_steps"],
                 SELECTION_SLICE, metrics["macro_f1"], per_lang, slice_macro_f1(record), record["skipped_updates"],
                 record["peak_gpu_mib"], record["wall_time_s"], record["run_dir"])
    return 0


if __name__ == "__main__":
    sys.exit(main())
