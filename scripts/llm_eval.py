"""Zero-/few-shot evaluation (no training) of one LLM config on the dev slices, one record per seed.

    python -X utf8 scripts/llm_eval.py --config configs/llm/qwen3_4b_zeroshot.yaml
    python -X utf8 scripts/llm_eval.py --config configs/llm/qwen3_4b_fewshot.yaml --seeds 42 43 44
    python -X utf8 scripts/llm_eval.py --config ... --limit 30                      # smoke run

The model is loaded once and every seed scores the selection dev (en + cfg.dev_langs, required)
and, with cfg.eval_dhoroni, the Dhoroni Bengali proxy. Few-shot examples come from TRAIN rows
only (cfg.train_langs), picked per seed. Each seed writes runs/<run_id>/ (predictions, run.json)
and appends one record to cfg.runs_log. Holdout and test files are never read.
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
from stance.llm.data import limit_rows, load_dev_data, load_train_data
from stance.llm.model import load_model
from stance.llm.train import eval_prompting, new_run_dir, slice_macro_f1

ROOT = Path(__file__).resolve().parents[1]
SMOKE_RUNS_DIR = "runs/smoke"
SMOKE_RUNS_LOG = "ml_pipeline/runs_smoke.jsonl"
log = logging.getLogger("llm_eval")


def _abs(path: str | Path) -> Path:
    path = Path(path)
    return path if path.is_absolute() else ROOT / path


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--config", required=True, help="configs/llm/<name>.yaml (kind llm-zeroshot / llm-fewshot)")
    p.add_argument("--base-config", default="configs/default.yaml")
    p.add_argument("--data-dir", default="data/processed")
    p.add_argument("--seeds", type=int, nargs="+", help="override the config's seeds")
    p.add_argument("--limit", type=int, help="smoke run: at most N rows per dev slice")
    p.add_argument("--device", help="override the config's device (auto/cpu/cuda)")
    p.add_argument("--runs-dir", help="override the config's runs_dir")
    p.add_argument("--runs-log", help="override the config's runs_log")
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    args = parse_args(argv)
    base = load_config(_abs(args.base_config))
    cfg = load_llm_config(_abs(args.config))
    if cfg.is_training:
        raise SystemExit(f"{args.config}: kind {cfg.kind}; use scripts/train_qlora.py for training configs")
    smoke = {"runs_dir": SMOKE_RUNS_DIR, "runs_log": SMOKE_RUNS_LOG} if args.limit else {}
    cfg = with_overrides(cfg, ROOT, seeds=args.seeds, device=args.device,
                         runs_dir=args.runs_dir or smoke.get("runs_dir"),
                         runs_log=args.runs_log or smoke.get("runs_log"))
    data_dir = _abs(args.data_dir)
    dev_frames, dev_files = load_dev_data(cfg, base, data_dir, ROOT)
    pool, files = None, dict(dev_files)
    if cfg.few_shot_per_class:
        pool, files["train"] = load_train_data(cfg, base, data_dir, ROOT)
    tags = {}
    if args.limit:
        dev_frames = {name: limit_rows(df, args.limit, 0) for name, df in dev_frames.items()}
        tags = {"limit": args.limit}
        log.warning("SMOKE RUN: --limit %d; its scores are not results", args.limit)
    model, tokenizer = load_model(cfg, for_training=False)
    for seed in cfg.seeds:
        record = eval_prompting(cfg, model, tokenizer, dev_frames, seed,
                                new_run_dir(Path(cfg.runs_dir), cfg.name, seed), few_shot_pool=pool,
                                data_files=files, tags=tags, notes="smoke run (--limit)" if args.limit else "")
        metrics = record["dev"]["metrics"]
        per_lang = {g: round(m["macro_f1"], 4) for g, m in metrics["per_language"].items()}
        log.info("%s seed %d: dev Macro-F1 %.4f %s, other slices %s, label mass %.3f, truncated %s -> %s",
                 cfg.name, seed, metrics["macro_f1"], per_lang, slice_macro_f1(record),
                 record["dev"]["label_mass_mean"], record["truncated"], record["run_dir"])
    return 0


if __name__ == "__main__":
    sys.exit(main())
