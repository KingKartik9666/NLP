"""Results tables from ml_pipeline/runs.jsonl (+ saved slice predictions): the one source of truth for scores.

Run (CPU only, reads logs and prediction files, trains and scores nothing):
    k:\\NLP\\.venv\\Scripts\\python.exe -X utf8 k:\\NLP\\scripts\\make_report.py
Writes (paths in configs/results.yaml):
    ml_pipeline/results.md                    main table (555-row selection dev), calibrated variants,
                                              other dev scopes, bookkeeping
    docs/paper/tables/main_results.md / .tex  paper-ready tables (booktabs)
    ml_pipeline/figures/12_dev_macro_f1.png   dev Macro-F1 per main-table config
Re-run after every logged run; queued runs appear once their record is in runs.jsonl.
"""

from __future__ import annotations

import argparse
import logging
import sys
from collections.abc import Sequence
from pathlib import Path

from stance.config import load_config
from stance.results import load_results_settings, write_results

ROOT = Path(__file__).resolve().parents[1]


def main(argv: Sequence[str] | None = None) -> dict:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--config", type=Path, default=ROOT / "configs" / "results.yaml")
    ap.add_argument("--base-config", type=Path, default=ROOT / "configs" / "default.yaml")
    ap.add_argument("--root", type=Path, default=ROOT, help="repo root the config's paths are relative to")
    args = ap.parse_args(argv)
    summary = write_results(load_results_settings(args.config), load_config(args.base_config), args.root)
    c = summary["counts"]
    print(f"{c['records']} records -> main {summary['main_configs']} configs, calibrated "
          f"{summary['calibrated_configs']}, other dev {summary['other_configs']} "
          f"({c['unusable']} skipped, {c['smoke_excluded']} smoke, {c['kind_excluded']} excluded kind, "
          f"{c['run_id_excluded']} excluded run id, {c['duplicates_ignored']} duplicates); wrote "
          f"{summary['out_md']}, {', '.join(summary['paper'])}" + (f", {summary['figure']}" if summary["figure"] else ""))
    return summary


if __name__ == "__main__":
    logging.basicConfig(level=logging.WARNING, format="%(levelname)s %(name)s: %(message)s")
    main(sys.argv[1:])
