"""Aggregate ml_pipeline/runs.jsonl into ml_pipeline/results.md and figures/12_dev_macro_f1.png.

Run:
    k:\\NLP\\.venv\\Scripts\\python.exe -X utf8 k:\\NLP\\scripts\\make_report.py
Works with 0, 1 or many runs (0 runs: results.md says so and no figure is written).
"""

from __future__ import annotations

import argparse
import logging
import sys
from collections.abc import Sequence
from pathlib import Path

from stance.report import write_report

ROOT = Path(__file__).resolve().parents[1]


def main(argv: Sequence[str] | None = None) -> dict:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--runs", type=Path, default=ROOT / "ml_pipeline" / "runs.jsonl")
    ap.add_argument("--out-md", type=Path, default=ROOT / "ml_pipeline" / "results.md")
    ap.add_argument("--fig", type=Path, default=ROOT / "ml_pipeline" / "figures" / "12_dev_macro_f1.png")
    args = ap.parse_args(argv)
    summary = write_report(args.runs, args.out_md, args.fig)
    print(
        f"{summary['n_runs']} runs ({summary['n_skipped']} skipped) -> {summary['n_configs']} configs; "
        f"wrote {args.out_md}" + (f" and {summary['figure']}" if summary["figure"] else " (no figure)")
    )
    return summary


if __name__ == "__main__":
    logging.basicConfig(level=logging.WARNING, format="%(levelname)s %(name)s: %(message)s")
    main(sys.argv[1:])
