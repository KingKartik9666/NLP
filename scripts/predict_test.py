"""Predict the AISoMe test inputs with one saved run (pipeline step 14 / submission only).

    python -X utf8 scripts/predict_test.py --run-dir runs/<run_id> --final

Writes predictions/<run_id>_test.csv (id,raw_id,lang,label,p_FAVOUR,p_AGAINST,p_NONE) and
predictions/<run_id>_submission_<lang>.csv (header from configs/default.yaml submission_header).
The test comments are predicted, never labelled or tuned on. `--final` is required as a reminder
that this runs only after Gate C is approved and a model was chosen on dev.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd
import yaml

from stance.config import load_config
from stance.predict import write_test_predictions

ROOT = Path(__file__).resolve().parents[1]


def _abs(path: str | Path) -> Path:
    path = Path(path)
    return path if path.is_absolute() else ROOT / path


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--run-dir", required=True, help="runs/<run_id> holding the saved checkpoint")
    p.add_argument("--inputs", default="data/processed/test_inputs.csv")
    p.add_argument("--base-config", default="configs/default.yaml")
    p.add_argument("--out-dir", default="predictions")
    p.add_argument("--max-len", type=int, help="default: the run's max_len_infer")
    p.add_argument("--batch-size", type=int, help="default: the run's eval_batch_size")
    p.add_argument("--device", default="auto")
    p.add_argument("--final", action="store_true", help="confirm Gate C is approved (required)")
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    if not args.final:
        print("refusing: pass --final (test inputs are predicted once, after Gate C approval)", file=sys.stderr)
        return 2
    run_dir = _abs(args.run_dir)
    run_cfg = yaml.safe_load((run_dir / "train_config.yaml").read_text(encoding="utf-8"))
    inputs = pd.read_csv(_abs(args.inputs), encoding="utf-8", dtype=str, keep_default_na=False)
    paths = write_test_predictions(
        run_dir, inputs, _abs(args.out_dir), load_config(_abs(args.base_config)),
        max_len=args.max_len or int(run_cfg["max_len_infer"]),
        batch_size=args.batch_size or int(run_cfg["eval_batch_size"]),
        device=args.device,
    )
    for key, path in paths.items():
        print(f"{key}: {path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
