"""Score saved ENCODER checkpoints on reporting slices (and the dev only if needed) for calibration.

    python -X utf8 scripts/score_encoder_dev.py --run-dir runs/<run_id> [runs/<run_id> ...]
    python -X utf8 scripts/score_encoder_dev.py --run-dir runs/<run_id> --rescore-dev   # reproducibility check

Encoder runs already store the 555-row dev class probabilities (dev_predictions.csv: p_<label>,
written at the best epoch), so calibration can use them as they are. This script adds:
  * <run>/dev_<slice>_predictions.csv (id,lang,label,pred,p_<label>...) for each --slice (default
    dhoroni_bn=data/processed/dev_dhoroni_bn.csv), scored ONCE with the saved best checkpoint at the
    run's max_len_infer; an existing file is kept unless --overwrite;
  * <run>/dev_predictions.csv only if it is missing or lacks probabilities (dev = dev.csv +
    dev_hi.csv + dev_bn.csv, all required); an existing file is first moved to
    dev_predictions.noprobs.csv and its argmax agreement with the new scores is logged;
  * with --rescore-dev: <run>/dev_predictions_rescored.csv plus the max |p - p_stored| and argmax
    agreement against the stored file (the stored file is never overwritten).
Provenance (file sha256, fingerprint, max_len, truncation count, device, versions, uncalibrated
metrics) goes to <run>/scoring.json. Nothing is appended to runs.jsonl: a second record with the
parent's config_id and seed would replace its training record in reports. Holdout/test are never read.
Meant for the GPU (bf16 autocast); CPU works but is slow for 473 long articles at 512 tokens.
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import transformers
import yaml

from stance.calibrate import read_predictions
from stance.config import TRAIN_LANGS, Config, load_config
from stance.metrics import evaluate
from stance.predict import count_truncated, load_run, predict_proba, prediction_table, resolve_device
from stance.split_files import (
    assert_eval_slice,
    file_sha256,
    frame_fingerprint,
    load_labelled_split,
    load_split_frames,
)

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_SLICE = "dhoroni_bn=data/processed/dev_dhoroni_bn.csv"
log = logging.getLogger("score_encoder_dev")


def _abs(path: str | Path) -> Path:
    path = Path(path)
    return path if path.is_absolute() else ROOT / path


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--run-dir", nargs="+", required=True, help="runs/<run_id> of an ENCODER run")
    p.add_argument("--slice", action="append", dest="slices", metavar="NAME=FILE",
                   help=f"reporting slice to score (repeatable; default {DEFAULT_SLICE})")
    p.add_argument("--base-config", default="configs/default.yaml")
    p.add_argument("--data-dir", default="data/processed")
    p.add_argument("--max-len", type=int, help="default: the run's max_len_infer")
    p.add_argument("--batch-size", type=int, help="default: the run's eval_batch_size")
    p.add_argument("--device", default="auto")
    p.add_argument("--rescore-dev", action="store_true", help="re-score the dev into dev_predictions_rescored.csv")
    p.add_argument("--overwrite", action="store_true", help="replace existing slice prediction files")
    return p.parse_args(argv)


def parse_slices(specs: list[str] | None) -> dict[str, str]:
    """['name=path', ...] -> {name: path}; names must be identifiers and not 'dev'/'train'."""
    out: dict[str, str] = {}
    for spec in specs or [DEFAULT_SLICE]:
        name, sep, path = spec.partition("=")
        name, path = name.strip(), path.strip()
        if not sep or not name.isidentifier() or not path or name in ("dev", "train") or name in out:
            raise ValueError(f"bad --slice {spec!r}; expected NAME=FILE with a new identifier NAME")
        out[name] = path
    return out


class Scorer:
    """One loaded checkpoint; probabilities come back in the project config's label order."""

    def __init__(self, run_dir: Path, base: Config, device: torch.device, max_len: int, batch_size: int):
        self.model, self.tokenizer, model_labs = load_run(run_dir, device)
        if sorted(model_labs) != sorted(base.labels):
            raise ValueError(f"{run_dir}: checkpoint labels {model_labs} differ from config labels {list(base.labels)}")
        self.order = [model_labs.index(lab) for lab in base.labels]
        self.labels, self.device, self.max_len, self.batch_size = list(base.labels), device, max_len, batch_size

    def table(self, df: pd.DataFrame) -> tuple[pd.DataFrame, int]:
        texts = df["text"].astype(str).tolist()
        probs = predict_proba(self.model, self.tokenizer, texts, max_len=self.max_len,
                              batch_size=self.batch_size, device=self.device)[:, self.order]
        return prediction_table(df, probs, self.labels), count_truncated(self.tokenizer, texts, self.max_len)

    def provenance(self, df: pd.DataFrame, table: pd.DataFrame, files: dict[str, str], truncated: int) -> dict:
        langs = {str(k): int(v) for k, v in df["lang"].value_counts().sort_index().items()}
        return {"files": files, "n_rows": len(df), "langs": langs,
                "fingerprint": frame_fingerprint(df), "max_len_infer": self.max_len, "batch_size": self.batch_size,
                "truncated": truncated, "device": str(self.device),
                "timestamp": datetime.now(timezone.utc).isoformat(timespec="seconds"),
                "versions": {"torch": torch.__version__, "transformers": transformers.__version__},
                "metrics_uncalibrated": evaluate(df["label"].tolist(), table["pred"].tolist(), self.labels,
                                                 langs=df["lang"].tolist())}


def _has_probs(path: Path, labels: list[str]) -> bool:
    try:
        read_predictions(path, labels)
        return True
    except (FileNotFoundError, ValueError):
        return False


def compare_with_stored(stored: pd.DataFrame, fresh: pd.DataFrame, labels: list[str]) -> dict:
    """max |p - p_stored| and argmax agreement, joined by id (ValueError if the ids differ)."""
    if set(stored["id"]) != set(fresh["id"]):
        raise ValueError("re-scored dev ids differ from the stored dev_predictions.csv")
    cols = [f"p_{lab}" for lab in labels]
    a = stored.set_index("id").loc[fresh["id"], cols].to_numpy(dtype=float)
    b = fresh[cols].to_numpy(dtype=float)
    return {"max_abs_prob_diff": float(np.abs(a - b).max()),
            "argmax_agreement": float((a.argmax(axis=1) == b.argmax(axis=1)).mean())}


def load_slice(path_str: str, base: Config) -> tuple[pd.DataFrame, dict[str, str]]:
    assert_eval_slice(path_str)
    path = _abs(path_str)
    df = load_labelled_split(path, base, lang="")
    if (df["lang"].astype(str).str.strip() == "").any():
        raise ValueError(f"{path}: a slice file needs its own lang column")
    return df, {path.name: file_sha256(path)}


def score_run(run_dir: Path, args: argparse.Namespace, base: Config, slices: dict[str, str]) -> dict:
    """Score one run dir; returns its scoring.json body (also written)."""
    cfg_path = run_dir / "train_config.yaml"
    if not cfg_path.exists():
        raise FileNotFoundError(f"{run_dir}: no train_config.yaml (not an encoder run? LLM runs score their own slices)")
    run_cfg = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))
    max_len = args.max_len or int(run_cfg["max_len_infer"])
    batch_size = args.batch_size or int(run_cfg["eval_batch_size"])
    scorer = Scorer(run_dir, base, resolve_device(args.device), max_len, batch_size)
    scoring_path = run_dir / "scoring.json"
    scoring = json.loads(scoring_path.read_text(encoding="utf-8")) if scoring_path.exists() else {}

    dev_path = run_dir / "dev_predictions.csv"
    need_dev = not _has_probs(dev_path, scorer.labels)
    if need_dev or args.rescore_dev:
        dev, files = load_split_frames(_abs(args.data_dir), "dev", TRAIN_LANGS, base, required=True)
        table, truncated = scorer.table(dev)
        entry = scorer.provenance(dev, table, files, truncated)
        if need_dev:
            if dev_path.exists():  # keep the original (no probabilities) and compare its decisions
                backup = run_dir / "dev_predictions.noprobs.csv"
                dev_path.replace(backup)
                old = pd.read_csv(backup, dtype=str, keep_default_na=False)
                if {"id", "pred"} <= set(old.columns) and set(old["id"]) == set(table["id"]):
                    fresh = table.set_index("id").loc[old["id"], "pred"].to_numpy()
                    entry["vs_stored_pred"] = {"argmax_agreement": float((old["pred"].to_numpy() == fresh).mean()),
                                               "backup": backup.name}
                    log.warning("%s: original dev file kept as %s; argmax agreement with it %.4f",
                                run_dir.name, backup.name, entry["vs_stored_pred"]["argmax_agreement"])
            table.to_csv(dev_path, index=False, encoding="utf-8")
            log.info("%s: dev_predictions.csv written (%d rows)", run_dir.name, len(table))
        else:
            out = run_dir / "dev_predictions_rescored.csv"
            table.to_csv(out, index=False, encoding="utf-8")
            entry["vs_stored"] = compare_with_stored(read_predictions(dev_path, scorer.labels), table, scorer.labels)
            log.info("%s: re-scored dev vs stored %s", run_dir.name, entry["vs_stored"])
        scoring["dev"] = entry
    else:
        log.info("%s: dev_predictions.csv already has class probabilities; kept", run_dir.name)

    for name, path_str in slices.items():
        out = run_dir / f"dev_{name}_predictions.csv"
        if out.exists() and not args.overwrite:
            log.info("%s: %s exists; kept (pass --overwrite to replace)", run_dir.name, out.name)
            continue
        df, files = load_slice(path_str, base)
        table, truncated = scorer.table(df)
        table.to_csv(out, index=False, encoding="utf-8")
        scoring[name] = scorer.provenance(df, table, files, truncated)
        m = scoring[name]["metrics_uncalibrated"]
        log.info("%s: %s scored (n=%d, truncated %d at %d tokens): Macro-F1 %.4f (uncalibrated, reporting only)",
                 run_dir.name, name, len(df), truncated, max_len, m["macro_f1"])
    scoring_path.write_text(json.dumps(scoring, indent=2), encoding="utf-8")
    del scorer
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return scoring


def main(argv: list[str] | None = None) -> int:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    args = parse_args(argv)
    base = load_config(_abs(args.base_config))
    slices = parse_slices(args.slices)
    for raw in args.run_dir:
        score_run(_abs(raw), args, base, slices)
    return 0


if __name__ == "__main__":
    sys.exit(main())
