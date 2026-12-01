"""Calibrate saved runs (encoder or LLM) from their dev class probabilities; log one record per method.

    python -X utf8 scripts/calibrate_runs.py --run-dir runs/<run_id> [runs/<run_id> ...]
    python -X utf8 scripts/calibrate_runs.py --run-dir runs/<run_id> --dry-run   # print only, write nothing

For each run dir and each method in configs/calibration.yaml:
  1. read <run>/dev_predictions.csv (p_<label> columns) and check ids, labels and langs against the
     gold dev files (dev.csv + dev_<lang>.csv for the langs present) and, when the parent record
     has one, its dev fingerprint (stale or partial predictions are refused);
  2. HONEST estimate: K-fold cross-fitted calibration on that dev (stance.calibrate.crossfit;
     stratified label x lang, grouped by base id, fixed seed) -> record dev.metrics;
  3. fit once on the full dev and apply that map to every reporting slice whose
     <run>/dev_<slice>_predictions.csv exists (e.g. dhoroni_bn); slices are never fitted on;
  4. write <out_dir>/<calib_run_id>/{calibrator.json, dev_crossfit_predictions.csv,
     dev_<slice>_predictions.csv, run.json} and append a kind='calibrated' record to runs.jsonl
     (config_id groups the seeds of one parent config + method; no run_dir key, so
     scripts/final_test.py can never pick a calibrated record as a checkpoint).
Encoder runs need scripts/score_encoder_dev.py first for the Dhoroni slice (their dev
probabilities are already in dev_predictions.csv). Holdout and test files are never read.
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
import uuid
from dataclasses import replace
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import sklearn

from stance.calibrate import (
    METHODS,
    CalibrationSettings,
    calibration_scores,
    crossfit,
    fit,
    load_settings,
    read_predictions,
)
from stance.config import TRAIN_LANGS, Config, load_config
from stance.metrics import evaluate
from stance.runlog import append_run, make_record, read_runs
from stance.split_files import (
    assert_eval_slice,
    file_sha256,
    frame_fingerprint,
    load_labelled_split,
    load_split_frames,
)

ROOT = Path(__file__).resolve().parents[1]
DEV_PREDICTIONS = "dev_predictions.csv"
NOTE = ("Cross-fitted dev metrics make only the calibration step honest: the parent run was itself "
        "selected on this dev (early stopping / best seed), so every dev number stays optimistic. "
        "Slices use the full-dev fit and were never fitted on.")
log = logging.getLogger("calibrate_runs")


def _abs(path: str | Path) -> Path:
    path = Path(path)
    return path if path.is_absolute() else ROOT / path


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--run-dir", nargs="+", required=True, help="runs/<run_id> (encoder or LLM)")
    p.add_argument("--config", default="configs/calibration.yaml")
    p.add_argument("--base-config", default="configs/default.yaml")
    p.add_argument("--data-dir", default="data/processed")
    p.add_argument("--runs-log", default="ml_pipeline/runs.jsonl")
    p.add_argument("--out-dir", help="override the config's out_dir")
    p.add_argument("--methods", nargs="+", help="override the config's methods")
    p.add_argument("--dry-run", action="store_true", help="compute and print; write no file and no record")
    return p.parse_args(argv)


# ------------------------------------------------------------------------------- inputs

def load_parent(run_dir: Path, runs_log: Path) -> dict:
    """The parent run's record: <run>/run.json, else the runs.jsonl record with run_id = dir name."""
    path = run_dir / "run.json"
    if path.exists():
        rec = json.loads(path.read_text(encoding="utf-8"))
    else:
        matches = [r for r in read_runs(runs_log) if r.get("run_id") == run_dir.name]
        if not matches:
            raise FileNotFoundError(f"{run_dir}: no run.json and no record with run_id {run_dir.name!r} in {runs_log}")
        rec = matches[-1]
    if rec.get("kind") == "calibrated":
        raise ValueError(f"{run_dir} is a calibrated output; calibrate its parent run instead")
    if "seed" not in rec or "config_id" not in rec:
        raise ValueError(f"{run_dir}: parent record lacks seed/config_id")
    return rec


def align(pred: pd.DataFrame, gold: pd.DataFrame, name: str) -> pd.DataFrame:
    """Gold rows (id, text, label, lang, in gold order) + the prediction probabilities; ValueError on any mismatch."""
    missing, extra = set(gold["id"]) - set(pred["id"]), set(pred["id"]) - set(gold["id"])
    if missing or extra:
        raise ValueError(f"{name}: prediction ids differ from the gold file ({len(missing)} missing, "
                         f"{len(extra)} extra, e.g. {sorted(missing | extra)[:3]}); re-score the run")
    merged = gold[["id", "text", "label", "lang"]].merge(pred, on="id", how="left", suffixes=("", "_pred"),
                                                         validate="one_to_one")
    for col in ("label", "lang"):
        bad = merged[col] != merged[f"{col}_pred"]
        if bad.any():
            raise ValueError(f"{name}: {int(bad.sum())} rows disagree with the gold {col}, "
                             f"e.g. id {merged.loc[bad, 'id'].iat[0]!r}")
    return merged.drop(columns=["label_pred", "lang_pred"])


def load_dev(run_dir: Path, data_dir: Path, base: Config, parent: dict) -> tuple[pd.DataFrame, dict]:
    """(aligned dev frame, provenance) for the langs present in <run>/dev_predictions.csv."""
    pred_path = run_dir / DEV_PREDICTIONS
    if not pred_path.exists():
        raise FileNotFoundError(f"{pred_path} missing; run scripts/score_encoder_dev.py on this run first")
    pred = read_predictions(pred_path, base.labels)
    langs = [g for g in TRAIN_LANGS if g in set(pred["lang"])]
    gold, files = load_split_frames(data_dir, "dev", langs, base, required=True)
    gold = gold[gold["lang"].isin(langs)].reset_index(drop=True)
    dev = align(pred, gold, f"{run_dir.name}/{DEV_PREDICTIONS}")
    fingerprint = frame_fingerprint(dev)
    expected = (parent.get("dev") or {}).get("fingerprint")
    if expected and expected != fingerprint:
        raise ValueError(f"{run_dir.name}: dev data differ from what the run was scored on (fingerprint)")
    return dev, {"files": files, "n_rows": len(dev), "langs": _sizes(dev), "fingerprint": fingerprint,
                 "predictions_sha256": file_sha256(pred_path)}


def load_slices(run_dir: Path, settings: CalibrationSettings, base: Config, parent: dict
                ) -> dict[str, tuple[pd.DataFrame, dict]]:
    """{slice: (aligned frame, provenance)} for every configured slice the run has predictions for."""
    scoring_path = run_dir / "scoring.json"
    scoring = json.loads(scoring_path.read_text(encoding="utf-8")) if scoring_path.exists() else {}
    out = {}
    for name, gold_file in settings.slices.items():
        pred_path = run_dir / f"dev_{name}_predictions.csv"
        if not pred_path.exists():
            log.warning("%s: no %s; slice %s not reported (encoder runs: scripts/score_encoder_dev.py)",
                        run_dir.name, pred_path.name, name)
            continue
        assert_eval_slice(gold_file)
        gold_path = _abs(gold_file)
        gold = load_labelled_split(gold_path, base, lang="")
        frame = align(read_predictions(pred_path, base.labels), gold, f"{run_dir.name}/{pred_path.name}")
        fingerprint = frame_fingerprint(frame)
        expected = ((parent.get("dev_slices") or {}).get(name) or scoring.get(name) or {}).get("fingerprint")
        if expected and expected != fingerprint:
            raise ValueError(f"{run_dir.name}: slice {name} data differ from what the run was scored on")
        out[name] = (frame, {"files": {gold_path.name: file_sha256(gold_path)}, "n_rows": len(frame),
                             "langs": _sizes(frame), "fingerprint": fingerprint,
                             "predictions_sha256": file_sha256(pred_path)})
    return out


def _sizes(df: pd.DataFrame) -> dict[str, int]:
    return {str(k): int(v) for k, v in df["lang"].value_counts().sort_index().items()}


# ------------------------------------------------------------------------------- one run x method

def _arrays(frame: pd.DataFrame, labels: tuple[str, ...]) -> tuple[np.ndarray, np.ndarray]:
    probs = frame[[f"p_{lab}" for lab in labels]].to_numpy(dtype=np.float64)
    y = np.array([labels.index(lab) for lab in frame["label"]], dtype=int)
    return probs, y


def _scored(frame: pd.DataFrame, pred_idx: np.ndarray, labels: tuple[str, ...]) -> dict:
    return evaluate(frame["label"].tolist(), [labels[i] for i in pred_idx], labels, langs=frame["lang"].tolist())


def _table(frame: pd.DataFrame, probs: np.ndarray, pred_idx: np.ndarray, labels: tuple[str, ...],
           fold: np.ndarray | None = None) -> pd.DataFrame:
    table = frame[["id", "lang", "label"]].reset_index(drop=True).copy()
    if fold is not None:
        table["fold"] = fold
    table["pred"] = [labels[i] for i in pred_idx]
    table[[f"p_{lab}" for lab in labels]] = probs
    return table


def calibrate_one(parent: dict, run_dir: Path, method: str, dev: pd.DataFrame, dev_info: dict,
                  slices: dict[str, tuple[pd.DataFrame, dict]], settings: CalibrationSettings,
                  labels: tuple[str, ...]) -> tuple[dict, dict[str, pd.DataFrame], dict]:
    """(runs.jsonl record, {file name: table}, calibrator.json body) for one parent run and method."""
    floor, bins = settings.prob_floor, settings.ece_bins
    probs, y = _arrays(dev, labels)
    cf = crossfit(method, probs, y, dev["lang"].tolist(), dev["id"].tolist(), labels, settings)
    full = fit(method, probs, y, labels, settings)
    dev_metrics = _scored(dev, cf.pred_idx, labels)
    tables = {"dev_crossfit_predictions.csv": _table(dev, cf.probs, cf.pred_idx, labels, cf.fold)}
    slice_out = {}
    for name, (frame, info) in slices.items():
        s_probs, s_y = _arrays(frame, labels)
        cal_probs, cal_pred = full.transform(s_probs), full.predict_idx(s_probs)
        slice_out[name] = {
            **info, "fit": "full dev (applied only; never fitted on this slice)",
            "metrics": _scored(frame, cal_pred, labels),
            "uncalibrated_metrics": _scored(frame, s_probs.argmax(axis=1), labels),
            "calibration_scores": {"uncalibrated": calibration_scores(s_probs, s_y, floor=floor, n_bins=bins),
                                   "calibrated": calibration_scores(cal_probs, s_y, floor=floor, n_bins=bins)},
        }
        tables[f"dev_{name}_predictions.csv"] = _table(frame, cal_probs, cal_pred, labels)

    parent_id = str(parent.get("run_id") or run_dir.name)
    calib_id = f"{parent_id}__cal-{method.replace('+', '-')}_{datetime.now():%Y%m%d-%H%M%S}_{uuid.uuid4().hex[:6]}"
    config = {"parent_config_id": parent["config_id"], "parent_kind": parent.get("kind", "unknown"),
              "method": method, **settings.fit_params(), "dev_fingerprint": dev_info["fingerprint"],
              "seed": int(parent["seed"])}
    record = make_record(
        model=str(parent.get("model", "?")), name=f"{parent.get('name', parent_id)} | cal={method}",
        config=config, train={"files": {}, "n_rows": 0, "langs": {}}, dev=dev_info, metrics=dev_metrics,
        notes=NOTE,
    )
    fold_sizes = [int((cf.fold == f).sum()) for f in range(settings.n_folds)]
    record.update({
        "run_id": calib_id,
        "kind": "calibrated",
        "parent_run_id": parent_id,
        "parent_run_dir": str(run_dir),
        "method": method,
        "fitted_params": full.to_dict(),  # fitted on the full dev; what a deployment would apply
        "crossfit": {"n_folds": settings.n_folds, "seed": settings.seed, "strata": "label x lang",
                     "grouped_by_base_id": settings.group_by_base_id, "fold_sizes": fold_sizes,
                     "fold_params": [c.to_dict() for c in cf.calibrators]},
        "uncalibrated": {"dev": _scored(dev, probs.argmax(axis=1), labels)},
        "calibration_scores": {"dev": {
            "uncalibrated": calibration_scores(probs, y, floor=floor, n_bins=bins),
            "crossfit": calibration_scores(cf.probs, y, floor=floor, n_bins=bins)}},
        "dev_slices": slice_out,
        "versions": {"numpy": np.__version__, "scikit-learn": sklearn.__version__},
    })
    body = {"parent_run_id": parent_id, "calib_run_id": calib_id, "method": method,
            "calibrator": full.to_dict(), "settings": settings.fit_params(),
            "fitted_on": {k: dev_info[k] for k in ("files", "n_rows", "langs", "fingerprint")}}
    return record, tables, body


def _summary(rec: dict) -> str:
    fp, unc = rec["fitted_params"], rec["uncalibrated"]["dev"]
    cal = rec["dev"]["metrics"]
    langs = " ".join(f"{g} {unc['per_language'][g]['macro_f1']:.4f}->{m['macro_f1']:.4f}"
                     for g, m in cal["per_language"].items())
    nll = rec["calibration_scores"]["dev"]
    lines = [f"{rec['parent_run_id']} | {rec['method']} | T={fp['temperature']:.3f} "
             f"bias={ {k: round(v, 2) for k, v in fp['bias'].items()} }",
             f"  dev Macro-F1 {unc['macro_f1']:.4f} -> {cal['macro_f1']:.4f} (cross-fit; {langs}); "
             f"NLL {nll['uncalibrated']['nll']:.3f} -> {nll['crossfit']['nll']:.3f}; "
             f"ECE {nll['uncalibrated']['ece']:.3f} -> {nll['crossfit']['ece']:.3f}"]
    for name, s in rec["dev_slices"].items():
        lines.append(f"  {name} Macro-F1 {s['uncalibrated_metrics']['macro_f1']:.4f} -> {s['metrics']['macro_f1']:.4f} "
                     f"(full-dev fit applied; n={s['n_rows']})")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    args = parse_args(argv)
    base = load_config(_abs(args.base_config))
    labels = tuple(base.labels)
    settings = load_settings(_abs(args.config), labels)
    if args.methods:
        unknown = [m for m in args.methods if m not in METHODS]
        if unknown:
            raise ValueError(f"unknown methods {unknown}; choose from {METHODS}")
        settings = replace(settings, methods=tuple(dict.fromkeys(args.methods)))
    out_root = _abs(args.out_dir or settings.out_dir)
    runs_log = _abs(args.runs_log)
    for raw in args.run_dir:
        run_dir = _abs(raw)
        parent = load_parent(run_dir, runs_log)
        dev, dev_info = load_dev(run_dir, _abs(args.data_dir), base, parent)
        slices = load_slices(run_dir, settings, base, parent)
        for method in settings.methods:
            record, tables, body = calibrate_one(parent, run_dir, method, dev, dev_info, slices, settings, labels)
            print(_summary(record))
            if args.dry_run:
                continue
            out = out_root / record["run_id"]
            out.mkdir(parents=True, exist_ok=False)
            for name, table in tables.items():
                table.to_csv(out / name, index=False, encoding="utf-8")
            (out / "calibrator.json").write_text(json.dumps(body, indent=2), encoding="utf-8")
            record["calib_dir"] = str(out)
            (out / "run.json").write_text(json.dumps(record, indent=2), encoding="utf-8")
            append_run(runs_log, record)
    if args.dry_run:
        print("DRY RUN: nothing written; these numbers are not logged results.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
