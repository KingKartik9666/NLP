"""Append-only experiment log (ml_pipeline/runs.jsonl): one JSON object per (config, seed) run.

Record schema (shared by baselines and encoders; readers must tolerate extra fields):
  run_id     unique per run: uuid4 hex (baselines) or the run directory name (encoders, so
             runs/<run_id>/ and predictions/<run_id>_test.csv trace back to the record)
  timestamp  UTC ISO-8601
  model      'majority' / 'tfidf' for baselines; the hub model's short name for encoders
             (e.g. 'muril-base-cased')
  name       human-readable variant name, e.g. 'tfidf | train=en | dev=en'
  seed       int, also inside config
  config_id  sha1 (12 hex) of `config` without 'seed': the key runs are aggregated by
  config     everything that defines the run (params, data files + sha256, seed)
  train      {'files': {name: sha256}, 'n_rows': int, 'langs': {lang: n}}
  dev        same as train plus 'metrics' = stance.metrics.evaluate(..., langs=...) output
  notes      free text
Encoder records (stance.train) add kind='encoder', run_dir, device, best_epoch, epochs_run,
history, class_weights, frozen_params, peak_gpu_mib, wall_time_s, versions, and
train/dev fingerprints + train label_counts; newer ones add dev_slices ({slice: provenance +
metrics}, reporting-only slices scored once with the best checkpoint).
Calibrated records (scripts/calibrate_runs.py) have kind='calibrated', parent_run_id,
parent_run_dir, method, fitted_params (full-dev fit), crossfit (folds + per-fold params),
uncalibrated, calibration_scores, dev_slices and calib_dir; dev.metrics are K-fold CROSS-FITTED.
They carry no run_dir (no checkpoint of their own), and config_id groups the seeds of one
parent config + method.
Rescore records (scripts/rescore_llm_dev.py, stance.llm.rescore) have kind='rescore', parent_run_id,
parent_config_id, overrides, inference, slices ({slice: timing + comparison with the parent's saved
predictions}) and reproduction. They are checks, not results: no 'dev' block, no run_dir, no
config_id and no top-level seed, so readers that need dev.metrics or run_dir skip them.
Holdout records (scripts/final_test_llm.py) have kind='final_test', parent_run_id, parent_config_id,
split='holdout', guard_touch, files, metrics (all / hi+bn / en), bootstrap, comparison, overrides,
inference, environment, timing and predictions. Like rescore records they carry no 'dev' block, no
run_dir, no config_id and no top-level seed; configs/results.yaml excludes the kind.
"""

from __future__ import annotations

import hashlib
import json
import logging
import uuid
from collections.abc import Mapping
from datetime import datetime, timezone
from pathlib import Path

log = logging.getLogger(__name__)


def config_id(config: Mapping) -> str:
    """Stable id of a config ignoring its seed (key order does not matter)."""
    body = {k: v for k, v in config.items() if k != "seed"}
    blob = json.dumps(body, sort_keys=True, ensure_ascii=True, default=str)
    return hashlib.sha1(blob.encode("ascii")).hexdigest()[:12]


def make_record(
    *,
    model: str,
    name: str,
    config: Mapping,
    train: Mapping,
    dev: Mapping,
    metrics: Mapping,
    notes: str = "",
) -> dict:
    if "seed" not in config:
        raise ValueError("config must contain 'seed'")
    return {
        "run_id": uuid.uuid4().hex,
        "timestamp": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "model": model,
        "name": name,
        "seed": int(config["seed"]),
        "config_id": config_id(config),
        "config": dict(config),
        "train": dict(train),
        "dev": {**dict(dev), "metrics": dict(metrics)},
        "notes": notes,
    }


def append_run(path: Path, record: Mapping) -> None:
    """Append one record as a single line (creates the file and parent dirs if needed)."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    line = json.dumps(record, ensure_ascii=True, sort_keys=False)
    with path.open("a", encoding="utf-8") as fh:
        fh.write(line + "\n")


def read_runs(path: Path) -> list[dict]:
    """All records in file order; [] if the file is absent. Malformed lines are skipped with a warning."""
    path = Path(path)
    if not path.exists():
        return []
    runs: list[dict] = []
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
        runs.append(rec)
    return runs
