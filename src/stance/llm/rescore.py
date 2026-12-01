"""Compare a re-score of a saved LLM run with the run's own saved predictions; build its log record.

scripts/rescore_llm_dev.py scores a run's dev slices again (e.g. a Colab-trained Qwen3-8B on the
local RTX 4050 with the memory overrides of stance.llm.overrides) and uses this module to compare
the new per-row predictions with the run's saved dev[_<slice>]_predictions.csv:

  label agreement (share of rows whose argmax label is unchanged) and the disagreeing ids,
  Macro-F1 of both prediction sets against the same gold labels, overall and per language,
  per-class recall and F1, mean and max |delta p| per class (p = probabilities renormalised over
  the labels, comparable across label heads), truncation-flag mismatches, and the label_mass means
  (label_mass is 1 by construction with a label_rows head, so it is only comparable between two
  full-head scorings).

The kind='rescore' record (rescore_record) is a reproduction check, never a training result: it
has no 'dev' block (stance.report.usable_runs and so results.md and final_test.py skip it), no
'run_dir' (final_test.py selection requires one), no 'config_id' and no top-level 'seed'
(stance.report.latest_per_seed cannot group it with its parent), and its run_id differs from every
run directory name (calibrate_runs.py looks parents up by directory name).
"""

from __future__ import annotations

import uuid
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd
import yaml

from stance.metrics import evaluate

RESCORE_KIND = "rescore"
REQUIRED_COLUMNS = ("id", "lang", "label", "pred")
SETTINGS_KEYS = ("min_label_agreement", "max_abs_macro_f1_delta", "dir_prefix", "runs_log", "smoke_runs_log")


@dataclass(frozen=True)
class RescoreSettings:
    """configs/rescore.yaml: reproduction criteria and where outputs and records go."""

    min_label_agreement: float
    max_abs_macro_f1_delta: float
    dir_prefix: str
    runs_log: str
    smoke_runs_log: str


def load_rescore_settings(path: Path) -> RescoreSettings:
    """Read configs/rescore.yaml; KeyError names missing or unknown keys, ValueError bad values."""
    raw = yaml.safe_load(Path(path).read_text(encoding="utf-8")) or {}
    if not isinstance(raw, dict):
        raise ValueError(f"{path}: expected a mapping")
    missing, unknown = sorted(set(SETTINGS_KEYS) - set(raw)), sorted(set(raw) - set(SETTINGS_KEYS))
    if missing or unknown:
        raise KeyError(f"{path}: missing keys {missing}, unknown keys {unknown}")
    settings = RescoreSettings(
        min_label_agreement=float(raw["min_label_agreement"]),
        max_abs_macro_f1_delta=float(raw["max_abs_macro_f1_delta"]),
        dir_prefix=str(raw["dir_prefix"]), runs_log=str(raw["runs_log"]), smoke_runs_log=str(raw["smoke_runs_log"]),
    )
    if not 0.0 < settings.min_label_agreement <= 1.0 or settings.max_abs_macro_f1_delta < 0.0:
        raise ValueError(f"{path}: need 0 < min_label_agreement <= 1 and max_abs_macro_f1_delta >= 0")
    return settings


def predictions_file(slice_name: str, selection_slice: str) -> str:
    """dev_predictions.csv for the selection slice, dev_<slice>_predictions.csv otherwise (as runs write them)."""
    return "dev_predictions.csv" if slice_name == selection_slice else f"dev_{slice_name}_predictions.csv"


def _as_bool(series: pd.Series, name: str) -> pd.Series:
    mapped = series.astype(str).str.strip().str.lower().map({"true": True, "false": False})
    if mapped.isna().any():
        raise ValueError(f"{name}: column 'truncated' holds values other than True/False")
    return mapped.astype(bool)


def read_scored(path: Path, labels: Sequence[str]) -> pd.DataFrame:
    """A run's per-row predictions (id, lang, label, pred, p_<label>..., optional label_mass, truncated).

    ValueError names missing columns, duplicate ids, or a pred outside `labels`.
    """
    path = Path(path)
    df = pd.read_csv(path, encoding="utf-8", dtype={c: str for c in REQUIRED_COLUMNS}, keep_default_na=False)
    check_scored(df, labels, path.name)
    if "truncated" in df.columns:
        df["truncated"] = _as_bool(df["truncated"], path.name)
    return df.reset_index(drop=True)


def check_scored(df: pd.DataFrame, labels: Sequence[str], name: str) -> None:
    """ValueError unless `df` has the prediction columns, unique ids and preds within `labels`."""
    cols = [*REQUIRED_COLUMNS, *(f"p_{lab}" for lab in labels)]
    missing = [c for c in cols if c not in df.columns]
    if missing:
        raise ValueError(f"{name}: missing columns {missing}")
    if df["id"].duplicated().any():
        raise ValueError(f"{name}: duplicate ids, e.g. {df.loc[df['id'].duplicated(), 'id'].iat[0]!r}")
    bad = sorted(set(df["pred"]) - set(labels))
    if bad:
        raise ValueError(f"{name}: predictions {bad} outside the labels {list(labels)}")


def _pair(saved: float, new: float) -> dict[str, float]:
    return {"saved": float(saved), "new": float(new), "delta": float(new) - float(saved)}


def _align(saved: pd.DataFrame, new: pd.DataFrame, subset: bool) -> pd.DataFrame:
    """new rows (in new's order) joined to the saved rows by id; gold label and lang must agree."""
    extra = sorted(set(new["id"]) - set(saved["id"]))
    missing = sorted(set(saved["id"]) - set(new["id"]))
    if extra or (missing and not subset):
        raise ValueError(f"re-scored ids differ from the saved predictions: {len(extra)} new-only "
                         f"{extra[:3]}, {len(missing)} saved-only {missing[:3]}")
    merged = new.merge(saved, on="id", how="left", suffixes=("_new", "_saved"), validate="one_to_one")
    for col in ("label", "lang"):
        differ = merged[f"{col}_new"] != merged[f"{col}_saved"]
        if differ.any():
            raise ValueError(f"{int(differ.sum())} rows have a different gold {col} in the saved predictions, "
                             f"e.g. id {merged.loc[differ, 'id'].iat[0]!r}")
    return merged


def compare_predictions(saved: pd.DataFrame, new: pd.DataFrame, labels: Sequence[str], *,
                        subset: bool = False) -> dict:
    """How far a re-score (`new`) is from the run's saved predictions (`saved`) on the same rows.

    Both frames need id, lang, label (gold), pred and p_<label> columns. `new` must cover exactly the
    saved ids, or with subset=True any subset of them (a --limit re-score; then the saved scores are
    restricted to those rows). Macro-F1 is stance.metrics.evaluate on the same gold labels for both.
    """
    labels = list(labels)
    check_scored(saved, labels, "saved predictions")
    check_scored(new, labels, "re-scored predictions")
    m = _align(saved, new, subset)
    gold, langs = m["label_new"].tolist(), m["lang_new"].tolist()
    agree = m["pred_new"] == m["pred_saved"]
    ev_saved = evaluate(gold, m["pred_saved"].tolist(), labels, langs=langs)
    ev_new = evaluate(gold, m["pred_new"].tolist(), labels, langs=langs)
    per_language = {}
    for lang in sorted(set(langs)):
        rows = m["lang_new"] == lang
        per_language[lang] = {
            "n_rows": int(rows.sum()), "label_agreement": float(agree[rows].mean()),
            "macro_f1": _pair(ev_saved["per_language"][lang]["macro_f1"], ev_new["per_language"][lang]["macro_f1"]),
        }
    per_class = {lab: {"recall": _pair(ev_saved["per_class"][lab]["recall"], ev_new["per_class"][lab]["recall"]),
                       "f1": _pair(ev_saved["per_class"][lab]["f1"], ev_new["per_class"][lab]["f1"])}
                 for lab in labels}
    prob = {}
    for lab in labels:
        diff = (m[f"p_{lab}_new"].astype(float) - m[f"p_{lab}_saved"].astype(float)).abs()
        prob[lab] = {"mean_abs_delta": float(diff.mean()), "max_abs_delta": float(diff.max())}
    out = {
        "n_rows": len(m), "n_saved_rows": len(saved), "subset": len(m) < len(saved),
        "label_agreement": float(agree.mean()), "n_disagree": int((~agree).sum()),
        "macro_f1": _pair(ev_saved["macro_f1"], ev_new["macro_f1"]),
        "accuracy": _pair(ev_saved["accuracy"], ev_new["accuracy"]),
        "per_language": per_language, "per_class": per_class, "prob_abs_delta": prob,
        "disagreements": [{"id": r.id, "lang": r.lang_new, "label": r.label_new, "saved": r.pred_saved,
                           "new": r.pred_new} for r in m.loc[~agree].itertuples(index=False)],
    }
    if "truncated_new" in m.columns and "truncated_saved" in m.columns:
        out["truncated_mismatch"] = int((m["truncated_new"].astype(bool) != m["truncated_saved"].astype(bool)).sum())
    if "label_mass_new" in m.columns and "label_mass_saved" in m.columns:
        out["label_mass_mean"] = _pair(m["label_mass_saved"].astype(float).mean(), m["label_mass_new"].astype(float).mean())
    return out


def within_tolerance(comparison: Mapping, settings: RescoreSettings) -> dict:
    """The reproduction verdict for one compared slice under configs/rescore.yaml's criteria."""
    agreement_ok = comparison["label_agreement"] >= settings.min_label_agreement
    f1_ok = abs(comparison["macro_f1"]["delta"]) <= settings.max_abs_macro_f1_delta
    return {"criteria": {"min_label_agreement": settings.min_label_agreement,
                         "max_abs_macro_f1_delta": settings.max_abs_macro_f1_delta},
            "label_agreement_ok": bool(agreement_ok), "macro_f1_delta_ok": bool(f1_ok),
            "reproduced": bool(agreement_ok and f1_ok)}


def rescore_run_id(parent_run_id: str, tag: str, now: datetime) -> str:
    """<parent run_id>__rescore-<tag>_<UTC timestamp>_<6 hex>: never equal to a run directory name."""
    return f"{parent_run_id}__rescore-{tag}_{now:%Y%m%d-%H%M%S}_{uuid.uuid4().hex[:6]}"


def rescore_record(parent: Mapping, *, tag: str, limit: int | None, overrides: Mapping, inference: Mapping,
                   slices: Mapping, verdict: Mapping | None, environment: Mapping, rescore_dir: Path,
                   notes: str = "") -> dict:
    """The kind='rescore' runs.jsonl record (see the module docstring for what it deliberately lacks).

    `parent` is the run's run.json; `overrides` = stance.llm.overrides.override_changes; `inference`
    = the settings actually used; `slices` = {slice: report with 'comparison' or 'oom'}; `verdict` =
    within_tolerance of the selection slice (None if it could not be compared); `environment` =
    device, gpu, package versions, prompt_sha, resolved_revision.
    """
    now = datetime.now(timezone.utc)
    logged = parent.get("config") or {}
    return {
        "run_id": rescore_run_id(str(parent["run_id"]), tag, now),
        "timestamp": now.isoformat(timespec="seconds"),
        "kind": RESCORE_KIND,
        "model": parent.get("model"),
        "name": f"rescore of {parent.get('name')} [{tag}]",
        "parent_run_id": parent["run_id"], "parent_config_id": parent.get("config_id"),
        "parent_kind": parent.get("kind"), "parent_seed": parent.get("seed"),
        "parent_device": parent.get("device"), "parent_platform": logged.get("platform"),
        "parent_versions": parent.get("versions"),
        "tag": tag, "limit": limit, "overrides": dict(overrides), "inference": dict(inference),
        **dict(environment),
        "slices": dict(slices), "reproduction": None if verdict is None else dict(verdict),
        "rescore_dir": str(rescore_dir), "notes": notes,
    }
