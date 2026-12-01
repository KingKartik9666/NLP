"""Pipeline step 13: error analysis of SAVED dev predictions (CPU only; fits and scores nothing).

    python -X utf8 scripts/error_analysis.py                  # JSON, tables, error sample, figures
    python -X utf8 scripts/error_analysis.py --no-figures     # numbers only

Settings (paths, run ids, bins, seeds, colours) live in configs/error_analysis.yaml.
Inputs: runs/<run_id>/dev_predictions.csv and dev_dhoroni_bn_predictions.csv of every listed model;
the gold selection dev (dev.csv + dev_hi.csv + dev_bn.csv; translated ids are '<base id>#<lang>');
the IndicTrans2 back-translations dev_hi_en.csv / dev_bn_en.csv (display and round-trip chrF only);
the Dhoroni proxy slice and, for its rows, titles/metadata from the raw Dhoroni table (read-only).
Every path read passes stance.split_files.assert_eval_slice, so holdout and test files are refused.

Outputs (paths in the config): error_analysis.json (every number), error_analysis_tables.md
(generated tables), error_analysis_sample.csv (stratified error sample of the primary model,
joined with the hand-written categories of error_analysis_annotations.csv when present; those
categories are an analyst's judgement on dev rows, never labels) and figures/13_*.png.
The notebook ml_pipeline/notebooks/13_error_analysis.py imports this module and shows the same figures.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import math
from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from sklearn.metrics import roc_auc_score

from stance.config import Config, load_config
from stance.metrics import evaluate
from stance.split_files import (
    assert_eval_slice,
    load_labelled_split,
    load_split_frames,
    load_translated_split,
)

ROOT = Path(__file__).resolve().parents[1]
log = logging.getLogger("error_analysis")


# ----------------------------------------------------------------------------------- settings

@dataclass(frozen=True)
class DhoroniSettings:
    file: str
    predictions: str
    raw_table: Path
    raw_file_column: str
    raw_id_prefix: str
    raw_columns: tuple[str, ...]
    length_bins_chars: tuple[float, ...]
    title_sample_per_label: int


@dataclass(frozen=True)
class SampleSettings:
    n: int
    min_per_cell: int
    seed: int
    annotations: Path
    categories: tuple[str, ...]


@dataclass(frozen=True)
class OutputSettings:
    json: Path
    tables_md: Path
    sample_csv: Path
    figures_dir: Path
    figure_prefix: str
    dpi: int


@dataclass(frozen=True)
class StyleSettings:
    palette: tuple[str, ...]
    sequential: tuple[str, ...]
    text: str
    text_secondary: str
    grid: str
    surface: str
    dark_cell_threshold: float
    min_segment_label: int
    min_bin_n: int


@dataclass(frozen=True)
class Settings:
    base_config: Path
    data_dir: Path
    dev_split: str
    langs: tuple[str, ...]
    source_column: str
    back_translations: dict[str, str]
    runs_dir: Path
    dev_predictions: str
    runs_log: Path
    quantiles: tuple[float, ...]
    prob_floor: float
    models: dict[str, str]
    primary: str
    seed_group: tuple[str, ...]
    row_compare: tuple[str, str]
    line_models: tuple[str, ...]
    figure_models: tuple[str, ...]  # models drawn in multi-model figures (one palette colour each)
    shift_pairs: tuple[tuple[str, str, str], ...]  # (title, new, ref): recall / confusion shifts of new vs ref
    bootstrap_pairs: tuple[tuple[str, str], ...]
    n_resamples: int
    bootstrap_seed: int
    ci: float
    length_bins_words: tuple[float, ...]
    confidence_bins: tuple[float, ...]
    chrf_order: int
    chrf_beta: float
    chrf_bins: tuple[float, ...]
    text_slices: dict[str, str]
    against_markers: tuple[str, ...]
    omission_ratio: float
    dhoroni: DhoroniSettings
    sample: SampleSettings
    outputs: OutputSettings
    style: StyleSettings


def _abs(value: str | Path, root: Path) -> Path:
    path = Path(value)
    return path if path.is_absolute() else root / path


def _edges(values: Sequence[float], key: str) -> tuple[float, ...]:
    edges = tuple(float(v) for v in values)
    if len(edges) < 2 or any(b <= a for a, b in zip(edges, edges[1:])):
        raise ValueError(f"{key}: need >= 2 strictly increasing edges, got {list(values)}")
    return edges


def load_settings(path: str | Path, root: Path = ROOT) -> Settings:
    """Typed settings from the YAML; relative paths resolve against `root`; names are cross-checked."""
    raw = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    models = {str(k): str(v) for k, v in raw["models"].items()}
    d, smp, out, sty, bs = raw["dhoroni"], raw["sample"], raw["outputs"], raw["style"], raw["bootstrap"]
    s = Settings(
        base_config=_abs(raw["base_config"], root),
        data_dir=_abs(raw["data_dir"], root),
        dev_split=str(raw["dev_split"]),
        langs=tuple(raw["langs"]),
        source_column=str(raw["source_column"]),
        back_translations={str(k): str(v) for k, v in raw["back_translations"].items()},
        runs_dir=_abs(raw["runs_dir"], root),
        dev_predictions=str(raw["dev_predictions"]),
        runs_log=_abs(raw["runs_log"], root),
        quantiles=tuple(float(q) for q in raw["quantiles"]),
        prob_floor=float(raw["prob_floor"]),
        models=models,
        primary=str(raw["primary"]),
        seed_group=tuple(raw["seed_group"]),
        row_compare=(str(raw["row_compare"]["new"]), str(raw["row_compare"]["old"])),
        line_models=tuple(raw["line_models"]),
        figure_models=tuple(str(m) for m in raw.get("figure_models") or models),
        shift_pairs=tuple((str(p["title"]), str(p["new"]), str(p["ref"])) for p in raw.get("shift_pairs") or ()),
        bootstrap_pairs=tuple((str(a), str(b)) for a, b in bs["pairs"]),
        n_resamples=int(bs["n_resamples"]),
        bootstrap_seed=int(bs["seed"]),
        ci=float(bs["ci"]),
        length_bins_words=_edges(raw["length_bins_words"], "length_bins_words"),
        confidence_bins=_edges(raw["confidence_bins"], "confidence_bins"),
        chrf_order=int(raw["chrf"]["max_order"]),
        chrf_beta=float(raw["chrf"]["beta"]),
        chrf_bins=_edges(raw["chrf"]["bins"], "chrf.bins"),
        text_slices={str(k): str(v) for k, v in raw["text_slices"].items()},
        against_markers=tuple(str(m).lower() for m in raw["against_markers"]),
        omission_ratio=float(raw["omission_ratio"]),
        dhoroni=DhoroniSettings(
            file=str(d["file"]), predictions=str(d["predictions"]), raw_table=_abs(d["raw_table"], root),
            raw_file_column=str(d["raw_file_column"]), raw_id_prefix=str(d["raw_id_prefix"]),
            raw_columns=tuple(d["raw_columns"]),
            length_bins_chars=_edges(d["length_bins_chars"], "dhoroni.length_bins_chars"),
            title_sample_per_label=int(d["title_sample_per_label"])),
        sample=SampleSettings(
            n=int(smp["n"]), min_per_cell=int(smp["min_per_cell"]), seed=int(smp["seed"]),
            annotations=_abs(smp["annotations"], root), categories=tuple(smp["categories"])),
        outputs=OutputSettings(
            json=_abs(out["json"], root), tables_md=_abs(out["tables_md"], root),
            sample_csv=_abs(out["sample_csv"], root), figures_dir=_abs(out["figures_dir"], root),
            figure_prefix=str(out["figure_prefix"]), dpi=int(out["dpi"])),
        style=StyleSettings(
            palette=tuple(sty["palette"]), sequential=tuple(sty["sequential"]), text=str(sty["text"]),
            text_secondary=str(sty["text_secondary"]), grid=str(sty["grid"]), surface=str(sty["surface"]),
            dark_cell_threshold=float(sty["dark_cell_threshold"]), min_segment_label=int(sty["min_segment_label"]),
            min_bin_n=int(sty["min_bin_n"])),
    )
    _check_names(s)
    return s


def _check_names(s: Settings) -> None:
    named = [s.primary, *s.seed_group, *s.row_compare, *s.line_models, *s.figure_models,
             *(m for p in s.bootstrap_pairs for m in p), *(m for _, new, ref in s.shift_pairs for m in (new, ref))]
    unknown = sorted(set(named) - set(s.models))
    if unknown:
        raise ValueError(f"names {unknown} are not keys of `models`")
    if s.primary not in s.figure_models:
        raise ValueError(f"figure_models must include the primary model {s.primary!r}")
    missing_lines = sorted(set(s.line_models) - set(s.figure_models))
    if missing_lines:
        raise ValueError(f"line_models {missing_lines} must also be in figure_models (they share its colours)")
    if len(s.style.palette) < len(s.figure_models):
        raise ValueError(f"style.palette has {len(s.style.palette)} colours for {len(s.figure_models)} figure models")
    if any(new == ref for _, new, ref in s.shift_pairs):
        raise ValueError("shift_pairs: `new` and `ref` must be different models")
    if s.sample.n < 1 or s.sample.min_per_cell < 0:
        raise ValueError("sample.n must be >= 1 and sample.min_per_cell >= 0")
    if "en" not in s.langs:
        raise ValueError("langs must include 'en' (the base rows the translations link to)")


# ----------------------------------------------------------------------------------- loading

def base_ids(ids: pd.Series) -> pd.Series:
    """'<base id>#<lang>' -> '<base id>'; English ids carry no suffix and map to themselves."""
    return ids.astype(str).str.split("#", n=1).str[0]


def _read_csv(path: Path) -> pd.DataFrame:
    assert_eval_slice(path)
    return pd.read_csv(path, dtype=str, keep_default_na=False, encoding="utf-8")


def load_gold(s: Settings, cfg: Config) -> pd.DataFrame:
    """id, text, label, lang, base_id, source, en_text, en_words, back_translation (hi/bn rows)."""
    for lang in s.langs:
        assert_eval_slice(s.data_dir / (f"{s.dev_split}.csv" if lang == "en" else f"{s.dev_split}_{lang}.csv"))
    frame, _ = load_split_frames(s.data_dir, s.dev_split, s.langs, cfg, required=True)
    frame["base_id"] = base_ids(frame["id"])
    raw_en = _read_csv(s.data_dir / f"{s.dev_split}.csv")
    source = raw_en.set_index(cfg.columns["id"])[s.source_column]
    en = frame[frame["lang"] == "en"].set_index("id")
    frame["source"] = frame["base_id"].map(source)
    frame["en_text"] = frame["base_id"].map(en["text"])
    if frame["source"].isna().any() or frame["en_text"].isna().any():
        raise ValueError("some translated rows do not link to an English base row")
    frame["en_words"] = frame["en_text"].str.split().str.len()
    frame["back_translation"] = ""
    parent = en.reset_index()[["id", "text", "label", "lang"]]
    for lang, name in s.back_translations.items():
        path = s.data_dir / name
        assert_eval_slice(path)
        bt, note = load_translated_split(path, parent, lang, cfg)
        if bt is None:
            raise FileNotFoundError(note)
        rows = frame["lang"] == lang
        frame.loc[rows, "back_translation"] = frame.loc[rows, "id"].map(bt.set_index("id")["text"])
    return frame.reset_index(drop=True)


def load_dhoroni(s: Settings, cfg: Config) -> pd.DataFrame:
    """Dhoroni slice (id, text, label, lang, base_id, n_chars) joined with raw-table metadata columns."""
    path = s.data_dir / s.dhoroni.file
    assert_eval_slice(path)
    df = load_labelled_split(path, cfg, lang="bn")
    df["base_id"] = df["id"]
    df["n_chars"] = df["text"].str.len()
    raw = _read_csv(s.dhoroni.raw_table)
    stem = raw[s.dhoroni.raw_file_column].str.removeprefix("ID-").str.removesuffix(".txt")
    raw = raw.assign(id=s.dhoroni.raw_id_prefix + stem)[["id", *s.dhoroni.raw_columns]]
    if raw["id"].duplicated().any():
        raise ValueError(f"{s.dhoroni.raw_table}: duplicate file ids")
    out = df.merge(raw, on="id", how="left", validate="one_to_one")
    if out[list(s.dhoroni.raw_columns)].isna().any().any():
        raise ValueError("some Dhoroni slice ids are missing from the raw table")
    return out


def prob_columns(labels: Sequence[str]) -> list[str]:
    return [f"p_{lab}" for lab in labels]


def load_predictions(path: Path, gold: pd.DataFrame, labels: Sequence[str]) -> pd.DataFrame:
    """Gold rows joined with pred, p_<label>, truncated (NA when not logged), correct, max_prob.

    Refuses a file that does not cover exactly the gold ids or whose label/lang disagree with gold.
    """
    raw = _read_csv(path)
    pcols = prob_columns(labels)
    missing = sorted({"id", "lang", "label", "pred", *pcols} - set(raw.columns))
    if missing:
        raise ValueError(f"{path}: missing columns {missing}")
    if raw["id"].duplicated().any():
        raise ValueError(f"{path}: duplicate ids")
    if len(raw) != len(gold) or set(raw["id"]) != set(gold["id"]):
        raise ValueError(f"{path}: ids do not match the gold file exactly ({len(raw)} vs {len(gold)} rows)")
    bad = sorted(set(raw["pred"]) - set(labels))
    if bad:
        raise ValueError(f"{path}: unknown predicted labels {bad}")
    keep = raw[["id", "lang", "label", "pred", *pcols]].rename(columns={"lang": "lang_pred", "label": "label_pred"})
    out = gold.merge(keep, on="id", how="left", validate="one_to_one")
    if (out["label"] != out["label_pred"]).any() or (out["lang"] != out["lang_pred"]).any():
        raise ValueError(f"{path}: label or lang disagree with the gold file")
    out[pcols] = out[pcols].astype(float)
    if "truncated" in raw.columns:
        flags = raw.set_index("id")["truncated"].map({"True": True, "False": False})
        if flags.isna().any():
            raise ValueError(f"{path}: truncated column holds values other than True/False")
        out["truncated"] = out["id"].map(flags).astype("boolean")
    else:
        out["truncated"] = pd.array([pd.NA] * len(out), dtype="boolean")
    out["correct"] = out["label"] == out["pred"]
    out["max_prob"] = out[pcols].max(axis=1)
    return out.drop(columns=["lang_pred", "label_pred"])


def file_sha256(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def logged_dev_macro_f1(runs_log: Path, run_id: str) -> float | None:
    """Dev Macro-F1 of the LAST runs.jsonl record for `run_id` that carries dev metrics, else None."""
    if not runs_log.is_file():
        return None
    value = None
    for line in runs_log.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        rec = json.loads(line)
        metrics = (rec.get("dev") or {}).get("metrics") or {}
        if rec.get("run_id") == run_id and "macro_f1" in metrics:
            value = float(metrics["macro_f1"])
    return value


# ----------------------------------------------------------------------------------- metrics

def codes(values: pd.Series | Sequence[str], labels: Sequence[str]) -> np.ndarray:
    index = {lab: i for i, lab in enumerate(labels)}
    return np.array([index[v] for v in values], dtype=np.int64)


def macro_f1_batch(cm: np.ndarray) -> np.ndarray:
    """Macro-F1 from confusion counts of shape (..., k, k) (rows true); empty classes score 0."""
    tp = np.diagonal(cm, axis1=-2, axis2=-1).astype(float)
    denom = cm.sum(axis=-1) + cm.sum(axis=-2)  # (tp + fn) + (tp + fp) = 2tp + fp + fn
    f1 = np.divide(2 * tp, denom, out=np.zeros_like(tp), where=denom > 0)
    return f1.mean(axis=-1)


def model_metrics(df: pd.DataFrame, labels: Sequence[str]) -> dict:
    """stance.metrics.evaluate plus per-language per-class P/R/F1, per-language confusion, pred counts."""
    out = evaluate(df["label"], df["pred"], labels, df["lang"])
    out["per_language_class"], out["per_language_confusion"] = {}, {}
    for lang, sub in df.groupby("lang", sort=True):
        res = evaluate(sub["label"], sub["pred"], labels)
        out["per_language_class"][lang] = res["per_class"]
        out["per_language_confusion"][lang] = res["confusion"]
    out["pred_counts"] = {lab: int((df["pred"] == lab).sum()) for lab in labels}
    return out


def error_cells(df: pd.DataFrame, labels: Sequence[str], langs: Sequence[str]) -> list[dict]:
    """Off-diagonal (true, pred) cells, largest first: n, share of all errors, n per language."""
    errors = df[~df["correct"]]
    rows = []
    for t in labels:
        for p in labels:
            if t == p:
                continue
            cell = errors[(errors["label"] == t) & (errors["pred"] == p)]
            row = {"true": t, "pred": p, "n": len(cell), "share_of_errors": len(cell) / max(len(errors), 1)}
            row.update({lang: int((cell["lang"] == lang).sum()) for lang in langs})
            if "source" in cell.columns:
                row.update({f"src:{v}": int((cell["source"] == v).sum()) for v in sorted(df["source"].unique())})
            rows.append(row)
    return sorted(rows, key=lambda r: (-r["n"], r["true"], r["pred"]))


def _wide(df: pd.DataFrame, column: str, langs: Sequence[str]) -> pd.DataFrame:
    return df.pivot(index="base_id", columns="lang", values=column)[list(langs)]


def cross_lingual(df: pd.DataFrame, labels: Sequence[str], langs: Sequence[str], ref: str = "en") -> dict:
    """Agreement of the en/hi/bn predictions of one base id, and errors gained or lost by translation."""
    pred, ok = _wide(df, "pred", langs), _wide(df, "correct", langs).astype(bool)
    gold = df[df["lang"] == ref].set_index("base_id")["label"].reindex(pred.index)
    agree = pred.nunique(axis=1).eq(1)
    others = [lang for lang in langs if lang != ref]
    out = {
        "n_base": int(len(pred)),
        "all_agree": float(agree.mean()),
        "all_correct": float(ok.all(axis=1).mean()),
        "all_wrong": float((~ok).all(axis=1).mean()),
        "agree_and_wrong": float((agree & ~ok[ref]).mean()),
        "ref_right_all_others_wrong_ids": sorted(pred.index[ok[ref] & (~ok[others]).all(axis=1)]),
        "pairs": {},
    }
    for lang in others:
        lost, gained = ok[ref] & ~ok[lang], ~ok[ref] & ok[lang]
        out["pairs"][lang] = {
            "agreement_with_ref": float((pred[ref] == pred[lang]).mean()),
            "ref_right_lang_wrong": int(lost.sum()),
            "ref_wrong_lang_right": int(gained.sum()),
            "ref_right_lang_wrong_by_gold": {lab: int((lost & (gold == lab)).sum()) for lab in labels},
            "ref_wrong_lang_right_by_gold": {lab: int((gained & (gold == lab)).sum()) for lab in labels},
            "ref_right_lang_wrong_ids": sorted(pred.index[lost]),
        }
    return out


def binned(df: pd.DataFrame, column: str, edges: Sequence[float], labels: Sequence[str]) -> list[dict]:
    """Per [lo, hi) bin of `column`: rows, base ids, accuracy and Macro-F1 (None for empty bins)."""
    cut = pd.cut(df[column], bins=list(edges), right=False)
    rows = []
    for interval, sub in df.groupby(cut, observed=False):
        n = len(sub)
        cm = np.zeros((len(labels), len(labels)), dtype=np.int64)
        if n:
            np.add.at(cm, (codes(sub["label"], labels), codes(sub["pred"], labels)), 1)
        rows.append({
            "bin": f"[{interval.left:g}, {interval.right:g})", "n": n,
            "n_base": int(sub["base_id"].nunique()),
            "accuracy": float(sub["correct"].mean()) if n else None,
            "macro_f1": float(macro_f1_batch(cm)) if n else None,
        })
    return rows


def by_group(df: pd.DataFrame, column: str, labels: Sequence[str]) -> dict:
    """Per value of `column` (e.g. source): n, Macro-F1, accuracy, per-class recall and support, per-lang F1."""
    out = {}
    for value, sub in df.groupby(column, sort=True):
        res = evaluate(sub["label"], sub["pred"], labels, sub["lang"])
        out[str(value)] = {
            "n": len(sub), "macro_f1": res["macro_f1"], "accuracy": res["accuracy"],
            "recall": {lab: res["per_class"][lab]["recall"] for lab in labels},
            "support": {lab: res["per_class"][lab]["support"] for lab in labels},
            "per_language_macro_f1": {g: v["macro_f1"] for g, v in res["per_language"].items()},
        }
    return out


def row_compare(new: pd.DataFrame, old: pd.DataFrame, langs: Sequence[str]) -> dict:
    """Rows `new` fixes (old wrong, new right) and breaks (old right, new wrong), by language and cell."""
    a = new.set_index("id")
    b = old.set_index("id").reindex(a.index)
    fixed, broken = ~b["correct"] & a["correct"], b["correct"] & ~a["correct"]
    both_wrong = ~a["correct"] & ~b["correct"]
    cell = lambda pred: a["label"] + "->" + pred  # noqa: E731
    return {
        "fixed": int(fixed.sum()), "broken": int(broken.sum()), "net": int(fixed.sum() - broken.sum()),
        "both_right": int((a["correct"] & b["correct"]).sum()), "both_wrong": int(both_wrong.sum()),
        "both_wrong_same_pred": int((both_wrong & (a["pred"] == b["pred"])).sum()),
        "fixed_by_lang": {g: int((fixed & (a["lang"] == g)).sum()) for g in langs},
        "broken_by_lang": {g: int((broken & (a["lang"] == g)).sum()) for g in langs},
        "fixed_by_old_cell": dict(Counter(cell(b["pred"])[fixed]).most_common()),
        "broken_by_new_cell": dict(Counter(cell(a["pred"])[broken]).most_common()),
        "fixed_ids": sorted(a.index[fixed]), "broken_ids": sorted(a.index[broken]),
    }


def _shift(ref: float | int, new: float | int) -> dict:
    return {"ref": ref, "new": new, "delta": new - ref}


def _matrix_shift(ref: Sequence[Sequence[int]], new: Sequence[Sequence[int]]) -> dict:
    r, n = np.asarray(ref, dtype=int), np.asarray(new, dtype=int)
    return {"ref": r.tolist(), "new": n.tolist(), "delta": (n - r).tolist()}


def shift_compare(new: pd.DataFrame, ref: pd.DataFrame, labels: Sequence[str], langs: Sequence[str]) -> dict:
    """What changed from `ref` to `new` on the same rows: Macro-F1, per-class recall (overall and per
    language), confusion counts, predicted-label counts, fixed/broken rows by gold label and the
    prediction moves ('<gold>: <ref pred>-><new pred>'). Deltas are new - ref."""
    if len(new) != len(ref) or set(new["id"]) != set(ref["id"]):
        raise ValueError("shift_compare needs both runs scored on the same rows")
    new = new.set_index("id").loc[ref["id"]].reset_index()
    mn, mr = model_metrics(new, labels), model_metrics(ref, labels)
    rows = row_compare(new, ref, langs)
    fixed = ~ref["correct"].to_numpy() & new["correct"].to_numpy()
    broken = ref["correct"].to_numpy() & ~new["correct"].to_numpy()
    moved = ref["pred"].to_numpy() != new["pred"].to_numpy()
    moves = ref["label"][moved] + ": " + ref["pred"][moved] + "->" + new["pred"].to_numpy()[moved]
    return {
        "macro_f1": _shift(mr["macro_f1"], mn["macro_f1"]),
        "macro_f1_by_lang": {g: _shift(mr["per_language"][g]["macro_f1"], mn["per_language"][g]["macro_f1"])
                             for g in langs},
        "recall": {lab: _shift(mr["per_class"][lab]["recall"], mn["per_class"][lab]["recall"]) for lab in labels},
        "recall_by_lang": {g: {lab: _shift(mr["per_language_class"][g][lab]["recall"],
                                           mn["per_language_class"][g][lab]["recall"]) for lab in labels}
                           for g in langs},
        "confusion": _matrix_shift(mr["confusion"], mn["confusion"]),
        "confusion_by_lang": {g: _matrix_shift(mr["per_language_confusion"][g], mn["per_language_confusion"][g])
                              for g in langs},
        "pred_counts": {lab: _shift(mr["pred_counts"][lab], mn["pred_counts"][lab]) for lab in labels},
        "fixed": rows["fixed"], "broken": rows["broken"], "net": rows["net"],
        "fixed_by_gold": {lab: int((fixed & (ref["label"] == lab).to_numpy()).sum()) for lab in labels},
        "broken_by_gold": {lab: int((broken & (ref["label"] == lab).to_numpy()).sum()) for lab in labels},
        "changed": dict(sorted(Counter(moves).items(), key=lambda kv: (-kv[1], kv[0]))),
    }


def stable_compare(new: pd.DataFrame, olds: Sequence[pd.DataFrame], labels: Sequence[str]) -> dict:
    """Rows every old run got wrong and `new` gets right (stable fixes), and the reverse (stable breaks)."""
    a = new.set_index("id")
    old_ok = pd.concat([o.set_index("id")["correct"].reindex(a.index) for o in olds], axis=1)
    fixes, breaks = (~old_ok).all(axis=1) & a["correct"], old_ok.all(axis=1) & ~a["correct"]
    return {
        "n_old_runs": len(olds),
        "stable_fixes": int(fixes.sum()), "stable_breaks": int(breaks.sum()),
        "stable_fixes_by_gold": {lab: int((fixes & (a["label"] == lab)).sum()) for lab in labels},
        "stable_breaks_by_gold": {lab: int((breaks & (a["label"] == lab)).sum()) for lab in labels},
        "stable_fixes_ids": sorted(a.index[fixes]), "stable_breaks_ids": sorted(a.index[breaks]),
    }


def paired_bootstrap(a: pd.DataFrame, b: pd.DataFrame, labels: Sequence[str], n_resamples: int,
                     seed: int, ci: float) -> dict:
    """Macro-F1(a) - Macro-F1(b), resampling BASE ids with replacement (a base id's rows move together)."""
    a = a.sort_values("id").reset_index(drop=True)
    b = b.set_index("id").loc[a["id"]].reset_index()
    k = len(labels)
    base_idx, uniques = pd.factorize(a["base_id"])
    t = codes(a["label"], labels)
    per_base = []
    for frame in (a, b):
        counts = np.zeros((len(uniques), k * k))
        np.add.at(counts, (base_idx, t * k + codes(frame["pred"], labels)), 1)
        per_base.append(counts)
    rng = np.random.default_rng(seed)
    weights = rng.multinomial(len(uniques), np.full(len(uniques), 1 / len(uniques)), size=n_resamples)
    f1 = [macro_f1_batch((weights @ c).reshape(n_resamples, k, k)) for c in per_base]
    full = [macro_f1_batch(c.sum(axis=0).reshape(k, k)) for c in per_base]
    diff = f1[0] - f1[1]
    lo, hi = np.quantile(diff, [(1 - ci) / 2, 1 - (1 - ci) / 2])
    return {"observed_diff": float(full[0] - full[1]), "a_macro_f1": float(full[0]), "b_macro_f1": float(full[1]),
            "boot_mean_diff": float(diff.mean()), "boot_sd_diff": float(diff.std(ddof=1)),
            "ci": ci, "ci_low": float(lo), "ci_high": float(hi), "p_diff_le_0": float((diff <= 0).mean()),
            "n_base": int(len(uniques)), "n_resamples": n_resamples, "seed": seed}


def seed_flips(frames: dict[str, pd.DataFrame], labels: Sequence[str], langs: Sequence[str]) -> dict:
    """Rows whose prediction differs across runs of one config (seeds); seed spread of Macro-F1."""
    first = next(iter(frames.values())).set_index("id")
    preds = pd.concat({n: f.set_index("id")["pred"].reindex(first.index) for n, f in frames.items()}, axis=1)
    oks = pd.concat({n: f.set_index("id")["correct"].reindex(first.index) for n, f in frames.items()}, axis=1)
    conf = pd.concat({n: f.set_index("id")["max_prob"].reindex(first.index) for n, f in frames.items()}, axis=1)
    flip = preds.nunique(axis=1) > 1
    f1 = {n: float(evaluate(f["label"], f["pred"], labels)["macro_f1"]) for n, f in frames.items()}
    sd = float(np.std(list(f1.values()), ddof=1)) if len(f1) > 1 else float("nan")
    names = list(frames)
    transitions = Counter(" / ".join(sorted(set(r))) for r in preds[flip].itertuples(index=False))
    return {
        "runs": names, "macro_f1": f1, "macro_f1_mean": float(np.mean(list(f1.values()))), "macro_f1_sd": sd,
        "single_seed_threshold": math.sqrt(2) * sd,
        "n_rows": int(len(preds)), "n_flip": int(flip.sum()), "share_flip": float(flip.mean()),
        "flip_by_lang": {g: {"n": int((first["lang"] == g).sum()), "flip": int((flip & (first["lang"] == g)).sum())}
                         for g in langs},
        "flip_by_gold": {lab: {"n": int((first["label"] == lab).sum()),
                               "flip": int((flip & (first["label"] == lab)).sum())} for lab in labels},
        "flip_by_gold_lang": {f"{lab}|{g}": int((flip & (first["label"] == lab) & (first["lang"] == g)).sum())
                              for lab in labels for g in langs},
        "correct_in_k_runs": {str(k): int((oks.sum(axis=1) == k).sum()) for k in range(len(names) + 1)},
        "pairwise_agreement": {f"{x}|{y}": float((preds[x] == preds[y]).mean())
                               for i, x in enumerate(names) for y in names[i + 1:]},
        "mean_max_prob_flip": float(conf[flip].mean(axis=1).mean()) if flip.any() else None,
        "mean_max_prob_stable": float(conf[~flip].mean(axis=1).mean()) if (~flip).any() else None,
        "transitions": dict(transitions.most_common()),
        "flip_ids": sorted(preds.index[flip]),
    }


def confidence_profile(df: pd.DataFrame, edges: Sequence[float]) -> list[dict]:
    """Accuracy per [lo, hi) bin of the max class probability."""
    cut = pd.cut(df["max_prob"], bins=list(edges), right=False)
    return [{"bin": f"[{iv.left:g}, {iv.right:g})", "n": len(sub),
             "accuracy": float(sub["correct"].mean()) if len(sub) else None}
            for iv, sub in df.groupby(cut, observed=False)]


def cell_margins(df: pd.DataFrame, true: str, pred: str, quantiles: Sequence[float]) -> dict:
    """For errors in cell true->pred: quantiles of p_true and of p_pred - p_true."""
    cell = df[(df["label"] == true) & (df["pred"] == pred)]
    if cell.empty:
        return {"n": 0}
    gap = cell[f"p_{pred}"] - cell[f"p_{true}"]
    return {"n": len(cell),
            "p_true_quantiles": {f"{q:g}": float(cell[f"p_{true}"].quantile(q)) for q in quantiles},
            "gap_quantiles": {f"{q:g}": float(gap.quantile(q)) for q in quantiles}}


# ----------------------------------------------------------------------------------- translation

def char_ngrams(text: str, n: int) -> Counter:
    s = "".join(text.split())
    return Counter(s[i:i + n] for i in range(len(s) - n + 1))


def chrf(hypothesis: str, reference: str, max_order: int, beta: float) -> float:
    """chrF-style score in [0, 100]: character n-gram (1..max_order, whitespace removed) precision and
    recall averaged over orders, combined as F-beta. Implemented here (stdlib), not sacrebleu."""
    precisions, recalls = [], []
    for n in range(1, max_order + 1):
        hyp, ref = char_ngrams(hypothesis, n), char_ngrams(reference, n)
        if not hyp or not ref:
            continue
        overlap = sum((hyp & ref).values())
        precisions.append(overlap / sum(hyp.values()))
        recalls.append(overlap / sum(ref.values()))
    if not precisions:
        return 0.0
    p, r = float(np.mean(precisions)), float(np.mean(recalls))
    if p + r == 0:
        return 0.0
    b2 = beta ** 2
    return 100 * (1 + b2) * p * r / (b2 * p + r)


def add_roundtrip_chrf(gold: pd.DataFrame, max_order: int, beta: float) -> pd.DataFrame:
    """roundtrip_chrf = chrF(back-translation, English source) for hi/bn rows; NaN for English rows."""
    out = gold.copy()
    has_bt = out["back_translation"].astype(str).str.len() > 0
    out["roundtrip_chrf"] = np.nan
    out.loc[has_bt, "roundtrip_chrf"] = [chrf(h, r, max_order, beta)
                                         for h, r in zip(out.loc[has_bt, "back_translation"], out.loc[has_bt, "en_text"])]
    return out


def roundtrip_errors(df: pd.DataFrame, edges: Sequence[float], ref: str = "en") -> dict:
    """Per language and round-trip chrF bin: of the rows whose English base is right, how many go wrong."""
    en_ok = df[df["lang"] == ref].set_index("base_id")["correct"]
    rows = df[df["lang"] != ref].assign(en_correct=lambda x: x["base_id"].map(en_ok))
    rows = rows[rows["roundtrip_chrf"].notna()]
    cut = pd.cut(rows["roundtrip_chrf"], bins=list(edges), right=False)
    out = {"bins": [], "mean_chrf": {}}
    for lang, sub in rows.groupby("lang", sort=True):
        lost = sub["en_correct"] & ~sub["correct"]
        kept = sub["en_correct"] & sub["correct"]
        out["mean_chrf"][lang] = {"all": float(sub["roundtrip_chrf"].mean()),
                                  "en_right_lang_wrong": float(sub.loc[lost, "roundtrip_chrf"].mean()) if lost.any() else None,
                                  "en_right_lang_right": float(sub.loc[kept, "roundtrip_chrf"].mean()) if kept.any() else None}
        for iv, b in sub.groupby(cut[sub.index], observed=False):
            n_en = int(b["en_correct"].sum())
            n_lost = int((b["en_correct"] & ~b["correct"]).sum())
            out["bins"].append({"lang": lang, "bin": f"[{iv.left:g}, {iv.right:g})", "n": len(b),
                                "n_en_right": n_en, "n_lost": n_lost, "lost_rate": n_lost / n_en if n_en else None})
    return out


def text_slice(df: pd.DataFrame, pattern: str, labels: Sequence[str]) -> dict:
    """Rows whose ENGLISH base text matches `pattern` (case-insensitive) vs the rest: n, accuracy, gold mix."""
    hit = df["en_text"].str.contains(pattern, case=False, regex=True)
    out = {}
    for name, mask in (("in", hit), ("out", ~hit)):
        sub = df[mask]
        out[name] = {"n": len(sub), "n_base": int(sub["base_id"].nunique()),
                     "accuracy": float(sub["correct"].mean()) if len(sub) else None,
                     "gold": {lab: int((sub["label"] == lab).sum()) for lab in labels},
                     "accuracy_by_gold": {lab: (float(sub.loc[sub["label"] == lab, "correct"].mean())
                                                if (sub["label"] == lab).any() else None) for lab in labels}}
    out["errors_in_slice"] = dict(Counter((df["label"] + "->" + df["pred"])[hit & ~df["correct"]]).most_common())
    return out


def _markers_in(text: str, markers: Sequence[str]) -> set[str]:
    low = str(text).lower()
    return {m for m in markers if m in low}


def marker_retention(df: pd.DataFrame, markers: Sequence[str], label: str, ref: str = "en") -> dict:
    """Translated rows of gold `label` whose English source holds a marker: is a marker still in the
    back-translation (kept) or not (lost)? Accuracy of the translated row and of its English base."""
    en_ok = df[df["lang"] == ref].set_index("base_id")["correct"]
    rows = df[(df["lang"] != ref) & (df["label"] == label)].copy()
    rows["en_markers"] = rows["en_text"].map(lambda x: _markers_in(x, markers))
    rows = rows[rows["en_markers"].str.len() > 0]
    rows["kept"] = [bool(m & _markers_in(bt, markers)) for m, bt in zip(rows["en_markers"], rows["back_translation"])]
    rows["en_correct"] = rows["base_id"].map(en_ok)
    out = {"label": label, "n_rows": len(rows),
           "n_label_rows": int(((df["lang"] != ref) & (df["label"] == label)).sum())}
    for name, mask in (("kept", rows["kept"]), ("lost", ~rows["kept"])):
        sub = rows[mask]
        out[name] = {"n": len(sub), "accuracy": float(sub["correct"].mean()) if len(sub) else None,
                     "en_accuracy": float(sub["en_correct"].mean()) if len(sub) else None,
                     "preds": dict(Counter(sub["pred"]).most_common()),
                     "rows": [{"id": r.id, "markers": sorted(r.en_markers), "pred": r.pred}
                              for r in sub.itertuples()]}
    return out


def omissions(df: pd.DataFrame, ratio: float, ref: str = "en") -> dict:
    """Translated rows whose back-translation has < `ratio` x the English word count (content dropped)."""
    en_ok = df[df["lang"] == ref].set_index("base_id")["correct"]
    rows = df[df["lang"] != ref].copy()
    rows["word_ratio"] = rows["back_translation"].str.split().str.len() / rows["en_words"]
    flag = rows["word_ratio"] < ratio
    rows["en_correct"] = rows["base_id"].map(en_ok)
    out = {"ratio": ratio, "by_lang": {}}
    for lang, sub in rows.groupby("lang", sort=True):
        f = flag[sub.index]
        out["by_lang"][lang] = {
            "n": len(sub), "flagged": int(f.sum()),
            "accuracy_flagged": float(sub.loc[f, "correct"].mean()) if f.any() else None,
            "en_accuracy_flagged": float(sub.loc[f, "en_correct"].mean()) if f.any() else None,
            "accuracy_not_flagged": float(sub.loc[~f, "correct"].mean()) if (~f).any() else None,
            "flagged_ids": sorted(sub.loc[f, "id"])}
    return out


# ----------------------------------------------------------------------------------- Dhoroni

def _auc(y: pd.Series, score: pd.Series) -> float | None:
    return float(roc_auc_score(y.astype(int), score)) if y.nunique() == 2 else None


def dhoroni_report(df: pd.DataFrame, labels: Sequence[str], edges: Sequence[float],
                   quantiles: Sequence[float], floor: float) -> dict:
    """Metrics, truncation by class, threshold-free ranking AUCs and length bins on the Dhoroni slice."""
    res = evaluate(df["label"], df["pred"], labels)
    fav_none = df[df["label"].isin(["FAVOUR", "NONE"])]
    log_ratio = np.log(np.maximum(fav_none["p_FAVOUR"], floor)) - np.log(np.maximum(fav_none["p_NONE"], floor))
    against = df["label"] == "AGAINST"
    out = {
        "macro_f1": res["macro_f1"], "accuracy": res["accuracy"], "per_class": res["per_class"],
        "confusion": res["confusion"], "pred_counts": {lab: int((df["pred"] == lab).sum()) for lab in labels},
        "auc_against_vs_rest": _auc(against, df["p_AGAINST"]),
        "auc_favour_vs_none": _auc(fav_none["label"] == "FAVOUR", log_ratio),
        "p_against_quantiles_against_rows": {f"{q:g}": float(df.loc[against, "p_AGAINST"].quantile(q)) for q in quantiles},
        "p_against_quantiles_other_rows": {f"{q:g}": float(df.loc[~against, "p_AGAINST"].quantile(q)) for q in quantiles},
        "p_against_max_against_rows": float(df.loc[against, "p_AGAINST"].max()),
        "truncation_logged": bool(df["truncated"].notna().all()),
    }
    if out["truncation_logged"]:
        trunc = df["truncated"].astype(bool)
        out["truncated_by_gold"] = {lab: {"truncated": int((trunc & (df["label"] == lab)).sum()),
                                          "n": int((df["label"] == lab).sum())} for lab in labels}
        for name, mask in (("truncated", trunc), ("not_truncated", ~trunc)):
            sub = df[mask]
            r = evaluate(sub["label"], sub["pred"], labels) if len(sub) else None
            out[f"metrics_{name}"] = None if r is None else {
                "n": len(sub), "macro_f1": r["macro_f1"], "accuracy": r["accuracy"],
                "recall": {lab: r["per_class"][lab]["recall"] for lab in labels},
                "support": {lab: r["per_class"][lab]["support"] for lab in labels}}
    cut = pd.cut(df["n_chars"], bins=list(edges), right=False)
    out["length_bins"] = [{"bin": f"[{iv.left:g}, {iv.right:g})", "n": len(sub),
                           "gold": {lab: int((sub["label"] == lab).sum()) for lab in labels},
                           "pred": {lab: int((sub["pred"] == lab).sum()) for lab in labels},
                           "accuracy": float(sub["correct"].mean()) if len(sub) else None}
                          for iv, sub in df.groupby(cut, observed=False)]
    return out


def dhoroni_title_sample(dh: pd.DataFrame, labels: Sequence[str], per_label: int, seed: int) -> pd.DataFrame:
    """`per_label` random rows per gold label (fixed seed) with raw-table metadata: what the labels mean."""
    rng = np.random.default_rng(seed)
    parts = []
    for lab in labels:
        sub = dh[dh["label"] == lab].sort_values("id")
        parts.append(sub.iloc[np.sort(rng.choice(len(sub), size=min(per_label, len(sub)), replace=False))])
    return pd.concat(parts).drop(columns=["text"]).reset_index(drop=True)


# ----------------------------------------------------------------------------------- error sample

def allocate(sizes: dict[str, int], n: int, min_per_cell: int) -> dict[str, int]:
    """Stratified allocation: min(size, min_per_cell) per cell, the rest proportional to the spare
    rows (largest remainder; ties by cell name). Never exceeds a cell's size."""
    base = {c: min(sz, min_per_cell) for c, sz in sizes.items()}
    target = min(n, sum(sizes.values()))
    if sum(base.values()) > target:
        raise ValueError(f"n={n} is smaller than min_per_cell x non-empty cells ({sum(base.values())})")
    spare = {c: sizes[c] - base[c] for c in sizes}
    remaining, total_spare = target - sum(base.values()), sum(spare.values())
    quota = {c: (remaining * spare[c] / total_spare if total_spare else 0.0) for c in sizes}
    alloc = {c: base[c] + math.floor(quota[c]) for c in sizes}
    leftover = target - sum(alloc.values())
    for c in sorted(sizes, key=lambda c: (-(quota[c] - math.floor(quota[c])), c))[:leftover]:
        alloc[c] += 1
    return alloc


def stratified_error_sample(df: pd.DataFrame, labels: Sequence[str], n: int, min_per_cell: int,
                            seed: int) -> pd.DataFrame:
    """Errors sampled per (true, pred) cell (see `allocate`); a base id is used once where possible."""
    errors = df[~df["correct"]].sort_values("id")
    cells = {f"{t}->{p}": errors[(errors["label"] == t) & (errors["pred"] == p)]
             for t in labels for p in labels if t != p}
    cells = {c: v for c, v in cells.items() if len(v)}
    alloc = allocate({c: len(v) for c, v in cells.items()}, n, min_per_cell)
    rng = np.random.default_rng(seed)
    used: set[str] = set()
    picked = []
    for cell in sorted(cells):
        rows = cells[cell].iloc[rng.permutation(len(cells[cell]))]
        repeat = rows["base_id"].isin(used) | rows["base_id"].duplicated()
        take = pd.concat([rows[~repeat], rows[repeat]]).iloc[:alloc[cell]]
        used.update(take["base_id"])
        picked.append(take.assign(cell=cell))
    out = pd.concat(picked)
    wide = df.pivot(index="base_id", columns="lang", values="pred")
    for lang in wide.columns:  # same model's prediction on every language copy of the base id
        out[f"pred_{lang}"] = out["base_id"].map(wide[lang])
    cols = ["cell", "id", "base_id", "lang", "source", "label", "pred", *prob_columns(labels),
            *[f"pred_{lang}" for lang in wide.columns], "en_text", "text", "back_translation"]
    return out[cols].reset_index(drop=True)


def join_annotations(sample: pd.DataFrame, path: Path, categories: Sequence[str]) -> tuple[pd.DataFrame, dict]:
    """Add the analyst's category/note per sampled id (judgement, not labels); report missing/stale ids."""
    out = sample.assign(category="", note="")
    if not path.is_file():
        return out, {"file": str(path), "present": False}
    ann = pd.read_csv(path, dtype=str, keep_default_na=False, encoding="utf-8")
    if not {"id", "category", "note"} <= set(ann.columns) or ann["id"].duplicated().any():
        raise ValueError(f"{path}: need unique ids and columns id, category, note")
    bad = sorted(set(ann["category"]) - set(categories))
    if bad:
        raise ValueError(f"{path}: categories {bad} not in the configured list {list(categories)}")
    ann = ann.set_index("id")
    out["category"] = out["id"].map(ann["category"]).fillna("")
    out["note"] = out["id"].map(ann["note"]).fillna("")
    status = {"file": str(path), "present": True,
              "missing_ids": sorted(set(sample["id"]) - set(ann.index)),
              "stale_ids": sorted(set(ann.index) - set(sample["id"])),
              "category_counts": dict(Counter(out.loc[out["category"] != "", "category"]).most_common())}
    if status["missing_ids"] or status["stale_ids"]:
        log.warning("annotations out of sync: missing %s, stale %s", status["missing_ids"], status["stale_ids"])
    return out, status


# ----------------------------------------------------------------------------------- assembly

@dataclass
class Analysis:
    settings: Settings
    labels: tuple[str, ...]
    gold: pd.DataFrame
    preds: dict[str, pd.DataFrame]
    dhoroni: dict[str, pd.DataFrame]
    dhoroni_gold: pd.DataFrame
    report: dict = field(default_factory=dict)
    sample: pd.DataFrame | None = None


def build(s: Settings) -> Analysis:
    """Load every artefact and compute the full report (no file is written)."""
    cfg = load_config(s.base_config)
    labels = tuple(cfg.labels)
    gold = add_roundtrip_chrf(load_gold(s, cfg), s.chrf_order, s.chrf_beta)
    dh_gold = load_dhoroni(s, cfg)
    preds, dhoroni, provenance = {}, {}, {}
    for name, run_id in s.models.items():
        run_dir = s.runs_dir / run_id
        preds[name] = load_predictions(run_dir / s.dev_predictions, gold, labels)
        dh_path = run_dir / s.dhoroni.predictions
        if dh_path.is_file():
            dhoroni[name] = load_predictions(dh_path, dh_gold, labels)
        provenance[name] = {"run_id": run_id,
                            "dev_predictions_sha256": file_sha256(run_dir / s.dev_predictions),
                            "dhoroni_predictions_sha256": file_sha256(dh_path) if dh_path.is_file() else None,
                            "logged_dev_macro_f1": logged_dev_macro_f1(s.runs_log, run_id)}
    if s.primary not in dhoroni:
        raise FileNotFoundError(f"primary model {s.primary!r} has no {s.dhoroni.predictions} in its run dir")
    a = Analysis(settings=s, labels=labels, gold=gold, preds=preds, dhoroni=dhoroni, dhoroni_gold=dh_gold)
    r = a.report
    r["provenance"] = provenance
    r["gold"] = {"n_rows": len(gold), "n_base": int(gold["base_id"].nunique()),
                 "by_lang": gold["lang"].value_counts().sort_index().to_dict(),
                 "by_source_label": {f"{k[0]}|{k[1]}": int(v) for k, v in
                                     gold[gold["lang"] == "en"].groupby([s.source_column, "label"]).size().items()},
                 "dhoroni_by_label": dh_gold["label"].value_counts().to_dict()}
    r["metrics"] = {n: model_metrics(df, labels) for n, df in preds.items()}
    for n, m in r["metrics"].items():
        logged = provenance[n]["logged_dev_macro_f1"]
        provenance[n]["matches_log"] = None if logged is None else abs(logged - m["macro_f1"]) < 1e-6
    r["error_cells"] = {n: error_cells(df, labels, s.langs) for n, df in preds.items()}
    r["cross_lingual"] = {n: cross_lingual(df, labels, s.langs) for n, df in preds.items()}
    r["length_bins"] = {n: binned(df, "en_words", s.length_bins_words, labels) for n, df in preds.items()}
    r["source"] = {n: by_group(df, "source", labels) for n, df in preds.items()}
    new, old = s.row_compare
    r["row_compare"] = {"new": new, "old": old, **row_compare(preds[new], preds[old], s.langs),
                        "stable_vs_seed_group": stable_compare(preds[new], [preds[m] for m in s.seed_group], labels)}
    r["bootstrap"] = [{"a": x, "b": y, **paired_bootstrap(preds[x], preds[y], labels, s.n_resamples,
                                                          s.bootstrap_seed, s.ci)} for x, y in s.bootstrap_pairs]
    r["shift"] = [{"title": title, "new": new_name, "ref": ref_name,
                   **shift_compare(preds[new_name], preds[ref_name], labels, s.langs)}
                  for title, new_name, ref_name in s.shift_pairs]
    r["seed_flips"] = seed_flips({m: preds[m] for m in s.seed_group}, labels, s.langs)
    r["confidence"] = {n: confidence_profile(df, s.confidence_bins) for n, df in preds.items()}
    r["margins"] = {n: {f"{t}->{p}": cell_margins(df, t, p, s.quantiles) for t in labels for p in labels if t != p}
                    for n, df in preds.items()}
    r["roundtrip"] = {n: roundtrip_errors(df, s.chrf_bins) for n, df in preds.items()}
    r["text_slices"] = {name: {n: text_slice(df, pattern, labels) for n, df in preds.items()}
                        for name, pattern in s.text_slices.items()}
    r["against_markers"] = {n: marker_retention(df, s.against_markers, "AGAINST") for n, df in preds.items()}
    r["omissions"] = {n: omissions(df, s.omission_ratio) for n, df in preds.items()}
    r["dhoroni"] = {n: dhoroni_report(df, labels, s.dhoroni.length_bins_chars, s.quantiles, s.prob_floor)
                    for n, df in dhoroni.items()}
    sample = stratified_error_sample(preds[s.primary], labels, s.sample.n, s.sample.min_per_cell, s.sample.seed)
    a.sample, r["sample_annotations"] = join_annotations(sample, s.sample.annotations, s.sample.categories)
    r["sample_cells"] = dict(Counter(a.sample["cell"]).most_common())
    return a


def dhoroni_against_rows(a: Analysis) -> pd.DataFrame:
    """The Dhoroni AGAINST rows with raw-table metadata, length, primary truncation and every model's pred."""
    s = a.settings
    prim = a.dhoroni[s.primary]
    rows = prim[prim["label"] == "AGAINST"][["id", *s.dhoroni.raw_columns, "n_chars", "truncated", "p_AGAINST"]]
    rows = rows.rename(columns={"p_AGAINST": f"p_AGAINST[{s.primary}]", "truncated": f"truncated[{s.primary}]"})
    for name, df in a.dhoroni.items():
        rows[f"pred[{name}]"] = rows["id"].map(df.set_index("id")["pred"])
    return rows.sort_values("id").reset_index(drop=True)


# ----------------------------------------------------------------------------------- markdown

def _fmt(v: object, nd: int = 3) -> str:
    if v is None or (isinstance(v, float) and math.isnan(v)):
        return "-"
    if isinstance(v, float):
        return f"{v:.{nd}f}"
    # Markdown cells: '|' would split the cell; '<user>' would be swallowed as an HTML tag ('&lt;' suffices)
    return str(v).replace("|", "/").replace("\n", " ").replace("<", "&lt;")


def md_table(headers: Sequence[str], rows: Sequence[Sequence[object]], nd: int = 3) -> str:
    lines = ["| " + " | ".join(headers) + " |", "|" + "|".join("---" for _ in headers) + "|"]
    lines += ["| " + " | ".join(_fmt(v, nd) for v in row) + " |" for row in rows]
    return "\n".join(lines)


def _arrow(d: dict, nd: int = 3) -> str:
    """'ref -> new (+delta)' for a _shift() dict (ints print without decimals)."""
    if isinstance(d["ref"], int) and isinstance(d["new"], int):
        return f"{d['ref']} -> {d['new']} ({d['delta']:+d})"
    return f"{d['ref']:.{nd}f} -> {d['new']:.{nd}f} ({d['delta']:+.{nd}f})"


def shift_markdown(shifts: Sequence[dict], labels: Sequence[str], langs: Sequence[str]) -> list[str]:
    """Section 10b: one block per configured shift pair (empty list when none is configured)."""
    if not shifts:
        return []
    out = ["## 10b. Shifts of one run vs a reference (same dev rows; each cell 'ref -> new (new - ref)')", ""]
    for sh in shifts:
        cm = sh["confusion"]
        out += [f"### {sh['title']}: {sh['new']} vs {sh['ref']}", "",
                f"Macro-F1 {_arrow(sh['macro_f1'], 4)}; "
                + ", ".join(f"{g} {_arrow(sh['macro_f1_by_lang'][g], 4)}" for g in langs) + ".", "",
                "Recall by gold class (all languages, then per language):", "",
                md_table(["gold", "all", *langs],
                         [[lab, _arrow(sh["recall"][lab]), *[_arrow(sh["recall_by_lang"][g][lab]) for g in langs]]
                          for lab in labels]), "",
                "Confusion counts, all languages (rows gold, columns predicted):", "",
                md_table(["gold \\ pred", *labels],
                         [[labels[i], *[_arrow({"ref": int(cm["ref"][i][j]), "new": int(cm["new"][i][j]),
                                                "delta": int(cm["delta"][i][j])}) for j in range(len(labels))]]
                          for i in range(len(labels))]), "",
                "Off-diagonal cells per language: " + "; ".join(
                    f"{labels[i]}->{labels[j]} " + ", ".join(
                        f"{g} {sh['confusion_by_lang'][g]['ref'][i][j]}->{sh['confusion_by_lang'][g]['new'][i][j]}"
                        for g in langs)
                    for i in range(len(labels)) for j in range(len(labels)) if i != j) + ".", "",
                "Predicted-label counts: " + ", ".join(f"{lab} {_arrow(sh['pred_counts'][lab])}" for lab in labels)
                + f". Rows fixed {sh['fixed']} (" + ", ".join(f"{k} {v}" for k, v in sh["fixed_by_gold"].items())
                + f"), broken {sh['broken']} (" + ", ".join(f"{k} {v}" for k, v in sh["broken_by_gold"].items())
                + f"), net {sh['net']:+d}.", "",
                "Prediction moves (gold: ref pred -> new pred): "
                + (", ".join(f"{k} {v}" for k, v in sh["changed"].items()) or "none") + ".", ""]
    return out


def tables_markdown(a: Analysis) -> str:
    """Every table of the report as Markdown (generated; never edited by hand)."""
    s, r, L = a.settings, a.report, a.labels
    out = ["# Step 13 error analysis: generated tables",
           "",
           "Generated by `scripts/error_analysis.py` from `configs/error_analysis.yaml`; do not edit by hand.",
           "Dev = 555 rows (185 English base rows + IndicTrans2 hi/bn translations of the same rows).",
           "Dhoroni = 473 Bengali climate NEWS articles (proxy slice, not comments). Fits nothing.", ""]

    out += ["## 1. Models and provenance", "",
            md_table(["model", "run id", "dev Macro-F1 (recomputed)", "runs.jsonl", "matches log"],
                     [[n, p["run_id"], r["metrics"][n]["macro_f1"], p["logged_dev_macro_f1"], p["matches_log"]]
                      for n, p in r["provenance"].items()], 4), ""]

    out += ["## 2. Overall and per-language metrics", "",
            md_table(["model", "Macro-F1", "weighted F1", "bal. acc", "acc", *[f"{g} Macro-F1" for g in s.langs],
                      *[f"pred {lab}" for lab in L]],
                     [[n, m["macro_f1"], m["weighted_f1"], m["balanced_accuracy"], m["accuracy"],
                       *[m["per_language"][g]["macro_f1"] for g in s.langs], *[m["pred_counts"][lab] for lab in L]]
                      for n, m in r["metrics"].items()]), "",
            "Gold counts: " + ", ".join(f"{lab} {r['metrics'][s.primary]['per_class'][lab]['support']}" for lab in L), ""]

    out += ["## 3. Per-language, per-class precision / recall / F1", ""]
    rows = []
    for n, m in r["metrics"].items():
        for g in s.langs:
            pc = m["per_language_class"][g]
            rows.append([n, g, *[pc[lab][k] for lab in L for k in ("precision", "recall", "f1")]])
    out += [md_table(["model", "lang", *[f"{lab[0]} {k}" for lab in L for k in ("P", "R", "F1")]], rows), ""]

    out += ["## 4. Confusion matrices (rows gold, columns predicted; order " + "/".join(L) + ")", ""]
    for n, m in r["metrics"].items():
        out += [f"**{n}** (all languages)", "",
                md_table(["gold \\ pred", *L], [[L[i], *row] for i, row in enumerate(m["confusion"])]), ""]
    for g in s.langs:
        cm = r["metrics"][s.primary]["per_language_confusion"][g]
        out += [f"**{s.primary}**, {g} only", "", md_table(["gold \\ pred", *L], [[L[i], *row] for i, row in enumerate(cm)]), ""]

    out += ["## 5. Error types (off-diagonal cells, largest first)", ""]
    for n, cells in r["error_cells"].items():
        src_cols = [k for k in cells[0] if k.startswith("src:")]
        out += [f"**{n}** ({sum(c['n'] for c in cells)} errors)", "",
                md_table(["gold -> pred", "n", "share of errors", *s.langs, *src_cols],
                         [[f"{c['true']} -> {c['pred']}", c["n"], c["share_of_errors"], *[c[g] for g in s.langs],
                           *[c[k] for k in src_cols]] for c in cells]), ""]

    out += ["## 6. Cross-lingual consistency (same base id)", "",
            md_table(["model", "all 3 agree", "all 3 correct", "all 3 wrong", "agree but wrong",
                      *[f"en right {g} wrong" for g in s.langs if g != "en"],
                      *[f"en wrong {g} right" for g in s.langs if g != "en"], "en right, all transl. wrong"],
                     [[n, c["all_agree"], c["all_correct"], c["all_wrong"], c["agree_and_wrong"],
                       *[c["pairs"][g]["ref_right_lang_wrong"] for g in s.langs if g != "en"],
                       *[c["pairs"][g]["ref_wrong_lang_right"] for g in s.langs if g != "en"],
                       len(c["ref_right_all_others_wrong_ids"])] for n, c in r["cross_lingual"].items()]), "",
            f"Translation-introduced errors of {s.primary} by gold label (en right, translation wrong):", "",
            md_table(["lang", *L], [[g, *[r["cross_lingual"][s.primary]["pairs"][g]["ref_right_lang_wrong_by_gold"][lab]
                                          for lab in L]] for g in s.langs if g != "en"]), "",
            f"{s.primary}: base ids right in English but wrong in every translation: "
            + ", ".join(r["cross_lingual"][s.primary]["ref_right_all_others_wrong_ids"]), ""]

    out += ["## 7. Accuracy by English length (words of the base row)", "",
            md_table(["model", *[f"{b['bin']} (n={b['n_base']})" for b in r["length_bins"][s.primary]]],
                     [[n, *[b["accuracy"] for b in bins]] for n, bins in r["length_bins"].items()]), "",
            "Macro-F1 per bin (small bins are noisy):", "",
            md_table(["model", *[b["bin"] for b in r["length_bins"][s.primary]]],
                     [[n, *[b["macro_f1"] for b in bins]] for n, bins in r["length_bins"].items()]), ""]

    srcs = list(next(iter(r["source"].values())))
    out += ["## 8. Source split (GWSD news sentences vs SemEval tweets)", "",
            "Gold per source (English rows, x3 with translations): "
            + ", ".join(f"{k} {v}" for k, v in r["gold"]["by_source_label"].items()), "",
            md_table(["model", *[f"{src} {k}" for src in srcs for k in ("Macro-F1", "acc", "R FAVOUR", "R AGAINST", "R NONE")]],
                     [[n, *[v[src][k] if k in ("macro_f1", "accuracy") else v[src]["recall"][k]
                            for src in srcs for k in ("macro_f1", "accuracy", "FAVOUR", "AGAINST", "NONE")]]
                      for n, v in r["source"].items()]), ""]

    rc = r["row_compare"]
    st = rc["stable_vs_seed_group"]
    out += [f"## 9. {rc['new']} vs {rc['old']} (row level)", "",
            md_table(["fixed", "broken", "net", "both right", "both wrong", "both wrong, same pred"],
                     [[rc["fixed"], rc["broken"], rc["net"], rc["both_right"], rc["both_wrong"], rc["both_wrong_same_pred"]]]), "",
            md_table(["", *s.langs], [["fixed", *[rc["fixed_by_lang"][g] for g in s.langs]],
                                       ["broken", *[rc["broken_by_lang"][g] for g in s.langs]]]), "",
            "Fixed rows by the OLD model's error cell: " + ", ".join(f"{k} {v}" for k, v in rc["fixed_by_old_cell"].items()), "",
            "Broken rows by the NEW model's error cell: " + ", ".join(f"{k} {v}" for k, v in rc["broken_by_new_cell"].items()), "",
            f"Against all {st['n_old_runs']} runs of the seed group: stable fixes {st['stable_fixes']} "
            f"({', '.join(f'{k} {v}' for k, v in st['stable_fixes_by_gold'].items())}); stable breaks {st['stable_breaks']} "
            f"({', '.join(f'{k} {v}' for k, v in st['stable_breaks_by_gold'].items())}).", "",
            "Stable breaks: " + ", ".join(st["stable_breaks_ids"]), ""]

    out += ["## 10. Paired bootstrap over base ids (Macro-F1 a - b)", "",
            md_table(["a", "b", "a F1", "b F1", "observed diff", f"{int(s.ci * 100)}% CI low", "CI high",
                      "boot sd", "P(diff <= 0)", "resamples"],
                     [[b["a"], b["b"], b["a_macro_f1"], b["b_macro_f1"], b["observed_diff"], b["ci_low"], b["ci_high"],
                       b["boot_sd_diff"], b["p_diff_le_0"], b["n_resamples"]] for b in r["bootstrap"]], 4), ""]

    out += shift_markdown(r["shift"], L, s.langs)

    sf = r["seed_flips"]
    out += ["## 11. Seed stability (" + ", ".join(sf["runs"]) + ")", "",
            f"Macro-F1 per seed: {', '.join(f'{k} {v:.4f}' for k, v in sf['macro_f1'].items())}; "
            f"mean {sf['macro_f1_mean']:.4f}, sd {sf['macro_f1_sd']:.4f}; sqrt(2) x sd = {sf['single_seed_threshold']:.4f}.", "",
            f"Rows whose prediction differs across seeds: {sf['n_flip']} of {sf['n_rows']} ({sf['share_flip']:.3f}).", "",
            md_table(["gold", *s.langs, "all", "n gold rows"],
                     [[lab, *[sf["flip_by_gold_lang"][f"{lab}|{g}"] for g in s.langs], sf["flip_by_gold"][lab]["flip"],
                       sf["flip_by_gold"][lab]["n"]] for lab in L]), "",
            "Rows correct in k of the runs: " + ", ".join(f"k={k}: {v}" for k, v in sf["correct_in_k_runs"].items()), "",
            "Pairwise agreement: " + ", ".join(f"{k} {v:.3f}" for k, v in sf["pairwise_agreement"].items()), "",
            f"Mean max-probability: flipping rows {_fmt(sf['mean_max_prob_flip'])}, stable rows {_fmt(sf['mean_max_prob_stable'])}.", "",
            "Label sets of flipping rows: " + ", ".join(f"{k} {v}" for k, v in sf["transitions"].items()), ""]

    out += ["## 12. Confidence (max class probability) vs accuracy", "",
            md_table(["model", *[f"{b['bin']}" for b in r["confidence"][s.primary]]],
                     [[n, *[f"{_fmt(b['accuracy'])} (n={b['n']})" for b in bins]] for n, bins in r["confidence"].items()]), "",
            f"{s.primary}, margins of the error cells (p_gold quantiles; gap = p_pred - p_gold):", "",
            md_table(["cell", "n", *[f"p_gold q{q:g}" for q in s.quantiles], "gap median"],
                     [[c, v["n"], *[v["p_true_quantiles"][f"{q:g}"] for q in s.quantiles], v["gap_quantiles"]["0.5"]]
                      for c, v in r["margins"][s.primary].items() if v["n"]]), ""]

    rt = r["roundtrip"][s.primary]
    out += ["## 13. Round-trip chrF (en source vs IndicTrans2 back-translation) and translation-introduced errors", "",
            f"Model: {s.primary}. lost = English base right but this translation wrong; rate = lost / en right.", "",
            md_table(["lang", "chrF bin", "rows", "en right", "lost", "lost rate"],
                     [[b["lang"], b["bin"], b["n"], b["n_en_right"], b["n_lost"], b["lost_rate"]] for b in rt["bins"]]), "",
            md_table(["lang", "mean chrF all", "mean chrF (en right, lang wrong)", "mean chrF (en right, lang right)"],
                     [[g, v["all"], v["en_right_lang_wrong"], v["en_right_lang_right"]] for g, v in rt["mean_chrf"].items()], 1), ""]

    out += ["## 13b. Text slices (regex on the English base text)", ""]
    for name, per_model in r["text_slices"].items():
        out += [f"**{name}** = `{s.text_slices[name]}`; in-slice gold: "
                + ", ".join(f"{k} {v}" for k, v in per_model[s.primary]["in"]["gold"].items()), "",
                md_table(["model", "n in", "acc in", "acc out", *[f"acc in, gold {lab}" for lab in L],
                          *[f"acc out, gold {lab}" for lab in L], "errors in slice"],
                         [[n, v["in"]["n"], v["in"]["accuracy"], v["out"]["accuracy"],
                           *[v["in"]["accuracy_by_gold"][lab] for lab in L], *[v["out"]["accuracy_by_gold"][lab] for lab in L],
                           ", ".join(f"{k} {c}" for k, c in v["errors_in_slice"].items())] for n, v in per_model.items()]), ""]

    mk = r["against_markers"][s.primary]
    out += ["## 13c. Dismissive English markers in AGAINST rows: kept or lost in translation", "",
            f"Markers: {', '.join(s.against_markers)} (substring, case-insensitive). {mk['n_rows']} of "
            f"{mk['n_label_rows']} hi/bn AGAINST rows have a marker in the English source; 'kept' = a marker is "
            "still in the IndicTrans2 back-translation (a loss can happen in either MT direction; check the "
            "forward text for the rows that matter).", "",
            md_table(["model", "kept n", "kept acc", "kept: en acc", "lost n", "lost acc", "lost: en acc", "lost preds"],
                     [[n, v["kept"]["n"], v["kept"]["accuracy"], v["kept"]["en_accuracy"], v["lost"]["n"],
                       v["lost"]["accuracy"], v["lost"]["en_accuracy"],
                       ", ".join(f"{k} {c}" for k, c in v["lost"]["preds"].items())] for n, v in r["against_markers"].items()]), "",
            f"{s.primary}, rows with a lost marker: "
            + "; ".join(f"{x['id']} ({'/'.join(x['markers'])}) -> {x['pred']}" for x in mk["lost"]["rows"]), ""]

    om = r["omissions"][s.primary]
    out += [f"## 13d. Possible content omission (back-translation words < {om['ratio']:g} x English words)", "",
            md_table(["model", *[f"{g} {k}" for g in om["by_lang"] for k in ("flagged", "acc flagged", "en acc same bases", "acc rest")]],
                     [[n, *[v["by_lang"][g][k] for g in v["by_lang"]
                            for k in ("flagged", "accuracy_flagged", "en_accuracy_flagged", "accuracy_not_flagged")]]
                      for n, v in r["omissions"].items()]), "",
            "Flagged ids: " + "; ".join(f"{g}: {', '.join(v['flagged_ids'])}" for g, v in om["by_lang"].items()), ""]

    out += ["## 14. Dhoroni Bengali news proxy", "",
            "Gold: " + ", ".join(f"{k} {v}" for k, v in r["gold"]["dhoroni_by_label"].items()), "",
            md_table(["model", "Macro-F1", "acc", "R FAVOUR", "R AGAINST", "R NONE", *[f"pred {lab}" for lab in L],
                      "AUC AGAINST vs rest", "AUC FAVOUR vs NONE", "max p_AGAINST on AGAINST rows"],
                     [[n, d["macro_f1"], d["accuracy"], *[d["per_class"][lab]["recall"] for lab in L],
                       *[d["pred_counts"][lab] for lab in L], d["auc_against_vs_rest"], d["auc_favour_vs_none"],
                       d["p_against_max_against_rows"]] for n, d in r["dhoroni"].items()]), ""]
    trunc_rows = []
    for n, d in r["dhoroni"].items():
        if not d["truncation_logged"]:
            trunc_rows.append([n, "not logged per row", "-", "-", "-", "-", "-"])
            continue
        tb, mt, mn = d["truncated_by_gold"], d["metrics_truncated"], d["metrics_not_truncated"]
        trunc_rows.append([n, ", ".join(f"{lab} {tb[lab]['truncated']}/{tb[lab]['n']}" for lab in L),
                           mt["n"] if mt else 0, mt["macro_f1"] if mt else None, mn["n"] if mn else 0,
                           mn["macro_f1"] if mn else None,
                           ", ".join(f"{lab} {mn['support'][lab]}" for lab in L) if mn else "-"])
    out += ["Truncation (LLM prompt cut at max_len_infer, comment kept from its START):", "",
            md_table(["model", "truncated / n by gold", "n trunc", "Macro-F1 trunc", "n not trunc",
                      "Macro-F1 not trunc", "gold in not-trunc"], trunc_rows), ""]
    d = r["dhoroni"][s.primary]
    out += [f"{s.primary} on Dhoroni, confusion (rows gold):", "",
            md_table(["gold \\ pred", *L], [[L[i], *row] for i, row in enumerate(d["confusion"])]), "",
            f"{s.primary} by article length (chars):", "",
            md_table(["bin", "n", *[f"gold {lab}" for lab in L], *[f"pred {lab}" for lab in L], "acc"],
                     [[b["bin"], b["n"], *[b["gold"][lab] for lab in L], *[b["pred"][lab] for lab in L], b["accuracy"]]
                      for b in d["length_bins"]]), "",
            "p_AGAINST quantiles, AGAINST rows vs other rows: "
            + ", ".join(f"q{k} {v:.4f} vs {d['p_against_quantiles_other_rows'][k]:.4f}"
                        for k, v in d["p_against_quantiles_against_rows"].items()), ""]
    ag = dhoroni_against_rows(a)
    out += ["The 30 Dhoroni AGAINST (source label 'Negative') rows: raw-table metadata and predictions", "",
            md_table(list(ag.columns), ag.astype(object).values.tolist(), 4), ""]
    ts = dhoroni_title_sample(a.dhoroni_gold, L, s.dhoroni.title_sample_per_label, s.sample.seed)
    out += [f"Random Dhoroni titles per label ({s.dhoroni.title_sample_per_label} each, seed {s.sample.seed}; "
            "Positive->FAVOUR, Neutral->NONE, Negative->AGAINST):", "",
            md_table(["label", "id", *s.dhoroni.raw_columns, "n_chars"],
                     [[x["label"], x["id"], *[x[c] for c in s.dhoroni.raw_columns], x["n_chars"]] for _, x in ts.iterrows()]), ""]

    st = r["sample_annotations"]
    out += [f"## 15. Stratified error sample of {s.primary} (n={len(a.sample)}, seed {s.sample.seed})", "",
            "Cells: " + ", ".join(f"{k} {v}" for k, v in r["sample_cells"].items()), "",
            "Categories are the analyst's judgement on dev rows (not relabelling; no data or label changed). "
            + ("Counts: " + ", ".join(f"{k} {v}" for k, v in st.get("category_counts", {}).items())
               if st.get("present") else "No annotation file yet."), "",
            md_table(["cell", "id", "lang", "src", "p_gold", "p_pred", "pred en/hi/bn", "category", "note",
                      "English source", "text as scored (hi/bn)", "back-translation"],
                     [[x["cell"], x["id"], x["lang"], x["source"], x[f"p_{x['label']}"], x[f"p_{x['pred']}"],
                       "/".join(str(x.get(f"pred_{g}", "-")) for g in s.langs), x["category"], x["note"], x["en_text"],
                       x["text"] if x["lang"] != "en" else "-", x["back_translation"] or "-"]
                      for _, x in a.sample.iterrows()]), ""]
    return "\n".join(out)


# ----------------------------------------------------------------------------------- figures

def _style_axes(ax, st: StyleSettings, grid_axis: str = "y") -> None:
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(st.grid)
    ax.tick_params(colors=st.text_secondary, labelsize=8)
    ax.yaxis.label.set_color(st.text_secondary)
    ax.xaxis.label.set_color(st.text_secondary)
    if grid_axis:
        ax.grid(axis=grid_axis, color=st.grid, linewidth=0.8)
        ax.set_axisbelow(True)


def _colours(a: Analysis) -> dict[str, str]:
    """Colour follows the model (figure_models order), never its rank."""
    return dict(zip(a.settings.figure_models, a.settings.style.palette))


def _figure_items(a: Analysis, section: dict) -> dict:
    """The entries of a per-model report section that multi-model figures draw (figure_models order)."""
    return {n: section[n] for n in a.settings.figure_models if n in section}


def _seq_cmap(st: StyleSettings):
    from matplotlib.colors import LinearSegmentedColormap
    return LinearSegmentedColormap.from_list("seq", list(st.sequential))


def _new_figure(st: StyleSettings, *size: float, **kw):
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(*kw.pop("grid", (1, 1)), figsize=size, facecolor=st.surface, **kw)
    return fig, axes


def _grouped_bars(ax, groups: Sequence[str], series: dict[str, Sequence[float]], colours: dict[str, str],
                  st: StyleSettings, width: float = 0.8, labels: bool = False, fmt: str = "{:.2f}") -> None:
    k = len(series)
    w = width / k
    x = np.arange(len(groups))
    for i, (name, values) in enumerate(series.items()):
        vals = [np.nan if v is None else v for v in values]
        bars = ax.bar(x - width / 2 + w * (i + 0.5), vals, w, color=colours[name], label=name,
                      edgecolor=st.surface, linewidth=1.0)
        if labels:
            for b, v in zip(bars, vals):
                if not np.isnan(v):
                    ax.text(b.get_x() + b.get_width() / 2, b.get_height(), fmt.format(v), ha="center",
                            va="bottom", fontsize=6.5, color=st.text_secondary)
    ax.set_xticks(x, groups)


def fig_confusions(a: Analysis):
    st, L = a.settings.style, a.labels
    metrics = _figure_items(a, a.report["metrics"])
    n = len(metrics)
    cols = 3
    rows = math.ceil(n / cols)
    fig, axes = _new_figure(st, 3.2 * cols, 3.0 * rows, grid=(rows, cols))
    axes = np.atleast_1d(axes).ravel()
    cmap = _seq_cmap(st)
    for ax, (name, m) in zip(axes, metrics.items()):
        cm = np.array(m["confusion"], dtype=float)
        norm = cm / cm.sum(axis=1, keepdims=True)
        ax.imshow(norm, cmap=cmap, vmin=0, vmax=1)
        for i in range(len(L)):
            for j in range(len(L)):
                ax.text(j, i, f"{int(cm[i, j])}\n{norm[i, j]:.2f}", ha="center", va="center", fontsize=8,
                        color=st.surface if norm[i, j] > st.dark_cell_threshold else st.text)
        ax.set_xticks(range(len(L)), L, fontsize=7)
        ax.set_yticks(range(len(L)), L, fontsize=7)
        ax.set_xlabel("predicted", fontsize=8, color=st.text_secondary)
        ax.set_ylabel("gold", fontsize=8, color=st.text_secondary)
        ax.set_title(f"{name}\nMacro-F1 {m['macro_f1']:.3f}", fontsize=9, color=st.text)
    for ax in axes[n:]:
        ax.axis("off")
    fig.suptitle("Dev confusion matrices (count, row share = recall), en+hi+bn, 555 rows", fontsize=10, color=st.text)
    fig.tight_layout()
    return fig


def fig_f1_by_lang_class(a: Analysis):
    st, s = a.settings.style, a.settings
    cols = _colours(a)
    panels = ["Macro-F1", *a.labels]
    fig, axes = _new_figure(st, 13, 3.4, grid=(1, len(panels)), sharey=True)
    for ax, panel in zip(axes, panels):
        series = {}
        for name, m in _figure_items(a, a.report["metrics"]).items():
            if panel == "Macro-F1":
                series[name] = [m["per_language"][g]["macro_f1"] for g in s.langs]
            else:
                series[name] = [m["per_language_class"][g][panel]["f1"] for g in s.langs]
        _grouped_bars(ax, list(s.langs), series, cols, st)
        ax.set_title(panel if panel == "Macro-F1" else f"{panel} F1", fontsize=9, color=st.text)
        ax.set_ylim(0, 1)
        _style_axes(ax, st)
    handles, names = axes[0].get_legend_handles_labels()
    fig.legend(handles, names, loc="upper center", ncol=len(names), fontsize=8, frameon=False)
    fig.tight_layout(rect=(0, 0, 1, 0.9))
    return fig


def fig_error_types(a: Analysis):
    st = a.settings.style
    order = [f"{c['true']}->{c['pred']}" for c in a.report["error_cells"][a.settings.primary]]
    cell_colours = dict(zip(order, st.palette))
    names = list(_figure_items(a, a.report["error_cells"]))
    fig, ax = _new_figure(st, 9, 3.6)
    left = np.zeros(len(names))
    for cell in order:
        vals = np.array([next(c["n"] for c in a.report["error_cells"][n] if f"{c['true']}->{c['pred']}" == cell)
                         for n in names], dtype=float)
        bars = ax.barh(names, vals, left=left, color=cell_colours[cell], label=cell, edgecolor=st.surface, linewidth=1.5)
        for b, v in zip(bars, vals):
            if v >= st.min_segment_label:
                ax.text(b.get_x() + v / 2, b.get_y() + b.get_height() / 2, f"{int(v)}", ha="center", va="center",
                        fontsize=7, color=st.surface)
        left += vals
    for y, total in enumerate(left):
        ax.text(total + 2, y, f"{int(total)} errors", va="center", fontsize=7.5, color=st.text_secondary)
    ax.invert_yaxis()
    ax.set_xlabel("dev rows (of 555)")
    ax.set_title("Error types per model (gold -> predicted)", fontsize=10, color=st.text, loc="left")
    ax.legend(ncol=3, fontsize=7.5, frameon=False, loc="lower left", bbox_to_anchor=(0, 1.06))
    _style_axes(ax, st, grid_axis="x")
    fig.tight_layout()
    return fig


def fig_cross_lingual(a: Analysis):
    st, s = a.settings.style, a.settings
    names = list(_figure_items(a, a.report["cross_lingual"]))
    cl = a.report["cross_lingual"]
    others = [g for g in s.langs if g != "en"]
    fig, axes = _new_figure(st, 12, 3.8, grid=(1, 2))
    series = {"all 3 agree": [cl[n]["all_agree"] for n in names], "all 3 correct": [cl[n]["all_correct"] for n in names]}
    _grouped_bars(axes[0], names, series, dict(zip(series, st.palette)), st, labels=True)
    axes[0].set_ylim(0, 1)
    axes[0].set_title("Share of 185 base ids: en/hi/bn predictions", fontsize=9, color=st.text, loc="left")
    series2 = {}
    for g in others:
        series2[f"en right, {g} wrong"] = [cl[n]["pairs"][g]["ref_right_lang_wrong"] for n in names]
    for g in others:
        series2[f"en wrong, {g} right"] = [cl[n]["pairs"][g]["ref_wrong_lang_right"] for n in names]
    _grouped_bars(axes[1], names, series2, dict(zip(series2, st.palette)), st, labels=True, fmt="{:.0f}")
    axes[1].set_title("Base ids where the translation flips correctness vs English", fontsize=9, color=st.text, loc="left")
    axes[1].set_ylabel("base ids")
    for ax in axes:
        ax.tick_params(axis="x", labelrotation=25)
        ax.legend(fontsize=7, frameon=False, loc="upper right")
        _style_axes(ax, st)
    fig.tight_layout()
    return fig


def fig_length_bins(a: Analysis):
    st, s = a.settings.style, a.settings
    cols = _colours(a)
    fig, ax = _new_figure(st, 7.5, 3.6)
    bins = a.report["length_bins"][s.primary]
    x = np.arange(len(bins))
    for name in s.line_models:
        acc = [b["accuracy"] for b in a.report["length_bins"][name]]
        ax.plot(x, acc, color=cols[name], linewidth=2, marker="o", markersize=6, label=name)
    ax.set_xticks(x, [f"{b['bin']}\n{b['n_base']} base ids" for b in bins], fontsize=7.5)
    ax.set_xlabel("English words of the base row (each bin holds the en + hi + bn copies)")
    ax.set_ylabel("accuracy")
    ax.set_ylim(0, 1)
    ax.legend(fontsize=7, frameon=False, loc="lower left")
    ax.set_title("Accuracy by item length (dev)", fontsize=10, color=st.text, loc="left")
    _style_axes(ax, st)
    fig.tight_layout()
    return fig


def fig_row_compare(a: Analysis):
    st, L = a.settings.style, a.labels
    rc = a.report["row_compare"]
    stb = rc["stable_vs_seed_group"]
    a_new, a_old = rc["new"], rc["old"]
    fixed = {lab: sum(v for k, v in rc["fixed_by_old_cell"].items() if k.startswith(lab + "->")) for lab in L}
    broken = {lab: sum(v for k, v in rc["broken_by_new_cell"].items() if k.startswith(lab + "->")) for lab in L}
    fig, axes = _new_figure(st, 11, 3.6, grid=(1, 2), sharey=True)
    s1 = {f"fixed by {a_new}": [fixed[lab] for lab in L], f"broken by {a_new}": [broken[lab] for lab in L]}
    _grouped_bars(axes[0], list(L), s1, dict(zip(s1, st.palette)), st, labels=True, fmt="{:.0f}")
    axes[0].set_title(f"vs {a_old} (same seed): net {rc['net']:+d} rows", fontsize=9, color=st.text, loc="left")
    s2 = {"stable fixes": [stb["stable_fixes_by_gold"][lab] for lab in L],
          "stable breaks": [stb["stable_breaks_by_gold"][lab] for lab in L]}
    _grouped_bars(axes[1], list(L), s2, dict(zip(s2, st.palette)), st, labels=True, fmt="{:.0f}")
    axes[1].set_title(f"vs all {stb['n_old_runs']} seeds of the 4B (all wrong -> right, all right -> wrong)",
                      fontsize=9, color=st.text, loc="left")
    axes[0].set_ylabel("dev rows")
    for ax in axes:
        ax.set_xlabel("gold label")
        ax.legend(fontsize=7.5, frameon=False)
        _style_axes(ax, st)
    fig.tight_layout()
    return fig


def fig_seed_flips(a: Analysis):
    st, s, L = a.settings.style, a.settings, a.labels
    sf = a.report["seed_flips"]
    fig, axes = _new_figure(st, 11, 3.6, grid=(1, 2))
    share = {g: [sf["flip_by_gold_lang"][f"{lab}|{g}"] / max(sf["flip_by_gold"][lab]["n"] / len(s.langs), 1)
                 for lab in L] for g in s.langs}
    _grouped_bars(axes[0], list(L), share, dict(zip(s.langs, st.palette)), st, labels=True)
    axes[0].set_ylim(0, 1)
    axes[0].set_title(f"Share of rows whose 4B prediction differs across seeds ({sf['n_flip']}/{sf['n_rows']})",
                      fontsize=9, color=st.text, loc="left")
    axes[0].set_xlabel("gold label")
    axes[0].legend(fontsize=7.5, frameon=False, title="lang", title_fontsize=7.5)
    first = a.preds[s.seed_group[0]].set_index("id")
    conf = pd.concat([a.preds[m].set_index("id")["max_prob"].reindex(first.index) for m in s.seed_group], axis=1).mean(axis=1)
    flip = first.index.isin(sf["flip_ids"])
    bins = np.linspace(min(s.confidence_bins), 1.0, 21)
    for i, (label, mask) in enumerate((("stable rows", ~flip), ("flipping rows", flip))):
        axes[1].hist(conf[mask], bins=bins, histtype="step", linewidth=2, color=st.palette[i], label=f"{label} (n={mask.sum()})",
                     density=True)
    axes[1].set_xlabel("mean max class probability over the seeds")
    axes[1].set_ylabel("density")
    axes[1].set_title("Flips happen on low-confidence rows", fontsize=9, color=st.text, loc="left")
    axes[1].legend(fontsize=7.5, frameon=False, loc="upper left")
    for ax in axes:
        _style_axes(ax, st)
    fig.tight_layout()
    return fig


def fig_confidence(a: Analysis):
    st, s = a.settings.style, a.settings
    cols = _colours(a)
    fig, axes = _new_figure(st, 11, 3.6, grid=(1, 2))
    bins = a.report["confidence"][s.primary]
    x = np.arange(len(bins))
    for name in s.line_models:
        acc = [np.nan if b["accuracy"] is None or b["n"] < st.min_bin_n else b["accuracy"]
               for b in a.report["confidence"][name]]
        axes[0].plot(x, acc, color=cols[name], linewidth=2, marker="o", markersize=6, label=name)
    axes[0].set_xticks(x, [b["bin"] for b in bins], fontsize=7)
    axes[0].set_xlabel("max class probability")
    axes[0].set_ylabel("accuracy")
    axes[0].set_ylim(0, 1.02)
    axes[0].set_title(f"Accuracy by confidence bin (bins with < {st.min_bin_n} rows not drawn)", fontsize=9,
                      color=st.text, loc="left")
    axes[0].legend(fontsize=7, frameon=False, loc="lower right")
    prim = a.preds[s.primary]
    top = a.report["error_cells"][s.primary][0]
    cell = prim[(prim["label"] == top["true"]) & (prim["pred"] == top["pred"])]
    # an argmax error has p_gold < p_pred and p_gold + p_pred <= 1, so p_gold < 0.5
    axes[1].hist(cell[f"p_{top['true']}"], bins=np.linspace(0, 0.5, 21), color=cols[s.primary],
                 edgecolor=st.surface, linewidth=1)
    axes[1].set_xlabel(f"p_{top['true']} on {top['true']}->{top['pred']} errors")
    axes[1].set_ylabel("rows")
    axes[1].set_title(f"{s.primary}: how close the {len(cell)} {top['true']}->{top['pred']} errors were",
                      fontsize=9, color=st.text, loc="left")
    for ax in axes:
        _style_axes(ax, st)
    fig.tight_layout()
    return fig


def fig_roundtrip(a: Analysis):
    st, s = a.settings.style, a.settings
    rt = a.report["roundtrip"][s.primary]
    langs = [g for g in s.langs if g != "en"]
    bins = [b["bin"] for b in rt["bins"] if b["lang"] == langs[0]]
    series = {g: [b["lost_rate"] if b["n_en_right"] >= st.min_bin_n else None for b in rt["bins"] if b["lang"] == g]
              for g in langs}
    fig, ax = _new_figure(st, 7.5, 3.6)
    _grouped_bars(ax, bins, series, dict(zip(langs, st.palette)), st, labels=True)
    counts = {g: [b["n_en_right"] for b in rt["bins"] if b["lang"] == g] for g in langs}
    ax.set_xticks(range(len(bins)), [f"{b}\n" + " / ".join(f"{g} n={counts[g][i]}" for g in langs)
                                     for i, b in enumerate(bins)], fontsize=7)
    ax.set_xlabel("round-trip chrF (back-translation vs English source); n = rows whose English base is right")
    ax.set_ylabel("share wrong in translation")
    ax.set_ylim(0, 0.6)
    ax.legend(fontsize=7.5, frameon=False, title="lang", title_fontsize=7.5)
    ax.set_title(f"{s.primary}: translation-introduced errors vs fidelity (bins with < {st.min_bin_n} rows not drawn)",
                 fontsize=9, color=st.text, loc="left")
    _style_axes(ax, st)
    fig.tight_layout()
    return fig


def fig_dhoroni(a: Analysis):
    st, s, L = a.settings.style, a.settings, a.labels
    cols = _colours(a)
    dh = _figure_items(a, a.report["dhoroni"])
    fig, axes = _new_figure(st, 12, 7.2, grid=(2, 2))
    ax = axes[0, 0]
    _grouped_bars(ax, list(L), {n: [d["per_class"][lab]["recall"] for lab in L] for n, d in dh.items()}, cols, st)
    ax.set_ylim(0, 1)
    n_against = int((a.dhoroni_gold["label"] == "AGAINST").sum())
    ax.set_title(f"Dhoroni per-class recall (AGAINST n={n_against}: recall 0 for every model)", fontsize=9,
                 color=st.text, loc="left")
    ax.legend(fontsize=6.5, frameon=False, ncol=2, loc="upper right")
    ax = axes[0, 1]
    cm = np.array(dh[s.primary]["confusion"], dtype=float)
    norm = cm / cm.sum(axis=1, keepdims=True)
    ax.imshow(norm, cmap=_seq_cmap(st), vmin=0, vmax=1)
    for i in range(len(L)):
        for j in range(len(L)):
            ax.text(j, i, f"{int(cm[i, j])}\n{norm[i, j]:.2f}", ha="center", va="center", fontsize=8,
                    color=st.surface if norm[i, j] > st.dark_cell_threshold else st.text)
    ax.set_xticks(range(len(L)), L, fontsize=7)
    ax.set_yticks(range(len(L)), L, fontsize=7)
    ax.set_xlabel("predicted", fontsize=8)
    ax.set_ylabel("gold", fontsize=8)
    ax.set_title(f"{s.primary} on Dhoroni (Macro-F1 {dh[s.primary]['macro_f1']:.3f})", fontsize=9, color=st.text, loc="left")
    ax = axes[1, 0]
    logged = [n for n, d in dh.items() if d["truncation_logged"]]
    series = {"truncated": [dh[n]["metrics_truncated"]["accuracy"] if dh[n]["metrics_truncated"] else None for n in logged],
              "not truncated": [dh[n]["metrics_not_truncated"]["accuracy"] if dh[n]["metrics_not_truncated"] else None
                                for n in logged]}
    _grouped_bars(ax, logged, series, dict(zip(series, st.palette)), st, labels=True)
    n_t = dh[s.primary]["metrics_truncated"]["n"] if dh[s.primary].get("metrics_truncated") else 0
    n_nt = dh[s.primary]["metrics_not_truncated"]["n"] if dh[s.primary].get("metrics_not_truncated") else 0
    ax.set_title(f"Accuracy on truncated vs untruncated articles ({s.primary}: {n_t} vs {n_nt})",
                 fontsize=9, color=st.text, loc="left")
    ax.set_ylim(0, 1)
    ax.tick_params(axis="x", labelrotation=20)
    ax.legend(fontsize=7, frameon=False)
    ax = axes[1, 1]
    prim = a.dhoroni[s.primary]
    groups = [("AGAINST rows", prim["label"] == "AGAINST"), ("FAVOUR rows", prim["label"] == "FAVOUR"),
              ("NONE rows", prim["label"] == "NONE")]
    data = [np.log10(np.maximum(prim.loc[m, "p_AGAINST"], s.prob_floor)) for _, m in groups]
    bp = ax.boxplot(data, patch_artist=True, widths=0.5)
    for patch, colour in zip(bp["boxes"], st.palette):
        patch.set_facecolor(colour)
        patch.set_edgecolor(st.text_secondary)
    for med in bp["medians"]:
        med.set_color(st.text)
    ax.set_xticks(range(1, len(groups) + 1), [f"{g} (n={int(m.sum())})" for g, m in groups], fontsize=7.5)
    ax.set_ylabel("log10 p_AGAINST")
    ax.set_title(f"{s.primary}: p_AGAINST by gold class (AUC AGAINST vs rest "
                 f"{_fmt(dh[s.primary]['auc_against_vs_rest'], 2)})", fontsize=9, color=st.text, loc="left")
    for ax in axes.ravel():
        if ax is not axes[0, 1]:
            _style_axes(ax, st)
    fig.tight_layout()
    return fig


FIGURES = {
    "confusions": fig_confusions,
    "f1_by_lang_class": fig_f1_by_lang_class,
    "error_types": fig_error_types,
    "cross_lingual": fig_cross_lingual,
    "length_bins": fig_length_bins,
    "8b_vs_4b": fig_row_compare,
    "seed_flips": fig_seed_flips,
    "confidence": fig_confidence,
    "roundtrip_chrf": fig_roundtrip,
    "dhoroni": fig_dhoroni,
}


# ----------------------------------------------------------------------------------- outputs

def _json_default(o: object):
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        return float(o)
    if isinstance(o, (np.bool_,)):
        return bool(o)
    if o is pd.NA:
        return None
    raise TypeError(f"not JSON serialisable: {type(o).__name__}")


def write_outputs(a: Analysis, figures: bool = True) -> list[Path]:
    """Write JSON, generated tables, the error sample and (optionally) the figures; return the paths."""
    o = a.settings.outputs
    written = []
    for path in (o.json, o.tables_md, o.sample_csv):
        path.parent.mkdir(parents=True, exist_ok=True)
    o.json.write_text(json.dumps(a.report, indent=1, ensure_ascii=False, default=_json_default), encoding="utf-8")
    o.tables_md.write_text(tables_markdown(a) + "\n", encoding="utf-8")
    a.sample.to_csv(o.sample_csv, index=False, encoding="utf-8")
    written += [o.json, o.tables_md, o.sample_csv]
    if figures:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        o.figures_dir.mkdir(parents=True, exist_ok=True)
        for name, make in FIGURES.items():
            fig = make(a)
            path = o.figures_dir / f"{o.figure_prefix}{name}.png"
            fig.savefig(path, dpi=o.dpi, facecolor=a.settings.style.surface)
            plt.close(fig)
            written.append(path)
    return written


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--config", default="configs/error_analysis.yaml")
    p.add_argument("--no-figures", action="store_true")
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    args = parse_args(argv)
    a = build(load_settings(_abs(args.config, ROOT)))
    for path in write_outputs(a, figures=not args.no_figures):
        log.info("wrote %s", path)
    for name, m in a.report["metrics"].items():
        prov = a.report["provenance"][name]
        log.info("%-22s dev Macro-F1 %.4f (matches runs.jsonl: %s)", name, m["macro_f1"], prov["matches_log"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
