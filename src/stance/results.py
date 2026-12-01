"""Results tables: one row per config, generated only from ml_pipeline/runs.jsonl and saved predictions.

Outputs (written by scripts/make_report.py; settings in configs/results.yaml):
  ml_pipeline/results.md         main table (the 555-row selection dev), calibrated variants (cross-fitted),
                                 other dev scopes (not comparable), and what was excluded
  docs/paper/tables/<stem>.md    paper-ready main table + per-class recall (markdown)
  docs/paper/tables/<stem>.tex   the same two tables in booktabs syntax (needs \\usepackage{booktabs})
  the dev Macro-F1 figure        stance.report.plot_dev_macro_f1 over the main-table configs
Records are deduplicated by stance.report.latest_per_seed (one record per (config_id, seed); the LLM
trainer's 'final' line replaces its 'selection' line). Before that dedup, configs/results.yaml `exclude`
drops smoke runs (config keys, run paths), excluded kinds (e.g. 'rescore' checks) and listed run ids (each
with a reason; calibrated records of a listed parent too), so none of them reaches a table, the paper
tables or the figure, and an excluded record never displaces the canonical one of its (config_id, seed).
Calibrated records only ever enter the calibrated block, never the main table. Seeds of a config are
summarised as mean and sample sd (sd only when n >= 2); single-seed values are marked n=1.
A reporting slice (e.g. Dhoroni) comes from the record's dev_slices, else from the run's saved
dev_<slice>_predictions.csv scored against the slice's gold file; anything else is '-'.
"""

from __future__ import annotations

import math
import re
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from stance.config import TRAIN_LANGS, Config
from stance.metrics import evaluate
from stance.report import aggregate, latest_per_seed, plot_dev_macro_f1, usable_runs
from stance.runlog import read_runs
from stance.split_files import load_labelled_split

CALIBRATED = "calibrated"
METRICS = ("macro_f1", "weighted_f1", "balanced_accuracy", "accuracy")
PEFT_NAMES = {"lora": "LoRA", "dora": "DoRA", "pissa": "PiSSA"}
TFIDF_METHODS = {"tfidf_en": "direct", "tfidf_translate_train": "translate-train",
                 "tfidf_translate_test": "translate-test"}
CAL_SCORES = ("nll", "ece")
NAN = float("nan")


# ------------------------------------------------------------------------------- settings

@dataclass(frozen=True)
class ResultsSettings:
    runs_log: str
    runs_dir: str
    out_md: str
    figure: str
    paper_dir: str
    paper_stem: str
    main_dev_n_rows: int
    main_dev_langs: tuple[str, ...]
    main_dev_fingerprint: str
    main_dev_files: Mapping[str, str]
    exclude_config_keys: tuple[str, ...]
    exclude_path_parts: tuple[str, ...]
    exclude_kinds: tuple[str, ...]
    exclude_run_ids: Mapping[str, str]  # run_id -> reason
    slices: Mapping[str, str]
    slice_display: Mapping[str, str]
    family_order: tuple[str, ...]
    display_names: Mapping[str, str]
    decimals: int
    paper_decimals: int


def parse_excluded_run_ids(exclude: Mapping) -> dict[str, str]:
    """`exclude.run_ids` (run_id -> reason) of a results config; ValueError when a reason is empty."""
    raw = exclude["run_ids"] or {}
    if not isinstance(raw, Mapping):
        raise ValueError("exclude.run_ids must map run_id -> reason")
    out = {str(k): " ".join(str(v or "").split()) for k, v in raw.items()}
    missing = sorted(k for k, v in out.items() if not v)
    if missing:
        raise ValueError(f"exclude.run_ids needs a reason for {missing}")
    return out


def load_excluded_run_ids(path: Path) -> dict[str, str]:
    """Only `exclude.run_ids` of configs/results.yaml (for scripts that refuse excluded runs)."""
    raw = yaml.safe_load(Path(path).read_text(encoding="utf-8")) or {}
    return parse_excluded_run_ids(raw["exclude"])


def load_results_settings(path: Path) -> ResultsSettings:
    """Parse configs/results.yaml (KeyError names a missing key, ValueError a run id without a reason)."""
    raw = yaml.safe_load(Path(path).read_text(encoding="utf-8")) or {}
    dev, exc = raw["main_dev"], raw["exclude"]
    return ResultsSettings(
        runs_log=str(raw["runs_log"]), runs_dir=str(raw["runs_dir"]), out_md=str(raw["out_md"]),
        figure=str(raw["figure"]), paper_dir=str(raw["paper_dir"]), paper_stem=str(raw["paper_stem"]),
        main_dev_n_rows=int(dev["n_rows"]), main_dev_langs=tuple(str(g) for g in dev["langs"]),
        main_dev_fingerprint=str(dev["fingerprint"]),
        main_dev_files={str(k): str(v) for k, v in dev["files"].items()},
        exclude_config_keys=tuple(str(k) for k in exc["config_keys"]),
        exclude_path_parts=tuple(str(p).lower() for p in exc["path_parts"]),
        exclude_kinds=tuple(str(k) for k in exc["kinds"] or ()),
        exclude_run_ids=parse_excluded_run_ids(exc),
        slices={str(k): str(v) for k, v in (raw.get("slices") or {}).items()},
        slice_display={str(k): str(v) for k, v in (raw.get("slice_display") or {}).items()},
        family_order=tuple(str(f) for f in raw["family_order"]),
        display_names={str(k): str(v) for k, v in (raw.get("display_names") or {}).items()},
        decimals=int(raw["decimals"]), paper_decimals=int(raw["paper_decimals"]),
    )


# ------------------------------------------------------------------------------- record helpers

@dataclass(frozen=True)
class Stat:
    mean: float
    sd: float  # NaN when n < 2
    n: int


def stat(values: Iterable[float | None]) -> Stat:
    """Mean and sample sd of the finite values (None/NaN ignored); n = how many were used."""
    arr = np.array([float(v) for v in values if v is not None and not math.isnan(float(v))], dtype=float)
    if arr.size == 0:
        return Stat(NAN, NAN, 0)
    return Stat(float(arr.mean()), float(arr.std(ddof=1)) if arr.size > 1 else NAN, int(arr.size))


def kind_of(rec: Mapping) -> str:
    """Record family: 'kind' (encoder, llm-*, calibrated), else the baseline's model name."""
    return str(rec.get("kind") or rec.get("model") or "?")


def _path_parts(path: object) -> list[str]:
    return [p.lower() for p in re.split(r"[\\/]+", str(path)) if p]


def is_excluded(rec: Mapping, settings: ResultsSettings) -> bool:
    """Smoke runs: a config key such as 'limit', or a run path under e.g. runs/smoke."""
    if any(k in (rec.get("config") or {}) for k in settings.exclude_config_keys):
        return True
    paths = [rec.get(k) for k in ("run_dir", "calib_dir", "parent_run_dir") if rec.get(k)]
    return any(set(_path_parts(p)) & set(settings.exclude_path_parts) for p in paths)


def excluded_run_id(rec: Mapping, run_ids: Mapping[str, str]) -> str | None:
    """The listed run id a record belongs to (its own run_id, or its parent's for a calibrated record)."""
    for key in ("run_id", "parent_run_id"):
        value = rec.get(key)
        if value is not None and str(value) in run_ids:
            return str(value)
    return None


def exclusion_of(rec: Mapping, settings: ResultsSettings) -> str | None:
    """Why a record is kept out of every table: 'run_id', 'smoke' or 'kind'; None when it is reported."""
    if excluded_run_id(rec, settings.exclude_run_ids):
        return "run_id"
    if is_excluded(rec, settings):
        return "smoke"
    if kind_of(rec) in settings.exclude_kinds:
        return "kind"
    return None


def on_main_dev(rec: Mapping, settings: ResultsSettings) -> bool:
    """Scored on exactly the selection dev: rows, langs, file hashes and (when logged) fingerprint."""
    dev = rec.get("dev") or {}
    if dev.get("n_rows") != settings.main_dev_n_rows or set(dev.get("langs") or {}) != set(settings.main_dev_langs):
        return False
    if dev.get("fingerprint") and dev["fingerprint"] != settings.main_dev_fingerprint:
        return False
    return not dev.get("files") or dict(dev["files"]) == dict(settings.main_dev_files)


def weighted_f1(metrics: Mapping) -> float:
    """Logged weighted F1, else recomputed from the logged per-class F1 and support (same formula)."""
    if "weighted_f1" in metrics:
        return float(metrics["weighted_f1"])
    per = metrics.get("per_class") or {}
    total = sum(int(v["support"]) for v in per.values())
    return sum(float(v["f1"]) * int(v["support"]) for v in per.values()) / total if total else NAN


def method_of(rec: Mapping, labels: Sequence[str]) -> str:
    cfg, kind = rec.get("config") or {}, kind_of(rec)
    if kind == "majority":
        return "-"
    if kind == "tfidf":
        return TFIDF_METHODS.get(str(cfg.get("variant")), str(cfg.get("variant")))
    if kind == "encoder":
        return "full fine-tune" + (", frozen embeddings" if cfg.get("freeze_embeddings") else "")
    if kind == "llm-zeroshot":
        return "zero-shot prompt"
    if kind == "llm-fewshot":
        return f"{int(cfg.get('few_shot_per_class', 0)) * len(labels)}-shot prompt"
    if kind == "llm-qlora":
        peft = str(cfg.get("peft_method", "lora"))
        name = f"QLoRA {PEFT_NAMES.get(peft, peft)}"
        optimizer = str(cfg.get("optimizer", "adamw"))
        name += "+" if optimizer == "loraplus" else "" if optimizer == "adamw" else f" ({optimizer})"
        return name + (", class-weighted CE" if cfg.get("class_weighted") else "")
    return kind


def train_of(rec: Mapping) -> str:
    """'en+hi+bn+synth (7299)': train langs, synthetic extras and train rows as logged.
    Oversampled runs show unique -> trained rows ('en+hi+bn oversampled (6699 -> 8586)') when the trained
    label counts were logged."""
    train, cfg = rec.get("train") or {}, rec.get("config") or {}
    n_rows = int(train.get("n_rows") or 0)
    if n_rows == 0:
        return "none"
    langs = train.get("langs") or {}
    text = "+".join([g for g in TRAIN_LANGS if g in langs] + sorted(set(langs) - set(TRAIN_LANGS)))
    if cfg.get("extra_train") or cfg.get("synthetic_files"):
        text += "+synth"
    if train.get("role"):
        text += f" {train['role']}"
    if not cfg.get("oversample"):
        return f"{text} ({n_rows})"
    trained = sum(int(v) for v in (train.get("label_counts_trained") or {}).values())
    return f"{text} oversampled ({n_rows}" + (f" -> {trained})" if trained else ")")


def dev_scope(rec: Mapping) -> str:
    dev = rec.get("dev") or {}
    langs = dev.get("langs") or {}
    return f"{dev.get('n_rows')} ({','.join(g for g in TRAIN_LANGS if g in langs)})"


# ------------------------------------------------------------------------------- slices

class SliceScorer:
    """Slice Macro-F1 per record: from dev_slices, else from saved predictions checked against gold."""

    def __init__(self, settings: ResultsSettings, root: Path, cfg: Config) -> None:
        self.settings, self.root, self.cfg = settings, root, cfg
        self._gold: dict[str, pd.DataFrame] = {}
        self.from_files: set[str] = set()  # run_ids whose slice score came from a saved file

    def _gold_frame(self, name: str) -> pd.DataFrame:
        if name not in self._gold:
            self._gold[name] = load_labelled_split(self.root / self.settings.slices[name], self.cfg)
        return self._gold[name]

    def n_rows(self, name: str) -> int:
        return len(self._gold_frame(name))

    def _run_dir(self, rec: Mapping) -> Path | None:
        logged = rec.get("run_dir")
        if logged and Path(logged).is_dir():
            return Path(logged)
        local = self.root / self.settings.runs_dir / str(rec.get("run_id"))
        return local if local.is_dir() else None

    def score_file(self, path: Path, name: str) -> float:
        gold = self._gold_frame(name)
        pred = pd.read_csv(path, encoding="utf-8", dtype=str, keep_default_na=False)
        if set(pred["id"]) != set(gold["id"]) or pred["id"].duplicated().any():
            raise ValueError(f"{path}: ids differ from {self.settings.slices[name]}")
        merged = gold[["id", "label"]].merge(pred[["id", "label", "pred"]], on="id", suffixes=("", "_file"))
        if (merged["label"] != merged["label_file"]).any():
            raise ValueError(f"{path}: gold labels differ from {self.settings.slices[name]}")
        return float(evaluate(merged["label"], merged["pred"], self.cfg.labels)["macro_f1"])

    def score(self, rec: Mapping, name: str) -> float | None:
        logged = ((rec.get("dev_slices") or {}).get(name) or {}).get("metrics")
        if logged:
            return float(logged["macro_f1"])
        run_dir = self._run_dir(rec)
        path = run_dir / f"dev_{name}_predictions.csv" if run_dir else None
        if path is None or not path.exists():
            return None
        self.from_files.add(str(rec.get("run_id")))
        return self.score_file(path, name)


# ------------------------------------------------------------------------------- rows

@dataclass(frozen=True)
class ConfigRow:
    config_id: str
    family: str
    model: str
    name: str
    method: str
    train: str
    dev: str
    seeds: tuple[int, ...]
    run_ids: tuple[str, ...]
    metrics: dict[str, Stat]
    lang_f1: dict[str, Stat]
    recall: dict[str, Stat]
    slices: dict[str, Stat]


@dataclass(frozen=True)
class CalibratedRow:
    config_id: str
    model: str
    parent_name: str
    parent_family: str
    method: str
    seeds: tuple[int, ...]
    run_ids: tuple[str, ...]
    raw: Stat
    cal: Stat
    delta: Stat  # paired per seed: cross-fitted - raw
    lang_f1: dict[str, Stat]
    recall: dict[str, Stat]
    scores: dict[str, tuple[Stat, Stat]]  # nll/ece: (raw, cross-fitted)
    temperature: Stat
    bias: dict[str, Stat]  # free classes only; empty for temperature-only methods
    bias_reference: str  # class whose bias is fixed at 0 ('' when there is no bias)
    slices: dict[str, tuple[Stat, Stat]]  # (raw, calibrated with the full-dev fit)


def _config_name(rec: Mapping) -> str:
    return str((rec.get("config") or {}).get("name") or rec.get("name") or rec.get("config_id"))


def _group(runs: Sequence[Mapping]) -> dict[str, list[Mapping]]:
    groups: dict[str, list[Mapping]] = {}
    for r in runs:
        groups.setdefault(str(r.get("config_id") or r.get("name")), []).append(r)
    for g in groups.values():
        g.sort(key=lambda r: (r.get("seed") is None, r.get("seed")))
    return groups


def config_row(key: str, runs: Sequence[Mapping], labels: Sequence[str], scorer: SliceScorer) -> ConfigRow:
    first, metrics = runs[0], [r["dev"]["metrics"] for r in runs]
    return ConfigRow(
        config_id=key, family=kind_of(first), model=str(first.get("model", "?")), name=_config_name(first),
        method=method_of(first, labels), train=train_of(first), dev=dev_scope(first),
        seeds=tuple(r.get("seed") for r in runs), run_ids=tuple(str(r.get("run_id")) for r in runs),
        metrics={"macro_f1": stat(m["macro_f1"] for m in metrics), "weighted_f1": stat(weighted_f1(m) for m in metrics),
                 "balanced_accuracy": stat(m.get("balanced_accuracy") for m in metrics),
                 "accuracy": stat(m.get("accuracy") for m in metrics)},
        lang_f1={g: stat((m.get("per_language") or {}).get(g, {}).get("macro_f1") for m in metrics) for g in TRAIN_LANGS},
        recall={lab: stat((m.get("per_class") or {}).get(lab, {}).get("recall") for m in metrics) for lab in labels},
        slices={name: stat(scorer.score(r, name) for r in runs) for name in scorer.settings.slices},
    )


def calibrated_row(key: str, runs: Sequence[Mapping], labels: Sequence[str], parents: Mapping[str, Mapping],
                   slice_names: Sequence[str]) -> CalibratedRow:
    first = runs[0]
    parent = parents.get(str(first.get("parent_run_id")), {})
    raw = [r["uncalibrated"]["dev"]["macro_f1"] for r in runs]
    cal = [r["dev"]["metrics"]["macro_f1"] for r in runs]
    cm = [r["dev"]["metrics"] for r in runs]

    def scores(name: str) -> tuple[Stat, Stat]:
        dev = [r["calibration_scores"]["dev"] for r in runs]
        return stat(d["uncalibrated"][name] for d in dev), stat(d["crossfit"][name] for d in dev)

    def slice_pair(name: str) -> tuple[Stat, Stat]:
        sl = [(r.get("dev_slices") or {}).get(name) or {} for r in runs]
        return (stat((s.get("uncalibrated_metrics") or {}).get("macro_f1") for s in sl),
                stat((s.get("metrics") or {}).get("macro_f1") for s in sl))

    fitted = [r.get("fitted_params") or {} for r in runs]
    reference = str((first.get("config") or {}).get("bias_reference", ""))
    bias_labels = [lab for lab in labels if lab != reference] if "bias" in str(first.get("method")) else []
    return CalibratedRow(
        config_id=key, model=str(first.get("model", "?")),
        parent_name=_config_name(parent) if parent else str(first.get("name", "")).split(" | ")[0],
        parent_family=kind_of(parent) if parent else str((first.get("config") or {}).get("parent_kind", "?")),
        method=str(first.get("method")), seeds=tuple(r.get("seed") for r in runs),
        run_ids=tuple(str(r.get("run_id")) for r in runs),
        raw=stat(raw), cal=stat(cal), delta=stat(c - r for c, r in zip(cal, raw)),
        lang_f1={g: stat((m.get("per_language") or {}).get(g, {}).get("macro_f1") for m in cm) for g in TRAIN_LANGS},
        recall={lab: stat((m.get("per_class") or {}).get(lab, {}).get("recall") for m in cm) for lab in labels},
        scores={name: scores(name) for name in CAL_SCORES},
        temperature=stat(f.get("temperature") for f in fitted),
        bias={lab: stat((f.get("bias") or {}).get(lab) for f in fitted) for lab in bias_labels},
        bias_reference=reference if bias_labels else "",
        slices={name: slice_pair(name) for name in slice_names},
    )


@dataclass
class Collected:
    main: list[ConfigRow]
    other: list[ConfigRow]
    calibrated: list[CalibratedRow]
    main_records: list[dict]
    counts: dict[str, int]
    slice_from_files: set[str]
    skipped_kinds: dict[str, int]  # records without dev metrics, by kind (e.g. 'rescore' checks)
    excluded_run_ids: dict[str, int]  # every listed run id -> records in the log that belong to it


def _family_key(settings: ResultsSettings, family: str) -> int:
    return settings.family_order.index(family) if family in settings.family_order else len(settings.family_order)


def collect(runs: Sequence[dict], settings: ResultsSettings, cfg: Config, root: Path) -> Collected:
    """Split deduplicated records into main / other-dev / calibrated config rows."""
    usable, n_unusable = usable_runs(runs)
    usable_ids = {id(r) for r in usable}
    skipped_kinds: dict[str, int] = {}
    for r in runs:
        if id(r) not in usable_ids:
            skipped_kinds[kind_of(r)] = skipped_kinds.get(kind_of(r), 0) + 1
    why = [exclusion_of(r, settings) for r in usable]  # before the dedup: an excluded record never wins a seed
    kept, n_dup = latest_per_seed([r for r, w in zip(usable, why) if w is None])
    listed = {rid: 0 for rid in settings.exclude_run_ids}
    for r in runs:
        rid = excluded_run_id(r, settings.exclude_run_ids)
        if rid:
            listed[rid] += 1
    calibrated = [r for r in kept if kind_of(r) == CALIBRATED]
    plain = [r for r in kept if kind_of(r) != CALIBRATED]
    main = [r for r in plain if on_main_dev(r, settings)]
    other = [r for r in plain if not on_main_dev(r, settings)]
    scorer = SliceScorer(settings, root, cfg)
    labels = list(cfg.labels)

    def rows(records: list[dict]) -> list[ConfigRow]:
        out = [config_row(k, g, labels, scorer) for k, g in _group(records).items()]
        return sorted(out, key=lambda r: (_family_key(settings, r.family), r.model, r.name, r.dev))

    parents = {str(r.get("run_id")): r for r in plain}
    cal_rows = [calibrated_row(k, g, labels, parents, list(settings.slices)) for k, g in _group(calibrated).items()]
    cal_rows.sort(key=lambda r: (_family_key(settings, r.parent_family), r.model, r.parent_name, r.method))
    counts = {"records": len(runs), "unusable": n_unusable, "smoke_excluded": why.count("smoke"),
              "kind_excluded": why.count("kind"), "run_id_excluded": why.count("run_id"),
              "duplicates_ignored": n_dup, "main": len(main), "other": len(other), "calibrated": len(calibrated)}
    main_rows, other_rows = rows(main), rows(other)
    return Collected(main_rows, other_rows, cal_rows, main, counts, set(scorer.from_files), skipped_kinds, listed)


# ------------------------------------------------------------------------------- formatting

def fmt(s: Stat, d: int, *, mark_single: bool = False, n_total: int | None = None, plus_minus: str = "+-",
        single_mark: str = " (n=1)") -> str:
    """'0.7216 +- 0.0101' (n >= 2), '0.7591 (n=1)' when marked, '-' when missing; '(k/n)' if partial."""
    if s.n == 0:
        return "-"
    text = f"{s.mean:.{d}f}"
    if s.n >= 2:
        text += f" {plus_minus} {s.sd:.{d}f}"
    elif mark_single:
        text += single_mark
    if n_total is not None and s.n < n_total:
        text += f" ({s.n}/{n_total})"
    return text


def _cell(text: object) -> str:
    return str(text).replace("|", "/")


def _md_table(head: Sequence[str], rows: Iterable[Sequence[object]]) -> list[str]:
    return (["| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
            + ["| " + " | ".join(_cell(c) for c in row) + " |" for row in rows])


def _seeds(seeds: Sequence[object]) -> str:
    return f"{len(seeds)} ({','.join(str(s) for s in seeds)})"


def _config_table(rows: Sequence[ConfigRow], labels: Sequence[str], slices: Sequence[str], d: int,
                  with_dev: bool) -> list[str]:
    head = ["Model", "Method", "Train data (rows)"] + (["Dev rows (langs)"] if with_dev else []) + [
        "Seeds", "Dev Macro-F1", "Weighted-F1", "Bal. acc", "Acc"]
    head += [f"Macro-F1 {g}" for g in TRAIN_LANGS] + [f"Recall {lab}" for lab in labels]
    head += [f"{name} Macro-F1" for name in slices] + ["config_id", "Run ids"]
    body = []
    for r in rows:
        n = len(r.seeds)
        cells = [r.model, r.method, r.train] + ([r.dev] if with_dev else []) + [_seeds(r.seeds)]
        cells.append(fmt(r.metrics["macro_f1"], d, mark_single=True))
        cells += [fmt(r.metrics[m], d) for m in METRICS[1:]]
        cells += [fmt(r.lang_f1[g], d) for g in TRAIN_LANGS] + [fmt(r.recall[lab], d) for lab in labels]
        cells += [fmt(r.slices[name], d, n_total=n) for name in slices]
        cells += [r.config_id, ", ".join(f"s{s}: {i}" for s, i in zip(r.seeds, r.run_ids))]
        body.append(cells)
    return _md_table(head, body)


def _arrow(pair: tuple[Stat, Stat], d: int) -> str:
    return "-" if pair[0].n == 0 else f"{fmt(pair[0], d)} -> {fmt(pair[1], d)}"


def _calibrated_table(rows: Sequence[CalibratedRow], labels: Sequence[str], slices: Sequence[str], d: int) -> list[str]:
    head = ["Parent config", "Model", "Calibration", "Seeds", "Raw dev Macro-F1", "Cross-fitted Macro-F1",
            "Paired delta (cal - raw)"] + [f"Macro-F1 {g}" for g in TRAIN_LANGS]
    head += [f"Recall {lab}" for lab in labels] + ["NLL raw -> cal", "ECE raw -> cal", "Temperature (full dev)",
                                                   "Bias (full dev)"]
    head += [f"{name} Macro-F1 raw -> cal" for name in slices] + ["config_id", "Run ids"]
    body = []
    for r in rows:
        bias = ", ".join(f"{lab} {fmt(s, 2)}" for lab, s in r.bias.items() if s.n)
        bias = f"{bias} ({r.bias_reference} 0)" if bias else "-"
        cells = [r.parent_name, r.model, r.method, _seeds(r.seeds), fmt(r.raw, d, mark_single=True),
                 fmt(r.cal, d, mark_single=True), fmt(r.delta, d)]
        cells += [fmt(r.lang_f1[g], d) for g in TRAIN_LANGS] + [fmt(r.recall[lab], d) for lab in labels]
        cells += [_arrow(r.scores["nll"], d), _arrow(r.scores["ece"], d), fmt(r.temperature, 3), bias]
        cells += [_arrow(r.slices[name], d) for name in slices]
        cells += [r.config_id, ", ".join(f"s{s}: {i}" for s, i in zip(r.seeds, r.run_ids))]
        body.append(cells)
    return _md_table(head, body)


def render_results_md(c: Collected, settings: ResultsSettings, labels: Sequence[str], figure: str | None) -> str:
    d, slices = settings.decimals, list(settings.slices)
    n_items = settings.main_dev_n_rows // max(len(settings.main_dev_langs), 1)
    out = [
        "# Dev results (generated by scripts/make_report.py from ml_pipeline/runs.jsonl and saved predictions; "
        "do not edit)",
        "",
        f"Dev = the selection set: {settings.main_dev_n_rows} rows = {n_items} English held-out items "
        f"({'/'.join(settings.main_dev_langs)} copies; hi/bn are IndicTrans2 translations). Not test scores. "
        "The parent runs were early-stopped (and the kept encoder checkpoints chosen) on this same dev, so every "
        "number here is optimistic.",
        "One row per config. Dev Macro-F1 is mean +- sample sd over seeds when n >= 2, else the single value "
        "marked (n=1). Single-seed rows cannot show seed noise; paired bootstrap intervals over base ids are in "
        "ml_pipeline/comparisons.md (scripts/compare_runs.py). Weighted-F1 of records logged before that field "
        "existed is recomputed from their logged per-class F1 and support (same formula).",
    ]
    for name, path in settings.slices.items():
        out.append(f"{name}: reporting-only slice ({path}); never used for selection. A '(k/n)' suffix means only "
                   "k of the config's n seeds have a score.")
    out += ["", f"## Main table: selection dev ({settings.main_dev_n_rows} rows)", ""]
    out += _config_table(c.main, labels, slices, d, with_dev=False) if c.main else ["No runs on this dev yet."]
    out += ["", "## Calibrated variants (K-fold cross-fitted on the same dev; scripts/calibrate_runs.py)", "",
            "Cross-fitted Macro-F1 is honest for the calibration step only. Temperature alone never changes a "
            "decision, so its Macro-F1 equals the raw one. Slice columns apply the full-dev fit (never fitted on "
            "the slice). Temperature and bias are the full-dev fit (mean over seeds).", ""]
    out += _calibrated_table(c.calibrated, labels, slices, d) if c.calibrated else ["No calibrated records."]
    out += ["", "## Other dev scopes (different dev rows; not comparable with the main table)", ""]
    out += _config_table(c.other, labels, slices, d, with_dev=True) if c.other else ["None."]
    k = c.counts
    kinds = ", ".join(f"{name} {n}" for name, n in sorted(c.skipped_kinds.items()))
    excluded_kinds = "/".join(settings.exclude_kinds) or "none"
    out += ["", "## Bookkeeping", "",
            f"- {k['records']} records read; {k['unusable']} without dev metrics skipped"
            f"{f' ({kinds})' if kinds else ''}; {k['smoke_excluded']} smoke "
            f"records excluded; {k['kind_excluded']} record(s) of excluded kinds ({excluded_kinds}) excluded; "
            f"{k['run_id_excluded']} record(s) excluded by run id; {k['duplicates_ignored']} older duplicate(s) of a "
            "(config_id, seed) ignored (latest kept).",
            f"- Records used: main {k['main']}, calibrated {k['calibrated']}, other dev scopes {k['other']}."]
    if settings.exclude_run_ids:
        out.append("- Run ids excluded from every table and the figure (configs/results.yaml exclude.run_ids; the "
                   "records stay in runs.jsonl; calibrated records of a listed parent are dropped too):")
        for rid, reason in settings.exclude_run_ids.items():
            n = c.excluded_run_ids.get(rid, 0)
            found = f"{n} record(s) in the log" if n else "not in the log"
            out.append(f"  - {rid} ({found}): {reason}")
    if c.slice_from_files:
        out.append("- Slice scores computed from saved predictions (no dev_slices in the record): "
                   + ", ".join(sorted(c.slice_from_files)) + ".")
    if figure:
        out += ["", f"Figure: {figure} (main-table configs)"]
    return "\n".join(out) + "\n"


# ------------------------------------------------------------------------------- paper tables

_TEX = {"\\": r"\textbackslash{}", "&": r"\&", "%": r"\%", "$": r"\$", "#": r"\#", "_": r"\_", "{": r"\{",
        "}": r"\}", "~": r"\textasciitilde{}", "^": r"\textasciicircum{}",
        "<": r"\textless{}", ">": r"\textgreater{}"}  # bare < > print as other glyphs in OT1 text mode


def tex_escape(text: object) -> str:
    return "".join(_TEX.get(ch, ch) for ch in str(text))


@dataclass(frozen=True)
class _Style:
    pm: str
    single: str
    missing: str
    esc: Callable[[object], str]


_MD = _Style("+-", " (n=1)", "-", str)
_LATEX = _Style(r"$\pm$", r"$^{\dagger}$", "--", tex_escape)


def _slice_title(settings: ResultsSettings, name: str) -> str:
    return settings.slice_display.get(name, name)


def _paper_rows(c: Collected, settings: ResultsSettings, labels: Sequence[str], st: _Style) -> list[tuple[str, list[str]]]:
    """(family, cells) per main row: model, method, train, seeds, 4 metrics, en/hi/bn, slices, recalls."""
    d = settings.paper_decimals

    def f(s: Stat, **kw) -> str:
        return st.missing if s.n == 0 else fmt(s, d, plus_minus=st.pm, **kw)

    rows = []
    for r in c.main:
        n = len(r.seeds)
        cells = [st.esc(settings.display_names.get(r.model, r.model)), st.esc(r.method), st.esc(r.train), str(n)]
        cells.append(f(r.metrics["macro_f1"], mark_single=True, single_mark=st.single))
        cells += [f(r.metrics[m]) for m in METRICS[1:]] + [f(r.lang_f1[g]) for g in TRAIN_LANGS]
        cells += [f(r.slices[name], n_total=n) for name in settings.slices]
        cells += [f(r.recall[lab]) for lab in labels]
        rows.append((r.family, cells))
    return rows


def _paper_caption(settings: ResultsSettings, slice_rows: Mapping[str, int], st: _Style) -> str:
    n_items = settings.main_dev_n_rows // max(len(settings.main_dev_langs), 1)
    slices = "".join(f" {st.esc(_slice_title(settings, k))}: Macro-F1 on a reporting-only proxy slice ({v} rows); "
                     "(k/n) = k of n seeds scored." for k, v in slice_rows.items())
    return (f"Dev results ({settings.main_dev_n_rows} rows: {n_items} English held-out items and their IndicTrans2 "
            f"Hindi and Bengali translations). Mean {st.pm} sample sd over seeds;{st.single} single seed. "
            f"en/hi/bn: per-language Macro-F1.{slices} The same dev was used for early stopping and checkpoint "
            "selection, so values are optimistic.")


def render_paper_md(c: Collected, settings: ResultsSettings, labels: Sequence[str], slice_rows: Mapping[str, int]) -> str:
    rows = _paper_rows(c, settings, labels, _MD)
    k = 4 + len(METRICS) + len(TRAIN_LANGS) + len(settings.slices)
    head = ["Model", "Method", "Train data (rows)", "Seeds", "Macro-F1", "Weighted-F1", "Bal. acc", "Acc"]
    head += list(TRAIN_LANGS) + [_slice_title(settings, s) for s in settings.slices]
    out = ["<!-- Generated by scripts/make_report.py from ml_pipeline/runs.jsonl; do not edit. -->", "",
           "## Table 1. Main results", "", _paper_caption(settings, slice_rows, _MD), ""]
    out += _md_table(head, [cells[:k] for _, cells in rows])
    out += ["", "## Table 2. Per-class recall", ""]
    out += _md_table(["Model", "Method", "Train data (rows)", "Seeds"] + [f"Recall {lab}" for lab in labels],
                     [cells[:4] + cells[k:] for _, cells in rows])
    return "\n".join(out) + "\n"


def _tex_tabular(head: Sequence[str], rows: Sequence[tuple[str, list[str]]], align: str) -> list[str]:
    out = [rf"\begin{{tabular}}{{{align}}}", r"\toprule", " & ".join(head) + r" \\", r"\midrule"]
    prev = None
    for family, cells in rows:
        if prev is not None and family != prev:
            out.append(r"\midrule")
        out.append(" & ".join(cells) + r" \\")
        prev = family
    return out + [r"\bottomrule", r"\end{tabular}"]


def render_paper_tex(c: Collected, settings: ResultsSettings, labels: Sequence[str], slice_rows: Mapping[str, int]) -> str:
    rows = _paper_rows(c, settings, labels, _LATEX)
    k = 4 + len(METRICS) + len(TRAIN_LANGS) + len(settings.slices)
    head = ["Model", "Method", "Train data (rows)", "Seeds", "Macro-F1", "W-F1", r"Bal.\ acc.", "Acc."]
    head += list(TRAIN_LANGS) + [tex_escape(_slice_title(settings, s)) for s in settings.slices]
    main = [(f, cells[:k]) for f, cells in rows]
    recall = [(f, cells[:4] + cells[k:]) for f, cells in rows]
    out = ["% Generated by scripts/make_report.py from ml_pipeline/runs.jsonl; do not edit.",
           r"% Requires \usepackage{booktabs}.", "",
           r"\begin{table*}[t]", r"\centering", r"\small", r"\setlength{\tabcolsep}{3pt}"]
    out += _tex_tabular(head, main, "lll" + "r" * (k - 3))
    out += [rf"\caption{{{_paper_caption(settings, slice_rows, _LATEX)}}}", r"\label{tab:main-results}",
            r"\end{table*}", "", r"\begin{table}[t]", r"\centering", r"\small", r"\setlength{\tabcolsep}{3pt}"]
    out += _tex_tabular(["Model", "Method", "Train data (rows)", "Seeds"] + [f"Recall {tex_escape(lab)}" for lab in labels],
                        recall, "lll" + "r" * (1 + len(labels)))
    out += [r"\caption{Per-class recall on the dev rows of Table~\ref{tab:main-results} "
            r"(mean $\pm$ sample sd over seeds).}", r"\label{tab:per-class-recall}", r"\end{table}"]
    return "\n".join(out) + "\n"


# ------------------------------------------------------------------------------- write

def write_results(settings: ResultsSettings, cfg: Config, root: Path) -> dict:
    """Read runs.jsonl, write results.md, the paper tables and the figure; return a summary."""
    collected = collect(read_runs(root / settings.runs_log), settings, cfg, root)
    labels = list(cfg.labels)
    fig_path = root / settings.figure
    wrote_fig = plot_dev_macro_f1(aggregate(collected.main_records), fig_path)
    out_md = root / settings.out_md
    try:
        fig_ref = fig_path.relative_to(out_md.parent).as_posix() if wrote_fig else None
    except ValueError:
        fig_ref = fig_path.as_posix() if wrote_fig else None
    out_md.parent.mkdir(parents=True, exist_ok=True)
    out_md.write_text(render_results_md(collected, settings, labels, fig_ref), encoding="utf-8")
    scorer = SliceScorer(settings, root, cfg)
    slice_rows = {name: scorer.n_rows(name) for name in settings.slices}
    paper = root / settings.paper_dir
    paper.mkdir(parents=True, exist_ok=True)
    (paper / f"{settings.paper_stem}.md").write_text(render_paper_md(collected, settings, labels, slice_rows),
                                                      encoding="utf-8")
    (paper / f"{settings.paper_stem}.tex").write_text(render_paper_tex(collected, settings, labels, slice_rows),
                                                       encoding="utf-8")
    return {"counts": collected.counts, "main_configs": len(collected.main), "other_configs": len(collected.other),
            "calibrated_configs": len(collected.calibrated), "figure": str(fig_path) if wrote_fig else None,
            "out_md": str(out_md), "paper": [str(paper / f"{settings.paper_stem}.{e}") for e in ("md", "tex")]}
