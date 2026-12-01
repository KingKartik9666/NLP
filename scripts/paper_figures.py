"""Figures for the IEEE paper, generated only from logged artefacts (CPU only; fits and scores nothing).

    python -X utf8 scripts/paper_figures.py                        # every figure
    python -X utf8 scripts/paper_figures.py --only main_results    # one figure (repeatable flag)

Settings: configs/paper_figures.yaml; run-record rules (runs log, selection dev, exclusions) come from
configs/results.yaml, the same as the results tables. Outputs in docs/paper/figures/ (only fig_* files,
fig_values.json and captions.md are written; nothing else there is touched):
  fig_data_balance   class counts and shares per data split (counted from the CSVs; test = row counts only)
  fig_main_results   dev Macro-F1 per model, all rows and en/hi/bn, L1 band + acceptance line (runs.jsonl)
  fig_imbalance      per-class dev recall of L1 (seed 42, seed mean), B1, B2, L3 and the 8B (runs.jsonl)
  fig_confusion_8b   row-normalised dev confusion matrices of the deployed 8B run (saved predictions vs gold)
  fig_method         method diagram with the serving path; its numbers come from the data files and the
                     run's llm_config.yaml
  fig_values.json    every plotted number, with its source files and run ids
  captions.md        one line per figure naming its data source (files + run ids)
Records: configs/results.yaml exclusions (smoke runs, excluded kinds such as 'rescore', listed run ids),
calibrated and other derived records (kind 'calibrated' or a parent_run_id) are dropped first, then the LAST
record per run id is kept (an LLM trainer's 'final' line replaces its 'selection' line). Only records
scored on exactly the selection dev (rows, languages, file hashes, fingerprint) are plotted; two run ids for
one (config, seed) raise. Labelled files pass stance.split_files.assert_eval_slice, so holdout*/test* files
and the AISoMe test directory are refused. Before a figure is saved it is checked: no text below the minimum
font size, outside the canvas or overlapping another text, and no diagram text outside its box (ValueError
otherwise, nothing written). Output is deterministic: no timestamps in the PDF metadata, fixed fonts.
"""

from __future__ import annotations

import argparse
import json
import logging
import math
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import yaml  # noqa: E402
from matplotlib.figure import Figure  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Patch, Rectangle  # noqa: E402
from matplotlib.text import Text  # noqa: E402

from stance.config import Config, load_config  # noqa: E402
from stance.metrics import evaluate  # noqa: E402
from stance.results import CALIBRATED, ResultsSettings, Stat, exclusion_of, kind_of, load_results_settings  # noqa: E402
from stance.results import on_main_dev, stat  # noqa: E402
from stance.runlog import read_runs  # noqa: E402
from stance.split_files import assert_eval_slice, file_sha256, load_labelled_split, load_split_frames  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
FIGURES = ("data_balance", "main_results", "imbalance", "confusion", "method")
log = logging.getLogger("paper_figures")
NOTE_BOX = {"boxstyle": "square,pad=0.12", "fc": "#ffffff", "ec": "none"}  # keeps grid/band lines off note text


# ----------------------------------------------------------------------------------- settings

@dataclass(frozen=True)
class Style:
    font_family: str
    font_size: float
    title_size: float
    min_font_size: float
    single_width_in: float
    double_width_in: float
    text_color: str
    muted_color: str
    axis_color: str
    grid_color: str
    class_colors: Mapping[str, str]
    lang_colors: Mapping[str, str]
    lang_markers: Mapping[str, str]
    marker_size: float
    marker_edge: str
    overall_color: str
    overall_marker: str
    overall_marker_size: float
    band_color: str
    connector_color: str
    hidden_color: str
    hidden_hatch_color: str
    confusion_cmap: str
    confusion_text_switch: float

    def width(self, name: str) -> float:
        """'single' -> IEEE column width, 'double' -> text width (inches)."""
        return {"single": self.single_width_in, "double": self.double_width_in}[name]


def parse_style(s: Mapping) -> Style:
    """Typed style; a missing key raises KeyError naming it."""
    return Style(
        font_family=str(s["font_family"]), font_size=float(s["font_size"]), title_size=float(s["title_size"]),
        min_font_size=float(s["min_font_size"]), single_width_in=float(s["single_width_in"]),
        double_width_in=float(s["double_width_in"]), text_color=str(s["text_color"]),
        muted_color=str(s["muted_color"]), axis_color=str(s["axis_color"]), grid_color=str(s["grid_color"]),
        class_colors=dict(s["class_colors"]), lang_colors=dict(s["lang_colors"]),
        lang_markers=dict(s["lang_markers"]), marker_size=float(s["marker_size"]),
        marker_edge=str(s["marker_edge"]), overall_color=str(s["overall_color"]),
        overall_marker=str(s["overall_marker"]), overall_marker_size=float(s["overall_marker_size"]),
        band_color=str(s["band_color"]), connector_color=str(s["connector_color"]),
        hidden_color=str(s["hidden_color"]), hidden_hatch_color=str(s["hidden_hatch_color"]),
        confusion_cmap=str(s["confusion_cmap"]), confusion_text_switch=float(s["confusion_text_switch"]),
    )


@dataclass(frozen=True)
class Context:
    """Everything a figure builder reads: raw YAML sections, typed style, label config, results rules."""
    raw: Mapping
    style: Style
    cfg: Config
    results: ResultsSettings
    root: Path


def load_context(config_path: Path, root: Path) -> Context:
    raw = yaml.safe_load(Path(config_path).read_text(encoding="utf-8")) or {}
    return Context(raw=raw, style=parse_style(raw["style"]), cfg=load_config(root / raw["base_config"]),
                   results=load_results_settings(root / raw["results_config"]), root=root)


# ----------------------------------------------------------------------------------- run records

def config_name(rec: Mapping) -> str:
    """Logged config name (record config.name), else the record name (baselines)."""
    return str((rec.get("config") or {}).get("name") or rec.get("name") or rec.get("config_id"))


def is_training_record(rec: Mapping, settings: ResultsSettings) -> bool:
    """Not excluded by configs/results.yaml, not calibrated and not derived from another run."""
    return (exclusion_of(rec, settings) is None and kind_of(rec) != CALIBRATED
            and rec.get("parent_run_id") is None)


def last_per_run_id(records: Iterable[Mapping]) -> list[Mapping]:
    """The last record of every run id, in order of first appearance."""
    last: dict[str, Mapping] = {}
    for rec in records:
        last[str(rec.get("run_id"))] = rec
    return list(last.values())


def has_dev_metrics(rec: Mapping) -> bool:
    return "macro_f1" in ((rec.get("dev") or {}).get("metrics") or {})


def dev_records(records: Sequence[Mapping], settings: ResultsSettings) -> dict[str, list[Mapping]]:
    """config name -> its training records on the selection dev (last per run id), sorted by seed."""
    kept = last_per_run_id(r for r in records if is_training_record(r, settings))
    out: dict[str, list[Mapping]] = {}
    for rec in kept:
        if has_dev_metrics(rec) and on_main_dev(rec, settings):
            out.setdefault(config_name(rec), []).append(rec)
    for name, group in out.items():
        seeds = [r.get("seed") for r in group]
        dup = sorted({str(s) for s in seeds if seeds.count(s) > 1})
        if dup:
            raise ValueError(f"{name}: several run ids for seed(s) {dup}; list the duplicate run id in "
                             "configs/results.yaml exclude.run_ids")
        group.sort(key=lambda r: (r.get("seed") is None, r.get("seed") or 0, str(r.get("run_id"))))
    return out


def check_dev_files(settings: ResultsSettings, dev_dir: Path) -> None:
    """The dev files on disk must be the ones the selection dev of configs/results.yaml names."""
    for name, sha in settings.main_dev_files.items():
        found = file_sha256(dev_dir / name)
        if found != sha:
            raise ValueError(f"{dev_dir / name}: sha256 {found[:12]} != configs/results.yaml {sha[:12]}")


def strict_stat(values: Sequence[object]) -> Stat:
    """Mean and sample sd (sd only for n >= 2); a missing or non-finite value raises (never dropped)."""
    vals = [float(v) for v in values]  # type: ignore[arg-type]
    if not vals or any(not math.isfinite(v) for v in vals):
        raise ValueError(f"need finite values, got {list(values)}")
    return stat(vals)


# ----------------------------------------------------------------------------------- main results rows

@dataclass(frozen=True)
class ResultRow:
    label: str
    section: str
    status: str                       # 'plotted' or 'pending'
    configs: tuple[str, ...]          # candidates named in the YAML
    config: str = ""                  # the plotted config
    model: str = ""
    run_ids: tuple[str, ...] = ()
    seeds: tuple[object, ...] = ()
    overall: Stat | None = None
    per_lang: Mapping[str, Stat] = field(default_factory=dict)
    emphasis: bool = False


def _row_stats(records: Sequence[Mapping], langs: Sequence[str]) -> tuple[Stat, dict[str, Stat]]:
    metrics = [r["dev"]["metrics"] for r in records]
    per_lang = {g: strict_stat([m["per_language"][g]["macro_f1"] for m in metrics]) for g in langs}
    return strict_stat([m["macro_f1"] for m in metrics]), per_lang


def result_row(spec: Mapping, section: str, by_config: Mapping[str, Sequence[Mapping]], langs: Sequence[str],
               display: Mapping[str, str]) -> ResultRow:
    """One row from a YAML spec. A listed config without records raises, unless `when_missing: pending`
    and none of its configs has a record yet. Several configs need `pick: best_mean`."""
    configs = tuple(str(c) for c in spec["configs"])
    emphasis = bool(spec.get("emphasis", False))
    missing = [c for c in configs if c not in by_config]
    if len(missing) == len(configs) and spec.get("when_missing") == "pending":
        return ResultRow(str(spec["label"]).format(model="?"), section, "pending", configs, emphasis=emphasis)
    if missing:
        raise ValueError(f"no plottable records for config(s) {missing}")
    if len(configs) > 1 and spec.get("pick") != "best_mean":
        raise ValueError(f"{list(configs)}: several configs need pick: best_mean")
    scored = [(c, *_row_stats(by_config[c], langs)) for c in configs]
    config, overall, per_lang = max(scored, key=lambda t: t[1].mean)
    recs = by_config[config]
    model = str(recs[0].get("model", "?"))
    return ResultRow(label=str(spec["label"]).format(model=display.get(model, model)), section=section,
                     status="plotted", configs=configs, config=config, model=model,
                     run_ids=tuple(str(r["run_id"]) for r in recs), seeds=tuple(r.get("seed") for r in recs),
                     overall=overall, per_lang=per_lang, emphasis=emphasis)


def result_rows(sec: Mapping, by_config: Mapping[str, Sequence[Mapping]], langs: Sequence[str],
                display: Mapping[str, str]) -> list[ResultRow]:
    return [result_row(spec, str(s["title"]), by_config, langs, display)
            for s in sec["sections"] for spec in s["rows"]]


@dataclass(frozen=True)
class Reference:
    config: str
    run_ids: tuple[str, ...]
    overall: Stat
    margin: float

    @property
    def threshold(self) -> float:
        return self.overall.mean + self.margin


def acceptance_margin(stats_cfg: Mapping) -> float:
    """Single-seed acceptance: gain > seed-noise margin AND > absolute margin, i.e. > the larger one."""
    acc = stats_cfg["acceptance"]
    return max(float(acc["min_gain_seed_noise"]), float(acc["min_gain_abs"]))


def reference_of(config: str, by_config: Mapping[str, Sequence[Mapping]], margin: float) -> Reference:
    recs = by_config.get(config)
    if not recs or len(recs) < 2:
        raise ValueError(f"reference {config}: needs >= 2 seeds for a mean +- sd band")
    return Reference(config, tuple(str(r["run_id"]) for r in recs),
                     strict_stat([r["dev"]["metrics"]["macro_f1"] for r in recs]), margin)


def off_scale(row: ResultRow, lo: float, hi: float) -> bool:
    """True when every value of a plotted row lies below the axis; a row only partly outside raises."""
    if row.status != "plotted" or row.overall is None:
        return False
    vals = [row.overall.mean, *(s.mean for s in row.per_lang.values())]
    if all(v < lo for v in vals):
        return True
    if any(v < lo or v > hi for v in vals):
        raise ValueError(f"{row.label}: values {vals} partly outside the axis {lo}..{hi}; widen x_range")
    return False


# ----------------------------------------------------------------------------------- imbalance rows

@dataclass(frozen=True)
class RecallRow:
    label: str
    config: str
    run_ids: tuple[str, ...]
    seeds: tuple[object, ...]
    recall: Mapping[str, Stat]
    reference: bool = False
    emphasis: bool = False
    separate: bool = False


def recall_row(spec: Mapping, by_config: Mapping[str, Sequence[Mapping]], labels: Sequence[str]) -> RecallRow:
    """Per-class dev recall of one config: one seed (`seed`) or the mean over all its seeds."""
    config = str(spec["config"])
    if config not in by_config:
        raise ValueError(f"no plottable records for config {config}")
    recs = list(by_config[config])
    if "seed" in spec:
        recs = [r for r in recs if r.get("seed") == spec["seed"]]
        if len(recs) != 1:
            raise ValueError(f"{config}: {len(recs)} records for seed {spec['seed']}")
    recall = {lab: strict_stat([r["dev"]["metrics"]["per_class"][lab]["recall"] for r in recs]) for lab in labels}
    return RecallRow(str(spec["label"]), config, tuple(str(r["run_id"]) for r in recs),
                     tuple(r.get("seed") for r in recs), recall, bool(spec.get("reference", False)),
                     bool(spec.get("emphasis", False)), bool(spec.get("separate", False)))


def recall_reference(rows: Sequence[RecallRow]) -> RecallRow:
    refs = [r for r in rows if r.reference]
    if len(refs) != 1 or any(s.n < 2 for s in refs[0].recall.values()):
        raise ValueError("imbalance: exactly one `reference: true` row with >= 2 seeds is needed for the band")
    return refs[0]


# ----------------------------------------------------------------------------------- data balance

@dataclass(frozen=True)
class BalanceRow:
    name: str
    detail: str
    files: tuple[str, ...]
    per_file: tuple[int, ...]          # rows per file, in `files` order
    counts: Mapping[str, int]          # label -> rows (empty for a hidden row)
    hidden: Mapping[str, int]          # lang -> rows when labels are hidden (empty otherwise)

    @property
    def n(self) -> int:
        return sum(self.per_file)

    def share(self, label: str) -> float:
        return self.counts[label] / self.n


def label_counts(paths: Sequence[Path], cfg: Config) -> tuple[tuple[int, ...], dict[str, int]]:
    """(rows per file, label -> rows summed over files); refuses holdout/test files, unknown labels raise."""
    per_file, total = [], {lab: 0 for lab in cfg.labels}
    for path in paths:
        assert_eval_slice(path)
        df = load_labelled_split(Path(path), cfg)
        per_file.append(len(df))
        for lab, k in df["label"].value_counts().items():
            total[lab] += int(k)
    return tuple(per_file), total


def hidden_counts(stats_path: Path, key: str) -> dict[str, int]:
    """Row counts by language from a stats JSON (the labels of these rows are never read)."""
    stats = json.loads(Path(stats_path).read_text(encoding="utf-8"))
    rows = stats[key]
    if not isinstance(rows, Mapping) or not rows:
        raise ValueError(f"{stats_path}: '{key}' must map language -> row count")
    return {str(k): int(v) for k, v in rows.items()}


def balance_rows(section: Mapping, cfg: Config, root: Path) -> list[BalanceRow]:
    rows = []
    for r in section["rows"]:
        per_file, counts = label_counts([root / f for f in r["files"]], cfg)
        rows.append(BalanceRow(str(r["name"]), str(r["detail"]), tuple(r["files"]), per_file, counts, {}))
    for r in section.get("hidden_rows") or ():
        hidden = hidden_counts(root / r["stats_file"], str(r["stats_key"]))
        rows.append(BalanceRow(str(r["name"]), str(r["detail"]), (str(r["stats_file"]),),
                               tuple(hidden.values()), {}, hidden))
    return rows


def split_text(per_file: Sequence[int]) -> str:
    """'n = 555 (185 + 185 + 185)', or 'n = 2,233' for a single file."""
    total = f"n = {sum(per_file):,}"
    return total if len(per_file) == 1 else f"{total} ({' + '.join(f'{k:,}' for k in per_file)})"


# ----------------------------------------------------------------------------------- confusion

def join_predictions(pred: pd.DataFrame, gold: pd.DataFrame) -> pd.DataFrame:
    """Predictions joined to gold by id; ids, gold labels and languages must agree exactly."""
    if pred["id"].duplicated().any():
        raise ValueError("duplicate ids in predictions")
    if set(pred["id"]) != set(gold["id"]):
        raise ValueError(f"prediction ids differ from gold ({len(set(pred['id']) ^ set(gold['id']))} ids)")
    merged = gold[["id", "label", "lang"]].merge(pred[["id", "label", "lang", "pred"]], on="id",
                                                  suffixes=("", "_pred"), validate="one_to_one")
    if (merged["label"] != merged["label_pred"]).any():
        raise ValueError("gold labels in the predictions file differ from the gold dev files")
    if (merged["lang"] != merged["lang_pred"]).any():
        raise ValueError("languages in the predictions file differ from the gold dev files")
    return merged[["id", "lang", "label", "pred"]]


def row_normalised(y_true: Sequence[str], y_pred: Sequence[str], labels: Sequence[str]) -> tuple[np.ndarray, np.ndarray]:
    """(counts, row shares): rows = gold, columns = predicted, both in `labels` order."""
    counts = np.asarray(evaluate(list(y_true), list(y_pred), labels)["confusion"], dtype=int)
    totals = counts.sum(axis=1, keepdims=True)
    if (totals == 0).any():
        raise ValueError("a gold class has no rows; row normalisation undefined")
    return counts, counts / totals


@dataclass(frozen=True)
class ConfusionPanel:
    key: str
    n: int
    macro_f1: float
    counts: np.ndarray
    shares: np.ndarray


def confusion_panels(merged: pd.DataFrame, labels: Sequence[str], langs: Sequence[str]) -> list[ConfusionPanel]:
    panels = []
    for key in ("all", *langs):
        sub = merged if key == "all" else merged[merged["lang"] == key]
        counts, shares = row_normalised(sub["label"], sub["pred"], labels)
        f1 = float(evaluate(sub["label"].tolist(), sub["pred"].tolist(), labels)["macro_f1"])
        panels.append(ConfusionPanel(key, len(sub), f1, counts, shares))
    return panels


def check_logged(panels: Sequence[ConfusionPanel], rec: Mapping, tol: float) -> None:
    """Recomputed Macro-F1 (all rows and per language) must equal the run's logged record."""
    metrics = rec["dev"]["metrics"]
    for p in panels:
        logged = metrics["macro_f1"] if p.key == "all" else metrics["per_language"][p.key]["macro_f1"]
        if abs(p.macro_f1 - float(logged)) > tol:
            raise ValueError(f"{p.key}: recomputed Macro-F1 {p.macro_f1:.6f} != logged {float(logged):.6f}")


# ----------------------------------------------------------------------------------- method values

def fill(text: str, values: Mapping[str, object]) -> str:
    """str.format with the method values; an unknown placeholder raises KeyError."""
    return str(text).format_map(dict(values))


def body_lines(box: Mapping) -> list[str]:
    """A box body must be a YAML list (one entry per line), so no line is ever folded by the YAML parser."""
    body = box.get("body") or []
    if isinstance(body, str):
        raise ValueError(f"box {box.get('id')}: body must be a list of lines, not a string")
    return [str(x) for x in body]


def method_values(section: Mapping, cfg: Config, root: Path) -> dict[str, object]:
    """Placeholders of the method diagram, counted from the files and the run's saved llm_config.yaml."""
    run_cfg = yaml.safe_load((root / section["runs_dir"] / section["run_id"] / "llm_config.yaml").read_text(encoding="utf-8"))
    n_tr_en = label_counts([root / section["train_files"]["en"]], cfg)[0][0]
    n_tr_tr = label_counts([root / f for f in section["train_files"]["translated"]], cfg)[0]
    n_dev_en = label_counts([root / section["dev_files"]["en"]], cfg)[0][0]
    n_dev_tr = label_counts([root / f for f in section["dev_files"]["translated"]], cfg)[0]
    return {
        "n_train_en": f"{n_tr_en:,}", "n_train_all": f"{n_tr_en + sum(n_tr_tr):,}",
        "n_dev_en": f"{n_dev_en:,}", "n_dev_all": f"{n_dev_en + sum(n_dev_tr):,}",
        "model": str(run_cfg["model_name"]).split("/")[-1], "quant": str(run_cfg["bnb_quant_type"]).upper(),
        "lora_r": int(run_cfg["lora_r"]), "lora_alpha": int(run_cfg["lora_alpha"]), "epochs": int(run_cfg["epochs"]),
        "claim": str(run_cfg["claim"]), "translator": str(section["translator"]),
    }


# ----------------------------------------------------------------------------------- drawing helpers

def apply_style(style: Style) -> None:
    plt.rcParams.update({
        "font.family": style.font_family, "font.size": style.font_size, "axes.titlesize": style.title_size,
        "axes.labelsize": style.font_size, "xtick.labelsize": style.font_size, "ytick.labelsize": style.font_size,
        "legend.fontsize": style.font_size, "text.color": style.text_color, "axes.labelcolor": style.text_color,
        "xtick.color": style.axis_color, "ytick.color": style.axis_color, "axes.edgecolor": style.axis_color,
        "axes.linewidth": 0.6, "xtick.major.width": 0.6, "ytick.major.width": 0.6, "xtick.major.size": 2.5,
        "ytick.major.size": 2.5, "pdf.fonttype": 42, "ps.fonttype": 42, "svg.hashsalt": "paper",
        "figure.dpi": 100, "savefig.dpi": 300, "axes.unicode_minus": False, "hatch.linewidth": 0.6,
        "legend.handletextpad": 0.5, "legend.borderaxespad": 0.2,
    })


def _luminance(color: str) -> float:
    rgb = matplotlib.colors.to_rgb(color)
    lin = [c / 12.92 if c <= 0.04045 else ((c + 0.055) / 1.055) ** 2.4 for c in rgb]
    return 0.2126 * lin[0] + 0.7152 * lin[1] + 0.0722 * lin[2]


def contrast(a: str, b: str) -> float:
    """WCAG contrast ratio of two colours."""
    hi, lo = sorted((_luminance(a), _luminance(b)), reverse=True)
    return (hi + 0.05) / (lo + 0.05)


def ink_for(fill_color: str, dark: str) -> str:
    """White or the dark text colour, whichever contrasts more with the fill."""
    return "#ffffff" if contrast("#ffffff", fill_color) >= contrast(dark, fill_color) else dark


def text_size_in(fig: Figure, text: str, **kw: object) -> tuple[float, float]:
    """(width, height) in inches of `text` drawn with these Text properties."""
    t = fig.text(0, 0, text, **kw)
    bb = t.get_window_extent(fig.canvas.get_renderer())
    t.remove()
    return bb.width / fig.dpi, bb.height / fig.dpi


def _drawn_texts(fig: Figure) -> list[Text]:
    return [t for t in fig.findobj(Text) if t.get_visible() and t.get_text().strip()]


def overflowing_texts(fig: Figure, tol_px: float = 0.5) -> list[str]:
    """Texts whose drawn extent leaves the figure canvas (clipped in the saved file)."""
    renderer = fig.canvas.get_renderer()
    W, H = fig.bbox.width, fig.bbox.height
    out = []
    for t in _drawn_texts(fig):
        bb = t.get_window_extent(renderer)
        if bb.x0 < -tol_px or bb.y0 < -tol_px or bb.x1 > W + tol_px or bb.y1 > H + tol_px:
            out.append(t.get_text())
    return out


def text_polygon(t: Text, renderer) -> np.ndarray:
    """The 4 corners (pixels) of a drawn text's rotated box: its unrotated size, turned by its rotation
    about the centre of its axis-aligned extent (which is also the rotated box's centre)."""
    bb = t.get_window_extent(renderer)
    probe = t.figure.text(0, 0, t.get_text(), fontproperties=t.get_fontproperties(),
                          linespacing=t.get_linespacing())
    w, h = probe.get_window_extent(renderer).width, probe.get_window_extent(renderer).height
    probe.remove()
    theta = math.radians(t.get_rotation())
    rot = np.array([[math.cos(theta), -math.sin(theta)], [math.sin(theta), math.cos(theta)]])
    half = np.array([[-w, -h], [w, -h], [w, h], [-w, h]]) / 2
    return half @ rot.T + np.array([(bb.x0 + bb.x1) / 2, (bb.y0 + bb.y1) / 2])


def polygons_overlap(p: np.ndarray, q: np.ndarray, tol: float = 0.5) -> bool:
    """Separating-axis test for two convex polygons; touching within `tol` pixels is not an overlap."""
    for poly in (p, q):
        for k in range(len(poly)):
            edge = poly[(k + 1) % len(poly)] - poly[k]
            axis = np.array([-edge[1], edge[0]])
            norm = float(np.hypot(*axis))
            if norm == 0:
                continue
            axis = axis / norm
            a, b = p @ axis, q @ axis
            if min(a.max(), b.max()) - max(a.min(), b.min()) <= tol:
                return False
    return True


def overlapping_texts(fig: Figure, tol_px: float = 0.5) -> list[tuple[str, str]]:
    """Pairs of drawn texts whose (rotated) boxes intersect by more than `tol_px`."""
    renderer = fig.canvas.get_renderer()
    items = [(t.get_text(), text_polygon(t, renderer)) for t in _drawn_texts(fig)]
    out = []
    for i, (a, pa) in enumerate(items):
        for b, pb in items[i + 1:]:
            if polygons_overlap(pa, pb, tol_px):
                out.append((a, b))
    return out


def small_texts(fig: Figure, min_size: float) -> list[str]:
    return [f"{t.get_text()!r} ({t.get_fontsize():.1f} pt)" for t in _drawn_texts(fig)
            if t.get_fontsize() < min_size - 1e-9]


def layout_problems(fig: Figure, min_size: float) -> list[str]:
    """Everything that would make a saved figure unreadable: tiny, clipped or overlapping text."""
    fig.canvas.draw()
    problems = [f"font below {min_size} pt: {s}" for s in small_texts(fig, min_size)]
    problems += [f"outside the canvas: {s!r}" for s in overflowing_texts(fig)]
    problems += [f"overlap: {a!r} / {b!r}" for a, b in overlapping_texts(fig)]
    return problems


def save(fig: Figure, out_dir: Path, stem: str, formats: Sequence[str], dpi: int, min_size: float) -> list[Path]:
    """Checked, deterministic files: no creation date in the PDF, fixed software string in the PNG."""
    problems = layout_problems(fig, min_size)
    if problems:
        plt.close(fig)
        raise ValueError(f"{stem}: " + "; ".join(problems))
    out_dir.mkdir(parents=True, exist_ok=True)
    paths = []
    for fmt in formats:
        path = out_dir / f"{stem}.{fmt}"
        meta = {"CreationDate": None, "ModDate": None} if fmt == "pdf" else {"Software": "matplotlib"}
        fig.savefig(path, dpi=dpi, metadata=meta)
        paths.append(path)
    plt.close(fig)
    return paths


def _strip(ax, keep: Sequence[str] = ("bottom",)) -> None:
    for side, spine in ax.spines.items():
        spine.set_visible(side in keep)


# ----------------------------------------------------------------------------------- figure: data balance

def _segment_label(count: int, share: float) -> tuple[str, str]:
    return f"{count:,} ({100 * share:.1f}%)", f"{100 * share:.1f}%"


def plot_data_balance(rows: Sequence[BalanceRow], order: Sequence[str], st: Style, lay: Mapping,
                      width: float) -> Figure:
    row_in, top_in, bottom_in = float(lay["row_in"]), float(lay["top_in"]), float(lay["bottom_in"])
    pad_in, gap_in = float(lay["pad_in"]), float(lay["gap_in"])
    height = top_in + len(rows) * row_in + bottom_in
    fig = plt.figure(figsize=(width, height))
    details = [f"{r.detail}, {split_text(r.per_file)}" for r in rows]
    label_in = max(text_size_in(fig, s)[0] for s in [r.name for r in rows] + details)
    right_in = text_size_in(fig, " 0,000 (00.0%)")[0] + pad_in
    left_in = pad_in + label_in + gap_in
    ax = fig.add_axes((left_in / width, bottom_in / height, (width - left_in - right_in) / width,
                       len(rows) * row_in / height))
    ax.set_xlim(0, 1)
    ax.set_ylim(len(rows) - 0.5, -0.5)
    bar_h = float(lay["bar_frac"])
    line_units = text_size_in(fig, "Ag")[1] * 0.58 / row_in     # half a line, in row units
    seg_px_per_unit = ax.get_window_extent().width
    x_lab = -gap_in / (width - left_in - right_in)
    for i, r in enumerate(rows):
        ax.text(x_lab, i - line_units, r.name, transform=ax.get_yaxis_transform(), ha="right", va="center",
                color=st.text_color)
        ax.text(x_lab, i + line_units, details[i], transform=ax.get_yaxis_transform(), ha="right",
                va="center", color=st.muted_color)
        if r.hidden:
            ax.barh(i, 1, height=bar_h, color=st.hidden_color, edgecolor=st.hidden_hatch_color, linewidth=0,
                    hatch="////")
            langs = ", ".join(f"{g} {k:,}" for g, k in r.hidden.items())
            ax.text(0.5, i, f"labels hidden ({langs})", ha="center", va="center", color=st.text_color,
                    bbox={"boxstyle": "round,pad=0.25", "fc": st.hidden_color, "ec": "none"})
            continue
        start = 0.0
        for j, lab in enumerate(order):
            share = r.share(lab)
            color = st.class_colors[lab]
            ax.barh(i, share, left=start, height=bar_h, color=color, edgecolor="white", linewidth=0.8)
            full, short = _segment_label(r.counts[lab], share)
            seg_px = share * seg_px_per_unit
            ink = ink_for(color, st.text_color)
            if text_size_in(fig, full)[0] * fig.dpi + 8 <= seg_px:
                ax.text(start + share / 2, i, full, ha="center", va="center", color=ink)
            elif j == len(order) - 1:  # right-edge segment: label just outside the bar end
                ax.text(1.008, i, full, ha="left", va="center", color=st.text_color)
            elif text_size_in(fig, short)[0] * fig.dpi + 8 <= seg_px:
                ax.text(start + share / 2, i, short, ha="center", va="center", color=ink)
            else:
                raise ValueError(f"data_balance: no room for the {r.name} {lab} label")
            start += share
    ax.set_yticks([])
    ax.set_xticks([0, 0.25, 0.5, 0.75, 1.0], ["0%", "25%", "50%", "75%", "100%"])
    ax.set_xlabel("Share of rows", color=st.muted_color, labelpad=2)
    _strip(ax)
    handles = [Rectangle((0, 0), 1, 1, color=st.class_colors[lab]) for lab in order]
    pos = ax.get_position()
    fig.legend(handles, list(order), loc="upper center", ncol=len(order), frameon=False,
               bbox_to_anchor=((pos.x0 + pos.x1) / 2, 1.0), handlelength=1.0, handleheight=0.8,
               columnspacing=1.4)
    return fig


# ----------------------------------------------------------------------------------- figure: main results

def _fmt_stat(s: Stat, d: int) -> str:
    return f"{s.mean:.{d}f}" if s.n < 2 else f"{s.mean:.{d}f} ± {s.sd:.{d}f}"


def value_text(row: ResultRow, d: int) -> str:
    if row.status == "pending" or row.overall is None:
        return "pending"
    return f"{_fmt_stat(row.overall, d)}  (n = {row.overall.n})"


def _note_text(row: ResultRow, d: int) -> str:
    vals = {"all": row.overall.mean, **{g: s.mean for g, s in row.per_lang.items()}}  # type: ignore[union-attr]
    if len({round(v, d) for v in vals.values()}) == 1:
        return f"below the axis: {row.overall.mean:.{d}f} (all rows, " + ", ".join(row.per_lang) + ")"  # type: ignore[union-attr]
    return "below the axis: " + ", ".join(f"{k} {v:.{d}f}" for k, v in vals.items())


def _row_layout(sections: Sequence[tuple[str, Sequence[ResultRow]]], lay: Mapping) -> tuple[list, float]:
    """[(kind, y_centre, item)] in inches from the top, and the total height of the row area."""
    row_in, sec_in, sec_gap = float(lay["row_in"]), float(lay["section_in"]), float(lay["section_gap_in"])
    y, items = 0.0, []
    for k, (title, rows) in enumerate(sections):
        y += sec_gap if k else 0.0
        items.append(("section", y + sec_in / 2, title))
        y += sec_in
        for r in rows:
            items.append(("row", y + row_in / 2, r))
            y += row_in
    return items, y


def plot_main_results(rows: Sequence[ResultRow], ref: Reference, langs: Sequence[str], st: Style, sec: Mapping,
                      width: float) -> Figure:
    d, lay = int(sec["decimals"]), sec["layout"]
    lo, hi = (float(v) for v in sec["x_range"])
    sections: list[tuple[str, list[ResultRow]]] = []
    for r in rows:
        if not sections or sections[-1][0] != r.section:
            sections.append((r.section, []))
        sections[-1][1].append(r)
    items, area_in = _row_layout(sections, lay)
    top_in, bottom_in = float(lay["top_in"]), float(lay["bottom_in"])
    pad_in, gap_in, indent_in = float(lay["pad_in"]), float(lay["gap_in"]), float(lay["indent_in"])
    height = top_in + area_in + bottom_in
    fig = plt.figure(figsize=(width, height))
    # the label column fits the row labels; a section title may run on into its own (empty) row of the plot
    label_in = max(indent_in + text_size_in(fig, r.label, fontweight="bold" if r.emphasis else "normal")[0]
                   for r in rows)
    values = [value_text(r, d) for r in rows]
    value_in = max(text_size_in(fig, v)[0] for v in [*values, str(sec["value_header"])])
    left_in, right_in = pad_in + label_in + gap_in, gap_in + value_in + pad_in
    ax_w = width - left_in - right_in
    ax = fig.add_axes((left_in / width, bottom_in / height, ax_w / width, area_in / height))
    ax.set_xlim(lo, hi)
    ax.set_ylim(area_in, 0)
    ax.axvspan(ref.overall.mean - ref.overall.sd, ref.overall.mean + ref.overall.sd, color=st.band_color, lw=0,
               zorder=0)
    ax.axvline(ref.threshold, color=st.muted_color, lw=0.8, ls=(0, (3, 2)), zorder=1)
    ax.set_xticks([float(t) for t in sec["x_ticks"]], [f"{float(t):.1f}" for t in sec["x_ticks"]])
    ax.xaxis.grid(True, color=st.grid_color, linewidth=0.5, zorder=0)
    ax.set_axisbelow(True)
    ax.set_yticks([])
    ax.set_xlabel(str(sec["x_label"]), color=st.muted_color, labelpad=2)
    _strip(ax)
    yt = ax.get_yaxis_transform()
    x_label, x_value = -(gap_in + label_in) / ax_w, 1 + gap_in / ax_w
    first = True
    for kind, y, item in items:
        if kind == "section":
            ax.text(x_label, y, item, transform=yt, ha="left", va="center", color=st.muted_color,
                    fontstyle="italic")
            if first:
                ax.text(x_value, y, str(sec["value_header"]), transform=yt, ha="left", va="center",
                        color=st.muted_color, fontstyle="italic")
                first = False
            continue
        row: ResultRow = item
        ax.text(x_label + indent_in / ax_w, y, row.label, transform=yt, ha="left", va="center",
                color=st.text_color, fontweight="bold" if row.emphasis else "normal")
        ax.text(x_value, y, value_text(row, d), transform=yt, ha="left", va="center", color=st.text_color,
                fontweight="bold" if row.emphasis else "normal")
        if row.status == "pending":
            ax.text(lo + 0.004, y, "pending: run not finished", ha="left", va="center", color=st.muted_color,
                    fontstyle="italic", bbox=NOTE_BOX, zorder=5)
            continue
        if off_scale(row, lo, hi):
            ax.text(lo + 0.004, y, _note_text(row, d), ha="left", va="center", color=st.muted_color,
                    fontstyle="italic", bbox=NOTE_BOX, zorder=5)
            continue
        _draw_result_markers(ax, row, y, langs, st)
    fig.legend(handles=_result_handles(langs, sec, st), loc="upper center", ncol=int(sec["legend_ncol"]),
               frameon=False, bbox_to_anchor=(0.5, 1.0), columnspacing=1.3, handlelength=1.6)
    return fig


def _draw_result_markers(ax, row: ResultRow, y: float, langs: Sequence[str], st: Style) -> None:
    vals = [row.overall.mean, *(row.per_lang[g].mean for g in langs)]  # type: ignore[union-attr]
    ax.plot([min(vals), max(vals)], [y, y], color=st.connector_color, lw=0.8, zorder=2, solid_capstyle="butt")
    for g in langs:
        ax.plot(row.per_lang[g].mean, y, ls="none", marker=st.lang_markers[g], ms=st.marker_size,
                mfc=st.lang_colors[g], mec=st.marker_edge, mew=0.4, zorder=3)
    s = row.overall
    ax.errorbar(s.mean, y, xerr=s.sd if s.n > 1 else None, fmt=st.overall_marker, ms=st.overall_marker_size,
                mew=1.6, color=st.overall_color, ecolor=st.overall_color, elinewidth=0.8, capsize=2, capthick=0.8,
                zorder=4)


def _result_handles(langs: Sequence[str], sec: Mapping, st: Style) -> list:
    names, ref = sec["lang_display"], sec["reference"]
    handles = [Line2D([], [], ls="none", marker=st.overall_marker, ms=st.overall_marker_size, mew=1.6,
                      color=st.overall_color, label=names["all"])]
    handles += [Line2D([], [], ls="none", marker=st.lang_markers[g], ms=st.marker_size, mfc=st.lang_colors[g],
                       mec=st.marker_edge, mew=0.4, label=names[g]) for g in langs]
    handles += [Patch(color=st.band_color, lw=0, label=str(ref["band_label"])),
                Line2D([], [], color=st.muted_color, lw=0.8, ls=(0, (3, 2)), label=str(ref["threshold_label"]))]
    return handles


# ----------------------------------------------------------------------------------- figure: imbalance

def plot_imbalance(rows: Sequence[RecallRow], labels: Sequence[str], st: Style, sec: Mapping, width: float) -> Figure:
    lay = sec["layout"]
    lo, hi = (float(v) for v in sec["x_range"])
    row_in, sep_in = float(lay["row_in"]), float(lay["sep_in"])
    top_in, bottom_in = float(lay["top_in"]), float(lay["bottom_in"])
    pad_in, gap_in, panel_gap = float(lay["pad_in"]), float(lay["gap_in"]), float(lay["panel_gap_in"])
    ys, y = [], 0.0
    for r in rows:
        y += sep_in if r.separate else 0.0
        ys.append(y + row_in / 2)
        y += row_in
    area_in = y
    ref = recall_reference(rows)
    for r in rows:
        for lab in labels:
            s, band = r.recall[lab], ref.recall[lab]
            edges = [s.mean, band.mean - band.sd, band.mean + band.sd]
            if any(not lo <= v <= hi for v in edges):
                raise ValueError(f"imbalance: {r.label} {lab} {edges} outside {lo}..{hi}; widen x_range")
    height = top_in + area_in + bottom_in
    fig = plt.figure(figsize=(width, height))
    label_in = max(text_size_in(fig, r.label, fontweight="bold" if r.emphasis else "normal")[0] for r in rows)
    left_in = pad_in + label_in + gap_in
    panel_in = (width - left_in - pad_in - (len(labels) - 1) * panel_gap) / len(labels)
    axes = []
    for k, lab in enumerate(labels):
        x0 = left_in + k * (panel_in + panel_gap)
        ax = fig.add_axes((x0 / width, bottom_in / height, panel_in / width, area_in / height))
        ax.set_xlim(lo, hi)
        ax.set_ylim(area_in, 0)
        band = ref.recall[lab]
        ax.axvspan(band.mean - band.sd, band.mean + band.sd, color=st.band_color, lw=0, zorder=0)
        for r, yc in zip(rows, ys):
            s = r.recall[lab]
            ax.errorbar(s.mean, yc, xerr=s.sd if s.n > 1 else None, fmt="o", ms=st.marker_size + 0.4,
                        mfc=st.class_colors[lab], mec=st.marker_edge, mew=0.4, ecolor=st.text_color,
                        elinewidth=0.8, capsize=2, capthick=0.8, zorder=3)
        if any(r.separate for r in rows):
            ysep = min(yc - row_in / 2 - sep_in / 2 for r, yc in zip(rows, ys) if r.separate)
            ax.axhline(ysep, color=st.grid_color, lw=0.6, zorder=1)
        ax.set_xticks([float(t) for t in sec["x_ticks"]], [f"{float(t):g}" for t in sec["x_ticks"]])
        ax.xaxis.grid(True, color=st.grid_color, linewidth=0.5, zorder=0)
        ax.set_axisbelow(True)
        ax.set_yticks([])
        ax.set_title(lab, color=st.text_color, fontsize=st.title_size, pad=3)
        _strip(ax)
        axes.append(ax)
    yt = axes[0].get_yaxis_transform()
    for r, yc in zip(rows, ys):
        axes[0].text(-gap_in / panel_in, yc, r.label, transform=yt, ha="right", va="center", color=st.text_color,
                     fontweight="bold" if r.emphasis else "normal")
    mid = axes[len(axes) // 2]
    mid.set_xlabel(str(sec["x_label"]), color=st.muted_color, labelpad=2)
    first, last = axes[0].get_position(), axes[-1].get_position()
    fig.legend(handles=[Patch(color=st.band_color, lw=0, label=str(sec["band_label"]))], loc="upper center",
               frameon=False, bbox_to_anchor=((first.x0 + last.x1) / 2, 1.0), handlelength=1.4)
    return fig


# ----------------------------------------------------------------------------------- figure: confusion

def plot_confusion(panels: Sequence[ConfusionPanel], labels: Sequence[str], st: Style, section: Mapping,
                   width: float) -> Figure:
    d = int(section["decimals"])
    titles = section["panel_titles"]
    fig, axes = plt.subplots(1, len(panels), figsize=(width, float(section["height_in"])), layout="constrained",
                             sharey=True)
    cmap = plt.get_cmap(st.confusion_cmap)
    for ax, p in zip(np.atleast_1d(axes), panels):
        ax.imshow(p.shares, cmap=cmap, vmin=0, vmax=1, aspect="equal")
        for (i, j), share in np.ndenumerate(p.shares):
            ink = "#ffffff" if share > st.confusion_text_switch else st.text_color
            ax.text(j, i, f"{share:.{d}f}\n({p.counts[i, j]})", ha="center", va="center", color=ink,
                    linespacing=1.15)
        ax.set_title(f"{titles[p.key]} (n = {p.n})\nMacro-F1 {p.macro_f1:.3f}", color=st.text_color,
                     fontsize=st.title_size)
        ax.set_xticks(range(len(labels)), labels, rotation=30, ha="right", rotation_mode="anchor")
        ax.set_yticks(range(len(labels)), labels)
        ax.tick_params(length=0, colors=st.text_color)
        ax.set_xlabel("Predicted", color=st.muted_color)
        for spine in ax.spines.values():
            spine.set_visible(False)
    np.atleast_1d(axes)[0].set_ylabel("Gold", color=st.muted_color)
    return fig


# ----------------------------------------------------------------------------------- figure: method

@dataclass(frozen=True)
class Box:
    x: float
    y: float
    w: float
    h: float

    @property
    def cx(self) -> float:
        return self.x + self.w / 2

    @property
    def cy(self) -> float:
        return self.y + self.h / 2


def method_geometry(sec: Mapping, width: float) -> tuple[dict[str, Box], dict[str, float], float]:
    """Box rectangles (inches, origin bottom-left), lane title y's and the figure height."""
    lay = {k: float(v) for k, v in sec["layout"].items()}
    lanes = list(sec["lanes"])
    if len(lanes) != 2:
        raise ValueError("method: exactly two lanes (training, inference) are supported")
    m, box_h, title_h = lay["margin_in"], lay["box_h_in"], lay["title_h_in"]
    frame_inner = lay["frame_pad_in"] + lay["serving_h_in"]
    height = m + title_h + box_h + lay["lane_gap_in"] + title_h + box_h + frame_inner + m
    lane_y = {lanes[0]["id"]: height - m - title_h - box_h, lanes[1]["id"]: m + frame_inner}
    title_y = {lanes[0]["id"]: height - m - title_h / 2, lanes[1]["id"]: lane_y[lanes[1]["id"]] + box_h + title_h / 2}
    cols = {str(ln["id"]): int(ln["cols"]) for ln in lanes}
    boxes = {}
    for b in sec["boxes"]:
        lane = str(b["lane"])
        n = cols[lane]
        w = (width - 2 * m - 2 * lay["frame_pad_in"] - (n - 1) * lay["gap_in"]) / n
        x = m + lay["frame_pad_in"] + int(b["col"]) * (w + lay["gap_in"])
        boxes[str(b["id"])] = Box(x, lane_y[lane], w, box_h)
    return boxes, title_y, height


def plot_method(sec: Mapping, values: Mapping[str, object], labels: Sequence[str], st: Style,
                width: float) -> Figure:
    lay = {k: float(v) for k, v in sec["layout"].items()}
    boxes, title_y, height = method_geometry(sec, width)
    fig = plt.figure(figsize=(width, height))
    ax = fig.add_axes((0, 0, 1, 1))
    ax.set_xlim(0, width)
    ax.set_ylim(0, height)
    ax.set_axis_off()
    lanes = list(sec["lanes"])
    infer = lanes[1]["id"]
    m = lay["margin_in"]
    frame_top = title_y[infer] + lay["title_h_in"] / 2
    ax.add_patch(FancyBboxPatch((m, m), width - 2 * m, frame_top - m, boxstyle="round,pad=0,rounding_size=0.05",
                                fc="#f6f6f6", ec=st.axis_color, lw=0.6, zorder=1))
    ax.text(width / 2, m + lay["serving_h_in"] / 2 + 0.01, fill(sec["serving"], values), ha="center", va="center",
            color=st.text_color, zorder=5)
    for ln in lanes:
        ax.text(m + lay["frame_pad_in"], title_y[ln["id"]], str(ln["title"]), ha="left", va="center",
                color=st.muted_color, fontstyle="italic", zorder=5)
    contained: list[tuple[Text, Box]] = []
    for b in sec["boxes"]:
        box = boxes[str(b["id"])]
        ax.add_patch(FancyBboxPatch((box.x, box.y), box.w, box.h, boxstyle="round,pad=0,rounding_size=0.04",
                                    fc="#ffffff", ec=st.axis_color, lw=0.7, zorder=2))
        top = box.y + box.h - lay["box_pad_in"]
        title = ax.text(box.cx, top, fill(b["title"], values), ha="center", va="top", fontweight="bold",
                        color=st.text_color, zorder=5)
        contained.append((title, box))
        body_top = top - text_size_in(fig, "Ag", fontweight="bold")[1] - lay["body_gap_in"]
        lines = [fill(x, values) for x in body_lines(b)]
        if lines:
            contained.append((ax.text(box.cx, body_top, "\n".join(lines), ha="center", va="top", color=st.text_color,
                                      linespacing=1.3, zorder=5), box))
        if b.get("chips"):
            contained += _chips(ax, fig, box, body_top, labels, st, lay["chip_in"])
    free = [_edge(ax, boxes[str(src)], boxes[str(dst)], str(text), st, frame_top) for src, dst, text in sec["edges"]]
    _check_contained(fig, contained)
    _check_clear(fig, [t for t in free if t is not None], list(boxes.values()))
    return fig


def _chips(ax, fig: Figure, box: Box, top: float, labels: Sequence[str], st: Style,
           size: float) -> list[tuple[Text, Box]]:
    """One class-coloured square + 'p(LABEL)' per class, stacked and centred in the verbalizer box."""
    line = text_size_in(fig, "Ag")[1] * 1.3
    widths = [text_size_in(fig, f"p({lab})")[0] for lab in labels]
    x0 = box.cx - (size + 0.05 + max(widths)) / 2
    out = []
    for k, lab in enumerate(labels):
        cy = top - line * (k + 0.5)
        ax.add_patch(Rectangle((x0, cy - size / 2), size, size, color=st.class_colors[lab], zorder=4))
        out.append((ax.text(x0 + size + 0.05, cy, f"p({lab})", ha="left", va="center", color=st.text_color,
                            zorder=5), box))
    return out


def _check_contained(fig: Figure, items: Sequence[tuple[Text, Box]], tol_in: float = 0.01) -> None:
    """Every diagram text must lie inside its box (ValueError naming the text otherwise)."""
    renderer = fig.canvas.get_renderer()
    bad = []
    for t, b in items:
        bb = t.get_window_extent(renderer)
        x0, x1, y0, y1 = (bb.x0 / fig.dpi, bb.x1 / fig.dpi, bb.y0 / fig.dpi, bb.y1 / fig.dpi)
        if x0 < b.x - tol_in or x1 > b.x + b.w + tol_in or y0 < b.y - tol_in or y1 > b.y + b.h + tol_in:
            bad.append(t.get_text().replace("\n", " / "))
    if bad:
        raise ValueError(f"method: text outside its box: {bad}")


def _check_clear(fig: Figure, texts: Sequence[Text], boxes: Sequence[Box], tol_in: float = 0.01) -> None:
    """Edge labels must not touch any box (ValueError naming the label otherwise)."""
    renderer = fig.canvas.get_renderer()
    for t in texts:
        bb = t.get_bbox_patch().get_window_extent(renderer) if t.get_bbox_patch() else t.get_window_extent(renderer)
        x0, x1, y0, y1 = (bb.x0 / fig.dpi, bb.x1 / fig.dpi, bb.y0 / fig.dpi, bb.y1 / fig.dpi)
        for b in boxes:
            if x0 < b.x + b.w - tol_in and x1 > b.x + tol_in and y0 < b.y + b.h - tol_in and y1 > b.y + tol_in:
                raise ValueError(f"method: edge label {t.get_text()!r} overlaps a box")


def _arrow(ax, start: tuple[float, float], end: tuple[float, float], color: str) -> None:
    ax.add_patch(FancyArrowPatch(start, end, arrowstyle="-|>", mutation_scale=7, lw=0.8, color=color,
                                 shrinkA=0, shrinkB=0, zorder=3))


def _edge(ax, a: Box, b: Box, text: str, st: Style, frame_top: float) -> Text | None:
    """Same lane: straight arrow between facing edges. Upper lane -> lower lane: elbow (down, across, down)
    whose horizontal run lies halfway between the upper boxes and the serving frame."""
    if abs(a.y - b.y) < 1e-9:
        start, end = ((a.x + a.w, a.cy), (b.x, b.cy)) if b.x > a.x else ((a.x, a.cy), (b.x + b.w, b.cy))
        _arrow(ax, start, end, st.text_color)
        if text:
            raise ValueError("method: same-lane edges carry no label (no room between boxes)")
        return None
    if a.y < b.y:
        raise ValueError("method: cross-lane edges must run from the upper (training) lane down")
    y_mid = (a.y + frame_top) / 2
    ax.plot([a.cx, a.cx, b.cx], [a.y, y_mid, y_mid], color=st.text_color, lw=0.8, zorder=3,
            solid_capstyle="butt", solid_joinstyle="miter")
    _arrow(ax, (b.cx, y_mid), (b.cx, b.y + b.h), st.text_color)
    if not text:
        return None
    return ax.text((a.cx + b.cx) / 2, y_mid, text, ha="center", va="center", color=st.muted_color,
                   fontstyle="italic", zorder=5, bbox={"boxstyle": "square,pad=0.15", "fc": "#ffffff", "ec": "none"})


# ----------------------------------------------------------------------------------- builders

def single_seed_note(rows: Sequence[ResultRow | RecallRow]) -> str:
    """' (n = 1: seed 42)' when every single-seed row used the same seed, else ''."""
    seeds = {r.seeds[0] for r in rows if len(r.seeds) == 1}
    return f" (n = 1: seed {seeds.pop()})" if len(seeds) == 1 else ""


def _rel(path: Path, root: Path) -> str:
    try:
        return Path(path).resolve().relative_to(root.resolve()).as_posix()
    except ValueError:
        return Path(path).as_posix()


def _stat_json(s: Stat) -> dict:
    return {"mean": s.mean, "sd": None if math.isnan(s.sd) else s.sd, "n": s.n}


def _records(ctx: Context) -> dict[str, list[Mapping]]:
    check_dev_files(ctx.results, ctx.root / ctx.raw["dev_dir"])
    return dev_records(read_runs(ctx.root / ctx.results.runs_log), ctx.results)


def _exclusion_text(ctx: Context) -> str:
    r = ctx.results
    return (f"{r.runs_log}, last training record per run id (dropped first: calibrated and other derived "
            f"records, kinds {', '.join(r.exclude_kinds)}, smoke runs, run ids {', '.join(r.exclude_run_ids)})")


def build_data_balance(ctx: Context) -> tuple[Figure, dict, str]:
    sec, st = ctx.raw["data_balance"], ctx.style
    rows = balance_rows(sec, ctx.cfg, ctx.root)
    fig = plot_data_balance(rows, sec["stack_order"], st, sec["layout"], st.width(sec["width"]))
    values = {r.name: {"n": r.n, "per_file": dict(zip(r.files, r.per_file)), "counts": dict(r.counts),
                       "share": {k: round(r.share(k), 4) for k in r.counts}, "hidden_rows_by_lang": dict(r.hidden)}
              for r in rows}
    files = [f for r in rows for f in r.files]
    caption = ("Class distribution per data split (rows and share; FAVOUR anchored left, AGAINST right). "
               "Train hi/bn are IndicTrans2 copies of the English train; the synthetic hi/bn rows are "
               "LLM-written and used only in ablation L3; dev = English held-out rows + IndicTrans2 copies; "
               "Dhoroni is a Bengali news proxy used for reporting only; test labels are hidden (row counts "
               f"only). Source: {', '.join(files)}.")
    return fig, values, caption


def build_main_results(ctx: Context) -> tuple[Figure, dict, str]:
    sec, st = ctx.raw["main_results"], ctx.style
    langs = [str(g) for g in sec["langs"]]
    by_config = _records(ctx)
    rows = result_rows(sec, by_config, langs, ctx.results.display_names)
    stats_cfg = yaml.safe_load((ctx.root / ctx.raw["stats_config"]).read_text(encoding="utf-8"))
    ref = reference_of(str(sec["reference"]["config"]), by_config, acceptance_margin(stats_cfg))
    fig = plot_main_results(rows, ref, langs, st, sec, st.width(sec["width"]))
    values = {"rows": [{
        "label": r.label, "section": r.section, "status": r.status, "config": r.config, "model": r.model,
        "candidates": list(r.configs), "seeds": list(r.seeds), "run_ids": list(r.run_ids),
        "macro_f1": _stat_json(r.overall) if r.overall else None,
        "per_language": {g: _stat_json(s) for g, s in r.per_lang.items()},
        "below_axis": off_scale(r, *(float(v) for v in sec["x_range"]))} for r in rows],
        "reference": {"config": ref.config, "run_ids": list(ref.run_ids), "macro_f1": _stat_json(ref.overall),
                      "margin": ref.margin, "threshold": ref.threshold}}
    d = int(sec["decimals"])
    plotted = [r for r in rows if r.status == "plotted"]
    pending = [r.label for r in rows if r.status == "pending"]
    below = [f"{r.label} ({r.overall.mean:.{d}f})" for r in plotted if off_scale(r, *(float(v) for v in sec["x_range"]))]  # type: ignore[union-attr]
    ids = "; ".join(f"{r.label}: {', '.join(r.run_ids)}" for r in plotted)
    caption = (f"Dev Macro-F1 ({ctx.results.main_dev_n_rows} rows: English held-out items + their IndicTrans2 "
               "Hindi and Bengali copies; the same dev selected checkpoints, so values are optimistic). Black tick "
               "= all rows (seed mean; whisker = sample sd over seeds when n >= 2), coloured markers = per-language "
               f"seed means; right column = all-row value and number of seeds n{single_seed_note(plotted)}. Grey band "
               f"= {ref.config} (L1) mean ± sd over {ref.overall.n} seeds ({_fmt_stat(ref.overall, d)}); dashed "
               f"line = L1 mean + {ref.margin:g} = {ref.threshold:.{d}f}, the pre-registered single-seed acceptance "
               "threshold. "
               + "".join(f"Row '{r.label}' = best mean of {', '.join(r.configs)}. " for r in plotted if len(r.configs) > 1)
               + (f"Below the axis: {'; '.join(below)}. " if below else "")
               + (f"Pending (no logged record yet): {', '.join(pending)}. " if pending else "")
               + f"Source: {_exclusion_text(ctx)}. Run ids: {ids}.")
    return fig, values, caption


def build_imbalance(ctx: Context) -> tuple[Figure, dict, str]:
    sec, st = ctx.raw["imbalance"], ctx.style
    labels = list(ctx.cfg.labels)
    by_config = _records(ctx)
    rows = [recall_row(spec, by_config, labels) for spec in sec["rows"]]
    fig = plot_imbalance(rows, labels, st, sec, st.width(sec["width"]))
    _, train = label_counts([ctx.root / f for f in sec["train_files"]], ctx.cfg)
    n_train = sum(train.values())
    shares = ", ".join(f"{lab} {100 * train[lab] / n_train:.1f}%" for lab in labels)
    values = {"rows": [{"label": r.label, "config": r.config, "seeds": list(r.seeds), "run_ids": list(r.run_ids),
                        "recall": {lab: _stat_json(s) for lab, s in r.recall.items()}} for r in rows],
              "train_label_counts": dict(train)}
    ref = recall_reference(rows)
    ids = "; ".join(f"{r.label}: {', '.join(r.run_ids)}" for r in rows)
    n_synth = sum(label_counts([ctx.root / f for f in sec["synthetic_files"]], ctx.cfg)[0])
    caption = (f"Per-class dev recall ({ctx.results.main_dev_n_rows} rows) of the imbalance and data rounds, each "
               f"Qwen3-4B QLoRA with one change vs L1{single_seed_note([r for r in rows if not r.reference])} "
               "(B1 class-weighted cross-entropy, B2 random oversampling of train to label parity per language, "
               f"L3 + {n_synth:,} synthetic hi/bn comments), next to L1 (one seed and the mean over "
               f"{len(ref.seeds)} seeds; whisker and grey band = sample sd) and the deployed Qwen3-8B. Train class "
               f"shares (en + hi + bn, {n_train:,} rows): {shares}. Source: {_exclusion_text(ctx)}; "
               f"{', '.join(sec['train_files'])}. Run ids: {ids}.")
    return fig, values, caption


def build_confusion(ctx: Context) -> tuple[Figure, dict, str]:
    sec, st = ctx.raw["confusion"], ctx.style
    langs = [str(g) for g in sec["langs"]]
    pred_path = ctx.root / sec["runs_dir"] / sec["run_id"] / sec["predictions"]
    assert_eval_slice(pred_path)
    pred = pd.read_csv(pred_path, encoding="utf-8", dtype=str, keep_default_na=False)
    gold, files = load_split_frames(ctx.root / sec["dev_dir"], str(sec["dev_split"]), langs, ctx.cfg, required=True)
    panels = confusion_panels(join_predictions(pred, gold), list(ctx.cfg.labels), langs)
    records = [r for r in read_runs(ctx.root / ctx.results.runs_log)
               if str(r.get("run_id")) == sec["run_id"] and is_training_record(r, ctx.results) and has_dev_metrics(r)]
    if not records:
        raise ValueError(f"{sec['run_id']}: no dev record in the run log")
    check_logged(panels, records[-1], float(sec["macro_f1_tolerance"]))
    fig = plot_confusion(panels, list(ctx.cfg.labels), st, sec, st.width(sec["width"]))
    values = {p.key: {"n": p.n, "macro_f1": p.macro_f1, "labels": list(ctx.cfg.labels),
                      "counts": p.counts.tolist(), "row_shares": np.round(p.shares, 4).tolist()} for p in panels}
    caption = (f"Row-normalised dev confusion matrices (rows = gold class; cell = share of the gold class, i.e. "
               f"recall on the diagonal; count in brackets) of the deployed Qwen3-8B QLoRA run {sec['run_id']} "
               "(raw argmax), all rows and per language. Source: "
               f"{_rel(pred_path, ctx.root)} joined by id with "
               f"{', '.join(sec['dev_dir'] + '/' + f for f in files)}; recomputed Macro-F1 equals the logged "
               f"record in {ctx.results.runs_log}.")
    return fig, values, caption


def build_method(ctx: Context) -> tuple[Figure, dict, str]:
    sec, st = ctx.raw["method"], ctx.style
    values = method_values(sec, ctx.cfg, ctx.root)
    fig = plot_method(sec, values, list(ctx.cfg.labels), st, st.width(sec["width"]))
    src = [sec["train_files"]["en"], *sec["train_files"]["translated"], sec["dev_files"]["en"],
           *sec["dev_files"]["translated"]]
    caption = ("Method. Training: English stance data are machine-translated into Hindi and Bengali with "
               f"{values['translator']} (translate-train) and {values['model']} is fine-tuned with QLoRA "
               f"({values['quant']} 4-bit frozen base + LoRA r = {values['lora_r']}, alpha = {values['lora_alpha']}, "
               f"{values['epochs']} epoch); the dev set (English held-out + IndicTrans2 copies) selects checkpoints "
               "and models. Inference: the prompt holds the fixed claim "
               f"(\"{values['claim']}\"), the label definitions and the comment; the label is the argmax of the "
               "first answer-token scores over FAVOUR / AGAINST / NONE. The hosted app (Render static front-end, "
               "Modal T4 GPU back-end; deploy/config.yaml, deploy/render.yaml) runs this inference path on an "
               f"uploaded id,text CSV. Source: {', '.join(src)}; {sec['runs_dir']}/{sec['run_id']}/llm_config.yaml.")
    return fig, dict(values), caption


BUILDERS = {"data_balance": build_data_balance, "main_results": build_main_results, "imbalance": build_imbalance,
            "confusion": build_confusion, "method": build_method}


def write_captions(path: Path, captions: Mapping[str, str], sizes: Mapping[str, str]) -> None:
    lines = ["# Figure captions", "",
             "Generated by scripts/paper_figures.py (configs/paper_figures.yaml); one line per figure, "
             "naming its data source. Plotted numbers: fig_values.json.", ""]
    lines += [f"- **{stem}** ({sizes[stem]}): {text}" for stem, text in captions.items()]
    Path(path).write_text("\n".join(lines) + "\n", encoding="utf-8")


def _read_captions(path: Path) -> dict[str, str]:
    """Existing caption lines (to keep the other figures' captions when only some are rebuilt)."""
    if not Path(path).exists():
        return {}
    out = {}
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        if line.startswith("- **") and "**" in line[4:]:
            stem = line[4:line.index("**", 4)]
            out[stem] = line.split("): ", 1)[1] if "): " in line else ""
    return out


def run(config_path: Path, root: Path, only: Sequence[str] | None = None) -> dict:
    ctx = load_context(config_path, root)
    raw = ctx.raw
    apply_style(ctx.style)
    out_dir = root / raw["out_dir"]
    values_path = out_dir / raw["values_file"]
    all_values = json.loads(values_path.read_text(encoding="utf-8")) if values_path.exists() and only else {}
    captions_path = root / raw["captions_file"]
    captions = _read_captions(captions_path) if only else {}
    sizes: dict[str, str] = {}
    for name in only or FIGURES:
        fig, values, caption = BUILDERS[name](ctx)
        stem = f"{raw['prefix']}{raw[name]['file']}"
        w_in, h_in = fig.get_size_inches()
        sizes[stem] = f"{raw[name]['width']} column, {w_in:.2f} x {h_in:.2f} in"
        paths = save(fig, out_dir, stem, raw["formats"], int(raw["dpi"]), ctx.style.min_font_size)
        log.info("wrote %s", ", ".join(_rel(p, root) for p in paths))
        all_values[stem] = {"size_in": [round(float(w_in), 3), round(float(h_in), 3)], "values": values}
        captions[stem] = caption
    order = [f"{raw['prefix']}{raw[n]['file']}" for n in FIGURES]
    old_sizes = _read_sizes(captions_path)
    sizes = {**old_sizes, **sizes}
    captions = {k: captions[k] for k in sorted(captions, key=lambda s: order.index(s) if s in order else 99)}
    write_captions(captions_path, captions, {k: sizes.get(k, "") for k in captions})
    values_path.write_text(json.dumps(all_values, indent=1, ensure_ascii=False, sort_keys=True) + "\n",
                           encoding="utf-8")
    return all_values


def _read_sizes(path: Path) -> dict[str, str]:
    if not Path(path).exists():
        return {}
    out = {}
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        if line.startswith("- **") and " (" in line and "): " in line:
            stem = line[4:line.index("**", 4)]
            out[stem] = line[line.index(" (") + 2:line.index("): ")]
    return out


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--config", type=Path, default=ROOT / "configs" / "paper_figures.yaml")
    ap.add_argument("--only", action="append", choices=FIGURES, help="build only this figure (repeatable)")
    args = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    logging.getLogger("fontTools").setLevel(logging.WARNING)  # PDF font subsetting chatter
    values = run(args.config, ROOT, args.only)
    print(json.dumps(values, indent=1, ensure_ascii=False, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
