"""Aggregate ml_pipeline/runs.jsonl across seeds into results.md and a dev Macro-F1 bar chart.

Every number comes from logged runs (stance.metrics.evaluate output stored by stance.runlog).
"""

from __future__ import annotations

import logging
from collections.abc import Sequence
from pathlib import Path

import numpy as np
import pandas as pd
from matplotlib.figure import Figure  # no pyplot: leaves the caller's (e.g. marimo's) backend alone

from stance.runlog import read_runs

log = logging.getLogger(__name__)

BASELINE_MODELS = ("majority", "tfidf")
LANG_ORDER = ("en", "hi", "bn")
# Categorical slots from the dataviz reference palette, fixed per series (never by rank).
SERIES_COLORS = ("#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300")


def usable_runs(runs: Sequence[dict]) -> tuple[list[dict], int]:
    """Records that carry dev.metrics.macro_f1; returns (usable, n_skipped)."""
    good = [
        r
        for r in runs
        if isinstance(r.get("dev"), dict)
        and isinstance(r["dev"].get("metrics"), dict)
        and "macro_f1" in r["dev"]["metrics"]
    ]
    return good, len(runs) - len(good)


def latest_per_seed(runs: Sequence[dict]) -> tuple[list[dict], int]:
    """Keep the latest record per (config_id, seed); a rerun replaces, never double-counts.

    Latest = greatest ISO timestamp, file order breaking ties. Records without a seed are all kept.
    Returns (kept in first-seen order, n_dropped).
    """
    best: dict[tuple, tuple[int, dict]] = {}
    for i, r in enumerate(runs):
        seed = r.get("seed")
        key = (str(r.get("config_id") or r.get("name")), seed) if seed is not None else ("run", i)
        if key not in best or str(r.get("timestamp", "")) >= str(best[key][1].get("timestamp", "")):
            best[key] = (best.get(key, (i, r))[0], r)
    kept = [r for _, r in sorted(best.values(), key=lambda pair: pair[0])]
    return kept, len(runs) - len(kept)


def _ordered_langs(langs: set[str]) -> list[str]:
    return [g for g in LANG_ORDER if g in langs] + sorted(langs - set(LANG_ORDER))


def _mean_sd(values: list[float]) -> tuple[float, float]:
    arr = np.array([v for v in values if v is not None and not np.isnan(v)], dtype=float)
    if arr.size == 0:
        return float("nan"), float("nan")
    return float(arr.mean()), float(arr.std(ddof=1)) if arr.size > 1 else float("nan")


def _group_row(key: str, runs: list[dict], labels: list[str], langs: list[str]) -> dict:
    metrics = [r["dev"]["metrics"] for r in runs]
    first = runs[0]
    seeds = sorted({r.get("seed") for r in runs if r.get("seed") is not None})
    run_langs = set().union(*(m.get("per_language", {}).keys() for m in metrics))
    row: dict = {
        "config_id": key,
        "name": first.get("name", key),
        "model": first.get("model", "?"),
        "n_seeds": len(runs),
        "seeds": ",".join(str(s) for s in seeds),
        "dev_langs": ",".join(_ordered_langs(run_langs)),
        "n_dev": metrics[0].get("support"),
    }
    for field in ("macro_f1", "balanced_accuracy", "accuracy"):
        row[f"{field}_mean"], row[f"{field}_sd"] = _mean_sd([m.get(field, np.nan) for m in metrics])
    for lab in labels:
        vals = [m.get("per_class", {}).get(lab, {}).get("recall", np.nan) for m in metrics]
        row[f"recall_{lab}_mean"], row[f"recall_{lab}_sd"] = _mean_sd(vals)
    for lang in langs:
        vals = [m.get("per_language", {}).get(lang, {}).get("macro_f1", np.nan) for m in metrics]
        row[f"f1_{lang}_mean"], row[f"f1_{lang}_sd"] = _mean_sd(vals)
    return row


def aggregate(runs: Sequence[dict]) -> pd.DataFrame:
    """One row per config_id (falls back to name): mean and sample sd over its seeds.

    Unusable records (no dev.metrics) are dropped and repeated (config_id, seed) records collapse to
    the latest; call usable_runs() / latest_per_seed() to count them.
    """
    runs, _ = latest_per_seed(usable_runs(runs)[0])
    if not runs:
        return pd.DataFrame(columns=["config_id", "name", "model", "n_seeds"])
    labels: list[str] = []
    for r in runs:
        labels += [lab for lab in r["dev"]["metrics"].get("per_class", {}) if lab not in labels]
    langs = _ordered_langs(set().union(*(r["dev"]["metrics"].get("per_language", {}).keys() for r in runs)))
    groups: dict[str, list[dict]] = {}
    for r in runs:
        groups.setdefault(str(r.get("config_id") or r.get("name")), []).append(r)
    table = pd.DataFrame([_group_row(k, g, labels, langs) for k, g in groups.items()])
    table["_baseline"] = ~table["model"].isin(BASELINE_MODELS)
    table = table.sort_values(["_baseline", "model", "name"]).drop(columns="_baseline")
    return table.reset_index(drop=True)


def _fmt(mean: float, sd: float, n: int, mark_single: bool = False) -> str:
    if mean is None or np.isnan(mean):
        return "-"
    if n > 1 and not np.isnan(sd):
        return f"{mean:.3f} +- {sd:.3f}"
    return f"{mean:.3f} (n=1, sd n/a)" if mark_single else f"{mean:.3f}"


def _cell(text: object) -> str:
    return str(text).replace("|", "\\|")


def render_markdown(
    table: pd.DataFrame, *, n_skipped: int, n_duplicates: int = 0, figure: str | None = None
) -> str:
    """ASCII markdown: one row per config, dev metrics as mean +- sd over seeds."""
    out = [
        "# Dev results (generated by scripts/make_report.py from ml_pipeline/runs.jsonl; do not edit)",
        "",
        "Dev = model-selection set (English held-out half + its hi/bn translations when available).",
        "Not test scores. Overall Macro-F1 pools whatever dev languages a row was scored on (see",
        "'Dev langs'), so compare rows on the per-language columns. Values are mean +- sample sd",
        "over seeds; a single-seed row has no sd.",
        "",
    ]
    if n_skipped:
        out += [f"{n_skipped} record(s) skipped: no dev.metrics in the record.", ""]
    if n_duplicates:
        out += [f"{n_duplicates} older record(s) of an already logged (config_id, seed) ignored; latest kept.", ""]
    if table.empty:
        out += ["No runs logged yet; no figure written.", ""]
        return "\n".join(out)
    labels = [c[len("recall_") : -len("_mean")] for c in table.columns if c.startswith("recall_") and c.endswith("_mean")]
    langs = [c[len("f1_") : -len("_mean")] for c in table.columns if c.startswith("f1_") and c.endswith("_mean")]
    head = ["Model", "Variant", "Dev langs", "Seeds", "n dev", "Macro-F1", "Bal. acc", "Acc"]
    head += [f"Recall {lab}" for lab in labels] + [f"Macro-F1 {lang}" for lang in langs] + ["config_id"]
    out += ["| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
    for _, r in table.iterrows():
        n = int(r["n_seeds"])
        cells = [r["model"], r["name"], r["dev_langs"] or "-", f"{n} ({r['seeds']})", r["n_dev"]]
        cells.append(_fmt(r["macro_f1_mean"], r["macro_f1_sd"], n, mark_single=True))
        cells += [_fmt(r[f"{f}_mean"], r[f"{f}_sd"], n) for f in ("balanced_accuracy", "accuracy")]
        cells += [_fmt(r[f"recall_{lab}_mean"], r[f"recall_{lab}_sd"], n) for lab in labels]
        cells += [_fmt(r[f"f1_{lang}_mean"], r[f"f1_{lang}_sd"], n) for lang in langs]
        cells.append(r["config_id"])
        out.append("| " + " | ".join(_cell(c) for c in cells) + " |")
    out.append("")
    if figure:
        out += [f"Figure: {figure}", ""]
    return "\n".join(out)


def plot_dev_macro_f1(table: pd.DataFrame, path: Path) -> bool:
    """Horizontal grouped bars per config: overall + per-language dev Macro-F1, sd error bars.

    Returns False (and writes nothing) when the table is empty.
    """
    if table.empty:
        return False
    langs = [c[len("f1_") : -len("_mean")] for c in table.columns if c.startswith("f1_") and c.endswith("_mean")]
    series = [("all dev", "macro_f1")] + [(lang, f"f1_{lang}") for lang in langs]
    n_rows, n_series = len(table), len(series)
    height = 0.8 / n_series
    fig = Figure(figsize=(9, 1.2 + 0.45 * n_rows * n_series))
    ax = fig.add_subplot()
    y = np.arange(n_rows)
    for j, (label, col) in enumerate(series):
        means = table[f"{col}_mean"].to_numpy(dtype=float)
        sds = table[f"{col}_sd"].to_numpy(dtype=float)  # NaN (n=1) -> no error bar drawn
        pos = y + (j - (n_series - 1) / 2) * height
        ok = ~np.isnan(means)
        ax.barh(
            pos[ok], means[ok], height=height * 0.9, xerr=sds[ok], color=SERIES_COLORS[j % len(SERIES_COLORS)],
            error_kw={"elinewidth": 1, "capsize": 2, "ecolor": "#444444"}, label=label,
        )
        for p, m, s in zip(pos[ok], means[ok], sds[ok]):
            ax.text(m + (0 if np.isnan(s) else s) + 0.01, p, f"{m:.3f}", va="center", fontsize=7, color="#333333")
    names = [
        f"{r['name']}{' [baseline]' if r['model'] in BASELINE_MODELS else ''}\n(seeds n={int(r['n_seeds'])})"
        for _, r in table.iterrows()
    ]
    ax.set_yticks(y, names, fontsize=8)
    ax.invert_yaxis()
    ax.set_xlim(0, 1.08)
    ax.set_xlabel("dev Macro-F1 (mean; bars = sample sd over seeds, none when n=1)")
    ax.set_title("Dev Macro-F1 by configuration and dev language", fontsize=10)
    ax.grid(axis="x", color="#dddddd", linewidth=0.6)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.legend(title="dev slice", fontsize=8, title_fontsize=8, loc="lower right", frameon=False)
    fig.tight_layout()
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150)
    return True


def write_report(runs_path: Path, md_path: Path, fig_path: Path) -> dict:
    """Read runs, write results.md (always) and the figure (only when there are runs)."""
    runs, n_skipped = usable_runs(read_runs(runs_path))
    runs, n_duplicates = latest_per_seed(runs)
    table = aggregate(runs)
    wrote_fig = plot_dev_macro_f1(table, fig_path)
    try:
        fig_ref = Path(fig_path).relative_to(Path(md_path).parent).as_posix() if wrote_fig else None
    except ValueError:
        fig_ref = Path(fig_path).as_posix() if wrote_fig else None
    md_path = Path(md_path)
    md_path.parent.mkdir(parents=True, exist_ok=True)
    md_path.write_text(
        render_markdown(table, n_skipped=n_skipped, n_duplicates=n_duplicates, figure=fig_ref), encoding="utf-8"
    )
    return {
        "n_runs": len(runs),
        "n_skipped": n_skipped,
        "n_duplicates": n_duplicates,
        "n_configs": len(table),
        "figure": str(fig_path) if wrote_fig else None,
    }
