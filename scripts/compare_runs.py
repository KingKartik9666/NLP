"""Paired bootstrap comparison of two saved runs on the same dev rows (CPU; reads files, logs no record).

    python -X utf8 scripts/compare_runs.py --a runs/<run_A> --b runs/<run_B>     # markdown to stdout
    python -X utf8 scripts/compare_runs.py --a ... --b ... --json out.json       # + machine-readable result
    python -X utf8 scripts/compare_runs.py --plan configs/comparisons.yaml       # every pair -> the plan's out files

A is the candidate, B the reference; every difference is A - B. For each run directory:
  1. its record = <dir>/run.json, else the last runs.jsonl line with run_id = the directory name;
  2. its predictions = dev_predictions.csv (calibrated dirs: dev_crossfit_predictions.csv, the
     out-of-fold decisions; file names from configs/stats.yaml);
  3. ids, labels and langs are checked against the gold dev files (dev.csv + dev_<lang>.csv), the
     gold frame against the record's dev fingerprint, and Macro-F1 recomputed from the file against
     the logged one (a stale or partial file is refused);
  4. a run (or the parent of a calibrated run) listed in exclude.run_ids of configs/results.yaml is
     refused, so an excluded duplicate never reaches a comparison.
Both runs must cover the same rows. The bootstrap resamples base ids (an English item and its hi/bn
copies move together); n_boot, seed and CI level come from configs/stats.yaml. It covers dev
sampling noise only: not seed variance, not selection on this dev, not the shift to native comments.
Holdout and test files are never read (stance.split_files refuses them).
"""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass
from pathlib import Path

import pandas as pd
import yaml

from stance.config import TRAIN_LANGS, Config, load_config
from stance.metrics import evaluate
from stance.results import excluded_run_id, load_excluded_run_ids
from stance.runlog import read_runs
from stance.split_files import frame_fingerprint, load_split_frames
from stance.stats import (
    ALL,
    AcceptanceCheck,
    PairedBootstrap,
    RunBootstrap,
    StatsSettings,
    bootstrap_macro_f1,
    load_stats_settings,
    paired_bootstrap,
    single_seed_check,
)

ROOT = Path(__file__).resolve().parents[1]
DEFAULTS = {
    "stats_config": "configs/stats.yaml",
    "base_config": "configs/default.yaml",
    "data_dir": "data/processed",
    "runs_log": "ml_pipeline/runs.jsonl",
    "results_config": "configs/results.yaml",
}
PRED_COLUMNS = ["id", "lang", "label", "pred"]


def _abs(path: str | Path) -> Path:
    path = Path(path)
    return path if path.is_absolute() else ROOT / path


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--a", help="candidate run dir (runs/<run_id> or runs/calibrated/<id>)")
    p.add_argument("--b", help="reference run dir")
    p.add_argument("--json", help="also write the full result as JSON to this path")
    p.add_argument("--plan", help="yaml with out_md, out_json and pairs [{title, a, b}]; writes those files")
    p.add_argument("--stats-config", default=DEFAULTS["stats_config"])
    p.add_argument("--base-config", default=DEFAULTS["base_config"])
    p.add_argument("--data-dir", default=DEFAULTS["data_dir"])
    p.add_argument("--runs-log", default=DEFAULTS["runs_log"])
    p.add_argument("--results-config", default=DEFAULTS["results_config"],
                   help="results config whose exclude.run_ids are refused")
    args = p.parse_args(argv)
    if bool(args.plan) == bool(args.a or args.b) or (not args.plan and not (args.a and args.b)):
        p.error("give either --a and --b, or --plan")
    return args


# ------------------------------------------------------------------------------- loading

@dataclass(frozen=True)
class LoadedRun:
    path: str  # as given on the command line / in the plan
    run_id: str
    kind: str
    model: str
    name: str
    seed: int | None
    predictions_file: str  # path relative to the repo root when possible
    logged_macro_f1: float
    frame: pd.DataFrame  # gold order: id, lang, label, pred
    metrics: dict  # stance.metrics.evaluate on frame (with langs)


def load_record(run_dir: Path, runs_log: Path) -> dict:
    """<run_dir>/run.json, else the LAST runs.jsonl record whose run_id is the directory name."""
    path = run_dir / "run.json"
    if path.exists():
        return json.loads(path.read_text(encoding="utf-8"))
    matches = [r for r in read_runs(runs_log) if r.get("run_id") == run_dir.name]
    if not matches:
        raise FileNotFoundError(f"{run_dir}: no run.json and no record with run_id {run_dir.name!r} in {runs_log}")
    return matches[-1]


def _rel(path: Path) -> str:
    try:
        return path.resolve().relative_to(ROOT).as_posix()
    except ValueError:
        return path.as_posix()


def _read_predictions(path: Path, labels: Sequence[str]) -> pd.DataFrame:
    df = pd.read_csv(path, encoding="utf-8", dtype=str, keep_default_na=False)
    missing = [c for c in PRED_COLUMNS if c not in df.columns]
    if missing:
        raise ValueError(f"{path}: missing columns {missing}")
    if df["id"].duplicated().any():
        raise ValueError(f"{path}: duplicate ids")
    bad = sorted(set(df["pred"]) - set(labels))
    if bad:
        raise ValueError(f"{path}: predicted labels {bad} not in {list(labels)}")
    return df[PRED_COLUMNS]


def _align_with_gold(pred: pd.DataFrame, gold: pd.DataFrame, name: str) -> pd.DataFrame:
    """Gold rows (gold order) + pred; ValueError when ids, labels or langs disagree."""
    missing, extra = set(gold["id"]) - set(pred["id"]), set(pred["id"]) - set(gold["id"])
    if missing or extra:
        raise ValueError(f"{name}: ids differ from the gold dev ({len(missing)} missing, {len(extra)} extra, "
                         f"e.g. {sorted(missing | extra)[:3]})")
    merged = gold[["id", "lang", "label"]].merge(pred, on="id", how="left", suffixes=("", "_file"),
                                                  validate="one_to_one")
    for col in ("label", "lang"):
        bad = merged[col] != merged[f"{col}_file"]
        if bad.any():
            raise ValueError(f"{name}: {int(bad.sum())} rows disagree with the gold {col}, "
                             f"e.g. id {merged.loc[bad, 'id'].iat[0]!r}")
    return merged[PRED_COLUMNS].reset_index(drop=True)


def refuse_excluded(run_dir: Path, rec: Mapping, excluded: Mapping[str, str]) -> None:
    """ValueError when the directory, its record or its calibrated parent is an excluded run id."""
    rid = excluded_run_id({"run_id": run_dir.name}, excluded) or excluded_run_id(rec, excluded)
    if rid:
        raise ValueError(f"{run_dir.name}: run id {rid} is excluded from results ({excluded[rid]})")


def load_run(path: str, settings: StatsSettings, cfg: Config, data_dir: Path, runs_log: Path,
             excluded: Mapping[str, str] | None = None) -> LoadedRun:
    """Saved predictions of one run, verified against the gold dev and the run's own record."""
    run_dir = _abs(path)
    if not run_dir.is_dir():
        raise FileNotFoundError(f"{run_dir}: not a run directory")
    rec = load_record(run_dir, runs_log)
    refuse_excluded(run_dir, rec, excluded or {})
    kind = str(rec.get("kind") or rec.get("model") or "?")
    file = run_dir / (settings.calibrated_predictions if kind == "calibrated" else settings.run_predictions)
    if not file.exists():
        raise FileNotFoundError(f"{file} missing")
    pred = _read_predictions(file, cfg.labels)
    langs = [g for g in TRAIN_LANGS if g in set(pred["lang"])]
    gold, _ = load_split_frames(data_dir, "dev", langs, cfg, required=True)
    gold = gold[gold["lang"].isin(langs)].reset_index(drop=True)
    frame = _align_with_gold(pred, gold, _rel(file))
    expected_fp = (rec.get("dev") or {}).get("fingerprint")
    if expected_fp and expected_fp != frame_fingerprint(gold):
        raise ValueError(f"{run_dir.name}: gold dev fingerprint differs from the record's (dev files changed?)")
    metrics = evaluate(frame["label"], frame["pred"], cfg.labels, langs=frame["lang"])
    logged = float(rec["dev"]["metrics"]["macro_f1"])
    if abs(metrics["macro_f1"] - logged) > settings.record_tolerance:
        raise ValueError(f"{_rel(file)}: Macro-F1 {metrics['macro_f1']:.6f} != logged {logged:.6f} (stale file?)")
    return LoadedRun(path=Path(path).as_posix(), run_id=str(rec.get("run_id", run_dir.name)), kind=kind,
                     model=str(rec.get("model", "?")), name=str(rec.get("name", "?")),
                     seed=rec.get("seed"), predictions_file=_rel(file), logged_macro_f1=logged,
                     frame=frame, metrics=metrics)


# ------------------------------------------------------------------------------- comparing

@dataclass(frozen=True)
class Comparison:
    a: LoadedRun
    b: LoadedRun
    paired: PairedBootstrap
    single_a: RunBootstrap
    single_b: RunBootstrap
    check: AcceptanceCheck
    a_only_right: int  # rows A gets right and B gets wrong
    b_only_right: int
    agree: int  # rows with the same prediction

    def to_json(self) -> dict:
        def run(r: LoadedRun) -> dict:
            return {"path": r.path, "run_id": r.run_id, "kind": r.kind, "model": r.model, "name": r.name,
                    "seed": r.seed, "predictions_file": r.predictions_file, "logged_macro_f1": r.logged_macro_f1,
                    "per_class_recall": {k: v["recall"] for k, v in r.metrics["per_class"].items()}}
        return {"a": run(self.a), "b": run(self.b), "paired": asdict(self.paired),
                "single": {"a": asdict(self.single_a), "b": asdict(self.single_b)},
                "single_seed_check": asdict(self.check),
                "rows": {"a_only_right": self.a_only_right, "b_only_right": self.b_only_right,
                         "same_prediction": self.agree, "n": self.paired.n_rows}}


def compare(a: LoadedRun, b: LoadedRun, settings: StatsSettings, labels: Sequence[str]) -> Comparison:
    if not (a.frame[["id", "lang", "label"]].equals(b.frame[["id", "lang", "label"]])):
        raise ValueError(f"{a.run_id} and {b.run_id} were not predicted on the same dev rows")
    gold, ids, langs = list(a.frame["label"]), list(a.frame["id"]), list(a.frame["lang"])
    pa, pb = list(a.frame["pred"]), list(b.frame["pred"])
    boot = settings.bootstrap
    right_a = a.frame["pred"] == a.frame["label"]
    right_b = b.frame["pred"] == b.frame["label"]
    return Comparison(
        a=a, b=b,
        paired=paired_bootstrap(gold, pa, pb, ids, labels, boot, langs=langs),
        single_a=bootstrap_macro_f1(gold, pa, ids, labels, boot, langs=langs),
        single_b=bootstrap_macro_f1(gold, pb, ids, labels, boot, langs=langs),
        check=single_seed_check(a.metrics, b.metrics, settings.acceptance),
        a_only_right=int((right_a & ~right_b).sum()), b_only_right=int((~right_a & right_b).sum()),
        agree=int((a.frame["pred"] == b.frame["pred"]).sum()),
    )


# ------------------------------------------------------------------------------- rendering (ASCII)

def _slice_order(names: Sequence[str]) -> list[str]:
    langs = [g for g in TRAIN_LANGS if g in names] + sorted(set(names) - set(TRAIN_LANGS) - {ALL})
    return [ALL] + langs


def _run_line(tag: str, r: LoadedRun) -> str:
    seed = "-" if r.seed is None else r.seed
    return (f"- **{tag}** `{r.run_id}` ({r.kind}, {r.model}, seed {seed}); predictions `{r.predictions_file}`; "
            f"logged dev Macro-F1 {r.logged_macro_f1:.4f}")


def render_pair(c: Comparison, settings: StatsSettings) -> str:
    """Markdown body for one comparison (identical in single-pair stdout and in the plan file)."""
    p, rule = c.paired, settings.acceptance
    pct = round(100 * p.ci_level)
    counts = c.a.frame["lang"].value_counts()
    lang_counts = ", ".join(f"{g} {int(counts[g])}" for g in _slice_order(list(counts.index))[1:])
    out = [
        _run_line("A", c.a), _run_line("B", c.b), "",
        f"Rows {p.n_rows} ({lang_counts}); resampling unit: {p.unit} ({p.n_groups}); {p.n_boot} resamples, "
        f"seed {p.seed}; {pct}% percentile intervals.", "",
        f"| Slice | A Macro-F1 [{pct}% CI] | B Macro-F1 [{pct}% CI] | A - B | bootstrap mean (sd) of A - B "
        f"| {pct}% CI of A - B | P(A - B <= 0) |",
        "|---|---|---|---|---|---|---|",
    ]
    for name in _slice_order(list(p.slices)):
        d, sa, sb = p.slices[name], c.single_a.slices[name], c.single_b.slices[name]
        out.append(
            f"| {name} | {d.a:.4f} [{sa.ci_low:.4f}, {sa.ci_high:.4f}] | {d.b:.4f} [{sb.ci_low:.4f}, {sb.ci_high:.4f}] "
            f"| {d.diff.observed:+.4f} | {d.diff.boot_mean:+.4f} ({d.diff.boot_sd:.4f}) "
            f"| [{d.diff.ci_low:+.4f}, {d.diff.ci_high:+.4f}] | {d.p_le_0:.4f} |")
    out += ["", "| Class | A recall | B recall | A - B |", "|---|---|---|---|"]
    for lab, stats_a in c.a.metrics["per_class"].items():
        ra, rb = stats_a["recall"], c.b.metrics["per_class"][lab]["recall"]
        out.append(f"| {lab} (n={stats_a['support']}) | {ra:.4f} | {rb:.4f} | {ra - rb:+.4f} |")
    warn = "; ".join(f"{g} {n} {d:+.4f}" for g, n, d in c.check.warnings) or "none"
    verdict = "PASS" if c.check.passes else "FAIL"
    out += [
        "",
        f"Rows only A gets right: {c.a_only_right}; only B: {c.b_only_right}; same prediction: {c.agree} of {p.n_rows}.",
        "",
        f"Single-seed rule (A - B > {rule.min_gain_seed_noise} and > {rule.min_gain_abs}): {verdict} "
        f"(observed {c.check.gain:+.4f}). Guard warnings (class recall drop > {rule.warn_class_recall_drop}, "
        f"language drop > {rule.warn_language_drop}): {warn}.",
    ]
    return "\n".join(out) + "\n"


def command_line(a: str, b: str, args: argparse.Namespace) -> str:
    """The single-pair command that reproduces one plan section (non-default options included)."""
    parts = ["python -X utf8 scripts/compare_runs.py", f"--a {a}", f"--b {b}"]
    for key, default in DEFAULTS.items():
        value = getattr(args, key)
        if value != default:
            parts.append(f"--{key.replace('_', '-')} {value}")
    return " ".join(parts)


# ------------------------------------------------------------------------------- plan mode

def _plan_header(plan_path: str, settings: StatsSettings) -> list[str]:
    b = settings.bootstrap
    return [
        f"# Paired dev comparisons (generated by `python -X utf8 scripts/compare_runs.py --plan {plan_path}`; "
        "do not edit)",
        "",
        "Source: saved predictions only (runs/<run_id>/dev_predictions.csv; calibrated dirs: "
        "dev_crossfit_predictions.csv), each checked against the gold dev files, the record's dev fingerprint "
        "and the Macro-F1 logged in ml_pipeline/runs.jsonl. A = candidate, B = reference; differences are A - B.",
        f"Bootstrap (configs/stats.yaml): {b.n_boot} resamples of {'base ids' if b.group_by_base_id else 'rows'} "
        f"(an English dev item and its IndicTrans2 hi/bn copies move together), seed {b.seed}, "
        f"{round(100 * b.ci_level)}% percentile intervals; P(A - B <= 0) = share of resamples where A does not beat B.",
        "Caveats: the intervals cover dev sampling noise only. They do not cover seed variance (the reason the "
        f"single-seed rule asks for a gain > {settings.acceptance.min_gain_seed_noise}), selection on this same "
        "dev (early stopping, kept best seeds) or the shift from translated news/tweets to native YouTube comments.",
        "The 'Single-seed rule' column applies the single-seed form of CLAUDE.md loop rule 5 to the observed gain. "
        "It helps reading but does not decide: a round that ran several seeds is decided on its seed means "
        "(ml_pipeline/results.md), and a pair whose runs differ in more than one thing is not a single-hypothesis "
        "test. Per-pair notes say which case applies.",
        "Commands run from the repo root with .venv/Scripts/python.exe; CPU only.",
        "",
    ]


def _pooled_cells(c: Comparison, name: str) -> str:
    """'A / B | A - B [CI] | P' of one pooled slice ('-' cells when the pair lacks its languages)."""
    d = c.paired.slices.get(name)
    if d is None:
        return "- | - | -"
    return (f"{d.a:.4f} / {d.b:.4f} | {d.diff.observed:+.4f} [{d.diff.ci_low:+.4f}, {d.diff.ci_high:+.4f}] "
            f"| {d.p_le_0:.4f}")


def _summary_table(results: list[tuple[dict, Comparison | None, str | None]], settings: StatsSettings) -> list[str]:
    pct = round(100 * settings.bootstrap.ci_level)
    pooled = [name for name, _ in settings.bootstrap.pooled]
    extra_head = "".join(f" {n} A / B | {n} A - B [{pct}% CI] | {n} P(A - B <= 0) |" for n in pooled)
    out = ["| # | Comparison | A | B | A - B | " + f"{pct}% CI | P(A - B <= 0) |{extra_head} Single-seed rule |",
           "|---|---|---|---|---|---|---|" + "---|---|---|" * len(pooled) + "---|"]
    for i, (pair, c, err) in enumerate(results, start=1):
        if c is None:
            out.append(f"| {i} | {pair['title']} | - | - | - | - | - |" + " - | - | - |" * len(pooled)
                       + f" NOT RUN: {err} |")
            continue
        d = c.paired.slices[ALL]
        verdict = "PASS" if c.check.passes else "FAIL"
        extra = "".join(f" {_pooled_cells(c, n)} |" for n in pooled)
        out.append(f"| {i} | {pair['title']} | {d.a:.4f} | {d.b:.4f} | {d.diff.observed:+.4f} "
                   f"| [{d.diff.ci_low:+.4f}, {d.diff.ci_high:+.4f}] | {d.p_le_0:.4f} |{extra} {verdict} |")
    return out + [""]


def run_plan(args: argparse.Namespace, settings: StatsSettings, cfg: Config, excluded: Mapping[str, str]) -> int:
    plan = yaml.safe_load(_abs(args.plan).read_text(encoding="utf-8")) or {}
    results: list[tuple[dict, Comparison | None, str | None]] = []
    for pair in plan["pairs"]:
        try:
            a = load_run(pair["a"], settings, cfg, _abs(args.data_dir), _abs(args.runs_log), excluded)
            b = load_run(pair["b"], settings, cfg, _abs(args.data_dir), _abs(args.runs_log), excluded)
            results.append((pair, compare(a, b, settings, cfg.labels), None))
        except (FileNotFoundError, ValueError) as exc:
            results.append((pair, None, str(exc).replace("|", "/")))
            print(f"NOT RUN {pair['title']}: {exc}", file=sys.stderr)
    md = _plan_header(Path(args.plan).as_posix(), settings) + _summary_table(results, settings)
    blobs = []
    for i, (pair, c, err) in enumerate(results, start=1):
        cmd = command_line(pair["a"], pair["b"], args)
        md += [f"## {i}. {pair['title']}", "", f"Command: `{cmd}`", ""]
        if pair.get("note"):
            md += [f"Note: {' '.join(str(pair['note']).split())}", ""]
        md.append(render_pair(c, settings) if c is not None else f"NOT RUN: {err}\n")
        blobs.append({"title": pair["title"], "command": cmd, "note": pair.get("note"), "error": err,
                      **(c.to_json() if c else {})})
    out_md = _abs(plan["out_md"])
    out_md.parent.mkdir(parents=True, exist_ok=True)
    out_md.write_text("\n".join(md), encoding="utf-8")
    if plan.get("out_json"):
        _abs(plan["out_json"]).write_text(json.dumps(blobs, indent=1), encoding="utf-8")
    n_bad = sum(c is None for _, c, _ in results)
    print(f"{len(results) - n_bad} of {len(results)} comparisons written to {_rel(out_md)}")
    return 1 if n_bad else 0


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    settings = load_stats_settings(_abs(args.stats_config))
    cfg = load_config(_abs(args.base_config))
    excluded = load_excluded_run_ids(_abs(args.results_config))
    if args.plan:
        return run_plan(args, settings, cfg, excluded)
    a = load_run(args.a, settings, cfg, _abs(args.data_dir), _abs(args.runs_log), excluded)
    b = load_run(args.b, settings, cfg, _abs(args.data_dir), _abs(args.runs_log), excluded)
    c = compare(a, b, settings, cfg.labels)
    sys.stdout.write(render_pair(c, settings))
    if args.json:
        Path(args.json).write_text(json.dumps(c.to_json(), indent=1), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
