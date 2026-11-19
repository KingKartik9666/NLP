"""Pipeline step 6: freeze train / dev / holdout from data/processed/en_model.csv.

Run (after scripts/build_tables.py):
    k:\\NLP\\.venv\\Scripts\\python.exe -X utf8 k:\\NLP\\scripts\\make_splits.py

- train   = pool == train_pool (GWSD not held out + SemEval official train), minus the train-side
            copy of any group that also has a row in heldout_pool (logged in split_log.csv).
- heldout_pool (GWSD in_held_out_test + SemEval climate test gold) is halved with
  stance.split.stratified_group_halves, stratified by label x source, seed 42:
    dev     = model selection (user decision 2026-11-17)
    holdout = internal English test, touched exactly once at step 14 via guard.final_test.
- Why not guard.split: it stratifies on its `target` column only, and the frame it freezes is
  fingerprinted over every column; a label x source stratum column inside the frozen frame would be
  handed to predict_fn at step 14 (label leakage). So the holdout is registered here with guard's own
  fingerprint function and state schema, after re-reading holdout.csv with stance.split.load_split_frame
  (the loader step 14 must use), and the fingerprint is verified on that reloaded frame.
- Asserts: no id, group, normalized text or near-duplicate key in two splits; guard.check_no_overlap.
Writes data/processed/{train,dev,holdout}.csv, split_log.csv, split_report.json/.md,
ml_pipeline/.guard_state.json and the figure ml_pipeline/figures/06_split_balance.png.
"""
from __future__ import annotations

import importlib.util
import json
from datetime import date
from pathlib import Path

import pandas as pd

from stance.split import SPLIT_COLUMNS, load_split_frame, stratified_group_halves

ROOT = Path(__file__).resolve().parents[1]
PROC = ROOT / "data" / "processed"
ML = ROOT / "ml_pipeline"
SEED = 42
LABELS = ["FAVOUR", "AGAINST", "NONE"]
COLORS = {"FAVOUR": "#4c72b0", "AGAINST": "#c44e52", "NONE": "#8c8c8c"}  # same as the step-2 figures
SPLITS = ["train", "dev", "holdout"]


def _module(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


guard = _module("guard", ML / "guard.py")
near_dup_key = _module("eda01", ML / "01_eda.py").near_dup_key


def resolve_straddlers(train: pd.DataFrame, heldout: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Drop train rows whose group also has a heldout_pool row; return (train, log)."""
    shared = set(train["group"]) & set(heldout["group"])
    drop = train["group"].isin(shared)
    held_ids = heldout.groupby("group")["id"].agg("|".join)
    log = train.loc[drop, ["id", "group", "label", "source", "text"]].assign(
        reason="group straddles train_pool/heldout_pool: train-side copy removed",
        heldout_ids=lambda d: d["group"].map(held_ids),
        heldout_texts=lambda d: d["group"].map(heldout.groupby("group")["text"].agg(" || ".join)))
    return train.loc[~drop].reset_index(drop=True), log


def assert_disjoint(frames: dict[str, pd.DataFrame]) -> dict:
    checks = {}
    keys = {
        "id": lambda f: set(f["id"]),
        "group": lambda f: set(f["group"]),
        "normalized_text_casefold": lambda f: set(f["text"].str.casefold()),
        "near_dup_key": lambda f: set(k for k in f["text"].map(near_dup_key) if k),
    }
    names = list(frames)
    for kind, fn in keys.items():
        sets = {n: fn(frames[n]) for n in names}
        for i, a in enumerate(names):
            for b in names[i + 1:]:
                common = sets[a] & sets[b]
                checks[f"{kind}:{a}&{b}"] = len(common)
                if common:
                    raise AssertionError(f"{len(common)} {kind} value(s) in both {a} and {b}: {sorted(common)[:3]}")
    guard.check_no_overlap(*frames.values())  # identical full rows
    return checks


def check_freeze(holdout: pd.DataFrame) -> str:
    """Fingerprint the holdout AS STEP 14 WILL LOAD IT and compare with any existing freeze.

    Runs before any split file is written, so a rerun that would change the holdout raises and
    leaves holdout.csv and .guard_state.json consistent with each other.
    """
    tmp = PROC / "holdout.csv.tmp"
    holdout[SPLIT_COLUMNS].to_csv(tmp, index=False, encoding="utf-8")
    try:
        fingerprint = guard._fingerprint(load_split_frame(tmp))
    finally:
        tmp.unlink()
    state_path = ML / guard.STATE_FILE
    if state_path.is_file():
        state = json.loads(state_path.read_text(encoding="utf-8"))
        if state["test_fingerprint"] != fingerprint:
            raise AssertionError(f"{state_path} already freezes a DIFFERENT holdout; nothing was written. "
                                 "An upstream change (cleaning, tables, seed) altered the holdout: ask the user.")
    return fingerprint


def register_holdout(path: Path, fingerprint: str) -> dict:
    """Write guard's state (if absent) and verify the written holdout.csv against it."""
    state_path = ML / guard.STATE_FILE
    if state_path.is_file():
        status = "already registered (same fingerprint), left unchanged"
    else:
        state = {
            "test_fingerprint": fingerprint,
            "n_test": int(len(load_split_frame(path))),
            "test_touches": 0,
            "duplicates_dropped": 0,
            "split": "stratified label x source halves of heldout_pool (scripts/make_splits.py), seed 42",
            "created": date.today().isoformat(),
            "test_file": "data/processed/holdout.csv",
            "load_with": "stance.split.load_split_frame",
            "target": "label",
        }
        state_path.write_text(json.dumps(state, indent=2), encoding="utf-8")
        status = "registered"
    reread = json.loads(state_path.read_text(encoding="utf-8"))
    if guard._fingerprint(load_split_frame(path)) != reread["test_fingerprint"]:
        raise AssertionError("reloaded holdout does not match the frozen fingerprint")
    return {"status": status, "state_file": str(state_path.relative_to(ROOT)), "n_test": reread["n_test"],
            "test_touches": reread["test_touches"], "fingerprint": reread["test_fingerprint"]}


def counts(frames: dict[str, pd.DataFrame]) -> dict:
    out = {}
    for name, f in frames.items():
        ct = pd.crosstab(f["source"], f["label"]).reindex(columns=LABELS, fill_value=0)
        out[name] = {s: {k: int(v) for k, v in row.items()} for s, row in ct.iterrows()}
        out[name]["total"] = {k: int(v) for k, v in f["label"].value_counts().reindex(LABELS, fill_value=0).items()}
    return out


def write_report(frames, table, checks, straddle_log, guard_info) -> None:
    lines = ["# Step 6 split report (generated by scripts/make_splits.py)", "",
             f"Seed {SEED}. Rows: " + ", ".join(f"{n} {len(f):,}" for n, f in frames.items()) + ".", "",
             "| split | source | FAVOUR | AGAINST | NONE | total |", "|---|---|---|---|---|---|"]
    for name in SPLITS:
        for src, row in table[name].items():
            total = sum(row.values())
            lines.append(f"| {name} | {src} | " + " | ".join(f"{row[l]:,}" for l in LABELS) + f" | {total:,} |")
    lines += ["", "Label shares: " + "; ".join(
        f"{n}: " + ", ".join(f"{l} {table[n]['total'][l] / len(frames[n]):.1%}" for l in LABELS) for n in SPLITS), "",
        f"Train rows removed because their group straddles train/heldout: {len(straddle_log)} "
        f"({', '.join(straddle_log['id'])}); see split_log.csv.", "",
        "Disjointness checks (count of shared values; all must be 0): " + json.dumps(checks), "",
        f"Holdout frozen in {guard_info['state_file']}: {guard_info['status']}; n_test {guard_info['n_test']}, "
        f"touches {guard_info['test_touches']}. Step 14 must load it with stance.split.load_split_frame and call "
        "guard.final_test(..., target='label', state_dir=<abs ml_pipeline>, pipeline_md=<abs PIPELINE.md>).", ""]
    (PROC / "split_report.md").write_text("\n".join(lines), encoding="utf-8")


def figure(frames: dict[str, pd.DataFrame]) -> str:
    plt = guard._plt()
    rows = []
    for name in SPLITS:
        f = frames[name]
        rows.append((f"{name} (all, n={len(f):,})", f))
        for src in sorted(f["source"].unique()):
            g = f[f["source"] == src]
            rows.append((f"  {name} | {src} (n={len(g):,})", g))
    fig, ax = plt.subplots(figsize=(9, 0.5 * len(rows) + 1.4))
    ylabels = [r[0] for r in rows][::-1]
    for y, (_, g) in enumerate(rows[::-1]):
        share = g["label"].value_counts(normalize=True).reindex(LABELS, fill_value=0)
        left = 0.0
        for lab in LABELS:
            w = float(share[lab])
            ax.barh(y, w, left=left, color=COLORS[lab], edgecolor="white", linewidth=2,
                    label=lab if y == 0 else None)
            if w >= 0.05:
                ax.text(left + w / 2, y, f"{w:.0%}", ha="center", va="center", color="white", fontsize=8)
            left += w
    ax.set_yticks(range(len(rows)))
    ax.set_yticklabels(ylabels, fontsize=8)
    ax.set_xlim(0, 1)
    ax.set_xlabel("share of rows")
    ax.set_title("Label share per split (and per source within each split)")
    ax.legend(ncol=3, loc="upper center", bbox_to_anchor=(0.5, -0.12), frameon=False)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)

    def sh(f, lab):
        return (f["label"] == lab).mean()

    t, d, h = (frames[n] for n in SPLITS)
    gap = max(abs(sh(d, l) - sh(h, l)) for l in LABELS)
    worst = max(LABELS, key=lambda l: abs(sh(t, l) - sh(h, l)))
    sem_against = {n: int(((frames[n]["source"] == "semeval2016") & (frames[n]["label"] == "AGAINST")).sum()) for n in SPLITS}
    explanation = (
        f"Label shares: train FAVOUR {sh(t, 'FAVOUR'):.1%} / AGAINST {sh(t, 'AGAINST'):.1%} / NONE {sh(t, 'NONE'):.1%} "
        f"(n={len(t):,}); dev {sh(d, 'FAVOUR'):.1%} / {sh(d, 'AGAINST'):.1%} / {sh(d, 'NONE'):.1%} (n={len(d)}); "
        f"holdout {sh(h, 'FAVOUR'):.1%} / {sh(h, 'AGAINST'):.1%} / {sh(h, 'NONE'):.1%} (n={len(h)}). "
        f"Dev and holdout differ by at most {gap * 100:.1f} points on any label because both halves are stratified by "
        f"label x source. Train differs most from holdout on {worst} ({sh(t, worst):.1%} vs {sh(h, worst):.1%}) because the "
        f"held-out pool contains SemEval test gold, which is FAVOUR-heavy; this is a real prior shift, so threshold or prior "
        f"tuning on dev transfers to holdout but not necessarily to the hi/bn test comments. SemEval AGAINST has only "
        f"{sem_against['dev']} dev and {sem_against['holdout']} holdout rows, so per-source AGAINST metrics there are very noisy.")
    path = guard.fig(6, "split_balance", fig, explanation, state_dir=ML)
    return f"{path.name}: {explanation}"


def main() -> int:
    model = pd.read_csv(PROC / "en_model.csv", encoding="utf-8", dtype=str, keep_default_na=False)
    if set(model["pool"]) != {"train_pool", "heldout_pool"}:
        raise AssertionError(f"unexpected pool values {set(model['pool'])}")
    train = model.loc[model["pool"] == "train_pool", SPLIT_COLUMNS].reset_index(drop=True)
    heldout = model.loc[model["pool"] == "heldout_pool", SPLIT_COLUMNS].reset_index(drop=True)
    train, straddle_log = resolve_straddlers(train, heldout)
    dev, holdout = stratified_group_halves(heldout, strata=["label", "source"], group_col="group", seed=SEED)
    frames = {"train": train.sort_values("id").reset_index(drop=True), "dev": dev, "holdout": holdout}
    checks = assert_disjoint(frames)
    if sum(len(f) for f in frames.values()) + len(straddle_log) != len(model):
        raise AssertionError("rows lost or duplicated by the split")

    PROC.mkdir(parents=True, exist_ok=True)
    fingerprint = check_freeze(frames["holdout"])  # before anything is written
    for name, f in frames.items():
        f[SPLIT_COLUMNS].to_csv(PROC / f"{name}.csv", index=False, encoding="utf-8")
    straddle_log.to_csv(PROC / "split_log.csv", index=False, encoding="utf-8")
    guard_info = register_holdout(PROC / "holdout.csv", fingerprint)
    table = counts(frames)
    write_report(frames, table, checks, straddle_log, guard_info)
    fig_line = figure(frames)
    report = {"seed": SEED, "rows": {n: int(len(f)) for n, f in frames.items()},
              "counts_label_x_source": table, "train_rows_removed_straddling": straddle_log["id"].tolist(),
              "disjointness_checks": checks, "guard": guard_info, "figure": fig_line}
    (PROC / "split_report.json").write_text(json.dumps(report, indent=1), encoding="utf-8")
    print(json.dumps(report, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
