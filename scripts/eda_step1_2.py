"""Pipeline steps 1-2 on data/interim/train_en.csv (+ input-only profile of the AISoMe test comments).

Run (after prepare_train.py and prepare_test_manifest.py):
    k:\\NLP\\.venv\\Scripts\\python.exe -I -X utf8 k:\\NLP\\scripts\\eda_step1_2.py

Read-only: counts and plots, nothing is fitted. Test inputs have no labels; only their script and
length are profiled, and guard.profile is never called on them (it would overwrite the train
profile). Writes ml_pipeline/data_profile.json, ml_pipeline/figures/0[12]_*.png and rewrites the
"## Step 1-2 findings" section plus the step 1/2 status lines of ml_pipeline/PIPELINE.md.
Idempotent: rerunning replaces its own lines instead of appending duplicates.
"""
from __future__ import annotations

import json
import re
import sys
from datetime import date
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
STATE = ROOT / "ml_pipeline"
PIPELINE_MD = STATE / "PIPELINE.md"
TRAIN = ROOT / "data" / "interim" / "train_en.csv"
TEST = ROOT / "data" / "interim" / "aisome_test_inputs.csv"
STATS = ROOT / "data" / "interim" / "train_en.stats.json"
SECTION = "## Step 1-2 findings"
LABELS = ["FAVOUR", "AGAINST", "NONE"]
SUBSETS = ["gwsd_train", "gwsd_heldout", "semeval_train", "semeval_test"]
SCRIPTS = ["devanagari", "bengali", "latin", "mixed", "other"]
# UTF-8 emoji/punctuation bytes mis-decoded as cp1252 ("ðŸ...", "â€...") or Latin-1 ("Ã", "Â").
MOJIBAKE = re.compile("\u00f0[\u0178\u009f]|\u00e2[\u20ac\u0080]|\u00c3|\u00c2")

sys.path.insert(0, str(STATE))
import guard  # noqa: E402


def ascii_safe(text: str) -> str:
    """guard's ledger uses the platform default encoding; keep explanations ASCII."""
    return text.encode("ascii", "backslashreplace").decode("ascii")


def subset_of(df: pd.DataFrame) -> pd.Series:
    s = pd.Series("semeval_" + df["semeval_split"].astype(str), index=df.index)
    gw = df["source"] == "gwsd"
    s[gw] = df.loc[gw, "gwsd_heldout"].map({True: "gwsd_heldout", False: "gwsd_train"})
    return s


def pct(a: int, b: int) -> str:
    return f"{a / b:.1%} ({a:,}/{b:,})"


# ------------------------------------------------------------------ PIPELINE.md
def reset_pipeline_md(step1: str, step2: str, summary: list[str]) -> None:
    text = PIPELINE_MD.read_text(encoding="utf-8")
    text = re.sub(r"(?m)^1\. Data inspection .*$", step1, text, count=1)
    text = re.sub(r"(?m)^2\. EDA .*$", step2, text, count=1)
    start = text.find(SECTION)
    if start != -1:
        nxt = text.find("\n## ", start + len(SECTION))
        text = text[:start] + (text[nxt + 1:] if nxt != -1 else "")
    text = text.rstrip("\n") + "\n\n" + SECTION + "\n" + "".join(f"{s}\n" for s in summary)
    PIPELINE_MD.write_text(text, encoding="utf-8")
    if text.find(SECTION) < text.rfind("\n## "):
        raise AssertionError("findings section is not last; guard.fig would append figure lines elsewhere")


# ------------------------------------------------------------------ figures
def fig_label_balance(df):
    ct = pd.crosstab(df["subset"], df["label"]).reindex(index=SUBSETS, columns=LABELS, fill_value=0)
    share = ct.div(ct.sum(axis=1), axis=0)
    f, ax = plt.subplots(figsize=(8, 3.2))
    left = pd.Series(0.0, index=share.index)
    colors = {"FAVOUR": "#4c72b0", "AGAINST": "#c44e52", "NONE": "#8c8c8c"}
    ylab = [f"{s} (n={ct.loc[s].sum():,})" for s in share.index]
    for lab in LABELS:
        ax.barh(ylab, share[lab], left=left, color=colors[lab], label=lab)
        left += share[lab]
    ax.invert_yaxis()
    ax.set_xlim(0, 1)
    ax.set_xlabel("share of rows")
    ax.set_title("Label balance by source / split (train_en.csv)")
    ax.legend(fontsize=8, loc="upper left", bbox_to_anchor=(1.01, 1), frameon=False)
    f.tight_layout()
    parts = [f"{s}: FAVOUR {share.loc[s, 'FAVOUR']:.1%}, AGAINST {share.loc[s, 'AGAINST']:.1%}, NONE {share.loc[s, 'NONE']:.1%} (n={ct.loc[s].sum():,})"
             for s in SUBSETS]
    diff = (share.loc["gwsd_train"] - share.loc["semeval_train"]).abs()
    lab = diff.idxmax()
    expl = ("Label shares per subset. " + "; ".join(parts) + f". The largest gap between the two training portions is "
            f"{lab}: {share.loc['gwsd_train', lab]:.1%} in gwsd_train vs {share.loc['semeval_train', lab]:.1%} in "
            f"semeval_train ({diff[lab] * 100:.1f} points), so the sources carry different priors; mixing them sets the prior "
            "a model learns, and neither is a known match for the unlabelled test comments.")
    return f, expl


def fig_length(df):
    f, axes = plt.subplots(1, 2, figsize=(10, 4), sharey=True)
    lines = []
    for ax, src in zip(axes, ["gwsd", "semeval2016"]):
        sub = df[df["source"] == src]
        data = [sub.loc[sub["label"] == lab, "n_words"].to_numpy() for lab in LABELS]
        ax.boxplot(data, showfliers=True)
        ax.set_xticks(range(1, 4))
        ax.set_xticklabels([f"{lab}\n(n={len(d):,})" for lab, d in zip(LABELS, data)])
        ax.set_title(src)
        med = sub.groupby("label")["n_words"].median()
        lines.append(f"{src} median words FAVOUR {med['FAVOUR']:g} / AGAINST {med['AGAINST']:g} / NONE {med['NONE']:g}")
    axes[0].set_ylabel("whitespace words (normalized text)")
    f.suptitle("Length by label and source")
    f.tight_layout()
    gap = df.groupby("source")["n_words"].median()
    within = max(float(df[df["source"] == s].groupby("label")["n_words"].median().agg(lambda m: m.max() - m.min()))
                 for s in ["gwsd", "semeval2016"])
    between = abs(float(gap["gwsd"] - gap["semeval2016"]))
    verdict = ("so length is a weak cue for both label and source here"
               if max(within, between) <= 3 else "so length carries label or source signal and should be checked as a shortcut")
    expl = ("; ".join(lines) + f". Label medians within a source differ by at most {within:g} words and the source "
            f"medians by {between:g} (gwsd {gap['gwsd']:g} vs semeval2016 {gap['semeval2016']:g}), {verdict}.")
    return f, expl


def fig_against(df):
    ct = df[df["label"] == "AGAINST"]["subset"].value_counts().reindex(SUBSETS, fill_value=0)
    f, ax = plt.subplots(figsize=(7, 3))
    bars = ax.bar(ct.index, ct.to_numpy(), color="#c44e52")
    ax.bar_label(bars, padding=2, fontsize=8)
    ax.set_ylabel("AGAINST rows")
    ax.set_title("AGAINST examples per source / split")
    f.tight_layout()
    total = int(ct.sum())
    pool = int(ct["gwsd_train"] + ct["semeval_train"])
    expl = (f"{total:,} AGAINST rows in total; {ct['gwsd_train']:,} in GWSD (not held out), {ct['gwsd_heldout']:,} in GWSD's "
            f"held-out 200, {ct['semeval_train']:,} in SemEval train and {ct['semeval_test']:,} in SemEval test gold. "
            f"Excluding both official test portions leaves {pool:,}, of which GWSD supplies {ct['gwsd_train'] / pool:.1%}: "
            "stage 2 (FAVOUR vs AGAINST) learns AGAINST almost entirely from English news sentences.")
    return f, expl


def fig_test_scripts(test):
    ct = pd.crosstab(test["lang"], test["script"]).reindex(index=["hi", "bn"], columns=SCRIPTS, fill_value=0)
    f, ax = plt.subplots(figsize=(8, 2.6))
    left = pd.Series(0, index=ct.index)
    cmap = plt.get_cmap("Set2")
    for i, s in enumerate(SCRIPTS):
        ax.barh(ct.index, ct[s], left=left, color=cmap(i), label=s)
        for y, (l, v) in enumerate(zip(left, ct[s])):
            if v:
                ax.text(l + v / 2, y, str(v), ha="center", va="center", fontsize=8)
        left += ct[s]
    ax.invert_yaxis()
    ax.set_xlabel("test comments (inputs only, no labels)")
    ax.set_title("Script mix of AISoMe test inputs (stance.normalize.detect_script)")
    ax.legend(fontsize=8, loc="upper left", bbox_to_anchor=(1.01, 1), frameon=False)
    f.tight_layout()
    moj = test["text"].str.contains(MOJIBAKE)
    parts = []
    for lang in ["hi", "bn"]:
        g = test["lang"] == lang
        mixed = g & (test["script"] == "mixed")
        parts.append(f"{lang}: " + ", ".join(f"{s} {ct.loc[lang, s]}" for s in SCRIPTS if ct.loc[lang, s])
                     + f"; {int((mixed & moj).sum())} of the {int(mixed.sum())} mixed rows contain mojibake "
                       "(emoji UTF-8 bytes F0 9F.. shown as cp1252 letters U+00F0 U+0178), the others a few Latin letters")
    n_latin = int(ct["latin"].sum())
    roman = ("No row is Latin-only (Romanized), so transliteration is not needed"
             if n_latin == 0 else f"{n_latin} rows are Latin-only (possibly Romanized)")
    expl = ("Test inputs only (no labels exist). " + "; ".join(parts) + f". {roman}; 'mixed' means any letter from a "
            "second script (stricter than the 80% dominance rule in SOURCE.md). Mojibake should be repaired or stripped "
            "identically for train and test in step 4.")
    return f, expl


def fig_test_length(train, test):
    groups = {"train gwsd (en)": train.loc[train["source"] == "gwsd"],
              "train semeval (en)": train.loc[train["source"] == "semeval2016"],
              "test hi": test.loc[test["lang"] == "hi"], "test bn": test.loc[test["lang"] == "bn"]}
    f, axes = plt.subplots(1, 2, figsize=(11, 4))
    for col, ax in zip(["n_chars", "n_words"], axes):
        for name, g in groups.items():
            v = g[col].sort_values().to_numpy()
            ax.plot(v, (pd.Series(range(1, len(v) + 1)) / len(v)).to_numpy(), label=f"{name} (n={len(v):,})")
        ax.set_xscale("log")
        ax.set_xlabel(f"{col} (normalized text, log scale)")
        ax.set_ylabel("cumulative share")
        ax.grid(alpha=0.3)
    axes[1].legend(fontsize=8)
    f.suptitle("Length: test inputs vs English training text (ECDF)")
    f.tight_layout()
    med = {k: (g["n_chars"].median(), g["n_words"].median()) for k, g in groups.items()}
    gmax = int(groups["train gwsd (en)"]["n_chars"].max())
    smax = int(groups["train semeval (en)"]["n_chars"].max())
    trmax = max(gmax, smax)
    over = {k: int((groups[k]["n_chars"] > trmax).sum()) for k in ["test hi", "test bn"]}
    expl = ("Median chars / words: " + "; ".join(f"{k} {c:g} / {w:g}" for k, (c, w) in med.items())
            + f". The longest training text has {trmax} chars, yet {over['test hi']} hi and {over['test bn']} bn test "
            "comments are longer, so test inputs have a longer tail than any training text. Words and chars are not "
            "comparable across scripts and subword vocabularies, so check token counts against max_len=128 with the "
            "actual tokenizers before choosing truncation.")
    return f, expl


def main() -> int:
    if not sys.flags.utf8_mode:
        raise SystemExit("run with -X utf8 so guard's PIPELINE.md writes stay UTF-8")
    train = pd.read_csv(TRAIN, encoding="utf-8", keep_default_na=True)
    test = pd.read_csv(TEST, encoding="utf-8", dtype={"id": str, "raw_id": str})

    profile = guard.profile(train, target="label", group_col="group", state_dir=STATE)

    plot = train.copy()
    plot["subset"] = subset_of(plot)
    plot["n_chars"] = plot["text"].str.len()
    plot["n_words"] = plot["text"].str.split().str.len()
    by_src = pd.crosstab(plot["source"], plot["label"]).reindex(columns=LABELS)
    suspects = sorted({s["column"] for s in profile["leakage_suspects"]})
    tscript = {lang: g["script"].value_counts().to_dict() for lang, g in test.groupby("lang")}

    stats = json.loads(STATS.read_text(encoding="utf-8"))
    dd = stats["dedup"]
    n_conf = int(dd.get("conflict_rows_within", 0) + dd.get("conflict_rows_across", 0))
    fmt_scripts = lambda d: " / ".join(f"{k} {v}" for k, v in d.items())  # noqa: E731
    moj_test = {lang: int(g["text"].str.contains(MOJIBAKE).sum()) for lang, g in test.groupby("lang")}
    today = date.today().isoformat()
    step1 = (f"1. Data inspection — done ({today}): data/interim/train_en.csv = {len(train):,} English rows "
             f"(GWSD {int(by_src.loc['gwsd'].sum()):,}, SemEval climate {int(by_src.loc['semeval2016'].sum()):,}) after "
             f"dropping {stats['gwsd_screening_rows_dropped']} GWSD screening rows and {dd['rows_removed_total']} duplicate "
             f"rows ({n_conf} of them conflicting-label copies); profile in ml_pipeline/data_profile.json "
             f"(leakage suspects: {', '.join(suspects) or 'none'}, all target-derived columns).")
    step2 = (f"2. EDA — done ({today}): figures in ml_pipeline/figures (01_/02_); AGAINST is "
             f"{pct(int(by_src.loc['gwsd', 'AGAINST']), int(by_src.loc['gwsd'].sum()))} of GWSD but "
             f"{pct(int(by_src.loc['semeval2016', 'AGAINST']), int(by_src.loc['semeval2016'].sum()))} of SemEval; "
             f"test inputs (no labels) hi {fmt_scripts(tscript['hi'])}, bn {fmt_scripts(tscript['bn'])}.")
    summary = [
        "- Scope: train = data/interim/train_en.csv (rules: data/interim/train_en.README.md); test = INPUTS ONLY "
        "(data/interim/aisome_test_inputs.csv), no labels exist, never labelled or tuned on.",
        "- Counts source x label: " + "; ".join(
            f"{s}: " + ", ".join(f"{lab} {int(by_src.loc[s, lab])}" for lab in LABELS) for s in by_src.index) + ".",
        f"- Dedup removals: {json.dumps(dd)} (log: data/interim/train_en_dedup_log.csv).",
        f"- Encoding damage left in text for step 4: train {json.dumps(stats['mojibake_rows'])} rows (punctuation "
        f"mojibake); test inputs {json.dumps(moj_test)} rows (emoji mojibake).",
        f"- data_profile.json traits: {json.dumps(profile['traits'])}.",
        f"- Leakage suspects flagged by guard: {', '.join(suspects) or 'none'}. These are target-derived audit columns "
        "(label_argmax/label_majority/gwsd_p_*) and must never be features.",
        "- Caveat for 02_distributions/02_correlations (generic guard figures): their only numeric columns are the "
        "target-derived gwsd_p_* (GWSD rows only), and `label` enters the correlation as arbitrary integer codes of a "
        "nominal class, so the reported correlation depends on code order; gwsd_p_* are leakage by construction "
        "whatever the 0.95 rule says.",
        f"- Groups straddling GWSD's held-out split: {stats['groups'].get('multi_row_groups_straddling_gwsd_heldout', 0)} "
        "(near-copies on both sides; handle at step 6 if GWSD held-out becomes an English dev set).",
    ]
    reset_pipeline_md(step1, step2, [ascii_safe(s) for s in summary])

    paths = guard.eda_figures(train, target="label", state_dir=STATE)
    for name, build in [("label_balance_by_source", lambda: fig_label_balance(plot)),
                        ("length_by_label_and_source", lambda: fig_length(plot)),
                        ("against_counts_by_source", lambda: fig_against(plot)),
                        ("test_inputs_script_mix_by_language", lambda: fig_test_scripts(test)),
                        ("test_inputs_length_vs_train", lambda: fig_test_length(plot, test))]:
        figure, expl = build()
        paths.append(guard.fig(2, name, figure, ascii_safe(expl), state_dir=STATE))

    print(json.dumps({"figures": [p.name for p in paths], "leakage_suspects": profile["leakage_suspects"],
                      "traits": profile["traits"], "test_script": tscript,
                      "test_mojibake_rows": {lang: int(g["text"].str.contains(MOJIBAKE).sum()) for lang, g in test.groupby("lang")}},
                     indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
