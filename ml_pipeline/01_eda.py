import marimo

__generated_with = "0.25.2"
app = marimo.App(width="medium")

with app.setup:
    # Pipeline steps 1-3: data inspection, EDA and the draft problem contract.
    # Read-only: nothing here learns parameters from the data.
    import os
    import re
    import sys
    import unicodedata
    from pathlib import Path

    import marimo as mo
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import pandas as pd

    NOTEBOOK_DIR = Path(__file__).resolve().parent
    PROJECT_ROOT = NOTEBOOK_DIR.parent
    if str(NOTEBOOK_DIR) not in sys.path:
        sys.path.insert(0, str(NOTEBOOK_DIR))
    import guard

    from stance.config import load_config
    from stance.data import load_comments

    PLACEHOLDER_RE = re.compile(r"<(?:url|user)>")


@app.function
def resolve_path(value: str | os.PathLike, root: Path) -> Path:
    """Absolute paths pass through; relative ones are taken relative to `root` (not the cwd)."""
    path = Path(value).expanduser()
    return path if path.is_absolute() else root / path


@app.function
def ascii_safe(text: str) -> str:
    """guard's figure ledger writes PIPELINE.md with the platform default encoding (cp1252 on
    Windows), so explanations are kept ASCII; any other character is escaped, not dropped."""
    return text.encode("ascii", "backslashreplace").decode("ascii")


@app.function
def near_dup_key(text: str) -> str:
    """Text reduced to its letters and combining marks: NFKC, casefolded, with <url>/<user>
    placeholders, digits, punctuation and emoji turned into spaces, format characters (ZWJ,
    ZWNJ, zero-width space; category Cf) deleted outright so a joiner variant of a word keeps
    the same key, and whitespace collapsed.
    Two comments with the same non-empty key are near-duplicates."""
    if not isinstance(text, str):
        return ""
    text = unicodedata.normalize("NFKC", PLACEHOLDER_RE.sub(" ", text)).casefold()
    kept = []
    for ch in text:
        category = unicodedata.category(ch)
        if category[0] in "LM":
            kept.append(ch)
        elif category != "Cf":
            kept.append(" ")
    return " ".join("".join(kept).split())


@app.function
def build_manifest(comments: pd.DataFrame) -> pd.DataFrame:
    """One row per comment: id, label, script, [lang], n_chars, n_words, is_empty,
    is_exact_dup, is_near_dup, near_dup_group_size, dup_stance_conflict.

    Duplicate flags mark every member of a duplicate group (not just the later copies).
    Empty texts are never flagged as duplicates; they have their own flag.
    """
    text = comments["text"].fillna("").astype(str)
    out = pd.DataFrame({"id": comments["id"], "label": comments["label"], "script": comments["script"]})
    if "lang" in comments.columns:
        out["lang"] = comments["lang"]
    out["n_chars"] = text.str.len().astype(int)
    out["n_words"] = text.str.split().str.len().fillna(0).astype(int)
    out["is_empty"] = text.str.strip() == ""

    nonempty = ~out["is_empty"]
    out["is_exact_dup"] = text.where(nonempty).duplicated(keep=False) & nonempty

    keys = text.map(near_dup_key)
    has_key = keys != ""
    sizes = keys[has_key].value_counts()
    out["near_dup_group_size"] = keys.map(sizes).where(has_key, 1).astype(int)
    out["is_near_dup"] = out["near_dup_group_size"] > 1
    labels_per_key = out.loc[has_key, "label"].groupby(keys[has_key]).nunique()
    conflict_keys = set(labels_per_key[labels_per_key > 1].index)
    out["dup_stance_conflict"] = has_key & keys.isin(conflict_keys)
    return out.reset_index(drop=True)


@app.function
def duplicate_summary(manifest: pd.DataFrame, texts: pd.Series) -> dict:
    """Counts for the duplicate figure. Group counts use sum(1/group_size) over member rows."""
    texts = texts.fillna("").astype(str).reset_index(drop=True)
    nonempty = ~manifest["is_empty"].to_numpy()
    near = manifest[manifest["is_near_dup"]]
    conflict = manifest[manifest["dup_stance_conflict"]]
    return {
        "n_rows": int(len(manifest)),
        "empty_texts": int(manifest["is_empty"].sum()),
        "exact_dup_rows": int(manifest["is_exact_dup"].sum()),
        "exact_dup_extra_copies": int(texts[nonempty].duplicated().sum()),
        "near_dup_rows": int(len(near)),
        "near_dup_groups": int(round(float((1.0 / near["near_dup_group_size"]).sum()))),
        "conflicting_label_groups": int(round(float((1.0 / conflict["near_dup_group_size"]).sum()))),
        "conflicting_label_rows": int(len(conflict)),
    }


@app.function
def label_order(manifest: pd.DataFrame) -> list[str]:
    return manifest["label"].astype(str).value_counts().index.tolist()


@app.function
def share_range(manifest: pd.DataFrame, by: str, label: str) -> str:
    """Sentence on how the share of `label` varies across the groups of column `by`."""
    groups = manifest[by].astype(str)
    sizes = groups.value_counts()
    if len(sizes) < 2:
        return f"All rows share one {by} value ({sizes.index[0]}), so no {by} comparison is possible."
    share = (manifest["label"].astype(str) == label).groupby(groups).mean()
    lo, hi = share.idxmin(), share.idxmax()
    return (f"Across {len(sizes)} {by} groups the {label} share ranges from {share[lo]:.1%} "
            f"({lo}, n={sizes[lo]:,}) to {share[hi]:.1%} ({hi}, n={sizes[hi]:,}).")


@app.function
def label_balance_figure(manifest: pd.DataFrame):
    """Stacked label shares overall, by lang (if present) and by script. Returns (figure, explanation)."""
    order = label_order(manifest)
    panels = [("overall", pd.Series("all", index=manifest.index))]
    if "lang" in manifest.columns:
        panels.append(("lang", manifest["lang"].astype(str)))
    panels.append(("script", manifest["script"].astype(str)))

    heights = [max(1, panel.nunique()) for _, panel in panels]
    f, axes = plt.subplots(len(panels), 1, figsize=(8, 1.2 + 0.45 * sum(heights) + 0.6 * len(panels)),
                           gridspec_kw={"height_ratios": heights}, squeeze=False)
    cmap = plt.get_cmap("tab10")
    for ax, (name, groups) in zip(axes[:, 0], panels):
        table = pd.crosstab(groups, manifest["label"].astype(str), normalize="index").reindex(columns=order, fill_value=0)
        sizes = groups.value_counts().reindex(table.index)
        left = pd.Series(0.0, index=table.index)
        ylabels = [f"{g} (n={sizes[g]:,})" for g in table.index]
        for i, label in enumerate(order):
            ax.barh(ylabels, table[label].to_numpy(), left=left.to_numpy(), color=cmap(i % 10), label=label)
            left += table[label]
        ax.set_xlim(0, 1)
        ax.set_title("Label share overall" if name == "overall" else f"Label share by {name}", fontsize=10, loc="left")
    axes[0, 0].legend(title="label", fontsize=8, loc="upper left", bbox_to_anchor=(1.01, 1), frameon=False)
    axes[-1, 0].set_xlabel("share of comments")
    f.tight_layout()

    balance = manifest["label"].astype(str).value_counts(normalize=True)
    top, minor = balance.index[0], balance.index[-1]
    parts = [f"Overall {top} is {balance[top]:.1%} and {minor} is {balance[minor]:.1%} of {len(manifest):,} comments."]
    if "lang" in manifest.columns:
        parts.append(share_range(manifest, "lang", minor))
    else:
        parts.append("The file has no lang column, so language balance is unknown (script is not language). "
                     + share_range(manifest, "script", minor))
    return f, " ".join(parts)


@app.function
def length_figure(manifest: pd.DataFrame, max_len: int):
    """Whitespace word counts per label. Returns (figure, explanation)."""
    order = label_order(manifest)
    data = [manifest.loc[manifest["label"].astype(str) == lab, "n_words"].to_numpy() for lab in order]
    f, ax = plt.subplots(figsize=(7, 4))
    ax.boxplot(data, showfliers=True)
    ax.set_xticks(range(1, len(order) + 1))
    ax.set_xticklabels(order)
    ax.set_ylabel("whitespace words per comment")
    ax.set_title("Comment length by label")
    if manifest["n_words"].max() >= max_len:
        ax.axhline(max_len, color="grey", linestyle="--", linewidth=1)
        ax.text(0.55, max_len, f" max_len={max_len}", va="bottom", fontsize=8, color="grey")

    medians = manifest.groupby(manifest["label"].astype(str))["n_words"].median()
    per_label = ", ".join(f"{lab} {medians[lab]:g}" for lab in order)
    over = int((manifest["n_words"] > max_len).sum())
    explanation = (f"Median words per comment: {per_label} (overall {manifest['n_words'].median():g}; "
                   f"median {manifest['n_chars'].median():g} characters). {over:,} comments "
                   f"({over / len(manifest):.1%}) exceed {max_len} whitespace words; every word becomes at least "
                   f"one subword token, so this is a lower bound on truncation at max_len={max_len}.")
    return f, explanation


@app.function
def script_mix_figure(manifest: pd.DataFrame):
    """Script shares within each label. Returns (figure, explanation)."""
    order = label_order(manifest)
    table = pd.crosstab(manifest["label"].astype(str), manifest["script"].astype(str), normalize="index").reindex(order)
    scripts = manifest["script"].astype(str).value_counts().index.tolist()
    table = table.reindex(columns=scripts, fill_value=0)
    f, ax = plt.subplots(figsize=(7, 1.2 + 0.5 * len(order)))
    cmap = plt.get_cmap("Set2")
    left = pd.Series(0.0, index=table.index)
    for i, script in enumerate(scripts):
        ax.barh(table.index, table[script].to_numpy(), left=left.to_numpy(), color=cmap(i % 8), label=script)
        left += table[script]
    ax.set_xlim(0, 1)
    ax.set_xlabel("share of comments with this label")
    ax.set_title("Script mix within each label")
    ax.legend(title="script", fontsize=8, loc="upper left", bbox_to_anchor=(1.01, 1), frameon=False)
    f.tight_layout()

    overall = manifest["script"].astype(str).value_counts(normalize=True)
    explanation = f"{overall.index[0]} is the most common script ({overall.iloc[0]:.1%} of comments)."
    if len(order) >= 2 and len(scripts) >= 2:
        spread = table.max() - table.min()
        s = spread.idxmax()
        lo_lab, hi_lab = table[s].idxmin(), table[s].idxmax()
        explanation += (f" The script whose share differs most between labels is {s}: {table.loc[lo_lab, s]:.1%} "
                        f"of {lo_lab} vs {table.loc[hi_lab, s]:.1%} of {hi_lab}; a large gap means script alone "
                        "partly predicts the label, so errors should be sliced by script later.")
    return f, explanation


@app.function
def duplicates_figure(summary: dict):
    """Bar chart of empty / duplicate counts. Returns (figure, explanation)."""
    items = {
        "empty texts": summary["empty_texts"],
        "exact-duplicate rows": summary["exact_dup_rows"],
        "near-duplicate rows": summary["near_dup_rows"],
        "near-duplicate groups": summary["near_dup_groups"],
        "groups with conflicting labels": summary["conflicting_label_groups"],
    }
    f, ax = plt.subplots(figsize=(7, 3))
    bars = ax.barh(list(items)[::-1], list(items.values())[::-1], color="#4c72b0")
    ax.bar_label(bars, padding=3, fontsize=8)
    ax.set_xlabel("count")
    ax.set_title(f"Empty and duplicate texts (of {summary['n_rows']:,} comments)")
    f.tight_layout()

    if not any(items.values()):
        return f, f"No empty, exact-duplicate or near-duplicate texts among {summary['n_rows']:,} comments."
    explanation = (
        f"{summary['empty_texts']:,} texts are empty; {summary['exact_dup_rows']:,} rows share an identical normalized text "
        f"({summary['exact_dup_extra_copies']:,} extra copies) and {summary['near_dup_rows']:,} rows fall in "
        f"{summary['near_dup_groups']:,} near-duplicate groups (same letters after casefolding and removing "
        f"punctuation, digits, emoji and url/user placeholders), {summary['conflicting_label_groups']:,} of them "
        "with conflicting labels. guard.split drops only fully identical rows and every row has its own id, so "
        "these must be deduplicated or grouped before step 6 or they leak across splits."
    )
    return f, explanation


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    # Steps 1-3: data inspection, EDA, problem contract

    Read-only pass over the instructor's **training** file. Nothing here learns from the data:
    it loads, counts and plots. Figures go to `<state dir>/figures/` and each one's explanation is
    appended to `<state dir>/PIPELINE.md` by `guard.fig`.

    Paths can be overridden with environment variables (used by the tests):
    `STANCE_DATA_PATH`, `STANCE_CONFIG_PATH`, `STANCE_STATE_DIR`. Relative paths are resolved
    against the project root, not the working directory.
    """)
    return


@app.cell
def _():
    # Edit these two constants (or set the env vars) when the instructor data arrives.
    DATA_PATH = os.environ.get("STANCE_DATA_PATH", "data/raw/train.csv")
    CONFIG_PATH = os.environ.get("STANCE_CONFIG_PATH", "configs/default.yaml")
    STATE_DIR = os.environ.get("STANCE_STATE_DIR", str(NOTEBOOK_DIR))

    data_path = resolve_path(DATA_PATH, PROJECT_ROOT)
    config_path = resolve_path(CONFIG_PATH, PROJECT_ROOT)
    state_dir = resolve_path(STATE_DIR, PROJECT_ROOT)

    _missing = not data_path.is_file()
    if _missing:
        _msg = (f"STOPPED: training file not found at {data_path}. Put the instructor's train CSV there, "
                "or set DATA_PATH in this cell / the STANCE_DATA_PATH env var, then re-run.")
        print(_msg)
    mo.stop(_missing, mo.callout(mo.md(f"**Data not found.** `{data_path}` does not exist. "
                                       "Put the instructor's training CSV there, or edit `DATA_PATH` "
                                       "in this cell (or set `STANCE_DATA_PATH`), then re-run."), kind="warn"))
    mo.md(f"Data: `{data_path}`  \nConfig: `{config_path}`  \nState dir: `{state_dir}`")
    return config_path, data_path, state_dir


@app.cell
def _(config_path, data_path):
    cfg = load_config(config_path)
    _error = None
    try:
        comments = load_comments(data_path, cfg, labelled=True)
    except (ValueError, KeyError, UnicodeDecodeError) as exc:
        comments = None
        try:
            _header = pd.read_csv(data_path, encoding="utf-8-sig", nrows=0).columns.tolist()
        except Exception as header_exc:  # report, never crash, on an unreadable file
            _header = [f"<header unreadable: {header_exc}>"]
        _error = (f"STOPPED: could not load {data_path}: {exc}. File columns: {_header}. "
                  f"Configured columns: {cfg.columns}; configured labels: {list(cfg.labels)}, "
                  f"aliases: {cfg.label_aliases}. Fix the column names or labels/label_aliases in "
                  f"{config_path} (never in code) and re-run.")
        print(_error)
    mo.stop(_error is not None, mo.callout(mo.md(f"**Load failed.** {_error}"), kind="danger"))
    mo.md(f"Loaded **{len(comments):,}** comments; columns `{list(comments.columns)}`; "
          f"{comments.attrs.get('n_empty', 0):,} empty after normalization.")
    return cfg, comments


@app.cell
def _(comments):
    manifest = build_manifest(comments)
    manifest
    return (manifest,)


@app.cell
def _(manifest):
    # dup_stance_conflict is computed from the label, so it must not reach guard as a "feature".
    profile_frame = manifest.drop(columns=["dup_stance_conflict"])
    return (profile_frame,)


@app.cell
def _(profile_frame, state_dir):
    data_profile = guard.profile(profile_frame, target="label", state_dir=state_dir)
    _traits = data_profile["traits"]
    _suspects = data_profile["leakage_suspects"]
    mo.md(
        f"""
        ### Step 1 profile (`{state_dir / guard.PROFILE_FILE}`)

        - rows: {_traits['n_rows']:,}; task: {_traits['task']}; minority share: {_traits['minority_frac']}
        - small data (< {guard.SMALL_DATA_ROWS:,} rows): {_traits['small_data']}; imbalanced (minority < {guard.IMBALANCE_MINORITY:.0%}): {_traits['imbalanced']}
        - class balance: {data_profile['target']['class_balance']}
        - leakage suspects: {_suspects or 'none'}
        """
    )
    return (data_profile,)


@app.cell
def _(profile_frame, state_dir):
    base_figures = guard.eda_figures(profile_frame, target="label", state_dir=state_dir)
    mo.vstack([mo.md("### guard.eda_figures (explanations are in PIPELINE.md)")]
              + [mo.vstack([mo.md(f"`{p.name}`"), mo.image(src=str(p))]) for p in base_figures])
    return (base_figures,)


@app.cell
def _(cfg, comments, manifest, state_dir):
    dup_counts = duplicate_summary(manifest, comments["text"])
    _builders = [
        ("label_balance_by_group", lambda: label_balance_figure(manifest)),
        ("length_by_label", lambda: length_figure(manifest, cfg.max_len)),
        ("script_mix_by_label", lambda: script_mix_figure(manifest)),
        ("duplicates", lambda: duplicates_figure(dup_counts)),
    ]
    text_figures = []
    _blocks = [mo.md("### Text-specific figures (step 2)")]
    for _name, _build in _builders:
        _figure, _explanation = _build()
        _explanation = ascii_safe(_explanation)
        _path = guard.fig(2, _name, _figure, _explanation, state_dir=state_dir)
        text_figures.append(_path)
        _blocks.append(mo.vstack([mo.md(f"**`{_path.name}`**: {_explanation}"), mo.image(src=str(_path))]))
    mo.vstack(_blocks)
    return dup_counts, text_figures


@app.cell(hide_code=True)
def _(cfg, data_profile, dup_counts, manifest):
    _balance = data_profile["target"]["class_balance"]
    _langs = (", ".join(f"{k}: {v:,}" for k, v in manifest["lang"].value_counts().items())
              if "lang" in manifest.columns else "no lang column in file")
    _scripts = ", ".join(f"{k}: {v:,}" for k, v in manifest["script"].value_counts().items())
    mo.md(f"""
    ## Step 3: problem contract (DRAFT, for the user to confirm before Gate A)

    Evidence from steps 1-2 (computed above): {len(manifest):,} comments; label balance {_balance};
    languages {_langs}; scripts {_scripts}; {dup_counts['near_dup_rows']:,} near-duplicate rows in
    {dup_counts['near_dup_groups']:,} groups ({dup_counts['conflicting_label_groups']:,} with conflicting labels);
    {dup_counts['empty_texts']:,} empty texts.

    | Item | Proposal | Status |
    |---|---|---|
    | **Target** | `label` in {list(cfg.labels)}: stance toward "Climate change and global warming is a serious concern". Two stages: relevance gate (NONE vs has-stance), then FAVOUR vs AGAINST; final output 3-class. | TODO(user): confirm the instructor's label definitions, esp. what NONE covers (off-topic vs neutral). |
    | **Unit of prediction** | One YouTube comment, keyed by `id`; output CSV `ID, Predicted Label`. | TODO(user): are several comments from the same video/thread? If so name the group column for the split. |
    | **Primary metric** | Macro-F1 (3-class); stage 2 also reports binary FAVOUR/AGAINST Macro-F1. | Fixed in CLAUDE.md. |
    | **Always reported** | Per-class P/R/F1, balanced accuracy, accuracy, confusion matrix, Hindi vs Bengali slices. | TODO(user): confirm how language is identified if there is no lang column. |
    | **Baselines** | Majority class and TF-IDF + linear SVM, measured at step 9 (no numbers yet). | - |
    | **Constraints** | Text only; RTX 4050 6 GB, base-size encoders, max_len {cfg.max_len}; dedup (incl. near-duplicates) before the language-stratified split; test set touched once at step 14. | TODO(user): decide how near-duplicates and conflicting-label groups are handled (drop, merge, or group-split). |
    | **Success criterion** | Beat TF-IDF + linear SVM on validation Macro-F1 by more than seed noise, no language regressing. | TODO(user): set the target number, if the course gives one. |

    **Gate A is not approved.** Do not start step 4 (cleaning) until the user says yes to this contract.
    """)
    return


if __name__ == "__main__":
    app.run()
