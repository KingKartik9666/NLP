"""Pipeline step 8 support: subword token-length distributions for the three candidate encoders.

Run from k:\\NLP:
    k:\\NLP\\.venv\\Scripts\\python.exe -X utf8 k:\\NLP\\scripts\\token_lengths.py [--ledger] [--out-md FILE]

What it does (read-only on data; nothing is fitted, trained or tuned):
- Tokenizes every English training text (data/interim/train_en.csv, all 2,603 rows) and every
  non-blank AISoMe test INPUT (data/interim/aisome_test_inputs.csv, per language) with the
  tokenizers of google/muril-base-cased, FacebookAI/xlm-roberta-base and
  google-bert/bert-base-multilingual-cased at the revisions pinned in scripts/probe_encoders.py,
  loaded from the local Hugging Face cache only (HF_HUB_OFFLINE=1, local_files_only=True).
- Counts tokens WITHOUT special tokens and without truncation. Token budgets are
  max_len - tokenizer.num_special_tokens_to_add(pair=False) for max_len 128 and 256.
- Reports percentiles (numpy 'linear' method), counts/shares strictly over each budget, how many
  texts exceed the model's position limit, and how many tokens truncation would drop.
- Test rows have no labels; only their lengths are measured. No label, prediction or score is
  computed on them.

Outputs:
- ml_pipeline/token_lengths.json (all numbers),
- ml_pipeline/figures/08_token_lengths.png,
- markdown tables on stdout (and in --out-md if given),
- with --ledger: appends ONE "- Figure 08_token_lengths.png: ..." line under a
  "## Step 8 findings" heading at the end of ml_pipeline/PIPELINE.md (append-only, never rewrites
  the file; skipped if the identical line is already present).
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import os
import platform
import sys
from pathlib import Path

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_VERBOSITY", "error")  # silences the harmless ">512 tokens" warning

import matplotlib  # noqa: E402
import matplotlib.ticker  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import tokenizers  # noqa: E402
import transformers  # noqa: E402
from transformers import AutoConfig, AutoTokenizer  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
STATE = ROOT / "ml_pipeline"
PIPELINE_MD = STATE / "PIPELINE.md"
FIGURE = STATE / "figures" / "08_token_lengths.png"
OUT_JSON = STATE / "token_lengths.json"
TRAIN = ROOT / "data" / "interim" / "train_en.csv"
TEST = ROOT / "data" / "interim" / "aisome_test_inputs.csv"

MODEL_IDS = (
    "google/muril-base-cased",
    "FacebookAI/xlm-roberta-base",
    "google-bert/bert-base-multilingual-cased",
)
SHORT = {
    "google/muril-base-cased": "MuRIL",
    "FacebookAI/xlm-roberta-base": "XLM-R",
    "google-bert/bert-base-multilingual-cased": "mBERT",
}
MAX_LENS = (128, 256)
EXPECTED_BUDGETS = {128: 126, 256: 254}  # stated in the task; asserted against the tokenizers
PERCENTILES = (50, 90, 95, 99)
EXPECTED_TEST_ROWS = {"hi": 500, "bn": 500}
FIG_SLICES = ("train_en", "test_hi", "test_bn")
FIG_LABELS = {"train_en": "train (English, n=2,603)", "test_hi": "test hi (n=500)", "test_bn": "test bn (n=500)"}
# Categorical slots 1-3 of the dataviz reference palette (light mode), plus line style as a second cue.
FIG_STYLE = {
    "train_en": {"color": "#2a78d6", "linestyle": "-"},
    "test_hi": {"color": "#eb6834", "linestyle": "--"},
    "test_bn": {"color": "#1baf7a", "linestyle": "-."},
}


def pinned_revisions() -> dict[str, str]:
    """Read the pinned revisions from scripts/probe_encoders.py so the two scripts cannot drift."""
    spec = importlib.util.spec_from_file_location("probe_encoders", ROOT / "scripts" / "probe_encoders.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module  # its @dataclass needs the module registered before exec
    spec.loader.exec_module(module)
    pins = dict(module.MODELS)
    missing = [m for m in MODEL_IDS if m not in pins]
    if missing:
        raise KeyError(f"no pinned revision in probe_encoders.MODELS for {missing}")
    return {m: pins[m] for m in MODEL_IDS}


def load_slices() -> dict[str, pd.Series]:
    train = pd.read_csv(TRAIN, keep_default_na=False, encoding="utf-8")
    test = pd.read_csv(TEST, keep_default_na=False, encoding="utf-8")
    if (train["text"].str.strip() == "").any():
        raise AssertionError("blank training text found")
    test = test.loc[test["text"].str.strip() != ""]
    counts = test.groupby("lang").size().to_dict()
    if counts != EXPECTED_TEST_ROWS:
        raise AssertionError(f"expected non-blank test rows {EXPECTED_TEST_ROWS}, found {counts}")
    return {
        "train_en": train["text"],
        "train_gwsd": train.loc[train["source"] == "gwsd", "text"],
        "train_semeval": train.loc[train["source"] == "semeval2016", "text"],
        "test_hi": test.loc[test["lang"] == "hi", "text"],
        "test_bn": test.loc[test["lang"] == "bn", "text"],
    }


def position_limit(tok, config) -> tuple[int, str]:
    """Longest input the model accepts (special tokens included), and where the number came from."""
    if 0 < tok.model_max_length < 100_000:
        return int(tok.model_max_length), "tokenizer.model_max_length"
    return int(config.max_position_embeddings), "config.max_position_embeddings"


def token_lengths(tok, texts: pd.Series) -> np.ndarray:
    enc = tok(texts.tolist(), add_special_tokens=False, truncation=False)
    return np.array([len(ids) for ids in enc["input_ids"]], dtype=int)


def truncation_stats(lengths: np.ndarray, budget: int) -> dict:
    over = lengths[lengths > budget]
    excess = over - budget
    return {
        "budget": budget,
        "n_over": int(len(over)),
        "share_over": round(float(len(over) / len(lengths)), 4),
        "tokens_dropped": int(excess.sum()),
        "share_of_all_tokens_dropped": round(float(excess.sum() / lengths.sum()), 4),
        "median_excess_over_length": float(np.median(excess)) if len(over) else 0.0,
        "median_kept_fraction_over_length": round(float(np.median(budget / over)), 4) if len(over) else None,
        "n_over_by_at_most_10pct": int(((lengths > budget) & (lengths <= budget * 1.1)).sum()),
    }


def slice_stats(lengths: np.ndarray, budgets: dict[int, int], pos_budget: int) -> dict:
    pct = np.percentile(lengths, PERCENTILES, method="linear")
    return {
        "n": int(len(lengths)),
        "mean": round(float(lengths.mean()), 2),
        **{f"p{p}": round(float(v), 1) for p, v in zip(PERCENTILES, pct)},
        "max": int(lengths.max()),
        "truncation": {str(ml): truncation_stats(lengths, b) for ml, b in budgets.items()},
        "n_over_position_limit": int((lengths > pos_budget).sum()),
    }


def measure(revisions: dict[str, str], slices: dict[str, pd.Series]) -> tuple[dict, dict]:
    results, raw = {}, {}
    for model_id, rev in revisions.items():
        tok = AutoTokenizer.from_pretrained(model_id, revision=rev, local_files_only=True)
        config = AutoConfig.from_pretrained(model_id, revision=rev, local_files_only=True)
        n_special = tok.num_special_tokens_to_add(pair=False)
        budgets = {ml: ml - n_special for ml in MAX_LENS}
        if budgets != EXPECTED_BUDGETS:
            raise AssertionError(f"{model_id}: budgets {budgets} differ from {EXPECTED_BUDGETS}")
        pos_limit, pos_source = position_limit(tok, config)
        pos_budget = pos_limit - n_special
        raw[model_id] = {name: token_lengths(tok, texts) for name, texts in slices.items()}
        results[model_id] = {
            "revision": rev,
            "tokenizer_class": type(tok).__name__,
            "n_special_tokens": n_special,
            "budgets": {str(k): v for k, v in budgets.items()},
            "position_limit": pos_limit,
            "position_limit_source": pos_source,
            "position_budget": pos_budget,
            "slices": {name: slice_stats(lengths, budgets, pos_budget) for name, lengths in raw[model_id].items()},
        }
    return results, raw


def fmt_share(t: dict) -> str:
    return f"{t['n_over']} ({100 * t['share_over']:.1f}%)"


def markdown_tables(results: dict) -> str:
    lines = ["### Percentiles (tokens, no special tokens; numpy linear interpolation)", "",
             "| Model | Slice | n | mean | p50 | p90 | p95 | p99 | max | > 126 | > 254 | > position budget |",
             "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for model_id, res in results.items():
        for name, s in res["slices"].items():
            t = s["truncation"]
            lines.append(
                f"| {SHORT[model_id]} | {name} | {s['n']} | {s['mean']} | {s['p50']} | {s['p90']} | {s['p95']} | "
                f"{s['p99']} | {s['max']} | {fmt_share(t['128'])} | {fmt_share(t['256'])} | "
                f"{s['n_over_position_limit']} (> {res['position_budget']}) |")
    lines += ["", "### Truncation load (only rows over the budget)", "",
              "| Model | Slice | max_len | rows over | over by <= 10% | tokens dropped | share of slice tokens dropped | median excess | median kept fraction |",
              "|---|---|---:|---:|---:|---:|---:|---:|---:|"]
    for model_id, res in results.items():
        for name in ("train_en", "test_hi", "test_bn"):
            for ml in map(str, MAX_LENS):
                t = res["slices"][name]["truncation"][ml]
                kept = "-" if t["median_kept_fraction_over_length"] is None else f"{t['median_kept_fraction_over_length']:.2f}"
                lines.append(
                    f"| {SHORT[model_id]} | {name} | {ml} | {t['n_over']} | {t['n_over_by_at_most_10pct']} | "
                    f"{t['tokens_dropped']} | {100 * t['share_of_all_tokens_dropped']:.1f}% | "
                    f"{t['median_excess_over_length']:g} | {kept} |")
    lines += ["", "### Tokenizer facts", "",
              "| Model | Revision | Class | Special tokens | Budget @128 | Budget @256 | Position limit (source) |",
              "|---|---|---|---:|---:|---:|---|"]
    for model_id, res in results.items():
        lines.append(
            f"| {SHORT[model_id]} | `{res['revision'][:7]}` | {res['tokenizer_class']} | {res['n_special_tokens']} | "
            f"{res['budgets']['128']} | {res['budgets']['256']} | {res['position_limit']} ({res['position_limit_source']}) |")
    return "\n".join(lines) + "\n"


def explanation(results: dict) -> str:
    parts = []
    for model_id, res in results.items():
        s = res["slices"]
        t128 = {k: s[k]["truncation"]["128"]["n_over"] for k in FIG_SLICES}
        t256 = {k: s[k]["truncation"]["256"]["n_over"] for k in FIG_SLICES}
        parts.append(
            f"{SHORT[model_id]} train/hi/bn p95 {s['train_en']['p95']:g}/{s['test_hi']['p95']:g}/{s['test_bn']['p95']:g} tokens, "
            f"over 126: {t128['train_en']}/{s['train_en']['n']} train, {t128['test_hi']}/500 hi, {t128['test_bn']}/500 bn; "
            f"over 254: {t256['train_en']}, {t256['test_hi']}, {t256['test_bn']}")
    return ("Share of texts longer than L subword tokens (no special tokens), one panel per tokenizer; dotted lines are "
            "the 126 and 254 budgets of max_len 128 and 256. " + "; ".join(parts) +
            ". Truncation affects test comments only, so its effect cannot be checked on the English dev set.")


def plot(raw: dict, results: dict) -> None:
    fig, axes = plt.subplots(1, len(raw), figsize=(13, 4.2), sharey=True)
    xmax = max(int(v.max()) for per_model in raw.values() for k, v in per_model.items() if k in FIG_SLICES)
    for ax, (model_id, per_model) in zip(axes, raw.items()):
        for name in FIG_SLICES:
            lengths = np.sort(per_model[name])
            xs = np.arange(1, xmax + 2)
            share_longer = 1.0 - np.searchsorted(lengths, xs, side="right") / len(lengths)
            ax.step(xs, share_longer, where="post", linewidth=2, label=FIG_LABELS[name], **FIG_STYLE[name])
        for ml in MAX_LENS:
            budget = results[model_id]["budgets"][str(ml)]
            ax.axvline(budget, color="#8a8a85", linewidth=1, linestyle=":")
            ax.text(budget, 1.0, f" {budget}", color="#5c5c58", fontsize=8, va="top")
        ax.set_xscale("log")
        ax.set_xlim(4, xmax * 1.1)
        ax.set_xticks([5, 10, 20, 50, 100, 200, 500])
        ax.xaxis.set_major_formatter(matplotlib.ticker.ScalarFormatter())
        ax.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
        ax.set_ylim(0, 1.02)
        ax.set_title(SHORT[model_id], fontsize=11)
        ax.set_xlabel("token length L (no special tokens, log scale)")
        ax.grid(True, which="major", color="#e6e5e0", linewidth=0.8)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
    axes[0].set_ylabel("share of texts longer than L")
    fig.suptitle("Token lengths: English training text vs AISoMe test inputs (labels not used)", fontsize=12)
    fig.tight_layout(rect=(0, 0.07, 1, 1))
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=len(labels), frameon=False, fontsize=9)
    FIGURE.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIGURE, dpi=120, bbox_inches="tight")
    plt.close(fig)


def append_ledger(line: str) -> str:
    """Append-only write so a concurrent editor of other PIPELINE.md lines is never overwritten."""
    text = PIPELINE_MD.read_text(encoding="utf-8")
    if line in text:
        return "already present"
    headings = [h for h in text.splitlines() if h.startswith("## ")]
    header = "## Step 8 findings"
    if header in headings and headings[-1] != header:
        raise RuntimeError(f"'{header}' exists but is not the last section; add the line by hand")
    chunk = ("" if text.endswith("\n") else "\n")
    if header not in headings:
        chunk += f"\n{header}\n"
    with PIPELINE_MD.open("a", encoding="utf-8", newline="\n") as fh:
        fh.write(chunk + line + "\n")
    return "appended"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--ledger", action="store_true", help="append the figure line to PIPELINE.md")
    parser.add_argument("--out-md", type=Path, help="also write the markdown tables to this file")
    args = parser.parse_args()

    revisions = pinned_revisions()
    slices = load_slices()
    results, raw = measure(revisions, slices)
    plot(raw, results)
    figure_line = f"- Figure {FIGURE.name}: {explanation(results)}"
    payload = {
        "environment": {"python": platform.python_version(), "transformers": transformers.__version__,
                        "tokenizers": tokenizers.__version__, "numpy": np.__version__, "pandas": pd.__version__},
        "inputs": {"train": str(TRAIN.relative_to(ROOT)), "test": str(TEST.relative_to(ROOT))},
        "percentile_method": "numpy.percentile(method='linear')",
        "models": results,
        "figure": str(FIGURE.relative_to(ROOT)),
        "figure_line": figure_line,
    }
    OUT_JSON.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    tables = markdown_tables(results)
    if args.out_md:
        args.out_md.write_text(tables, encoding="utf-8")
    print(tables)
    print(figure_line)
    if args.ledger:
        print("PIPELINE.md:", append_ledger(figure_line))


if __name__ == "__main__":
    main()
