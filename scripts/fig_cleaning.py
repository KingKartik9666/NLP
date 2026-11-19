"""Step 4 figure: rows changed by text cleaning, per table and language (from cleaning_log.csv)."""

from __future__ import annotations

import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "ml_pipeline"))
import guard  # noqa: E402


def main() -> None:
    log = pd.read_csv(ROOT / "data/processed/cleaning_log.csv", encoding="utf-8", dtype=str)
    model = pd.read_csv(ROOT / "data/processed/en_model.csv", encoding="utf-8", dtype=str)
    test = pd.read_csv(ROOT / "data/processed/test_inputs.csv", encoding="utf-8", dtype=str)

    lang = log["id"].str.extract(r"^(hi|bn)-")[0].fillna("en")
    changed = lang.value_counts()
    totals = {"en": len(model), "hi": int((test["lang"] == "hi").sum()), "bn": int((test["lang"] == "bn").sum())}
    keys = ["en", "hi", "bn"]
    counts = [int(changed.get(k, 0)) for k in keys]
    shares = [100 * c / totals[k] for c, k in zip(counts, keys)]

    fig, ax = plt.subplots(figsize=(6, 3.5))
    bars = ax.bar(["English train+heldout", "Hindi test inputs", "Bengali test inputs"], counts, color="#4c72b0")
    for bar, c, s in zip(bars, counts, shares):
        ax.annotate(f"{c} ({s:.1f}%)", (bar.get_x() + bar.get_width() / 2, bar.get_height()), ha="center", va="bottom")
    ax.set_ylabel("rows changed by clean_text")
    ax.set_title("Step 4: rows repaired (mojibake / Excel escapes)")
    fig.tight_layout()

    explanation = (
        f"clean_text changed {counts[0]} of {totals['en']} English rows ({shares[0]:.1f}%), "
        f"{counts[1]} of {totals['hi']} Hindi and {counts[2]} of {totals['bn']} Bengali test inputs; "
        "the same function runs on train and test, so cleaning cannot create a train/test mismatch, "
        "and no row was deleted."
    )
    guard.fig(4, "cleaning_changes", fig, explanation, state_dir=str(ROOT / "ml_pipeline"))
    print(explanation)


if __name__ == "__main__":
    main()
