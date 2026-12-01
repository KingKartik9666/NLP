"""Write the public smoke-test file for the hosted app from OUR dev rows only (never test or gold data).

    k:\\NLP\\.venv\\Scripts\\python.exe -X utf8 deploy/make_smoke_csv.py

deploy/examples/smoke_dev.csv           id,text: 4 dev base sentences x (en + IndicTrans2 hi + bn) = 12 rows,
                                        one per gold label plus one more (seeded), in seeded shuffled order,
                                        plus ONE SYNTHETIC empty-text row (id smoke-empty-SYNTHETIC) that shows
                                        the empty-text rule. Only rows whose text clean_text leaves unchanged.
deploy/examples/smoke_dev_expected.csv  id, lang, gold_label, expected_label: the deployed run's SAVED dev
                                        prediction for each row (what the app must return), and the
                                        configured empty-text label for the synthetic row.
These rows are part of the dev set the run was selected on; the file checks the plumbing, not accuracy.
"""

from __future__ import annotations

import argparse
import sys
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from stance.config import load_config  # noqa: E402
from stance.llm.config import load_saved_config  # noqa: E402
from stance.llm.data import SELECTION_SLICE, load_dev_data  # noqa: E402
from stance.normalize import clean_text  # noqa: E402
from stance.serve_config import load_deploy_settings  # noqa: E402

EXTRA_BASES = 1  # one base sentence beyond one per gold label
EMPTY_ID = "smoke-empty-SYNTHETIC"
LANG_SEP = "#"  # dev ids: <base id> for English, <base id>#<lang> for the IndicTrans2 copies


def base_id(row_id: str) -> str:
    return row_id.split(LANG_SEP, 1)[0]


def pick_bases(dev: pd.DataFrame, labels: list[str], seed: int) -> list[str]:
    """One base id per gold label + EXTRA_BASES more, seeded; all three language copies unchanged by clean_text."""
    dev = dev.assign(base=dev["id"].map(base_id), stable=dev["text"].map(clean_text) == dev["text"])
    ok = dev.groupby("base")["stable"].all() & (dev.groupby("base")["lang"].nunique() == 3)
    gold = dev[dev["lang"] == "en"].set_index("base")["label"]
    rng = np.random.default_rng(seed)
    chosen: list[str] = []
    for lab in labels:
        pool = sorted(b for b in ok[ok].index if gold.get(b) == lab)
        chosen.append(str(rng.choice(pool)))
    rest = sorted(set(ok[ok].index) - set(chosen))
    chosen.extend(str(b) for b in rng.choice(rest, size=EXTRA_BASES, replace=False))
    return chosen


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--out-dir", default=str(HERE / "examples"))
    args = p.parse_args(argv)
    settings = load_deploy_settings(HERE / "config.yaml")
    run_dir = ROOT / "runs" / settings.run.run_id
    cfg = load_saved_config(run_dir / "llm_config.yaml")
    base = load_config(ROOT / "configs" / "default.yaml")
    frames, _ = load_dev_data(replace(cfg, eval_dhoroni=False), base, ROOT / "data" / "processed", ROOT)
    dev = frames[SELECTION_SLICE]
    saved = pd.read_csv(run_dir / "dev_predictions.csv", dtype=str, keep_default_na=False).set_index("id")
    bases = pick_bases(dev, list(cfg.labels), base.seed)
    rows = dev[dev["id"].map(base_id).isin(bases)].sample(frac=1.0, random_state=base.seed)
    id_col, text_col = settings.input.id_column, settings.input.text_column
    smoke = pd.concat([rows[["id", "text"]], pd.DataFrame([{"id": EMPTY_ID, "text": ""}])], ignore_index=True)
    expected = pd.concat([
        pd.DataFrame({"id": rows["id"], "lang": rows["lang"], "gold_label": rows["label"],
                      "expected_label": saved.loc[rows["id"], "pred"].to_numpy()}),
        pd.DataFrame([{"id": EMPTY_ID, "lang": "und", "gold_label": "",
                       "expected_label": settings.input.empty_text_label}]),
    ], ignore_index=True)
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    smoke.rename(columns={"id": id_col, "text": text_col}).to_csv(out / "smoke_dev.csv", index=False,
                                                                  encoding="utf-8", lineterminator="\n")
    expected.to_csv(out / "smoke_dev_expected.csv", index=False, encoding="utf-8", lineterminator="\n")
    print(f"wrote {out / 'smoke_dev.csv'} ({len(smoke)} rows: bases {bases} x en/hi/bn + 1 synthetic empty row)")
    print(f"wrote {out / 'smoke_dev_expected.csv'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
