"""Pipeline step 14 (after Gate C): pick the winner on dev, score the frozen holdout ONCE, predict test.

    k:\\NLP\\.venv\\Scripts\\python.exe -X utf8 scripts/final_test.py --final

Selection rule (pre-registered in PIPELINE.md at Gate C, applied mechanically here):
    among encoder configs whose latest runs cover >= 3 seeds on the full dev set (en + hi + bn),
    the config with the highest MEAN dev Macro-F1 wins; within it, the seed with the highest dev
    Macro-F1 is the checkpoint used. Baselines are reported but cannot win (no checkpoint).
Then:
    1. holdout.csv (English, frozen at step 6) is scored once through guard.final_test (Macro-F1);
       the same predictions give the full metric set. holdout_{hi,bn}.csv (IndicTrans2 copies of
       the same frozen rows) are scored in the same single step.
    2. The 1,000 test inputs are predicted once (predictions/<run_id>_test.csv + per-language
       submission files). Nothing is tuned on holdout or test.
Writes ml_pipeline/final_test.json and predictions/<run_id>_holdout.csv.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from statistics import mean

import pandas as pd
import yaml

from stance.config import load_config
from stance.metrics import evaluate
from stance.predict import predict, write_test_predictions
from stance.report import latest_per_seed, usable_runs
from stance.split import load_split_frame

ROOT = Path(__file__).resolve().parents[1]
PROC = ROOT / "data" / "processed"
ML = ROOT / "ml_pipeline"
sys.path.insert(0, str(ML))
import guard  # noqa: E402  (ml_pipeline/guard.py, the ml-pipeline skill's test guard)

FULL_DEV_LANGS = {"en", "hi", "bn"}
MIN_SEEDS = 3


def select_winner(runs_path: Path) -> tuple[dict, list[dict]]:
    """(winning run record, ranking table) by the pre-registered rule above."""
    records = [json.loads(line) for line in runs_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    runs, _ = latest_per_seed(usable_runs(records)[0])
    groups: dict[str, list[dict]] = {}
    for r in runs:
        langs = set(r["dev"]["metrics"].get("per_language", {}))
        if r.get("run_dir") and langs == FULL_DEV_LANGS:
            groups.setdefault(str(r["config_id"]), []).append(r)
    ranking = []
    for cid, rs in groups.items():
        f1s = [r["dev"]["metrics"]["macro_f1"] for r in rs]
        ranking.append({"config_id": cid, "name": rs[0]["name"], "n_seeds": len(rs),
                        "mean_macro_f1": mean(f1s), "eligible": len(rs) >= MIN_SEEDS, "runs": rs})
    ranking.sort(key=lambda g: g["mean_macro_f1"], reverse=True)
    eligible = [g for g in ranking if g["eligible"]]
    if not eligible:
        raise SystemExit(f"no encoder config has >= {MIN_SEEDS} seeds on the full dev set; nothing selected")
    best = max(eligible[0]["runs"], key=lambda r: r["dev"]["metrics"]["macro_f1"])
    table = [{k: g[k] for k in ("config_id", "name", "n_seeds", "mean_macro_f1", "eligible")} for g in ranking]
    return best, table


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--runs", type=Path, default=ML / "runs.jsonl")
    p.add_argument("--base-config", type=Path, default=ROOT / "configs" / "default.yaml")
    p.add_argument("--out-dir", type=Path, default=ROOT / "predictions")
    p.add_argument("--final", action="store_true", help="confirm Gate C is approved (required)")
    args = p.parse_args(argv)
    if not args.final:
        print("refusing: pass --final (holdout and test are used once, after Gate C)", file=sys.stderr)
        return 2

    cfg = load_config(args.base_config)
    best, ranking = select_winner(args.runs)
    run_dir = Path(best["run_dir"])
    run_dir = run_dir if run_dir.is_absolute() else ROOT / run_dir
    run_cfg = yaml.safe_load((run_dir / "train_config.yaml").read_text(encoding="utf-8"))
    max_len, batch = int(run_cfg["max_len_infer"]), int(run_cfg["eval_batch_size"])
    print(f"winner: {best['name']} seed {best['seed']} (dev Macro-F1 {best['dev']['metrics']['macro_f1']:.4f}) "
          f"-> {run_dir}")

    # 1. holdout: one guarded touch; keep the predictions for the full metric set
    holdout = load_split_frame(PROC / "holdout.csv")
    captured: list[str] = []

    def predict_fn(features: pd.DataFrame) -> list[str]:
        labels, _ = predict(run_dir, features["text"].tolist(), max_len, batch)
        captured.extend(labels)
        return labels

    def macro_f1(y_true, y_pred) -> float:
        return evaluate(list(y_true), list(y_pred), cfg.labels)["macro_f1"]

    guard.final_test(predict_fn, holdout, target="label", metric_fn=macro_f1,
                     state_dir=ML, pipeline_md=ML / "PIPELINE.md")
    frames = [holdout.assign(lang="en", pred=captured)]
    for lang in ("hi", "bn"):
        tr = pd.read_csv(PROC / f"holdout_{lang}.csv", dtype=str, keep_default_na=False)
        labels, _ = predict(run_dir, tr["text"].tolist(), max_len, batch)
        frames.append(tr.assign(lang=lang, pred=labels))
    scored = pd.concat(frames, ignore_index=True)
    holdout_metrics = {
        "all": evaluate(scored["label"].tolist(), scored["pred"].tolist(), cfg.labels, langs=scored["lang"].tolist()),
        "en_only": evaluate(holdout["label"].tolist(), captured, cfg.labels),
    }
    args.out_dir.mkdir(parents=True, exist_ok=True)
    scored[["id", "lang", "label", "pred"]].to_csv(args.out_dir / f"{run_dir.name}_holdout.csv", index=False,
                                                   encoding="utf-8")

    # 2. test inputs: predicted once
    inputs = pd.read_csv(PROC / "test_inputs.csv", encoding="utf-8", dtype=str, keep_default_na=False)
    paths = write_test_predictions(run_dir, inputs, args.out_dir, cfg, max_len=max_len, batch_size=batch)
    test_dist = pd.read_csv(paths["predictions"]).groupby("lang")["label"].value_counts().unstack(fill_value=0)

    out = {"selection_rule": "highest mean dev Macro-F1 (en+hi+bn dev, >= 3 seeds); best seed within it",
           "ranking": ranking, "winner": {"run_id": best["run_id"], "name": best["name"], "seed": best["seed"],
                                          "config_id": best["config_id"], "run_dir": str(run_dir),
                                          "dev_metrics": best["dev"]["metrics"]},
           "holdout": holdout_metrics, "test_prediction_counts": test_dist.to_dict(orient="index"),
           "files": {k: str(v) for k, v in paths.items()}}
    (ML / "final_test.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    m = holdout_metrics["all"]
    print(f"holdout (en+hi+bn, n={m['support']}): Macro-F1 {m['macro_f1']:.4f}, bal. acc {m['balanced_accuracy']:.4f}, "
          f"per-lang " + " ".join(f"{g}={v['macro_f1']:.4f}" for g, v in m["per_language"].items()))
    print(f"test predictions per language:\n{test_dist}")
    for k, v in paths.items():
        print(f"{k}: {v}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
