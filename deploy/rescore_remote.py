"""Run rescore_dev on the DEPLOYED Modal app (the exact serving stack) and check it reproduces the run.

    python deploy/rescore_remote.py                  # in the Modal CLI venv, from k:\\NLP, after `modal deploy`
    python deploy/rescore_remote.py --append-log     # also append the kind='rescore' record to ml_pipeline/runs.jsonl

The deployed Scorer sends OUR 555 dev rows (en + IndicTrans2 hi/bn; public-derived, allowed in the cloud)
through the upload path (CSV parse, clean_text, script language detection, scoring) and compares the labels
with the run's saved dev_predictions.csv. Criteria: configs/rescore.yaml (label agreement >= 0.99 and
|dev Macro-F1 delta| <= 0.01). The verdict is computed TWICE: in the container (stance.llm.rescore) and
here, independently, from the returned per-row predictions and the LOCAL runs/<run_id>/dev_predictions.csv
(standard library only). Both must pass. Writes runs/<run_id>/rescore_modal[_<n>]/{rescore.json,
dev_predictions.csv}. Exit code 0 = reproduced (the URL may be shared), 1 = not reproduced (do not share
it), 2 = refused. Needs only `modal` and `pyyaml` (deploy/requirements-cli.txt). Never sends test or gold
data: the dev rows are already inside the deployed image.
"""

from __future__ import annotations

import argparse
import csv
import io
import json
import sys
from collections.abc import Sequence
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))
from stance.runlog import append_run  # noqa: E402  (standard library only)
from stance.serve_config import load_deploy_settings  # noqa: E402  (yaml only)

TAG = "modal"  # = deploy/engine.py RESCORE_TAG


def output_dir(run_dir: Path, prefix: str) -> Path:
    """runs/<run_id>/<prefix>modal, or the first free _2, _3, ... (earlier reports are never overwritten)."""
    candidate, n = run_dir / f"{prefix}{TAG}", 2
    while candidate.exists():
        candidate, n = run_dir / f"{prefix}{TAG}_{n}", n + 1
    return candidate


def macro_f1(gold: Sequence[str], pred: Sequence[str], labels: Sequence[str]) -> float:
    """Unweighted mean over `labels` of per-class F1 (a class with no gold and no prediction scores 0)."""
    scores = []
    for lab in labels:
        tp = sum(g == lab and p == lab for g, p in zip(gold, pred))
        fp = sum(g != lab and p == lab for g, p in zip(gold, pred))
        fn = sum(g == lab and p != lab for g, p in zip(gold, pred))
        scores.append(2 * tp / (2 * tp + fp + fn) if tp else 0.0)
    return sum(scores) / len(scores)


def local_verdict(predictions_csv: str, saved_csv: Path, labels: Sequence[str], criteria: dict) -> dict:
    """Reproduction verdict from the returned rows (id, label, pred, ...) vs the local saved predictions.

    ValueError if the ids or gold labels differ (the deployed image does not hold the run's dev rows).
    """
    new = {r["id"]: r for r in csv.DictReader(io.StringIO(predictions_csv, newline=""))}
    with Path(saved_csv).open(encoding="utf-8", newline="") as fh:
        saved = {r["id"]: r for r in csv.DictReader(fh)}
    if set(new) != set(saved):
        raise ValueError(f"returned ids differ from {saved_csv}: {len(set(new) - set(saved))} new-only, "
                         f"{len(set(saved) - set(new))} saved-only")
    ids = sorted(saved)
    if any(new[i]["label"] != saved[i]["label"] for i in ids):
        raise ValueError("gold labels of the returned rows differ from the saved predictions")
    gold = [saved[i]["label"] for i in ids]
    f1_saved = macro_f1(gold, [saved[i]["pred"] for i in ids], labels)
    f1_new = macro_f1(gold, [new[i]["pred"] for i in ids], labels)
    agreement = sum(new[i]["pred"] == saved[i]["pred"] for i in ids) / len(ids)
    ok_agree = agreement >= criteria["min_label_agreement"]
    ok_f1 = abs(f1_new - f1_saved) <= criteria["max_abs_macro_f1_delta"]
    return {"n_rows": len(ids), "label_agreement": agreement, "macro_f1_saved": f1_saved, "macro_f1_new": f1_new,
            "macro_f1_delta": f1_new - f1_saved, "reproduced": bool(ok_agree and ok_f1)}


def summary_lines(report: dict, local: dict) -> list[str]:
    record = report["record"]
    dev = record["slices"]["dev"]
    c = dev["comparison"]
    verdict = report["reproduction"]
    langs = ", ".join(f"{g} {v['macro_f1']['new']:.4f} (saved {v['macro_f1']['saved']:.4f}, agreement "
                      f"{v['label_agreement']:.4f})" for g, v in c["per_language"].items())
    return [
        f"run {record['parent_run_id']} on {record.get('gpu')} ({record.get('device')}), model load {record.get('model_load_s')} s",
        f"dev Macro-F1 new {c['macro_f1']['new']:.4f} vs saved {c['macro_f1']['saved']:.4f} "
        f"(delta {c['macro_f1']['delta']:+.4f}); weighted-F1 {report['metrics']['weighted_f1']:.4f}",
        f"label agreement {c['label_agreement']:.4f} ({c['n_disagree']} of {c['n_rows']} rows differ)",
        f"per language: {langs}",
        f"upload path: {report['upload_info']['n_text_changed_by_cleaning']} texts changed by clean_text; "
        f"detected language by gold language {report['detected_lang_by_gold_lang']}",
        f"scoring: {dev['prompt_tokens']:,} prompt tokens in {dev['seconds']} s ({dev['tokens_per_s'] or 0:.1f} tokens/s), "
        f"OOM retries {dev['oom_retries']}",
        f"container verdict: reproduced={verdict['reproduced']} (criteria {verdict['criteria']})",
        f"local verdict: reproduced={local['reproduced']} (agreement {local['label_agreement']:.4f}, "
        f"Macro-F1 {local['macro_f1_new']:.4f} vs {local['macro_f1_saved']:.4f})",
    ]


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--config", default=str(ROOT / "deploy" / "config.yaml"))
    p.add_argument("--rescore-config", default=str(ROOT / "configs" / "rescore.yaml"))
    p.add_argument("--append-log", action="store_true",
                   help="append the kind='rescore' record to the rescore config's runs_log")
    args = p.parse_args(argv)

    settings = load_deploy_settings(Path(args.config))
    rescore_cfg = yaml.safe_load(Path(args.rescore_config).read_text(encoding="utf-8"))
    run_dir = ROOT / "runs" / settings.run.run_id
    saved_csv = run_dir / "dev_predictions.csv"
    if not saved_csv.is_file():
        print(f"refusing: {saved_csv} does not exist locally", file=sys.stderr)
        return 2
    labels = yaml.safe_load((run_dir / "llm_config.yaml").read_text(encoding="utf-8"))["labels"]
    criteria = {k: rescore_cfg[k] for k in ("min_label_agreement", "max_abs_macro_f1_delta")}

    import modal

    out_dir = output_dir(run_dir, rescore_cfg["dir_prefix"])
    scorer = modal.Cls.from_name(settings.modal.app_name, "Scorer")
    result = scorer().rescore_dev.remote(out_dir.relative_to(ROOT).as_posix())
    report = json.loads(result["report_json"])
    if report["reproduction"]["criteria"] != criteria:
        print(f"refusing: the deployed image judged with {report['reproduction']['criteria']}, the local "
              f"{args.rescore_config} says {criteria}; re-deploy first", file=sys.stderr)
        return 2
    try:
        local = local_verdict(result["predictions_csv"], saved_csv, labels, criteria)
    except ValueError as err:
        print(f"refusing: {err}", file=sys.stderr)
        return 2
    report["local_verdict"] = local
    out_dir.mkdir(parents=True)
    (out_dir / "dev_predictions.csv").write_text(result["predictions_csv"], encoding="utf-8", newline="")
    (out_dir / "rescore.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    for line in summary_lines(report, local):
        print(line)
    print(f"saved -> {out_dir}")
    reproduced = bool(report["reproduction"]["reproduced"] and local["reproduced"])
    if args.append_log:
        log = ROOT / rescore_cfg["runs_log"]
        append_run(log, report["record"])
        print(f"appended kind='rescore' record {report['record']['run_id']} -> {log}")
    print("REPRODUCED: the app URL may be shared." if reproduced else "NOT REPRODUCED: do not share the app URL.")
    return 0 if reproduced else 1


if __name__ == "__main__":
    sys.exit(main())
