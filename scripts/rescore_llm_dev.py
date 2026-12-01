"""Re-score a saved LLM run on its dev slices (e.g. locally, with memory overrides) and compare with its saved predictions.

    set HF_HOME=K:\\hf_cache  and  HF_HUB_OFFLINE=1   (the base model must already be in the cache)
    python -X utf8 scripts/rescore_llm_dev.py --run-dir runs/<run_id> --overrides configs/local_rtx4050.yaml --dhoroni --check-only
    python -X utf8 scripts/rescore_llm_dev.py --run-dir runs/<run_id> --overrides configs/local_rtx4050.yaml --tag local --limit 24
    python -X utf8 scripts/rescore_llm_dev.py --run-dir runs/<run_id> --overrides configs/local_rtx4050.yaml --tag local --dhoroni

Purpose: show that a run trained elsewhere (Qwen3-8B QLoRA on a Colab T4) gives the same dev
predictions when it runs on this laptop with the settings the gated local test prediction will use
(scripts/predict_llm.py takes the same overrides through the same helper, stance.llm.overrides).

Reads runs/<run_id>/{llm_config.yaml, run.json, adapter/, dev_predictions.csv} (with --dhoroni also
dev_dhoroni_bn_predictions.csv), the selection dev files (dev.csv + dev_<lang>.csv) and, with
--dhoroni, the Dhoroni slice. Holdout and test files are never read (stance.llm.data refuses them).
Scores with the training code's scoring function (stance.llm.train.score_slice) and compares per
row with stance.llm.rescore.compare_predictions: label agreement, Macro-F1 delta overall and per
language, per-class recall/F1, mean and max |delta p| per class, the disagreeing ids.

Refuses (SystemExit) before the model is loaded: a record that is not an LLM run (rescore,
calibrated, encoder), and, with scripts/predict_llm.py's own checks, a smoke run, a prompt_sha or
revision mismatch, a run saved before revisions were pinned, overrides the config refuses, a QLoRA
run without adapter/, or a few-shot pool that changed. It also refuses dev data whose fingerprint
differs from the one the run was scored on, saved predictions that do not reproduce the logged
Macro-F1, and an existing output directory. After loading: a resolved snapshot that differs.
--check-only runs exactly these pre-load checks (CPU, no model, nothing written) and prints the plan.
Writes runs/<run_id>/<dir_prefix><tag>/ (--limit N adds _limit<N>): dev_predictions.csv,
dev_dhoroni_bn_predictions.csv, rescore.json; appends ONE kind='rescore' record (configs/rescore.yaml
runs_log; --limit goes to smoke_runs_log). The record has no 'dev' block, no run_dir, no config_id
and no top-level seed, so results tables, final_test.py and calibrate_runs.py never treat it as a run.
"""

from __future__ import annotations

import argparse
import json
import logging
import math
import re
import sys
import time
from dataclasses import replace
from typing import NamedTuple
from pathlib import Path

SCRIPTS = Path(__file__).resolve().parent
ROOT = SCRIPTS.parent
if str(SCRIPTS) not in sys.path:
    sys.path.append(str(SCRIPTS))
import predict_llm  # noqa: E402  (the gated predictor's refusal checks, imported, not copied)

TAG = re.compile(r"[A-Za-z0-9][A-Za-z0-9_-]*")
SAME_SCORE_ABS_TOL = 1e-9  # saved predictions must reproduce the logged Macro-F1 exactly (float round-off only)
log = logging.getLogger("rescore_llm_dev")


def _abs(path: str | Path) -> Path:
    path = Path(path)
    return path if path.is_absolute() else ROOT / path


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    from stance.llm.overrides import add_override_args

    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--run-dir", required=True, help="runs/<run_id> of an LLM run")
    p.add_argument("--tag", default="local", help="output folder suffix (letters, digits, _ and -)")
    p.add_argument("--dhoroni", action="store_true", help="also re-score the Dhoroni slice (long prompts)")
    p.add_argument("--limit", type=int, help="smoke check: at most N rows per slice (logged to the smoke log)")
    p.add_argument("--config", default="configs/rescore.yaml", help="reproduction criteria and output places")
    p.add_argument("--base-config", default="configs/default.yaml")
    p.add_argument("--data-dir", default="data/processed")
    p.add_argument("--out-dir", help="default: runs/<run_id>/<dir_prefix><tag>[_limit<N>]")
    p.add_argument("--runs-log", help="default: the config's runs_log (smoke_runs_log with --limit)")
    p.add_argument("--check-only", action="store_true",
                   help="run every check that needs no model (CPU, seconds), print the plan, write nothing")
    add_override_args(p)
    return p.parse_args(argv)


# ------------------------------------------------------------------------------- checks

def load_parent(run_dir: Path) -> dict:
    """The run's run.json; SystemExit unless it is an LLM run record."""
    from stance.llm.config import KINDS

    path = run_dir / "run.json"
    if not path.is_file():
        raise SystemExit(f"{run_dir}: no run.json (not a saved LLM run)")
    record = json.loads(path.read_text(encoding="utf-8"))
    if record.get("kind") not in KINDS:
        raise SystemExit(f"{run_dir.name}: kind {record.get('kind')!r} is not an LLM run {KINDS}; "
                         "only LLM runs can be re-scored here")
    return record


def logged_slice(record: dict, name: str, selection: str) -> dict:
    """{'fingerprint', 'macro_f1'} the run logged for one slice; SystemExit if it has none."""
    if name == selection:
        info = record.get("dev") or {}
        fingerprint = (record.get("config") or {}).get("dev_fingerprint") or info.get("fingerprint")
    else:
        info = (record.get("dev_slices") or {}).get(name) or {}
        fingerprint = info.get("fingerprint")
    macro_f1 = (info.get("metrics") or {}).get("macro_f1")
    if fingerprint is None or macro_f1 is None:
        raise SystemExit(f"{record.get('run_id')}: no logged fingerprint/Macro-F1 for slice {name!r} "
                         "(scored with oom, pending, or never)")
    return {"fingerprint": fingerprint, "macro_f1": float(macro_f1)}


def saved_predictions(run_dir: Path, name: str, selection: str, labels, logged: dict, gold):
    """The run's saved predictions for a slice; SystemExit unless they cover the gold rows and
    reproduce the logged Macro-F1 (otherwise the comparison base is not the logged result)."""
    from stance.llm.rescore import predictions_file, read_scored
    from stance.metrics import evaluate

    path = run_dir / predictions_file(name, selection)
    if not path.is_file():
        raise SystemExit(f"{run_dir.name}: {path.name} missing; nothing to compare the re-score with")
    try:
        saved = read_scored(path, labels)
    except ValueError as err:
        raise SystemExit(f"{run_dir.name}: {err}") from err
    if set(saved["id"]) != set(gold["id"]):
        raise SystemExit(f"{run_dir.name}: {path.name} ids differ from the {name} data")
    score = evaluate(saved["label"].tolist(), saved["pred"].tolist(), list(labels),
                     langs=saved["lang"].tolist())["macro_f1"]
    if not math.isclose(score, logged["macro_f1"], abs_tol=SAME_SCORE_ABS_TOL):
        raise SystemExit(f"{run_dir.name}: {path.name} gives Macro-F1 {score:.6f}, the run logged "
                         f"{logged['macro_f1']:.6f}; the saved predictions are not the logged result")
    return saved


def check_fingerprint(run_name: str, name: str, frame, logged: dict) -> None:
    from stance.train import _fingerprint

    if _fingerprint(frame) != logged["fingerprint"]:
        raise SystemExit(f"{run_name}: {name} data fingerprint {_fingerprint(frame)} differs from the one the run "
                         f"was scored on ({logged['fingerprint']}); the split files changed")


def _tag(tag: str) -> str:
    if not TAG.fullmatch(tag):
        raise SystemExit(f"--tag must be letters, digits, '_' or '-', got {tag!r}")
    return tag


# ------------------------------------------------------------------------------- scoring

def score_one(model, tokenizer, verbalizer, df, cfg, pairs, saved, out_path: Path, *, subset: bool) -> dict:
    """Score one slice, write its predictions, compare with the saved ones; {'oom': True, ...} on OOM at batch 1."""
    import torch

    from stance.llm.data import build_prompts
    from stance.llm.model import free_cuda_cache, model_device
    from stance.llm.rescore import compare_predictions
    from stance.llm.train import peak_gpu_mib, reset_peak, score_slice

    device = model_device(model)
    prompts, cut = build_prompts(df, tokenizer, cfg, max_len=cfg.max_len_infer, few_shot=pairs)
    tokens = sum(len(tokenizer(p, add_special_tokens=False)["input_ids"]) for p in prompts)
    retries: list[int] = []
    reset_peak(device)
    error = None
    tick = time.perf_counter()
    try:
        _, table = score_slice(model, tokenizer, verbalizer, df, prompts, cut, cfg, on_oom=retries.append)
    except torch.cuda.OutOfMemoryError as err:
        error = (str(err).strip().splitlines() or ["CUDA out of memory"])[0][:300]
    seconds = time.perf_counter() - tick
    peak, peak_reserved = peak_gpu_mib(device)
    report = {"n_rows": len(df), "truncated": int(sum(cut)), "prompt_tokens": tokens, "seconds": round(seconds, 1),
              "tokens_per_s": round(tokens / seconds, 1) if seconds > 0 else None,
              "seconds_per_row": round(seconds / len(df), 4) if len(df) else None,
              "oom_retries": len(retries), "peak_gpu_mib": peak, "peak_gpu_reserved_mib": peak_reserved}
    if error is not None:
        free_cuda_cache(device)
        log.warning("%s: out of memory even at batch size 1; recorded as oom (%s)", out_path.name, error)
        return {**report, "oom": True, "error": error}
    table.to_csv(out_path, index=False, encoding="utf-8")
    return {**report, "predictions": out_path.name,
            "comparison": compare_predictions(saved, table, list(cfg.labels), subset=subset)}


def _gpu_name(device) -> str | None:
    import torch

    return torch.cuda.get_device_name(device) if device.type == "cuda" else None


class Plan(NamedTuple):
    """Everything checked before the model is loaded (prepare); execute() scores and logs it."""

    run_dir: Path
    tag: str
    limit: int | None
    settings: object  # stance.llm.rescore.RescoreSettings
    record: dict
    saved_cfg: object  # LLMConfig as saved
    cfg: object  # LLMConfig with the local overrides
    adapter: Path | None
    pairs: list
    frames: dict
    files: dict
    saved: dict
    out_dir: Path
    runs_log: Path


def prepare(args: argparse.Namespace) -> Plan:
    """Every refusal that needs no model: SystemExit names the first problem. Writes nothing."""
    from stance.config import load_config
    from stance.llm.data import SELECTION_SLICE, limit_rows, load_dev_data
    from stance.llm.overrides import overrides_from_args
    from stance.llm.rescore import load_rescore_settings

    run_dir = _abs(args.run_dir)
    tag = _tag(args.tag)
    if args.limit is not None and args.limit < 1:
        raise SystemExit("--limit must be >= 1")
    settings = load_rescore_settings(_abs(args.config))
    base = load_config(_abs(args.base_config))
    record = load_parent(run_dir)
    try:
        overrides = overrides_from_args(args, ROOT)
    except (KeyError, ValueError) as err:
        raise SystemExit(f"overrides: {err}") from err
    saved_cfg, cfg = predict_llm.local_config(run_dir, overrides)
    predict_llm.check_run(cfg, record)
    adapter = predict_llm.adapter_path(run_dir, cfg)
    if args.dhoroni and not cfg.dhoroni_dev:
        raise SystemExit(f"{run_dir.name}: --dhoroni but the run's config names no dhoroni_dev file")
    cfg = replace(cfg, eval_dhoroni=bool(args.dhoroni))
    data_dir = _abs(args.data_dir)
    pairs, _ = predict_llm._few_shot(cfg, record, base, data_dir)
    frames, files = load_dev_data(cfg, base, data_dir, ROOT)
    saved = {}
    for name, df in frames.items():
        logged = logged_slice(record, name, SELECTION_SLICE)
        check_fingerprint(run_dir.name, name, df, logged)
        saved[name] = saved_predictions(run_dir, name, SELECTION_SLICE, list(cfg.labels), logged, df)
    if args.limit is not None:
        frames = {name: limit_rows(df, args.limit, 0) for name, df in frames.items()}
    suffix = f"_limit{args.limit}" if args.limit is not None else ""
    out_dir = _abs(args.out_dir) if args.out_dir else run_dir / f"{settings.dir_prefix}{tag}{suffix}"
    if out_dir.exists():
        raise SystemExit(f"{out_dir} already exists; choose another --tag")
    runs_log = _abs(args.runs_log or (settings.smoke_runs_log if args.limit is not None else settings.runs_log))
    return Plan(run_dir=run_dir, tag=tag, limit=args.limit, settings=settings, record=record, saved_cfg=saved_cfg,
                cfg=cfg, adapter=adapter, pairs=pairs, frames=frames, files=files, saved=saved, out_dir=out_dir,
                runs_log=runs_log)


def execute(plan: Plan) -> dict:
    """Load the model, score every slice, compare, append the kind='rescore' record; return it."""
    from stance.llm.data import SELECTION_SLICE
    from stance.llm.model import load_model, model_device, resolved_revision
    from stance.llm.overrides import override_changes
    from stance.llm.prompt import prompt_sha
    from stance.llm.rescore import predictions_file, rescore_record, within_tolerance
    from stance.llm.train import versions
    from stance.llm.verbalizer import build_verbalizer
    from stance.runlog import append_run

    cfg = plan.cfg
    tick = time.perf_counter()
    model, tokenizer = load_model(cfg, for_training=False, adapter_dir=plan.adapter)
    load_s = time.perf_counter() - tick
    resolved = resolved_revision(cfg.model_name, cfg.revision)
    predict_llm.check_resolved(plan.run_dir.name, resolved, plan.record)
    verbalizer = build_verbalizer(tokenizer, cfg.answers, labels=cfg.labels, eot_token=cfg.eot_token)
    plan.out_dir.mkdir(parents=True)
    slices = {}
    for name, df in plan.frames.items():
        report = score_one(model, tokenizer, verbalizer, df, cfg, plan.pairs, plan.saved[name],
                           plan.out_dir / predictions_file(name, SELECTION_SLICE), subset=plan.limit is not None)
        slices[name] = {"files": plan.files.get(name, {}), **report}
    selection = slices[SELECTION_SLICE].get("comparison")
    verdict = None if selection is None else within_tolerance(selection, plan.settings)
    device = model_device(model)
    environment = {"device": str(device), "gpu": _gpu_name(device), "versions": versions(), "prompt_sha": prompt_sha(),
                   "resolved_revision": resolved, "model_load_s": round(load_s, 1)}
    inference = {k: getattr(cfg, k) for k in ("model_name", "revision", "load_in_4bit", "compute_dtype", "label_head",
                                              "embed_on_cpu", "eval_batch_size", "max_len_infer", "device")}
    rec = rescore_record(plan.record, tag=plan.tag, limit=plan.limit, overrides=override_changes(plan.saved_cfg, cfg),
                         inference=inference, slices=slices, verdict=verdict, environment=environment,
                         rescore_dir=plan.out_dir,
                         notes="smoke re-score (--limit); not a full check" if plan.limit else "")
    append_run(plan.runs_log, rec)
    (plan.out_dir / "rescore.json").write_text(json.dumps(rec, indent=2), encoding="utf-8")
    return rec


def _plan_lines(plan: Plan) -> list[str]:
    from stance.llm.overrides import override_changes

    lines = [f"{plan.run_dir.name}: checks passed (no model loaded, nothing written)",
             f"  overrides: {override_changes(plan.saved_cfg, plan.cfg) or 'none'}"]
    for name, df in plan.frames.items():
        lines.append(f"  {name}: {len(df)} rows to score; saved predictions reproduce the logged Macro-F1")
    lines.append(f"  would write {plan.out_dir} and append to {plan.runs_log}")
    return lines


def _summary(rec: dict) -> list[str]:
    lines = [f"{rec['run_id']}: overrides {rec['overrides'] or 'none'}"]
    for name, s in rec["slices"].items():
        if s.get("oom"):
            lines.append(f"  {name}: OUT OF MEMORY at batch 1 ({s['error']})")
            continue
        c = s["comparison"]
        langs = " ".join(f"{g} {v['macro_f1']['delta']:+.4f}" for g, v in c["per_language"].items())
        dp = " ".join(f"{lab} {v['mean_abs_delta']:.2e}/{v['max_abs_delta']:.2e}" for lab, v in c["prob_abs_delta"].items())
        lines.append(f"  {name}: n={c['n_rows']} agreement {100 * c['label_agreement']:.2f}% ({c['n_disagree']} flips), "
                     f"Macro-F1 saved {c['macro_f1']['saved']:.4f} new {c['macro_f1']['new']:.4f} "
                     f"(delta {c['macro_f1']['delta']:+.4f}; per lang {langs}); |dp| mean/max {dp}; "
                     f"{s['seconds']}s, {s['tokens_per_s']} tok/s, peak {s['peak_gpu_mib']} MiB")
    verdict = rec["reproduction"]
    lines.append(f"  reproduced: {verdict['reproduced'] if verdict else 'n/a'} {verdict['criteria'] if verdict else ''}")
    return lines


def main(argv: list[str] | None = None) -> int:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    args = parse_args(argv)
    plan = prepare(args)
    if args.check_only:
        for line in _plan_lines(plan):
            print(line)
        return 0
    rec = execute(plan)
    for line in _summary(rec):
        print(line)
    print(f"record -> {rec['rescore_dir']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
