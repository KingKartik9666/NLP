"""GATED (Gate C, holdout): score ONE saved LLM run on the frozen English holdout and its hi/bn copies, once.

    set HF_HOME=K:\\hf_cache  and  HF_HUB_OFFLINE=1   (the base model must already be in the cache)
    python -X utf8 scripts/final_test_llm.py --run-dir runs/<run_id> --overrides configs/local_rtx4050.yaml --check-only
    python -X utf8 scripts/final_test_llm.py --run-dir runs/<run_id> --overrides configs/local_rtx4050.yaml \\
        --compare predictions/<encoder_run_id>_holdout.csv --i-have-gate-c

Refuses to do anything (exit 2, nothing read) unless --i-have-gate-c is passed. The holdout was frozen at
pipeline step 6 (ml_pipeline/.guard_state.json); every touch after the first needs its own
"- Override: final test - ..." line in ml_pipeline/PIPELINE.md, written only after the user said yes.
The run must already be chosen on dev: nothing is tuned, selected or calibrated on the holdout.

Same scoring path as the dev re-score (scripts/rescore_llm_dev.py): the run's own llm_config.yaml with the
same local overrides (stance.llm.overrides), predict_llm's refusal checks (smoke run, prompt_sha, revision,
overrides, adapter, few-shot pool, resolved snapshot), stance.llm.data.build_prompts and
stance.llm.train.score_slice (raw argmax). The English holdout goes through guard.final_test, which checks the
frozen fingerprint and the override line BEFORE anything is scored, then counts the touch and writes the
"Step 14 final test" line into PIPELINE.md. The hi/bn copies (ids '<id>#<lang>', labels from the English
parent) are scored inside the same guarded call, as one 552-row slice like the 555-row dev slice.

--check-only runs every check that needs no model and reads no holdout row (CPU, seconds), prints the plan.
Writes predictions/<run_id>_holdout.csv (id, lang, label, pred, p_<label>, label_mass, truncated) and
predictions/<run_id>_holdout_meta.json, and appends ONE kind='final_test' record to ml_pipeline/runs.jsonl
(no 'dev' block, no run_dir, no config_id, no top-level seed: results tables never treat it as a run).
--compare adds a paired bootstrap over base ids against another model's saved holdout predictions
(columns id, label, pred; same ids and gold labels required).
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import sys
import time
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path
from typing import NamedTuple

SCRIPTS = Path(__file__).resolve().parent
ROOT = SCRIPTS.parent
ML = ROOT / "ml_pipeline"
for extra in (SCRIPTS, ML):
    if str(extra) not in sys.path:
        sys.path.append(str(extra))
import predict_llm  # noqa: E402  (the gated predictor's refusal checks, imported, not copied)
import rescore_llm_dev  # noqa: E402  (load_parent, _gpu_name)

GATE_FLAG = "--i-have-gate-c"
HOLDOUT = "holdout"
TRANSLATED_LANGS = ("hi", "bn")
OUT_COLUMNS = ["id", "text", "label", "lang"]
KIND = "final_test"
log = logging.getLogger("final_test_llm")


def _abs(path: str | Path) -> Path:
    path = Path(path)
    return path if path.is_absolute() else ROOT / path


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    from stance.llm.overrides import add_override_args

    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--run-dir", required=True, help="runs/<run_id> of the LLM run chosen on dev")
    p.add_argument("--base-config", default="configs/default.yaml")
    p.add_argument("--stats-config", default="configs/stats.yaml", help="bootstrap settings")
    p.add_argument("--data-dir", default="data/processed")
    p.add_argument("--out-dir", default="predictions")
    p.add_argument("--runs-log", default="ml_pipeline/runs.jsonl")
    p.add_argument("--state-dir", default="ml_pipeline", help="holds .guard_state.json and PIPELINE.md")
    p.add_argument("--compare", help="another model's saved holdout predictions (id,label,pred) for a paired bootstrap")
    p.add_argument("--check-only", action="store_true",
                   help="every check that needs no model and reads no holdout row; print the plan, write nothing")
    p.add_argument(GATE_FLAG, dest="gate_c", action="store_true",
                   help="confirm the user approved this holdout touch in PIPELINE.md (required)")
    add_override_args(p)
    return p.parse_args(argv)


# ------------------------------------------------------------------------------- holdout frames

def english_frame(guard_frame, base):
    """id, text, label (canonical), lang='en' from the guard's frame of holdout.csv (text as stored, already cleaned)."""
    from stance.labels import canonical

    df = guard_frame[["id", "text", "label"]].copy()
    df["label"] = [canonical(x, base) for x in df["label"]]
    df["lang"] = "en"
    return df[OUT_COLUMNS].reset_index(drop=True)


def translated_frame(raw, parent, lang: str, base):
    """id, text, label, lang for one translated copy; ValueError unless it is a complete copy of `parent`.

    Complete = ids are exactly '<parent id>#<lang>' (same count, no duplicates), no empty text, a lang
    column (if present) holding only `lang`, and a label column (if present) equal to the parent's labels.
    Labels always come from the English parent.
    """
    from stance.labels import canonical

    suffix = f"#{lang}"
    ids = raw["id"].astype(str)
    if not ids.str.endswith(suffix).all():
        raise ValueError(f"{lang}: every id must end with {suffix!r}")
    stem = ids.str.removesuffix(suffix)
    parent_ids = set(parent["id"])
    if stem.duplicated().any() or len(raw) != len(parent) or set(stem) != parent_ids:
        raise ValueError(f"{lang}: not a complete copy of the English holdout "
                         f"({len(set(stem) & parent_ids)} of {len(parent)} ids, {len(raw)} rows)")
    empty = int((raw["text"].astype(str).str.strip() == "").sum())
    if empty:
        raise ValueError(f"{lang}: {empty} empty translations")
    if "lang" in raw.columns and set(raw["lang"].astype(str).str.strip().str.lower()) - {lang}:
        raise ValueError(f"{lang}: lang column holds values other than {lang!r}")
    labels = stem.map(parent.set_index("id")["label"]).tolist()
    if "label" in raw.columns:
        own = [canonical(x, base) for x in raw["label"]]
        bad = sum(a != b for a, b in zip(own, labels))
        if bad:
            raise ValueError(f"{lang}: {bad} labels differ from the English parent")
    out = raw.assign(id=ids, label=labels, lang=lang)
    return out[OUT_COLUMNS].reset_index(drop=True)


def holdout_frames(data_dir: Path, base):
    """(guard frame of holdout.csv, 552-row scoring frame en+hi+bn, {file name: sha256})."""
    import pandas as pd

    from stance.split import load_split_frame
    from stance.split_files import file_sha256

    parent_path = data_dir / f"{HOLDOUT}.csv"
    guard_frame = load_split_frame(parent_path)
    parent = english_frame(guard_frame, base)
    frames, files = [parent], {parent_path.name: file_sha256(parent_path)}
    for lang in TRANSLATED_LANGS:
        path = data_dir / f"{HOLDOUT}_{lang}.csv"
        raw = pd.read_csv(path, encoding="utf-8", dtype=str, keep_default_na=False)
        frames.append(translated_frame(raw, parent, lang, base))
        files[path.name] = file_sha256(path)
    return guard_frame, pd.concat(frames, ignore_index=True), files


# ------------------------------------------------------------------------------- checks

class Plan(NamedTuple):
    run_dir: Path
    record: dict
    saved_cfg: object
    cfg: object
    adapter: Path | None
    pairs: list
    data_dir: Path
    base: object
    out_csv: Path
    out_meta: Path
    runs_log: Path
    state_dir: Path
    compare: Path | None
    touches: int


def holdout_approved(pipeline_md: Path, run_name: str) -> bool:
    """True if PIPELINE.md has a non-negated '- Override: final test' line naming the holdout AND this run.

    Stricter than guard._override_allows (any non-negated line with the keywords), which would also accept
    an approval written for the test inputs or for another run.
    """
    import guard

    if not pipeline_md.is_file():
        return False
    for line in pipeline_md.read_text(encoding="utf-8").splitlines():
        low = line.lower()
        if ("override: final test" in low and HOLDOUT in low and run_name.lower() in low
                and not guard._NEGATED.search(line)):
            return True
    return False


def guard_touches(state_dir: Path) -> int:
    import guard

    state_path = state_dir / guard.STATE_FILE
    if not state_path.is_file():
        raise SystemExit(f"{state_path}: no frozen holdout (pipeline step 6 never ran)")
    return int(json.loads(state_path.read_text(encoding="utf-8"))["test_touches"])


def guard_status(state_dir: Path, run_name: str) -> int:
    """Touches so far; SystemExit if a further touch has no holdout approval line for this run."""
    import guard

    touches = guard_touches(state_dir)
    pipeline_md = state_dir / "PIPELINE.md"
    if touches >= 1 and not (holdout_approved(pipeline_md, run_name) and guard._override_allows(pipeline_md, "final test")):
        raise SystemExit("the holdout was already scored; the user must approve another touch and a "
                         f"'- Override: final test - ...' line naming the holdout and {run_name} must be in PIPELINE.md")
    return touches


def prepare(args: argparse.Namespace) -> Plan:
    """Every refusal that needs no model and no holdout row: SystemExit names the first problem. Writes nothing."""
    from stance.config import load_config
    from stance.llm.overrides import overrides_from_args

    run_dir = _abs(args.run_dir)
    base = load_config(_abs(args.base_config))
    record = rescore_llm_dev.load_parent(run_dir)
    try:
        overrides = overrides_from_args(args, ROOT)
    except (KeyError, ValueError) as err:
        raise SystemExit(f"overrides: {err}") from err
    saved_cfg, cfg = predict_llm.local_config(run_dir, overrides)
    predict_llm.check_run(cfg, record)
    adapter = predict_llm.adapter_path(run_dir, cfg)
    data_dir = _abs(args.data_dir)
    pairs, _ = predict_llm._few_shot(cfg, record, base, data_dir)
    state_dir = _abs(args.state_dir)
    touches = guard_status(state_dir, run_dir.name)
    out_dir = _abs(args.out_dir)
    out_csv, out_meta = out_dir / f"{run_dir.name}_{HOLDOUT}.csv", out_dir / f"{run_dir.name}_{HOLDOUT}_meta.json"
    for path in (out_csv, out_meta):
        if path.exists():
            raise SystemExit(f"{path} already exists; this run's holdout was already scored")
    compare = _abs(args.compare) if args.compare else None
    if compare is not None and not compare.is_file():
        raise SystemExit(f"--compare {compare}: not found")
    for name in (f"{HOLDOUT}.csv", *(f"{HOLDOUT}_{g}.csv" for g in TRANSLATED_LANGS)):
        if not (data_dir / name).is_file():
            raise SystemExit(f"{data_dir / name}: missing")
    return Plan(run_dir=run_dir, record=record, saved_cfg=saved_cfg, cfg=cfg, adapter=adapter, pairs=pairs,
                data_dir=data_dir, base=base, out_csv=out_csv, out_meta=out_meta, runs_log=_abs(args.runs_log),
                state_dir=state_dir, compare=compare, touches=touches)


# ------------------------------------------------------------------------------- scoring

def load_compare(path: Path, frame, labels) -> list[str]:
    """The other model's predictions in `frame` row order; ValueError on an id, label or column mismatch.

    Called BEFORE guard.final_test, so a bad file can never fail after the holdout touch is counted.
    """
    import pandas as pd

    other = pd.read_csv(path, encoding="utf-8", dtype=str, keep_default_na=False)
    missing = {"id", "label", "pred"} - set(other.columns)
    if missing:
        raise ValueError(f"{path.name}: missing columns {sorted(missing)}")
    if other["id"].duplicated().any() or set(other["id"]) != set(frame["id"]):
        raise ValueError(f"{path.name}: ids differ from the scored holdout rows")
    aligned = other.set_index("id").loc[frame["id"]]
    if (aligned["label"].to_numpy() != frame["label"].to_numpy()).any():
        raise ValueError(f"{path.name}: gold labels differ from ours")
    bad = sorted(set(aligned["pred"]) - set(labels))
    if bad:
        raise ValueError(f"{path.name}: predictions outside the labels: {bad}")
    return aligned["pred"].tolist()


def compare_with(name: str, theirs: list[str], table, labels, boot) -> dict:
    """Paired bootstrap (base ids) of this run minus the other model's aligned holdout predictions."""
    from stance.metrics import evaluate
    from stance.stats import paired_bootstrap

    gold, ours = table["label"].tolist(), table["pred"].tolist()
    langs, ids = table["lang"].tolist(), table["id"].tolist()
    paired = paired_bootstrap(gold, ours, theirs, ids, list(labels), boot, langs=langs)
    return {"file": name, "other_metrics": evaluate(gold, theirs, list(labels), langs=langs),
            "paired_bootstrap": asdict(paired)}


def _shown(path: Path) -> str:
    try:
        return Path(os.path.relpath(path, ROOT)).as_posix()
    except ValueError:  # another drive on Windows
        return str(path)


def execute(plan: Plan, args: argparse.Namespace) -> dict:
    """Load the model, score the holdout inside guard.final_test, write predictions + meta, append the record."""
    import guard

    from stance.llm.data import build_prompts
    from stance.llm.model import load_model, model_device, resolved_revision
    from stance.llm.overrides import override_changes
    from stance.llm.prompt import prompt_sha
    from stance.llm.train import peak_gpu_mib, reset_peak, score_slice, versions
    from stance.llm.verbalizer import build_verbalizer
    from stance.metrics import evaluate
    from stance.runlog import append_run
    from stance.stats import bootstrap_macro_f1, load_stats_settings

    cfg, labels = plan.cfg, list(plan.cfg.labels)
    boot = load_stats_settings(_abs(args.stats_config)).bootstrap
    tick = time.perf_counter()
    model, tokenizer = load_model(cfg, for_training=False, adapter_dir=plan.adapter)
    load_s = time.perf_counter() - tick
    resolved = resolved_revision(cfg.model_name, cfg.revision)
    predict_llm.check_resolved(plan.run_dir.name, resolved, plan.record)
    verbalizer = build_verbalizer(tokenizer, cfg.answers, labels=cfg.labels, eot_token=cfg.eot_token)
    device = model_device(model)

    guard_frame, frame, files = holdout_frames(plan.data_dir, plan.base)
    theirs = load_compare(plan.compare, frame, labels) if plan.compare else None  # before the touch
    partial = plan.out_csv.with_name(plan.out_csv.stem + ".partial.csv")
    plan.out_csv.parent.mkdir(parents=True, exist_ok=True)
    captured: dict = {}

    def predict_fn(features):
        prompts, cut = build_prompts(frame, tokenizer, cfg, max_len=cfg.max_len_infer, few_shot=plan.pairs)
        retries: list[int] = []
        reset_peak(device)
        start = time.perf_counter()
        _, table = score_slice(model, tokenizer, verbalizer, frame, prompts, cut, cfg, on_oom=retries.append)
        table.to_csv(partial, index=False, encoding="utf-8")  # saved before the guard counts the touch
        captured.update(table=table, seconds=time.perf_counter() - start, oom_retries=len(retries),
                        prompt_tokens=sum(len(tokenizer(p, add_special_tokens=False)["input_ids"]) for p in prompts),
                        peak=peak_gpu_mib(device))
        en = table[table["lang"] == "en"].set_index("id")["pred"]
        return en.loc[features["id"]].tolist()

    def macro_f1(y_true, y_pred) -> float:
        return evaluate(list(y_true), list(y_pred), labels)["macro_f1"]

    en_score = guard.final_test(predict_fn, guard_frame, target="label", metric_fn=macro_f1,
                                state_dir=plan.state_dir, pipeline_md=plan.state_dir / "PIPELINE.md")
    partial.replace(plan.out_csv)
    touch = guard_touches(plan.state_dir)
    table = captured["table"]
    gold, pred, langs = table["label"].tolist(), table["pred"].tolist(), table["lang"].tolist()
    hi_bn = table["lang"].isin(TRANSLATED_LANGS)
    metrics = {"all": evaluate(gold, pred, labels, langs=langs),
               "hi+bn": evaluate(table.loc[hi_bn, "label"].tolist(), table.loc[hi_bn, "pred"].tolist(), labels),
               "en": evaluate(table.loc[~hi_bn, "label"].tolist(), table.loc[~hi_bn, "pred"].tolist(), labels)}
    bootstrap = asdict(bootstrap_macro_f1(gold, pred, table["id"].tolist(), labels, boot, langs=langs))
    comparison = compare_with(plan.compare.name, theirs, table, labels, boot) if plan.compare else None
    peak, peak_reserved = captured["peak"]
    seconds = captured["seconds"]
    rec = {
        "run_id": f"{plan.run_dir.name}__{HOLDOUT}_touch{touch}",
        "kind": KIND, "timestamp": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "parent_run_id": plan.record.get("run_id"), "parent_config_id": plan.record.get("config_id"),
        "name": f"{plan.record.get('name', plan.run_dir.name)} | holdout",
        "split": HOLDOUT, "guard_touch": touch, "guard_en_macro_f1": en_score,
        "files": files, "n_rows": len(table), "truncated": int(table["truncated"].sum()),
        "metrics": metrics, "bootstrap": bootstrap, "comparison": comparison,
        "overrides": override_changes(plan.saved_cfg, cfg),
        "inference": {k: getattr(cfg, k) for k in ("model_name", "revision", "load_in_4bit", "compute_dtype",
                                                   "label_head", "embed_on_cpu", "eval_batch_size", "max_len_infer",
                                                   "device")},
        "environment": {"device": str(device), "gpu": rescore_llm_dev._gpu_name(device), "versions": versions(),
                        "prompt_sha": prompt_sha(), "resolved_revision": resolved, "model_load_s": round(load_s, 1)},
        "timing": {"seconds": round(seconds, 1), "prompt_tokens": captured["prompt_tokens"],
                   "tokens_per_s": round(captured["prompt_tokens"] / seconds, 1) if seconds > 0 else None,
                   "oom_retries": captured["oom_retries"], "peak_gpu_mib": peak, "peak_gpu_reserved_mib": peak_reserved},
        "predictions": _shown(plan.out_csv),
        "notes": f"holdout touch {touch}; scored once after selection on dev; nothing tuned on it",
    }
    plan.out_meta.write_text(json.dumps(rec, indent=2), encoding="utf-8")
    append_run(plan.runs_log, rec)
    return rec


def _summary(rec: dict) -> list[str]:
    m = rec["metrics"]["all"]
    lines = [f"{rec['parent_run_id']}: holdout touch {rec['guard_touch']}, n={rec['n_rows']}, "
             f"truncated {rec['truncated']}, {rec['timing']['seconds']}s, peak {rec['timing']['peak_gpu_mib']} MiB",
             f"  all: Macro-F1 {m['macro_f1']:.4f} weighted {m['weighted_f1']:.4f} bal.acc {m['balanced_accuracy']:.4f} "
             f"acc {m['accuracy']:.4f}; per lang " + " ".join(f"{g}={v['macro_f1']:.4f}" for g, v in m["per_language"].items()),
             f"  hi+bn Macro-F1 {rec['metrics']['hi+bn']['macro_f1']:.4f}; guard en Macro-F1 {rec['guard_en_macro_f1']:.4f}"]
    if rec["comparison"]:
        d = rec["comparison"]["paired_bootstrap"]["slices"]["all"]["diff"]
        lines.append(f"  vs {rec['comparison']['file']}: diff {d['observed']:+.4f} [{d['ci_low']:+.4f}, {d['ci_high']:+.4f}]")
    ci = rec["bootstrap"]["slices"]["all"]
    lines.append(f"  Macro-F1 95% CI (base-id bootstrap): [{ci['ci_low']:.4f}, {ci['ci_high']:.4f}]")
    return lines


def main(argv: list[str] | None = None) -> int:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    args = parse_args(argv)
    if not args.gate_c:
        print(f"refusing: pass {GATE_FLAG} only after the user approved this holdout touch in PIPELINE.md",
              file=sys.stderr)
        return 2
    plan = prepare(args)
    if args.check_only:
        from stance.llm.overrides import override_changes

        print(f"{plan.run_dir.name}: checks passed (no model loaded, no holdout row read, nothing written)")
        print(f"  overrides: {override_changes(plan.saved_cfg, plan.cfg) or 'none'}")
        print(f"  holdout touches so far: {plan.touches}; this would be touch {plan.touches + 1}")
        print(f"  would write {plan.out_csv.name}, {plan.out_meta.name} and append to {plan.runs_log}")
        return 0
    rec = execute(plan, args)
    for line in _summary(rec):
        print(line)
    return 0


if __name__ == "__main__":
    sys.exit(main())
