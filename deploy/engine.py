"""Model side of the hosted app: check the deployed run, load it once, score uploads, re-score dev.

Importable without Modal: deploy/modal_app.py calls it inside the GPU container, and
tests/test_deploy_engine.py runs it on CPU with a tiny RANDOM model. Nothing here is copied from the
training or prediction code; it calls it:

  refusals before loading   scripts/predict_llm.py (smoke run, prompt_sha, model revision, adapter
                            present, overrides refused) and scripts/rescore_llm_dev.py (LLM record)
  after loading             predict_llm.check_resolved (Hub snapshot = the logged one)
  prompts and scoring       stance.llm.data.build_prompts, stance.llm.model.score_labels and
                            predictions_table: the functions the run's own dev scoring used
  upload handling, outputs  stance.serve (stance.prediction_inputs, stance.submission)
  dev reproduction          rescore_llm_dev.{logged_slice, check_fingerprint, saved_predictions},
                            stance.llm.rescore.{compare_predictions, within_tolerance, rescore_record}

The helpers in scripts/ report refusals with SystemExit (they are CLI code); here they become
RuntimeError so a server never exits without a message. Uploaded text is never logged or stored.
"""

from __future__ import annotations

import sys
import time
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from dataclasses import dataclass, replace
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
SCRIPTS = ROOT / "scripts"
if str(SCRIPTS) not in sys.path:
    sys.path.append(str(SCRIPTS))
import predict_llm  # noqa: E402  (refusal checks of the gated predictor, imported, not copied)
import rescore_llm_dev  # noqa: E402  (dev reproduction checks)

from stance.config import Config  # noqa: E402
from stance.serve_config import DeploySettings  # noqa: E402

RESCORE_TAG = "modal"  # kind='rescore' record tag and output folder suffix


def to_json(obj: object) -> str:
    """JSON text with numpy scalars and paths made plain (the caller's venv may lack numpy)."""
    import json

    def plain(value: object) -> object:
        if hasattr(value, "item") and callable(value.item):
            return value.item()
        if isinstance(value, Path):
            return str(value)
        raise TypeError(f"not JSON serialisable: {type(value).__name__}")

    return json.dumps(obj, indent=2, default=plain, ensure_ascii=True)


def _no_exit(fn: Callable, *args, **kwargs):
    """Call a scripts/ helper; its SystemExit refusal becomes a RuntimeError with the same message."""
    try:
        return fn(*args, **kwargs)
    except SystemExit as err:
        raise RuntimeError(str(err)) from None


# ------------------------------------------------------------------------------- the deployed run

@dataclass(frozen=True)
class ServingRun:
    run_dir: Path
    saved_cfg: object  # LLMConfig as the run saved it
    cfg: object  # LLMConfig with deploy/config.yaml [run].inference_overrides (none by default)
    record: dict  # run.json
    adapter: Path | None


def check_serving_run(run_dir: Path, settings: DeploySettings) -> ServingRun:
    """Every refusal that needs no model (CPU, seconds). RuntimeError names the first problem."""
    from stance.llm.overrides import overrides_from_mapping
    from stance.split_files import file_sha256

    run_dir = Path(run_dir)
    if run_dir.name != settings.run.run_id:
        raise RuntimeError(f"run dir {run_dir.name} is not the configured run {settings.run.run_id}")
    missing = [f for f in settings.run.files if not (run_dir / f).is_file()]
    if missing:
        raise RuntimeError(f"{run_dir}: missing {missing}; upload them to the run Volume (deploy/README.md)")
    record = _no_exit(rescore_llm_dev.load_parent, run_dir)
    if record.get("run_id") != run_dir.name:
        raise RuntimeError(f"{run_dir}/run.json belongs to run {record.get('run_id')!r}")
    overrides = overrides_from_mapping(settings.run.inference_overrides, "deploy config [run].inference_overrides")
    saved_cfg, cfg = _no_exit(predict_llm.local_config, run_dir, overrides)
    _no_exit(predict_llm.check_run, cfg, record)
    adapter = _no_exit(predict_llm.adapter_path, run_dir, cfg)
    if adapter is not None:
        digest = file_sha256(run_dir / settings.run.adapter_file)
        if digest != settings.run.adapter_sha256:
            raise RuntimeError(f"{settings.run.adapter_file}: sha256 {digest} is not the configured "
                               f"{settings.run.adapter_sha256}; the uploaded adapter is not the deployed run's")
    return ServingRun(run_dir=run_dir, saved_cfg=saved_cfg, cfg=cfg, record=record, adapter=adapter)


@dataclass
class Engine:
    run: ServingRun
    model: object
    tokenizer: object
    verbalizer: object
    pairs: list  # few-shot pairs (empty for zero-shot and QLoRA runs)
    resolved_revision: str | None
    load_s: float


def load_engine(run: ServingRun, base: Config, data_dir: Path) -> Engine:
    """Load the base model + adapter exactly as predict_llm.py does; check the resolved snapshot."""
    from stance.llm.model import load_model, resolved_revision
    from stance.llm.verbalizer import build_verbalizer

    tick = time.perf_counter()
    cfg = run.cfg
    pairs, _ = _no_exit(predict_llm._few_shot, cfg, run.record, base, Path(data_dir))
    model, tokenizer = load_model(cfg, for_training=False, adapter_dir=run.adapter)
    resolved = resolved_revision(cfg.model_name, cfg.revision)
    _no_exit(predict_llm.check_resolved, run.run_dir.name, resolved, run.record)
    verbalizer = build_verbalizer(tokenizer, cfg.answers, labels=cfg.labels, eot_token=cfg.eot_token)
    return Engine(run=run, model=model, tokenizer=tokenizer, verbalizer=verbalizer, pairs=pairs,
                  resolved_revision=resolved, load_s=time.perf_counter() - tick)


# ------------------------------------------------------------------------------- scoring

@contextmanager
def counting_rows(model, on_rows: Callable[[int], None] | None) -> Iterator[None]:
    """Call on_rows(batch rows) after every successful forward pass of `model` (progress only).

    A forward hook, so stance.llm.model.score_labels is used unchanged (same batches, same order).
    """
    if on_rows is None:
        yield
        return

    def hook(module, args, kwargs, output) -> None:
        ids = kwargs.get("input_ids", args[0] if args else None)
        if ids is not None:
            on_rows(int(ids.shape[0]))

    handle = model.register_forward_hook(hook, with_kwargs=True)
    try:
        yield
    finally:
        handle.remove()


@dataclass(frozen=True)
class Scored:
    table: pd.DataFrame  # stance.llm.model.predictions_table: id, lang, pred, p_<label>..., label_mass, truncated
    prompt_tokens: int
    seconds: float
    oom_batch_sizes: list[int]


def score_rows(engine: Engine, frame: pd.DataFrame, *, on_rows: Callable[[int], None] | None = None) -> Scored:
    """Score rows (id, lang, text) with the run's prompt, max_len_infer and eval_batch_size."""
    from stance.llm.data import build_prompts
    from stance.llm.model import predictions_table, score_labels

    cfg = engine.run.cfg
    tick = time.perf_counter()
    prompts, cut = build_prompts(frame, engine.tokenizer, cfg, max_len=cfg.max_len_infer, few_shot=engine.pairs)
    tokens = sum(len(engine.tokenizer(p, add_special_tokens=False)["input_ids"]) for p in prompts)
    halvings: list[int] = []
    with counting_rows(engine.model, on_rows):
        logp = score_labels(engine.model, engine.tokenizer, engine.verbalizer, prompts, cfg.eval_batch_size,
                            cfg.max_len_infer, on_oom=halvings.append)
    table = predictions_table(frame, logp, cfg.labels, cut)
    return Scored(table=table, prompt_tokens=tokens, seconds=time.perf_counter() - tick, oom_batch_sizes=halvings)


@dataclass(frozen=True)
class JobOutput:
    details: pd.DataFrame
    labels_csv: str
    details_csv: str
    summary: dict

    def payload(self) -> dict:
        """The job's result entry in the jobs store (plain types, no comment text; deleted after the retention)."""
        return {"labels_csv": self.labels_csv, "details_csv": self.details_csv, "summary": self.summary}


def predict_upload(engine: Engine, frame: pd.DataFrame, info: dict, settings: DeploySettings, base: Config, *,
                   on_rows: Callable[[int], None] | None = None) -> JobOutput:
    """Labels for a parsed upload (stance.serve.parse_upload frame): empty-text rows are not scored.

    The non-empty rows are scored in input order and placed back by position (stance.serve.assemble_details),
    so every output keeps the upload's row order, also when ids repeat.
    """
    from stance import serve

    tick = time.perf_counter()
    cfg = engine.run.cfg
    empty = serve.empty_text_mask(frame)
    scored = score_rows(engine, frame.loc[~empty].reset_index(drop=True), on_rows=on_rows) if (~empty).any() else None
    details = serve.assemble_details(frame, None if scored is None else scored.table, cfg.labels,
                                     settings.input.empty_text_label)
    summary = serve.job_summary(details, info, run_id=engine.run.run_dir.name, seconds=time.perf_counter() - tick,
                                prompt_tokens=0 if scored is None else scored.prompt_tokens,
                                oom_batch_sizes=[] if scored is None else scored.oom_batch_sizes)
    escape = settings.output.escape_formula_ids
    labels_text = serve.labels_csv(details, settings.output.header, base, escape=escape,
                                   allow_repeated_ids=serve.repeats_allowed(settings))
    return JobOutput(details=details, labels_csv=labels_text,
                     details_csv=serve.details_csv(details, settings.output.probability_decimals, escape=escape),
                     summary=summary)


# ------------------------------------------------------------------------------- dev reproduction

def _detection_table(gold_lang: pd.Series, detected: pd.Series) -> dict[str, dict[str, int]]:
    """{gold lang: {detected lang: rows}}: how the upload path tags the dev rows (en is expected 'und')."""
    table = pd.crosstab(gold_lang.to_numpy(), detected.to_numpy())
    return {str(g): {str(d): int(n) for d, n in row.items() if n} for g, row in table.iterrows()}


def rescore_dev(engine: Engine, settings: DeploySettings, base: Config, data_dir: Path, rescore_settings,
                *, local_out_dir: str) -> dict:
    """Score OUR dev slice (en + IndicTrans2 hi/bn, 555 rows) through the full upload path and compare
    with the run's saved dev_predictions.csv (label agreement, Macro-F1 overall / per language).

    The dev rows are written as an id,text CSV and go through stance.serve.parse_upload, i.e. the same
    checks, cleaning and scoring a teacher's file gets. Refused (RuntimeError) if the dev files are not
    the ones the run was scored on or the saved predictions do not reproduce the logged Macro-F1.
    `rescore_settings` = stance.llm.rescore.load_rescore_settings(configs/rescore.yaml).
    Returns the report, the per-row predictions CSV and a kind='rescore' runs.jsonl record (not written here).
    """
    import torch

    from stance import serve
    from stance.llm.data import SELECTION_SLICE, load_dev_data
    from stance.llm.model import model_device
    from stance.llm.overrides import override_changes
    from stance.llm.prompt import prompt_sha
    from stance.llm.rescore import compare_predictions, rescore_record, within_tolerance
    from stance.llm.train import versions
    from stance.metrics import evaluate

    run, labels = engine.run, list(engine.run.cfg.labels)
    frames, files = load_dev_data(replace(run.cfg, eval_dhoroni=False), base, Path(data_dir), ROOT)
    dev = frames[SELECTION_SLICE]
    logged = _no_exit(rescore_llm_dev.logged_slice, run.record, SELECTION_SLICE, SELECTION_SLICE)
    _no_exit(rescore_llm_dev.check_fingerprint, run.run_dir.name, SELECTION_SLICE, dev, logged)
    saved = _no_exit(rescore_llm_dev.saved_predictions, run.run_dir, SELECTION_SLICE, SELECTION_SLICE, labels,
                     logged, dev)
    upload = dev.rename(columns={"id": settings.input.id_column, "text": settings.input.text_column})
    upload = upload[[settings.input.id_column, settings.input.text_column]].to_csv(index=False).encode("utf-8")
    parsed = serve.parse_upload(upload, settings)
    out = predict_upload(engine, parsed.frame, parsed.info, settings, base)
    gold = dev.set_index("id").loc[out.details["id"]]
    new = out.details.rename(columns={"label": "pred", "lang": "detected_lang"}).assign(
        lang=gold["lang"].to_numpy(), label=gold["label"].to_numpy())
    comparison = compare_predictions(saved, new, labels)
    verdict = within_tolerance(comparison, rescore_settings)
    metrics = evaluate(new["label"].tolist(), new["pred"].tolist(), labels, langs=new["lang"].tolist())
    summary = out.summary
    device = model_device(engine.model)
    inference = {k: getattr(run.cfg, k) for k in ("model_name", "revision", "load_in_4bit", "compute_dtype",
                                                  "label_head", "embed_on_cpu", "eval_batch_size",
                                                  "max_len_infer", "device")}
    tokens_per_s = summary["prompt_tokens"] / summary["seconds"] if summary["seconds"] > 0 else None
    slice_report = {"files": files.get(SELECTION_SLICE, {}), "n_rows": len(dev), "truncated": summary["n_truncated"],
                    "prompt_tokens": summary["prompt_tokens"], "seconds": summary["seconds"],
                    "tokens_per_s": tokens_per_s, "oom_retries": len(summary["oom_batch_sizes"]),
                    "predictions": "dev_predictions.csv", "comparison": comparison}
    environment = {"device": str(device),
                   "gpu": torch.cuda.get_device_name(device) if device.type == "cuda" else None,
                   "versions": versions(), "prompt_sha": prompt_sha(),
                   "resolved_revision": engine.resolved_revision, "model_load_s": round(engine.load_s, 1)}
    record = rescore_record(run.record, tag=RESCORE_TAG, limit=None,
                            overrides=override_changes(run.saved_cfg, run.cfg), inference=inference,
                            slices={SELECTION_SLICE: slice_report}, verdict=verdict, environment=environment,
                            rescore_dir=Path(local_out_dir),
                            notes="hosted-app serving stack (deploy/modal_app.py rescore_dev): dev rows sent "
                                  "through the upload path (parse, clean_text, lang detection, scoring)")
    return {
        "record": record,
        "metrics": metrics,
        "reproduction": verdict,
        "upload_info": parsed.info,
        "detected_lang_by_gold_lang": _detection_table(new["lang"], new["detected_lang"]),
        "predictions_csv": new[["id", "lang", "detected_lang", "label", "pred", *serve.prob_columns(labels),
                                "label_mass", "truncated", "empty_text"]].to_csv(index=False, lineterminator="\n"),
    }
