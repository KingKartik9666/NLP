"""GATED (Gate C): predict the AISoMe test inputs with one saved LLM run. Do not run before approval.

    python -X utf8 scripts/predict_llm.py --run-dir runs/<run_id> --i-have-gate-c
    python -X utf8 scripts/predict_llm.py --run-dir runs/<run_id> --overrides configs/local_rtx4050.yaml --i-have-gate-c

Refuses to do anything (exit 2, nothing read) unless --i-have-gate-c is passed. Use it only after
the user has explicitly approved Gate C in ml_pipeline/PIPELINE.md and the run was chosen on dev.
The test comments are predicted once, never labelled, tuned on or used as prompt examples.

Reads runs/<run_id>/llm_config.yaml and run.json; loads the base model plus runs/<run_id>/adapter
when present (QLoRA runs); rebuilds the few-shot examples of a few-shot run from TRAIN by the ids
in run.json. Comments longer than max_len_infer are cut from the end (count reported).

Local inference overrides (stance.llm.overrides; --overrides PRESET and/or --embed-on-cpu,
--label-head, --eval-batch-size (alias --batch-size), --compute-dtype, --device) change only
memory placement, batch size or numerics, so a run trained on a cloud GPU can predict on the
6 GB RTX 4050; the meta file records every override. scripts/rescore_llm_dev.py checks the same
overrides against the run's saved dev predictions first.

Inputs (stance.prediction_inputs): the processed test table (id, raw_id, lang, text; used as is)
or ANY CSV with an id and a text column (--id-column / --text-column). Without a lang column the
language is detected from the script (Devanagari -> hi, Bengali -> bn, else --undetected-lang) and
recorded per row (lang_source); without raw_id the id is written to the submission files; such a
file's text is cleaned with stance.normalize.clean_text unless --no-clean-text.

Before reading any input it refuses (SystemExit) a run that this code could not reproduce:
a smoke run ('limit' in its logged config), a prompt wording change (logged prompt_sha differs
from stance.llm.prompt.prompt_sha()), a model revision that differs from the logged one (or a run
saved before revisions were pinned), overrides the config refuses, or, for a few-shot run, a train
pool whose fingerprint differs from the logged train_fingerprint. After loading it also checks the
resolved snapshot. Writes predictions/<run_id>_<out-name>.csv (id,raw_id,lang,lang_source,label,
p_<label>...,label_mass,truncated), per-language submission files (header from configs/default.yaml):
predictions/<run_id>_submission_<lang>.csv for the default out-name 'test', else
predictions/<run_id>_<out-name>_submission_<lang>.csv; when the language was detected (no lang
column) also one <...>_submission_all.csv in input order; and predictions/<run_id>_<out-name>_meta.json
(config_id, prompt_sha, revision, fingerprints, versions, overrides, input handling).
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

GATE_FLAG = "--i-have-gate-c"
ROOT = Path(__file__).resolve().parents[1]
TEST_INPUT_COLUMNS = ("id", "raw_id", "lang", "text")  # the processed table; any id,text CSV is accepted too
DEFAULT_OUT_NAME = "test"
OUT_NAME = re.compile(r"[A-Za-z0-9][A-Za-z0-9_-]*")
COMBINED = "all"  # submission file holding every row when the language was detected


def _abs(path: str | Path) -> Path:
    path = Path(path)
    return path if path.is_absolute() else ROOT / path


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    from stance.llm.overrides import add_override_args
    from stance.prediction_inputs import InputOptions

    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--run-dir", required=True, help="runs/<run_id> of an LLM run (llm_config.yaml, run.json)")
    p.add_argument("--inputs", default="data/processed/test_inputs.csv",
                   help="the processed test table, or any CSV with an id and a text column")
    p.add_argument("--base-config", default="configs/default.yaml")
    p.add_argument("--data-dir", default="data/processed", help="train files, only for few-shot examples")
    p.add_argument("--out-dir", default="predictions")
    p.add_argument("--out-name", default=DEFAULT_OUT_NAME,
                   help="output file stem after the run id (letters, digits, _ and -); keep 'test' for the test inputs")
    p.add_argument("--max-len", type=int, help="default: the run's max_len_infer")
    p.add_argument("--id-column", default=InputOptions.id_column, help="id column of the inputs")
    p.add_argument("--text-column", default=InputOptions.text_column, help="text column of the inputs")
    p.add_argument("--undetected-lang", default=InputOptions.undetected_lang,
                   help="lang written for rows whose language the script does not reveal (no lang column)")
    p.add_argument("--clean-text", action=argparse.BooleanOptionalAction, default=None,
                   help="apply stance.normalize.clean_text (default: only for a file without lang and raw_id)")
    add_override_args(p)
    p.add_argument(GATE_FLAG, dest="gate_c", action="store_true",
                   help="confirm the user approved Gate C (test inputs are predicted once)")
    return p.parse_args(argv)


def _saved_config(run_dir: Path):
    """The run's llm_config.yaml, validated, with runs_dir/runs_log made absolute (no overrides)."""
    from stance.llm.config import load_saved_config, with_overrides
    from stance.llm.train import CONFIG_FILE

    try:
        return with_overrides(load_saved_config(run_dir / CONFIG_FILE), ROOT)
    except (KeyError, ValueError) as err:
        raise SystemExit(f"{run_dir}: {CONFIG_FILE} does not load with the current code ({err}); a run saved "
                         "before model revisions were pinned cannot be predicted") from err


def local_config(run_dir: Path, overrides):
    """(saved config, config with the local inference overrides) for a run; SystemExit if refused."""
    from stance.llm.overrides import apply_overrides

    saved = _saved_config(run_dir)
    try:
        return saved, apply_overrides(saved, overrides, ROOT)
    except ValueError as err:
        raise SystemExit(f"{run_dir.name}: {err}") from err


def check_run(cfg, record: dict) -> None:
    """SystemExit unless the run is a real (non-smoke) run of the current prompt and the same model revision."""
    from stance.llm.prompt import prompt_sha

    logged = record.get("config", {})
    run_id = record.get("run_id", "?")
    if "limit" in logged:
        raise SystemExit(f"{run_id}: smoke run (--limit {logged['limit']}); its scores are not results, "
                         "never predict test inputs with it")
    if logged.get("prompt_sha") != prompt_sha():
        raise SystemExit(f"{run_id}: prompt wording changed since this run (logged prompt_sha "
                         f"{logged.get('prompt_sha')}, current {prompt_sha()}); re-run it on dev first")
    if logged.get("revision") != cfg.revision:
        raise SystemExit(f"{run_id}: model revision {cfg.revision} (llm_config.yaml) differs from the logged "
                         f"revision {logged.get('revision')}")


def check_resolved(run_name: str, resolved: str | None, record: dict) -> None:
    """SystemExit unless the loaded model files resolve to the snapshot the run logged."""
    if resolved != record.get("resolved_revision"):
        raise SystemExit(f"{run_name}: model files resolve to {resolved}, the run used "
                         f"{record.get('resolved_revision')}")


def adapter_path(run_dir: Path, cfg) -> Path | None:
    """runs/<run_id>/adapter if present; SystemExit for a QLoRA run without one."""
    from stance.llm.train import ADAPTER_DIR

    adapter = run_dir / ADAPTER_DIR
    if cfg.is_training and not adapter.is_dir():
        raise SystemExit(f"{run_dir}: QLoRA run without {ADAPTER_DIR}/")
    return adapter if adapter.is_dir() else None


def _few_shot(cfg, record: dict, base, data_dir: Path) -> tuple[list[tuple[str, str]], str | None]:
    """(few-shot pairs rebuilt from TRAIN by the logged ids, current pool fingerprint); ([], None) for
    a zero-shot or QLoRA run. SystemExit if the pool is not the one the run drew its examples from."""
    from stance.llm.data import few_shot_pairs, load_train_data
    from stance.train import _fingerprint

    if not cfg.few_shot_per_class:
        return [], None
    ids = record.get("few_shot_ids") or []
    if len(ids) != cfg.few_shot_per_class * len(cfg.labels):
        raise SystemExit(f"{record.get('run_id')}: few-shot run logs {len(ids)} example ids, expected "
                         f"{cfg.few_shot_per_class * len(cfg.labels)}")
    pool, _ = load_train_data(cfg, base, data_dir, ROOT)
    fingerprint = _fingerprint(pool)
    logged = record.get("config", {}).get("train_fingerprint")
    if fingerprint != logged:
        raise SystemExit(f"{record.get('run_id')}: few-shot pool fingerprint {fingerprint} differs from the "
                         f"logged train_fingerprint {logged}; the train files changed since the run")
    shots = pool.set_index("id").loc[ids].reset_index()
    return few_shot_pairs(shots, cfg.answers), fingerprint


def _out_name(name: str) -> str:
    if not OUT_NAME.fullmatch(name):
        raise SystemExit(f"--out-name must be letters, digits, '_' or '-', got {name!r}")
    return name


def _read_inputs(args: argparse.Namespace):
    """(inputs frame, input info, inputs path) via stance.prediction_inputs; SystemExit on a bad file."""
    from stance.prediction_inputs import InputOptions, load_prediction_inputs

    path = _abs(args.inputs)
    options = InputOptions(id_column=args.id_column, text_column=args.text_column,
                           undetected_lang=args.undetected_lang, clean_text=args.clean_text)
    try:
        frame, info = load_prediction_inputs(path, options)
    except (FileNotFoundError, ValueError) as err:
        raise SystemExit(f"inputs {path}: {err}") from err
    return frame, info, path


def run(args: argparse.Namespace) -> dict[str, Path]:
    import numpy as np

    from stance.config import load_config
    from stance.llm.data import build_prompts
    from stance.llm.model import load_model, probabilities, resolved_revision, score_labels
    from stance.llm.overrides import override_changes, overrides_from_args
    from stance.llm.prompt import prompt_sha
    from stance.llm.train import versions
    from stance.llm.verbalizer import build_verbalizer
    from stance.split_files import file_sha256
    from stance.submission import write_submission

    run_dir = _abs(args.run_dir)
    out_name = _out_name(args.out_name)
    base = load_config(_abs(args.base_config))
    try:
        overrides = overrides_from_args(args, ROOT)
    except (KeyError, ValueError) as err:
        raise SystemExit(f"overrides: {err}") from err
    saved, cfg = local_config(run_dir, overrides)
    record = json.loads((run_dir / "run.json").read_text(encoding="utf-8"))
    check_run(cfg, record)
    adapter = adapter_path(run_dir, cfg)
    pairs, pool_fingerprint = _few_shot(cfg, record, base, _abs(args.data_dir))
    inputs, input_info, inputs_path = _read_inputs(args)
    max_len = args.max_len or cfg.max_len_infer
    batch = cfg.eval_batch_size

    model, tokenizer = load_model(cfg, for_training=False, adapter_dir=adapter)
    resolved = resolved_revision(cfg.model_name, cfg.revision)
    check_resolved(run_dir.name, resolved, record)
    verbalizer = build_verbalizer(tokenizer, cfg.answers, labels=cfg.labels, eot_token=cfg.eot_token)
    prompts, cut = build_prompts(inputs, tokenizer, cfg, max_len=max_len, few_shot=pairs)
    halvings: list[int] = []  # out-of-memory batch halvings (score_labels retries the same rows)
    logp = score_labels(model, tokenizer, verbalizer, prompts, batch, max_len, on_oom=halvings.append)

    table = inputs[["id", "raw_id", "lang", "lang_source"]].reset_index(drop=True).copy()
    table["label"] = [cfg.labels[i] for i in logp.argmax(axis=1)]
    table[[f"p_{lab}" for lab in cfg.labels]] = probabilities(logp)
    table["label_mass"] = np.exp(logp).sum(axis=1)
    table["truncated"] = cut
    out_dir = _abs(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    run_id = run_dir.name
    stem = f"{run_id}_{out_name}"
    sub_stem = run_id if out_name == DEFAULT_OUT_NAME else stem
    paths = {"predictions": out_dir / f"{stem}.csv"}
    table.to_csv(paths["predictions"], index=False, encoding="utf-8")
    for lang, part in table.groupby("lang", sort=True):
        paths[f"submission_{lang}"] = out_dir / f"{sub_stem}_submission_{lang}.csv"
        write_submission(part["raw_id"].tolist(), part["label"].tolist(), paths[f"submission_{lang}"], base)
    if not input_info["lang_given"]:
        paths[f"submission_{COMBINED}"] = out_dir / f"{sub_stem}_submission_{COMBINED}.csv"
        write_submission(table["raw_id"].tolist(), table["label"].tolist(), paths[f"submission_{COMBINED}"], base)
    logged = record.get("config", {})
    meta = {"run_id": run_id, "config_id": record.get("config_id"), "seed": record.get("seed"),
            "model_name": cfg.model_name, "revision": cfg.revision, "resolved_revision": resolved,
            "prompt_sha": prompt_sha(), "out_name": out_name,
            "fingerprints": {"train": logged.get("train_fingerprint"), "dev": logged.get("dev_fingerprint"),
                             "few_shot_pool": pool_fingerprint, "inputs_file_sha256": file_sha256(inputs_path)},
            "few_shot_ids": record.get("few_shot_ids", []), "versions": versions(),
            "overrides": override_changes(saved, cfg),
            "inference": {"label_head": cfg.label_head, "embed_on_cpu": cfg.embed_on_cpu,
                          "compute_dtype": cfg.compute_dtype, "device": cfg.device},
            "input": input_info,
            "max_len": max_len, "batch_size": batch, "oom_batch_sizes": halvings, "n_rows": len(table),
            "truncated": {str(g): int(p["truncated"].sum()) for g, p in table.groupby("lang")},
            "label_counts": {str(k): int(v) for k, v in table["label"].value_counts().items()}}
    paths["meta"] = out_dir / f"{stem}_meta.json"
    paths["meta"].write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return paths


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    if not args.gate_c:
        print(f"refusing: pass {GATE_FLAG} only after the user approved Gate C "
              "(test inputs are predicted once, after a model was chosen on dev)", file=sys.stderr)
        return 2
    for key, path in run(args).items():
        print(f"{key}: {path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
