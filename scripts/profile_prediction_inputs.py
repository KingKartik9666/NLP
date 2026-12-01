"""Profile prediction INPUTS for a saved LLM run: rows, script mix, prompt tokens, cuts, runtime estimate.

    CUDA_VISIBLE_DEVICES= HF_HUB_OFFLINE=1 k:/NLP/.venv/Scripts/python.exe -X utf8 scripts/profile_prediction_inputs.py \
        --run-dir runs/<run_id> --inputs data/processed/test_inputs.csv \
        --speed runs/<run_id>/rescore_local/rescore.json [--out FILE.json]

CPU only; loads no model weights and predicts nothing. Inputs are read through
stance.prediction_inputs exactly as scripts/predict_llm.py reads them (the processed test table is
used as is; an id,text file is cleaned and its language detected from the script). Every prompt is
rendered with the run's own tokenizer (runs/<run_id>/tokenizer) and stance.llm.data.build_prompts
at the run's max_len_infer (--max-len overrides), i.e. the same prompts scoring would see; prompt
tokens are counted like stance.llm.model.score_labels counts them (no extra special tokens).

Reported per language and overall: rows, detected script mix (stance.normalize.detect_script),
prompt tokens (total, mean, p50, p95, max), rows cut at max_len and the tokens the cut drops.
Runtime estimate from a logged rescore record (rescore.json of scripts/rescore_llm_dev.py with the
same overrides): model_load_s + prompt tokens / tokens_per_s, plus a rows x seconds_per_row cross-check.
No text, label or prediction is printed or written; only these aggregates (stdout JSON, --out).
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from collections import Counter
from collections.abc import Mapping, Sequence
from pathlib import Path

import numpy as np

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_VERBOSITY", "error")

ROOT = Path(__file__).resolve().parents[1]
TOKENIZER_DIR = "tokenizer"
SPEED_SLICE = "dev"  # the rescore.json slice whose measured speed is used


def _abs(path: str | Path) -> Path:
    path = Path(path)
    return path if path.is_absolute() else ROOT / path


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--run-dir", required=True, help="runs/<run_id> (llm_config.yaml, tokenizer/)")
    p.add_argument("--inputs", required=True, help="the processed test table or any id,text CSV")
    p.add_argument("--speed", help="rescore.json with the measured local scoring speed (optional)")
    p.add_argument("--max-len", type=int, help="default: the run's max_len_infer")
    p.add_argument("--out", help="also write the JSON report here")
    return p.parse_args(argv)


def script_mix(scripts: Sequence[str]) -> dict[str, dict[str, float]]:
    """{script: {'n': count, 'share': count / total}} sorted by script name; {} for no rows."""
    counts = Counter(scripts)
    total = sum(counts.values())
    return {s: {"n": n, "share": round(n / total, 4)} for s, n in sorted(counts.items())}


def token_summary(prompt_tokens: Sequence[int], full_tokens: Sequence[int], cut: Sequence[bool]) -> dict:
    """Prompt-token aggregates; `full_tokens` = the uncut prompt length, so dropped = full - fitted."""
    if not (len(prompt_tokens) == len(full_tokens) == len(cut)):
        raise ValueError("prompt_tokens, full_tokens and cut differ in length")
    if not prompt_tokens:
        return {"n_rows": 0, "total": 0, "n_cut": 0, "tokens_dropped": 0}
    fitted = np.asarray(prompt_tokens, dtype=np.int64)
    full = np.asarray(full_tokens, dtype=np.int64)
    flags = np.asarray(cut, dtype=bool)
    return {"n_rows": int(fitted.size), "total": int(fitted.sum()), "mean": round(float(fitted.mean()), 1),
            "p50": float(np.percentile(fitted, 50)), "p95": float(np.percentile(fitted, 95)),
            "max": int(fitted.max()), "max_uncut": int(full.max()), "n_cut": int(flags.sum()),
            "tokens_dropped": int((full - fitted)[flags].sum())}


def runtime_estimate(total_tokens: int, n_rows: int, speed: Mapping) -> dict:
    """Seconds to score `total_tokens` prompt tokens at a logged speed.

    `speed` is a rescore.json record: model_load_s and slices.dev.{tokens_per_s, seconds_per_row}.
    tokens-based = model_load_s + total_tokens / tokens_per_s (the primary estimate, since time grows
    with prompt length); rows-based = model_load_s + n_rows * seconds_per_row (cross-check only).
    """
    measured = speed["slices"][SPEED_SLICE]
    tok_s, row_s, load_s = float(measured["tokens_per_s"]), float(measured["seconds_per_row"]), float(speed["model_load_s"])
    if tok_s <= 0 or row_s <= 0:
        raise ValueError("tokens_per_s and seconds_per_row must be > 0")
    return {"source_run_id": speed.get("run_id"), "measured_tokens_per_s": tok_s,
            "measured_seconds_per_row": row_s, "model_load_s": load_s,
            "measured_prompt_tokens": measured.get("prompt_tokens"), "measured_rows": measured.get("n_rows"),
            "tokens_based_s": round(load_s + total_tokens / tok_s, 1),
            "rows_based_s": round(load_s + n_rows * row_s, 1)}


def _prompt_lengths(texts: Sequence[str], tokenizer, cfg, max_len: int) -> tuple[list[int], list[int], list[bool]]:
    """(fitted prompt tokens, uncut prompt tokens, cut flags) with the scoring prompt builder."""
    import pandas as pd

    from stance.llm.data import build_prompts
    from stance.llm.prompt import n_tokens

    frame = pd.DataFrame({"text": list(texts)})
    prompts, cut = build_prompts(frame, tokenizer, cfg, max_len=max_len)
    fitted = [n_tokens(tokenizer, p) for p in prompts]
    longest = max(fitted, default=0)
    if longest > max_len:
        raise RuntimeError(f"a fitted prompt has {longest} tokens > max_len={max_len}")
    full_prompts, _ = build_prompts(frame, tokenizer, cfg, max_len=sys.maxsize)
    full = [n_tokens(tokenizer, p) for p in full_prompts]
    return fitted, full, list(cut)


def profile(args: argparse.Namespace) -> dict:
    from stance.llm.config import load_saved_config
    from stance.llm.model import load_tokenizer
    from stance.llm.train import CONFIG_FILE
    from stance.normalize import detect_script
    from stance.prediction_inputs import load_prediction_inputs
    from stance.split_files import file_sha256

    run_dir, inputs_path = _abs(args.run_dir), _abs(args.inputs)
    cfg = load_saved_config(run_dir / CONFIG_FILE)
    max_len = args.max_len or cfg.max_len_infer
    tokenizer = load_tokenizer(str(run_dir / TOKENIZER_DIR))
    frame, info = load_prediction_inputs(inputs_path)
    fitted, full, cut = _prompt_lengths(frame["text"].tolist(), tokenizer, cfg, max_len)
    frame = frame.assign(script=[detect_script(t) for t in frame["text"]], fitted=fitted, full=full, cut=cut)

    def block(part) -> dict:
        return {"scripts": script_mix(part["script"].tolist()),
                "prompt_tokens": token_summary(part["fitted"].tolist(), part["full"].tolist(), part["cut"].tolist())}

    report = {"run_id": run_dir.name, "inputs": str(args.inputs), "inputs_file_sha256": file_sha256(inputs_path),
              "max_len": max_len, "tokenizer": f"{args.run_dir}/{TOKENIZER_DIR}",
              "input_info": {k: info[k] for k in ("n_rows", "lang_given", "raw_id_given", "text_cleaned",
                                                   "n_empty_text", "lang_counts", "lang_source_counts")},
              "all": block(frame),
              "per_language": {str(lang): block(part) for lang, part in frame.groupby("lang", sort=True)}}
    if args.speed:
        speed = json.loads(_abs(args.speed).read_text(encoding="utf-8"))
        report["runtime_estimate"] = {"speed_file": str(args.speed),
                                      **runtime_estimate(report["all"]["prompt_tokens"]["total"], len(frame), speed)}
    return report


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    report = profile(args)
    text = json.dumps(report, indent=2, ensure_ascii=False)
    print(text)
    if args.out:
        out = _abs(args.out)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(text + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
