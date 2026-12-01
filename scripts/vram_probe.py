"""Measure memory and speed of a QLoRA config with N real optimizer steps; logs NOTHING.

    set HF_HOME=K:\\hf_cache
    python -X utf8 scripts/vram_probe.py --config configs/llm/qwen3_4b_qlora_en_hi_bn.yaml --steps 10

Phases (each reports its own peak; peaks include the resident weights):
  load     model + fresh LoRA adapters
  train    --steps optimizer steps (batch_size x grad_accum micro-batches each) on random train rows
           -> seconds/step, tokens/s
  worst    one optimizer step on the LONGEST training rows (memory worst case at max_len_train)
  infer    one scoring batch (eval_batch_size) of a prompt filled to max_len_infer, built by repeating
           the longest TRAIN comment (no test text is read)
  dev      scoring of a sample of selection-dev rows -> seconds/row for the eval-time estimate
Prints one JSON summary with an estimate of seconds per epoch and per run. Writes no runs.jsonl
record, no adapter and no run directory. The runs use the training code path (stance.llm.train).
A phase that runs out of GPU memory is reported as {"oom": true, "error", peaks} and the other
phases still run; the JSON is printed even when a phase fails (exit code 1 if any phase OOMed).
The infer and dev phases score at exactly eval_batch_size (no out-of-memory batch halving), so
an "infer" OOM means eval_batch_size x max_len_infer does not fit.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from dataclasses import replace
from pathlib import Path

import numpy as np
import torch

from stance.config import load_config
from stance.llm.config import load_llm_config, with_overrides
from stance.llm.data import SELECTION_SLICE, build_prompts, encode_sft, load_dev_data, load_train_data, oversample
from stance.llm.model import free_cuda_cache, load_model, score_labels
from stance.llm.prompt import fit_prompt
from stance.llm.train import (
    make_optimizer, make_scaler, micro_step, optimizer_step, pad_id_of, peak_gpu_mib, reset_peak, train_loader,
)
from stance.llm.verbalizer import build_verbalizer
from stance.predict import resolve_device
from stance.train import seed_everything

ROOT = Path(__file__).resolve().parents[1]


def _abs(path: str | Path) -> Path:
    path = Path(path)
    return path if path.is_absolute() else ROOT / path


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--config", required=True, help="configs/llm/<name>.yaml (kind llm-qlora)")
    p.add_argument("--steps", type=int, required=True, help="optimizer steps to time (each = grad_accum micro-batches)")
    p.add_argument("--base-config", default="configs/default.yaml")
    p.add_argument("--data-dir", default="data/processed")
    p.add_argument("--device", help="override the config's device")
    p.add_argument("--seed", type=int, help="default: the config's first seed")
    return p.parse_args(argv)


def _sync(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def _phase(device: torch.device) -> dict:
    alloc, reserved = peak_gpu_mib(device)
    return {"peak_gpu_mib": None if alloc is None else round(alloc, 1),
            "peak_gpu_reserved_mib": None if reserved is None else round(reserved, 1)}


def _run_steps(model, loader, cfg, device, n_steps: int) -> tuple[float, int, int]:
    """(seconds, optimizer steps done, non-pad tokens) for up to n_steps optimizer steps."""
    from transformers import get_linear_schedule_with_warmup

    optimizer = make_optimizer(model, cfg)
    scheduler = get_linear_schedule_with_warmup(optimizer, 0, max(n_steps, 1))
    scaler = make_scaler(device, cfg)
    model.train()
    steps, tokens, n_batches = 0, 0, len(loader)
    _sync(device)
    t0 = time.perf_counter()
    for i, batch in enumerate(loader):
        group = min(cfg.grad_accum, n_batches - (i // cfg.grad_accum) * cfg.grad_accum)
        tokens += micro_step(model, batch, None, scaler, group, device, cfg)[1]
        if (i + 1) % cfg.grad_accum == 0 or i + 1 == n_batches:
            optimizer_step(model, optimizer, scheduler, scaler, cfg)
            steps += 1
            if steps >= n_steps:
                break
    _sync(device)
    return time.perf_counter() - t0, steps, tokens


def _train_phase(model, tokenizer, verbalizer, cfg, train, device, n_steps: int, seed: int, pad: int) -> dict:
    rng = np.random.default_rng(seed)
    need = n_steps * cfg.batch_size * cfg.grad_accum
    sample = train.iloc[rng.choice(len(train), size=need, replace=need > len(train))]
    loader = train_loader(encode_sft(sample, tokenizer, verbalizer, cfg), cfg, pad, seed)
    seconds, steps, tokens = _run_steps(model, loader, cfg, device, n_steps)
    return {"steps": steps, "seconds": round(seconds, 2), "seconds_per_step": round(seconds / steps, 3),
            "tokens_per_s": round(tokens / seconds, 1), **_phase(device)}


def _worst_phase(model, tokenizer, verbalizer, cfg, train, device, seed: int, pad: int) -> dict:
    examples = encode_sft(train, tokenizer, verbalizer, cfg)
    longest = sorted(examples, key=lambda ex: len(ex["input_ids"]), reverse=True)[:cfg.batch_size]
    worst_cfg = replace(cfg, grad_accum=1)
    _run_steps(model, train_loader(longest, worst_cfg, pad, seed), worst_cfg, device, 1)
    return {"tokens_per_row": len(longest[0]["input_ids"]), "rows": len(longest), **_phase(device)}


def _infer_phase(model, tokenizer, verbalizer, cfg, train, device) -> dict:
    """One batch of eval_batch_size prompts filled to max_len_infer, at EXACTLY that batch size."""
    long_text = max(train["text"].astype(str), key=len)
    filler = " ".join([long_text] * math.ceil(cfg.max_len_infer / max(len(long_text.split()), 1)))
    prompt, _ = fit_prompt(tokenizer, filler, cfg.claim, cfg.max_len_infer, answers=cfg.answers)
    score_labels(model, tokenizer, verbalizer, [prompt] * cfg.eval_batch_size, cfg.eval_batch_size,
                 cfg.max_len_infer, min_batch=cfg.eval_batch_size)
    return {"prompt_tokens": len(tokenizer(prompt, add_special_tokens=False)["input_ids"]),
            "batch": cfg.eval_batch_size, **_phase(device)}


def _dev_phase(model, tokenizer, verbalizer, cfg, dev, device, n_steps: int, seed: int) -> dict:
    dev_sample = dev.sample(n=min(len(dev), n_steps * cfg.eval_batch_size), random_state=seed)
    prompts, _ = build_prompts(dev_sample, tokenizer, cfg, max_len=cfg.max_len_infer)
    _sync(device)
    t0 = time.perf_counter()
    score_labels(model, tokenizer, verbalizer, prompts, cfg.eval_batch_size, cfg.max_len_infer,
                 min_batch=cfg.eval_batch_size)
    _sync(device)
    return {"rows": len(prompts), "seconds_per_row": round((time.perf_counter() - t0) / len(prompts), 4),
            **_phase(device)}


def _estimate(cfg, train, dev, seed: int, train_out: dict, dev_out: dict) -> dict:
    rows = len(oversample(train, seed)) if cfg.oversample else len(train)
    steps_per_epoch = math.ceil(math.ceil(rows / cfg.batch_size) / cfg.grad_accum)
    epoch_s = steps_per_epoch * train_out["seconds"] / train_out["steps"]
    eval_s = dev_out["seconds_per_row"] * len(dev)
    evals_per_epoch = steps_per_epoch / cfg.eval_every
    return {
        "train_rows": rows, "steps_per_epoch": steps_per_epoch, "seconds_per_epoch_train": round(epoch_s),
        "seconds_per_dev_eval": round(eval_s), "evals_per_epoch": round(evals_per_epoch, 2),
        "seconds_per_run_max": round(cfg.epochs * (epoch_s + evals_per_epoch * eval_s)),
        "note": "train timing uses random rows; early stopping can end a run sooner",
    }


def _oom_message(err: BaseException) -> str:
    return (str(err).strip().splitlines() or ["CUDA out of memory"])[0][:300]


def probe(cfg, train, dev, n_steps: int, seed: int, out: dict | None = None) -> dict:
    """Run the phases, filling `out` as they finish (so a caller can print it even after an error).

    A phase that raises torch.cuda.OutOfMemoryError is recorded as {'oom': True, 'error', peaks}
    and the remaining phases still run (after a failed load nothing else can). No estimate is
    made unless both 'train' and 'dev' finished.
    """
    out = {} if out is None else out
    device = resolve_device(cfg.device)
    out.update({"config": cfg.name, "model": cfg.model_name, "device": str(device), "seed": seed,
                "steps_requested": n_steps})
    if device.type == "cuda":
        props = torch.cuda.get_device_properties(device)
        out["gpu"] = {"name": props.name, "total_mib": round(props.total_memory / 2**20, 1)}
    seed_everything(seed)
    reset_peak(device)
    t0 = time.perf_counter()
    error = None
    try:
        model, tokenizer = load_model(cfg, for_training=True)
    except torch.cuda.OutOfMemoryError as err:
        error = _oom_message(err)
    if error is not None:
        out["load"] = {"oom": True, "error": error, **_phase(device)}
        return out
    out["load"] = {"seconds": round(time.perf_counter() - t0, 1), **_phase(device),
                   "trainable_params": sum(p.numel() for p in model.parameters() if p.requires_grad)}
    verbalizer = build_verbalizer(tokenizer, cfg.answers, labels=cfg.labels, eot_token=cfg.eot_token)
    pad = pad_id_of(tokenizer)

    phases = {
        "train": lambda: _train_phase(model, tokenizer, verbalizer, cfg, train, device, n_steps, seed, pad),
        "worst": lambda: _worst_phase(model, tokenizer, verbalizer, cfg, train, device, seed, pad),
        "infer": lambda: _infer_phase(model, tokenizer, verbalizer, cfg, train, device),
        "dev": lambda: _dev_phase(model, tokenizer, verbalizer, cfg, dev, device, n_steps, seed),
    }
    for name, run_phase in phases.items():
        reset_peak(device)
        error = None
        try:
            out[name] = run_phase()
        except torch.cuda.OutOfMemoryError as err:
            error = _oom_message(err)
        if error is not None:  # outside the except block, so the failed phase's tensors are released
            out[name] = {"oom": True, "error": error, **_phase(device)}
            model.zero_grad(set_to_none=True)
            free_cuda_cache(device)
    if not out["train"].get("oom") and not out["dev"].get("oom"):
        out["estimate"] = _estimate(cfg, train, dev, seed, out["train"], out["dev"])
    return out


def main(argv: list[str] | None = None) -> int:
    """Print the probe's JSON (also a partial one if a phase or the probe fails); 1 if any phase ran out of memory."""
    args = parse_args(argv)
    base = load_config(_abs(args.base_config))
    cfg = load_llm_config(_abs(args.config))
    if not cfg.is_training:
        raise SystemExit(f"{args.config}: kind {cfg.kind}; the probe needs a llm-qlora config")
    cfg = replace(with_overrides(cfg, ROOT, device=args.device), eval_dhoroni=False)
    data_dir = _abs(args.data_dir)
    train, _ = load_train_data(cfg, base, data_dir, ROOT)
    dev_frames, _ = load_dev_data(cfg, base, data_dir, ROOT)
    seed = cfg.seeds[0] if args.seed is None else args.seed
    out: dict = {}
    try:
        probe(cfg, train, dev_frames[SELECTION_SLICE], args.steps, seed, out)
    finally:
        print(json.dumps(out, indent=2))
    return 1 if any(isinstance(v, dict) and v.get("oom") for v in out.values()) else 0


if __name__ == "__main__":
    sys.exit(main())
