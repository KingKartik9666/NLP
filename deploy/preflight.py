"""CPU preflight for the hosted app: run it in the PROJECT venv before uploading or deploying anything.

    set HF_HUB_OFFLINE=1
    k:\\NLP\\.venv\\Scripts\\python.exe -X utf8 deploy/preflight.py

No GPU, no network, nothing written. It checks, on the local copy of the deployed run, everything the
cloud checks before serving:
  1. deploy/config.yaml loads and validates (stance.serve_config); a WARNING is printed while no shared
     access key is configured (stance.serve.open_endpoint_warning);
  2. runs/<run_id> passes engine.check_serving_run: every file to upload is present, the adapter's
     sha256 equals the configured one, the run is not a smoke run, its prompt_sha and model revision match
     the current code (scripts/predict_llm.py checks);
  3. our dev files are the ones the run was scored on and its saved dev predictions reproduce the logged
     Macro-F1 (scripts/rescore_llm_dev.py checks, as rescore_dev does in the cloud);
then prints a throughput / cost ESTIMATE (stance.serve.eval_tokens_per_s: a lower bound from run.json
wall_time_s - train_time_s and the prompt tokens of the slices the run scored, counted with the run's
own saved tokenizer), the worst-case daily spend the [limits] caps (file jobs) and the [demo] caps
(single-sentence checks, POST /demo; a separate counter) allow, and the `modal volume put` commands for
the run files.
"""

from __future__ import annotations

import argparse
import sys
from dataclasses import replace
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
for path in (ROOT / "src", HERE):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

import engine  # noqa: E402

from stance.serve import open_endpoint_warning, refuse_mode_warning  # noqa: E402
from stance.serve_config import load_deploy_settings  # noqa: E402


def prompt_tokens(run, frames: dict) -> dict[str, list[int]]:
    """Prompt token counts per slice with the run's saved tokenizer and its max_len_infer (CPU)."""
    from transformers import AutoTokenizer

    from stance.llm.data import build_prompts

    tokenizer = AutoTokenizer.from_pretrained(str(run.run_dir / "tokenizer"))
    out = {}
    for name, df in frames.items():
        prompts, _ = build_prompts(df, tokenizer, run.cfg, max_len=run.cfg.max_len_infer)
        out[name] = [len(tokenizer(p, add_special_tokens=False)["input_ids"]) for p in prompts]
    return out


def cost_lines(settings, rate: float, mean_dev: float, max_len: int) -> list[str]:
    """Per-job estimates (warm / cold, dev-like / every comment cut at max_len) and the daily worst cases
    (file jobs under [limits], single-sentence checks under [demo]; both share the one GPU container)."""
    from stance.serve import (
        SECONDS_PER_DAY, estimate_job_cost, usd_per_gpu_container_s, worst_case_daily_cost,
        worst_case_demo_daily_cost,
    )

    per_s = usd_per_gpu_container_s(settings)
    rows = settings.cost.expected_job_rows
    lines = [f"   a running GPU container costs ${per_s:.6f}/s (${per_s * 3600:.2f}/hour)"]
    for label, mean in (("dev-like comments", mean_dev), ("every comment cut at max_len_infer", float(max_len))):
        for cold in (False, True):
            est = estimate_job_cost(rows, mean, rate, settings, cold_start=cold)
            lines.append(
                f"   {rows:,} rows, {label} ({mean:,.1f} tokens/row), {'cold' if cold else 'warm'} start: "
                f"scoring <= {est['scoring_s']:,.0f} s, billed ~{est['billed_s']:,.0f} s "
                f"(incl. {est['load_s']:,.0f} s assumed load + {est['idle_s']:,.0f} s idle window), "
                f"~${est['usd']:.3f} (GPU part ${est['gpu_only_usd']:.3f}); "
                f"${settings.cost.monthly_credit_usd:.0f} credit ~ {est['jobs_per_monthly_credit']:,.0f} such jobs")
    worst = worst_case_daily_cost(max_len, rate, settings)
    lim = settings.limits
    lines.append(
        f"   worst case per day under the caps ({lim.max_jobs_per_day} jobs/day, each {lim.max_rows:,} rows x "
        f"{max_len:,} tokens + a {settings.cost.assumed_cold_start_s:.0f} s cold start): GPU busy <= "
        f"{worst['busy_s'] / 3600:.1f} h, <= ${worst['usd']:.2f}/day; the "
        f"${settings.cost.monthly_credit_usd:.0f} credit would last {worst['days_to_spend_credit']:.1f} such days")
    demo = worst_case_demo_daily_cost(max_len, rate, settings)
    d, m = settings.demo, settings.modal
    lines.append(
        f"   worst case per day from sentence checks alone ({d.max_per_day} checks/day, {d.max_per_hour}/hour; each "
        f"spaced to pay a {settings.cost.assumed_cold_start_s:.0f} s cold start + {max_len:,} tokens + the "
        f"{m.scaledown_window_s} s idle window = {demo['check_s']:,.0f} s): GPU busy <= {demo['busy_s'] / 3600:.1f} h, "
        f"<= ${demo['usd']:.2f}/day; the ${settings.cost.monthly_credit_usd:.0f} credit would last "
        f"{demo['days_to_spend_credit']:.1f} such days")
    both_s = min(worst["busy_s"] + demo["busy_s"], SECONDS_PER_DAY * m.max_gpu_containers)
    lines.append(
        f"   files + checks together: GPU busy <= {both_s / 3600:.1f} h/day, <= ${both_s * per_s:.2f}/day "
        f"(one GPU container caps it at {m.max_gpu_containers * 24} h/day)")
    return lines


def main(argv: list[str] | None = None) -> int:
    from stance.config import load_config
    from stance.llm.data import SELECTION_SLICE, load_dev_data
    from stance.serve import eval_tokens_per_s

    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--config", default=str(HERE / "config.yaml"))
    p.add_argument("--data-dir", default=str(ROOT / "data" / "processed"))
    args = p.parse_args(argv)

    settings = load_deploy_settings(Path(args.config))
    print(f"1. {args.config}: OK (run {settings.run.run_id}, GPU {settings.modal.gpu}, "
          f"max_rows {settings.limits.max_rows}, origins {list(settings.web.allowed_origins)}, "
          f"repeated ids: {settings.input.on_duplicate_ids}; files {settings.limits.max_jobs_per_hour}/h "
          f"{settings.limits.max_jobs_per_day}/24 h; sentence checks {settings.demo.max_per_hour}/h "
          f"{settings.demo.max_per_day}/24 h, max {settings.demo.max_chars:,} characters, kept "
          f"{settings.demo.retention_hours:g} h)")
    for warning in (open_endpoint_warning(settings), refuse_mode_warning(settings)):
        if warning:
            print(f"   {warning}")
    run_dir = ROOT / "runs" / settings.run.run_id
    run = engine.check_serving_run(run_dir, settings)
    print(f"2. {run_dir.name}: serving checks passed (files, adapter sha256, prompt_sha, revision "
          f"{run.cfg.revision[:12]}, compute_dtype {run.cfg.compute_dtype}, eval_batch_size {run.cfg.eval_batch_size}, "
          f"max_len_infer {run.cfg.max_len_infer})")

    base = load_config(ROOT / "configs" / "default.yaml")
    extra = sorted((run.record.get("dev_slices") or {}))
    frames, _ = load_dev_data(replace(run.cfg, eval_dhoroni=bool(extra)), base, Path(args.data_dir), ROOT)
    logged = engine._no_exit(engine.rescore_llm_dev.logged_slice, run.record, SELECTION_SLICE, SELECTION_SLICE)
    engine._no_exit(engine.rescore_llm_dev.check_fingerprint, run_dir.name, SELECTION_SLICE,
                    frames[SELECTION_SLICE], logged)
    engine._no_exit(engine.rescore_llm_dev.saved_predictions, run_dir, SELECTION_SLICE, SELECTION_SLICE,
                    list(run.cfg.labels), logged, frames[SELECTION_SLICE])
    print(f"3. dev: fingerprint matches; dev_predictions.csv reproduces the logged Macro-F1 {logged['macro_f1']:.4f}")

    tokens = prompt_tokens(run, frames)
    dev_tok, extra_tok = sum(tokens[SELECTION_SLICE]), sum(sum(tokens[n]) for n in extra)
    rate = eval_tokens_per_s(run.record, dev_tok, extra_tok)
    mean_dev = dev_tok / len(tokens[SELECTION_SLICE])
    print(f"4. throughput (LOWER BOUND): ({run.record['evals']} evals x {dev_tok:,} dev prompt tokens + "
          f"{extra_tok:,} tokens of {extra}) / (wall_time_s {run.record['wall_time_s']} - train_time_s "
          f"{run.record['train_time_s']}) = {rate:,.1f} prompt tokens/s on the run's T4")
    for line in cost_lines(settings, rate, mean_dev, run.cfg.max_len_infer):
        print(line)
    print("5. upload the run files (needs your explicit yes; from k:\\NLP in the Modal venv, PowerShell):")
    for rel in settings.run.files:
        print(f"   modal volume put {settings.modal.run_volume} runs/{run_dir.name}/{rel} /{run_dir.name}/{rel}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
