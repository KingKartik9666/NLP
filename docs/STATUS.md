# Status: 1 Dec 2026, about 02:00 IST

For a reader joining now. Rules: [`CLAUDE.md`](../CLAUDE.md). Full log: [`ml_pipeline/PIPELINE.md`](../ml_pipeline/PIPELINE.md). Plan and open questions: [`docs/TRD.md`](TRD.md) (sections 8 to 14). Every number here comes from `ml_pipeline/runs.jsonl` (line numbers given) or a log file.

**Deadline: 3 Dec 2026, 10:00 IST** (window 10:00 to 14:00). Deliverables:
- A hosted app. The teacher uploads a hidden hi 500 + bn 500 `id,text` CSV and computes F1 on our `id,label` output.
- An IEEE conference paper of about 6 pages.

## Deployed model

`qwen3_8b_qlora_en_hi_bn_s42_20261129-234205_53e061`, served with raw argmax over the 3 label tokens. Training setup (runs.jsonl line 39):
- Qwen/Qwen3-8B at revision `b968826d9c46...`, NF4 QLoRA, LoRA r16 / alpha 32 on all linear projections, 43.6M trainable parameters.
- 1 epoch (419 steps) on 6,699 rows: English 2,233 + IndicTrans2 hi 2,233 + bn 2,233. Labels: FAVOUR 2,724 / AGAINST 1,113 / NONE 2,862.
- Colab T4, fp16, peak 7,143 MiB.

Dev results on 555 rows (185 English held-out items + their IndicTrans2 hi and bn copies):

| Macro-F1 | Weighted-F1 | Balanced acc. | Accuracy | en / hi / bn Macro-F1 |
|---|---|---|---|---|
| **0.7591** | 0.7766 | 0.7622 | 0.7712 | 0.8259 / 0.7676 / 0.6799 |

| Gold \ predicted | FAVOUR | AGAINST | NONE | Precision / Recall / F1 |
|---|---|---|---|---|
| FAVOUR (300) | 223 | 3 | 74 | 0.918 / 0.743 / 0.821 |
| AGAINST (75) | 4 | 52 | 19 | 0.788 / 0.693 / 0.738 |
| NONE (180) | 16 | 11 | 153 | 0.622 / 0.850 / 0.718 |

Reference rows (dev Macro-F1 on the same 555 rows):
- Majority class: 0.1633 (line 8).
- MuRIL en+hi+bn: mean 0.6504, sd 0.0134, 3 seeds (lines 15 to 17).
- Qwen3-4B zero-shot: 0.6051 (line 33).
- Qwen3-4B QLoRA L1: mean 0.7217, sd 0.0101, 3 seeds (lines 37, 41, 43).

The 8B minus the 4B seed mean is +0.0374, 95% CI [-0.0013, +0.0784] (`ml_pipeline/grading_2026-11-30.md`). The Dhoroni Bengali-news proxy (reporting only) gives 0.3124.

**Local re-score: reproduced** (line 78, 1 Dec 01:59 IST). Setup: RTX 4050, NF4 + `embed_on_cpu` + `label_rows` head. Result: 555 of 555 labels agree, Macro-F1 0.7591 (delta 0.0000), 151.2 s, peak 3,743 MiB. The Modal re-score is still to do.

Caveats:
- Dev hi/bn are machine translations of English news sentences and tweets, not native comments.
- Checkpoints were selected on this same dev, so these numbers are optimistic and do not forecast the teacher's score.

## Running now (GPU, one process at a time)

Queue log: [`logs/queue_2026-12-01.log`](../logs/queue_2026-12-01.log). ETAs are estimates scaled from the logged L1 timings (TRD section 8).

| Step | State | Est. end (IST) |
|---|---|---|
| B1: 4B class-weighted CE, s42 (`configs/llm/qwen3_4b_qlora_en_hi_bn_cw.yaml`) | running since 01:59:57 | 03:05-03:10 |
| B2: 4B oversample to parity, s42 | queued | 04:30-04:40 |
| L3: 4B + 600 synthetic hi/bn, s42 | queued | 05:40-05:55 |
| Gemma-3-4B probe, zero-shot, QLoRA s42 (timings unmeasured) | queued | 07:10-08:05 |
| LoRA+ s42 retry (the first attempt died with an NVIDIA driver error at 01:55) | queued (queue 2) | 08:15-09:15 |

## Pending

- **Grading of the queued runs**: accept against L1 if dev Macro-F1 > 0.7357. A run replaces the 8B only if it reaches >= 0.7451 on all rows AND >= 0.7106 on hi+bn.
- **Gate C** (one test prediction + a holdout re-score): ask the user after the queue finishes. NOT approved.
- **Deploy** (`deploy/`, owned by the deploy workflow), in order: preflight; user-approved uploads to Modal; `modal deploy`; `deploy/rescore_remote.py` must exit 0 before the URL is shared; Render static site; set `allowed_origins`; end-to-end check on our dev CSV.
- **Paper** (`docs/paper/`, owned by the paper workflow): `paper.tex` and `refs.bib` are in progress; then the IEEE layout and an Overleaf compile.
- **Approvals**: delete the partial dir `runs/qwen3_4b_qlora_en_hi_bn_loraplus_s42_20261201-012029_904eb0`; confirm the `configs/rescore.yaml` criteria; decide on an app access key.

## Key files

| What | Where |
|---|---|
| Run records (source of every number) | [`ml_pipeline/runs.jsonl`](../ml_pipeline/runs.jsonl) |
| Results, paired comparisons, grading | [`ml_pipeline/results.md`](../ml_pipeline/results.md), [`comparisons.md`](../ml_pipeline/comparisons.md), [`grading_2026-11-30.md`](../ml_pipeline/grading_2026-11-30.md) |
| Error analysis (step 13) | [`ml_pipeline/error_analysis.md`](../ml_pipeline/error_analysis.md) |
| Deployed run and local re-score | `runs/qwen3_8b_qlora_en_hi_bn_s42_20261129-234205_53e061/` (`rescore_local/`) |
| Hosted app | [`deploy/config.yaml`](../deploy/config.yaml), [`modal_app.py`](../deploy/modal_app.py), [`render.yaml`](../deploy/render.yaml), [`preflight.py`](../deploy/preflight.py), [`rescore_remote.py`](../deploy/rescore_remote.py) |
| Configs | [`configs/llm/`](../configs/llm/), [`configs/rescore.yaml`](../configs/rescore.yaml), [`configs/local_rtx4050.yaml`](../configs/local_rtx4050.yaml) |
| Paper tables and figures | [`docs/paper/tables/`](paper/tables/), [`docs/paper/figures/`](paper/figures/) |
| Verified sources and hosting facts | [`docs/research/2026-11-29-llm-sources.md`](research/2026-11-29-llm-sources.md) |
| Frozen code interfaces | [`docs/superpowers/specs/2026-11-29-llm-interfaces.md`](superpowers/specs/2026-11-29-llm-interfaces.md) |
