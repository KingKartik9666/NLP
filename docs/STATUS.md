# Status: 2 Dec 2026, about 02:30 IST

For a reader joining now. Rules: [`CLAUDE.md`](../CLAUDE.md). Full log: [`ml_pipeline/PIPELINE.md`](../ml_pipeline/PIPELINE.md). Plan and open questions: [`docs/TRD.md`](TRD.md) (sections 8 to 14). Every number here comes from `ml_pipeline/runs.jsonl` (line numbers given), a named result file, or a recomputation from saved predictions.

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

**Local re-score: reproduced** (line 78, 1 Dec 01:59 IST). Setup: RTX 4050, NF4 + `embed_on_cpu` + `label_rows` head. Result: 555 of 555 labels agree, Macro-F1 0.7591 (delta 0.0000), 151.2 s, peak 3,743 MiB.

**Modal re-score: reproduced** (1 Dec, about 11:56 IST; `runs/qwen3_8b_qlora_en_hi_bn_s42_20261129-234205_53e061/rescore_modal/rescore.json` and `dev_predictions.csv`; not a runs.jsonl line). Setup: Modal T4, NF4 4-bit (fp16 compute), full output head, batch 4, the dev rows sent through the app's upload path (parse, `clean_text`, language detection, scoring). Result: 555 of 555 labels agree, Macro-F1 0.7591 (delta 0.0000), weighted F1 0.7766, en / hi / bn 0.8259 / 0.7676 / 0.6799; 97.3 s of scoring after a 24.1 s model load.

Caveats:
- Dev hi/bn are machine translations of English news sentences and tweets, not native comments.
- Checkpoints were selected on this same dev, so these numbers are optimistic and do not forecast the teacher's score.

## Held-out evaluation: done (2 Dec, about 02:06 to 02:09 IST)

The holdout's second touch (the user's yes of 1 Dec, about 12:21 IST; MuRIL s43 had touch 1 on 19 Nov). 552 rows = the 184 English GWSD/SemEval holdout items (frozen at step 6, never used for selection or tuning) + their IndicTrans2 hi/bn copies; gold per language FAVOUR 99 / AGAINST 25 / NONE 60. Deployed 8B, raw argmax, local RTX 4050 (`configs/local_rtx4050.yaml`), 0 truncated, 148.1 s. Nothing was tuned on it, and the deployed model stays the same.

| Model (552 holdout rows) | Macro-F1 [95% CI] | Weighted-F1 | en / hi / bn Macro-F1 | hi+bn Macro-F1 | hi+bn Weighted-F1 |
|---|---|---|---|---|---|
| Qwen3-8B, deployed (line 103) | **0.7741** [0.7154, 0.8247] | 0.7733 | 0.8092 / 0.7754 / 0.7374 | 0.7566 [0.6948, 0.8110] | 0.7584 |
| MuRIL en+hi+bn s43 (touch 1) | 0.7116 | 0.7357 | 0.7281 / 0.7306 / 0.6782 | 0.7035 | 0.7288 * |
| Majority class (always NONE) * | 0.1639 | 0.1604 | 0.1639 each | 0.1639 | 0.1604 |

\* Recomputed from the saved prediction CSVs; everything else is in runs.jsonl line 103.

- Paired bootstrap 8B minus MuRIL (10,000 resamples of 184 base ids): all rows +0.0625 [-0.0066, +0.1341], P(diff <= 0) 0.038; hi+bn +0.0532 [-0.0188, +0.1282]; en +0.0811 [-0.0012, +0.1676]; hi +0.0449 [-0.0478, +0.1389]; bn +0.0592 [-0.0138, +0.1356]. Every interval includes 0.
- 8B per class P / R / F1: FAVOUR 0.897 / 0.707 / 0.791, AGAINST 0.808 / 0.787 / 0.797, NONE 0.637 / 0.867 / 0.734. Confusion (rows gold F/A/N) [[210, 7, 80], [7, 59, 9], [17, 7, 156]]: the main error is again FAVOUR to NONE (80 of 127 errors).
- Reading: both models score higher on the holdout than on dev, so this half appears easier, but MuRIL s43 rises more (0.6639 to 0.7116, +0.048; dev from `ml_pipeline/final_test.json`) than the 8B (0.7591 to 0.7741, +0.015; its dev score was the best of 4 checkpoint evaluations, runs.jsonl line 39 `history`). So the 8B's lead over MuRIL shrinks from +0.095 on dev (paper Table II, `ml_pipeline/comparisons.md` pair 4) to +0.0625 here, and 184 base ids cannot separate extra dev-selection optimism for the 8B (MuRIL s43 was also picked on dev) from sampling noise. The hi/bn rows are machine translations, not native comments.
- Files: `predictions/qwen3_8b_qlora_en_hi_bn_s42_20261129-234205_53e061_holdout.csv` and `..._holdout_meta.json`; runs.jsonl line 103 (`kind = final_test`, run id `..._53e061__holdout_touch2`, excluded from the results tables and figures by `configs/results.yaml`); MuRIL: `predictions/muril_en_hi_bn_s43_20261119-043226_33af8e_holdout.csv`, `ml_pipeline/final_test.json`. Paper: Table III and the "Held-out evaluation" paragraph in Section VI.

## Done since the 1 Dec 02:00 status

- B1 class-weighted CE (line 80): dev 0.7176. B2 oversampling (line 82): 0.7084. L3 + 600 synthetic hi/bn (line 84): 0.7107. All graded REJECT (acceptance line 0.7357 for B1 and B2, 0.7356 for L3, pre-registered from the rounded L1 mean; `ml_pipeline/grading_2026-12-01.md`).
- Gemma-3-4B: zero-shot 0.6071 (line 86); QLoRA s42 0.7432 (line 88). It passes the rule against L1 but misses the switch rule on all rows (0.7432 < 0.7451), so the 8B stays deployed.
- LoRA+ s42 (line 100): 0.6680, graded REJECT.
- Gate C test prediction (1 Dec, about 07:58 to 08:11 IST): label counts only, no score. hi FAVOUR 205 / AGAINST 154 / NONE 141; bn 183 / 157 / 160. Files `predictions/qwen3_8b_..._53e061_submission_{hi,bn}.csv` (validated).
- Hosted app live (1 Dec, about 11:40 to 12:15 IST): Modal T4 back end + Vercel static front end; Modal re-score reproduced (above); end-to-end smoke test through the public API on 13 dev rows passed. API access key OFF (user decision, 1 Dec about 12:21 IST). URLs and the deploy log: PIPELINE.md, 1 Dec entries.
- Holdout re-score (above).
- Paper (2 Dec): Table III and the held-out paragraph; the Modal re-score replaces its pending marker; the `fig_method` caption now says Vercel (`scripts/paper_figures.py` re-run, plotted values unchanged); the data-balance figure is switched off for the page budget (`docs/paper/README.md`).

## In progress

- **Demo box** ("Try one sentence" on the app page, `POST /demo`), built by another workflow in `deploy/`, `src/stance/serve*.py`, `tests/test_serve_demo.py` and `tests/test_deploy_web_demo.py` (not committed yet). The user approved a Modal redeploy once it passes review.
- **Paper**: compile on Overleaf and check the page count (`docs/paper/README.md`, "Page budget").

## Pending

- Paper blockers: authors, the teacher's blind score (or "not available at submission"), the AI-disclosure wording (`docs/paper/README.md`, "Open items").
- The teacher's blind grading on the hidden gold (hi 500 + bn 500) through the app, 3 Dec.
- After everything is finished: the prune audit (user, 1 Dec: "not rn, after everything is finished at last"), including the partial dir `runs/qwen3_4b_qlora_en_hi_bn_loraplus_s42_20261201-012029_904eb0`; commit and push only when the user says so.

## Key files

| What | Where |
|---|---|
| Run records (source of every number) | [`ml_pipeline/runs.jsonl`](../ml_pipeline/runs.jsonl) |
| Results, paired comparisons, grading | [`ml_pipeline/results.md`](../ml_pipeline/results.md), [`comparisons.md`](../ml_pipeline/comparisons.md), [`grading_2026-11-30.md`](../ml_pipeline/grading_2026-11-30.md), [`grading_2026-12-01.md`](../ml_pipeline/grading_2026-12-01.md) |
| Error analysis (step 13) | [`ml_pipeline/error_analysis.md`](../ml_pipeline/error_analysis.md) |
| Deployed run, local and Modal re-scores | `runs/qwen3_8b_qlora_en_hi_bn_s42_20261129-234205_53e061/` (`rescore_local/`, `rescore_modal/`) |
| Holdout predictions (8B touch 2, MuRIL touch 1) | `predictions/qwen3_8b_qlora_en_hi_bn_s42_20261129-234205_53e061_holdout{.csv,_meta.json}`, `predictions/muril_en_hi_bn_s43_20261119-043226_33af8e_holdout.csv`, [`ml_pipeline/final_test.json`](../ml_pipeline/final_test.json) |
| Test predictions (label counts only) | `predictions/qwen3_8b_qlora_en_hi_bn_s42_20261129-234205_53e061_{test.csv,test_meta.json,submission_hi.csv,submission_bn.csv}` |
| Hosted app | [`deploy/README.md`](../deploy/README.md), [`config.yaml`](../deploy/config.yaml), [`modal_app.py`](../deploy/modal_app.py), [`web/vercel.json`](../deploy/web/vercel.json), [`preflight.py`](../deploy/preflight.py), [`rescore_remote.py`](../deploy/rescore_remote.py) |
| Configs | [`configs/llm/`](../configs/llm/), [`configs/rescore.yaml`](../configs/rescore.yaml), [`configs/local_rtx4050.yaml`](../configs/local_rtx4050.yaml) |
| Paper, tables and figures | [`docs/paper/`](paper/) ([`README.md`](paper/README.md): build notes, open items, number sources) |
| Verified sources and hosting facts | [`docs/research/2026-11-29-llm-sources.md`](research/2026-11-29-llm-sources.md) |
| Frozen code interfaces | [`docs/superpowers/specs/2026-11-29-llm-interfaces.md`](superpowers/specs/2026-11-29-llm-interfaces.md) |
