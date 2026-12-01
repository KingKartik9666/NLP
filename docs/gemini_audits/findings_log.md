# Gemini Continuous Audit — Findings Log

---

## Check #1 — `2026-12-01 01:23` IST (Delta since `2026-11-29 19:35`)

### Fixes Verified Since Prior Audit
- [predict_llm.py](file:///k:/NLP/scripts/predict_llm.py) now uses [prediction_inputs.py](file:///k:/NLP/src/stance/prediction_inputs.py) to support plain `id, text` CSVs, applies `clean_text()`, detects `hi`/`bn` script fallback, enforces prompt/revision checks, and accepts local inference overrides ([overrides.py](file:///k:/NLP/src/stance/llm/overrides.py)).
- [results.py](file:///k:/NLP/src/stance/results.py) surfaces `weighted_f1`, `kind`, and `dhoroni_bn` in [results.md](file:///k:/NLP/ml_pipeline/results.md).
- [.gitignore](file:///k:/NLP/.gitignore#L28-L30) now excludes `runs/**/adapter_model.safetensors` and `dist/`.

---

### A. Concrete Bugs & Broken Artifacts

1. **PyTorch LR scheduler stepping before/without optimizer step on skipped updates** (`OPEN`)
   - **Location:** [train.py](file:///k:/NLP/src/stance/llm/train.py#L395-L406)
   - **Flaw:** `optimizer_step()` always calls `scheduler.step()` even when `updated` is `False` (non-finite gradients skipped in fp16/bf16). `pytest` directly flags PyTorch's warning (`Detected call of lr_scheduler.step() before optimizer.step() ... skipping the first value of the learning rate schedule`) on `test_skipped_updates_are_logged_and_too_many_abort_the_run`, and the chosen `qwen3_8b_qlora_en_hi_bn_s42` run recorded `2` skipped fp16 updates.

2. **Duplicate `"selection"` and `"final"` records in `runs.jsonl` share identical timestamps** (`OPEN`)
   - **Location:** [train.py](file:///k:/NLP/src/stance/llm/train.py#L592-L629), [runs.jsonl](file:///k:/NLP/ml_pipeline/runs.jsonl) (`#38/#39`, `#40/#41`, `#42/#43`)
   - **Flaw:** `train_qlora()` creates `"timestamp"` once in `make_record()` before scoring `dhoroni_bn`, writes `"record_stage": "selection"`, and after scoring extra slices (`+526s` to `+655s` later) appends `"record_stage": "final"` with the exact same ISO timestamp (`01:20:56`, `07:34:14`, `08:43:05`). Deduplication in `latest_per_seed()` relies solely on `>=` file line order, and downstream notes ([handoff-indic-climate-stance.md](file:///k:/NLP/handoff-indic-climate-stance.md#L133)) miscount lines (`74` vs `77` actual lines).

3. **Stale generated reports & grading docs cite wrong zombie-queue mBERT run (`d0eac9`)** (`OPEN`)
   - **Location:** [results.md](file:///k:/NLP/ml_pipeline/results.md#L14,L61), [grading_2026-11-30.md](file:///k:/NLP/ml_pipeline/grading_2026-11-30.md#L3,L17,L82), [main_results.md](file:///k:/NLP/docs/paper/tables/main_results.md), [main_results.tex](file:///k:/NLP/docs/paper/tables/main_results.tex)
   - **Flaw:** `results.md` and `grading_2026-11-30.md` were generated on `76` records before canonical `mbert_en_hi_bn_synth_s42_..._f54ae9` (`0.6081`, line `#77`, finished `15:35:54`), so all paper/results/grading tables still display the duplicate `d0eac9` run (`0.6303`) produced by an unkilled bash loop. Even [handoff-indic-climate-stance.md](file:///k:/NLP/handoff-indic-climate-stance.md#L134) notes this error yet left the published artifacts stale.

4. **Five orphaned/crashed directories left in `runs/` with no `runs.jsonl` entry** (`OPEN`)
   - **Location:** `runs/` on disk (`c073c4`, `0e737a`, `9cecbe`, `545e52`, plus `qwen3_4b_qlora_en_hi_bn_loraplus_s42_20261201-012029_904eb0` created at `01:20:29` today containing only `llm_config.yaml` and `tokenizer/`).
   - **Flaw:** Multi-seed OOM crashes, overlapping queues (`queue_gpu2` + `queue_gpu3`), and aborted launches leave gigabytes of partial model checkpoints (`~711 MB` `model.safetensors` in `9cecbe`) and tokenizer dumps without tracking or cleanup.

5. **`pissa_init/` omitted from `.gitignore` despite Claude claiming it is covered** (`OPEN`)
   - **Location:** [.gitignore](file:///k:/NLP/.gitignore#L28-L30) vs [audit-fixes-queue-2026-11-30.md](file:///k:/NLP/docs/handoff/audit-fixes-queue-2026-11-30.md#L39)
   - **Flaw:** The audit-fix queue asserts `"adapter_model.safetensors and pissa_init/ are already covered"`, yet `.gitignore` only lists `runs/**/model.safetensors`, `runs/**/adapter_model.safetensors`, and `dist/`.

6. **Previously audited core bugs left queued and unfixed** (`OPEN`)
   - [app/server.py](file:///k:/NLP/app/server.py#L46-L71): Still BERT-only + single-text JSON `/api/predict`; cannot serve QLoRA adapters or `id, text` CSV grading uploads.
   - [scripts/final_test.py](file:///k:/NLP/scripts/final_test.py#L45-L93): Still doesn't filter `runs.jsonl` by `kind` or existing `run_dir` (`18` deleted encoder dirs).
   - `--limit 0` / negative `--limit`: Still unchecked falsy `if args.limit:` in [llm_eval.py](file:///k:/NLP/scripts/llm_eval.py#L69), [train_qlora.py](file:///k:/NLP/scripts/train_qlora.py), [train_encoder.py](file:///k:/NLP/scripts/train_encoder.py), and [train_qlora_kaggle.py](file:///k:/NLP/kaggle/train_qlora_kaggle.py#L127).
   - [scripts/vram_probe.py](file:///k:/NLP/scripts/vram_probe.py): Still lacks early `--steps >= 1` validation and passes `weights=None` even when `cfg.class_weighted` is true.
   - [tests/test_final_and_app.py](file:///k:/NLP/tests/test_final_and_app.py#L113-L146): Still fails `3` tests behind `HTTP_PROXY` (`3 failed, 943 passed, 6 skipped, 2 deselected` right now) and passes `test_predict_rejects_bad_input` falsely on the proxy's `400`.
   - Submission CSV header conflict unresolved: `[ID, Label]` ([default.yaml](file:///k:/NLP/configs/default.yaml#L15)) vs `id,label` ([TRD.md](file:///k:/NLP/docs/TRD.md#L124)) vs `ID, Predicted Label` ([SOURCE.md](file:///k:/NLP/data/external/aisome2026_test/SOURCE.md#L3)).
   - `TEST_INPUT_COLUMNS` in [predict_llm.py](file:///k:/NLP/scripts/predict_llm.py#L49) is now dead unused code; `load_extra()` in [llm/data.py](file:///k:/NLP/src/stance/llm/data.py#L76-L92) still keys hashes by basename only and skips `clean_text()`; `to_stage1`/`to_stage2`/`decode` remain dead in [labels.py](file:///k:/NLP/src/stance/labels.py#L39-L55).

---

### B. Wrong Approaches & Misinterpreted Logics / Values

1. **Calibration NLL (`5.95`) & Temperature (`14.55`) distorted by extreme-logit clipping**
   - **Location:** [calibrate.py](file:///k:/NLP/src/stance/calibrate.py#L113-L157), [calibration.yaml](file:///k:/NLP/configs/calibration.yaml#L10), [results.md](file:///k:/NLP/ml_pipeline/results.md#L41-L44)
   - **Flaw:** `qwen3_4b_zeroshot` and `fewshot` saturate renormalized CSV probabilities (`528/555` and `455/555` rows have `min_p < 1e-6`, down to `1.44e-14`), which `log_probs()` reconstructs via `prob_floor = 1e-12` (`|z| ~ 27.6`). Confident errors therefore dominate mean NLL (`5.9462`) and drive `T` to `14.546`, making cross-family NLL/temperature numbers artifacts of logit saturation rather than comparable calibration.

2. **Dev-prior `temperature+bias` tuning Goodharts translated dev and hurts real Bengali**
   - **Location:** [results.md](file:///k:/NLP/ml_pipeline/results.md#L46,L48), [grading_2026-11-30.md](file:///k:/NLP/ml_pipeline/grading_2026-11-30.md#L130-L133)
   - **Flaw:** Bias fitting (`AGAINST -0.60, NONE -0.40`) boosts 8B on translated dev (`0.7591 -> 0.7798`) solely by shifting predictions toward dev's `54.1%` FAVOUR prior, while dropping `dhoroni_bn` (`0.3124 -> 0.2947`) and regressing `2/3` L1 4B seeds (`-0.0126`, `-0.0057`). Even the separate grader had to explicitly recommend against using it.

3. **Method inconsistency in `error_analysis.py` (`5,000` custom bootstrap vs `10,000` standard)**
   - **Location:** [error_analysis.py](file:///k:/NLP/scripts/error_analysis.py) & [error_analysis.md](file:///k:/NLP/ml_pipeline/error_analysis.md#L116,L157) vs [comparisons.md](file:///k:/NLP/ml_pipeline/comparisons.md#L4)
   - **Flaw:** `error_analysis.py` reimplements `paired_bootstrap()` with `5,000` resamples instead of importing `stance.stats.paired_bootstrap` (`10,000` resamples used in `compare_runs.py` and grading), producing slightly mismatched CIs/p-values across reports (e.g., 8B vs 4B s42 CI `[-0.006, 0.077], P=0.048` vs `[-0.0061, +0.0774], P=0.0473`).

4. **Prompting `llm_config.yaml` save/pop round-trip hack contradicts `config.py` spec**
   - **Location:** [src/stance/llm/config.py](file:///k:/NLP/src/stance/llm/config.py#L4-L6,L240-L243)
   - **Flaw:** `write_run_config()` dumps QLoRA-only fields (`kbit_prepare`, `length_bucket`, `peft_method`, `label_head_trainable`) into prompting run files, then `load_saved_config()` pops them out on reload — dismissed as `"verified as wrong"` in [audit-fixes-queue-2026-11-30.md](file:///k:/NLP/docs/handoff/audit-fixes-queue-2026-11-30.md#L72) instead of serializing cleanly.

5. **Model selection rests on single Colab `fp16` seed unverified on local deployment stack**
   - **Location:** [handoff-indic-climate-stance.md](file:///k:/NLP/handoff-indic-climate-stance.md#L123,L174), [grading_2026-11-30.md](file:///k:/NLP/ml_pipeline/grading_2026-11-30.md#L115-L125)
   - **Flaw:** `qwen3_8b_qlora_en_hi_bn_s42` (`0.7591`) has 1 seed (`float16`, `2` skipped updates, Colab T4), `dev` is 100% translated news/tweets where IndicTrans2 strips dismissive words in `13/16` AGAINST rows, `dhoroni_bn` fails (`0.312`, `0` AGAINST recall), and local RTX 4050 rescore (`rescore_llm_dev.py`) has not been run yet.

---

### C. Extra-Long / Duplicated Code & AI Slop

1. **Extreme code bloat & monster functions**
   - [scripts/error_analysis.py](file:///k:/NLP/scripts/error_analysis.py): **`1,505` lines / `83,530 B`**, `64` functions, `tables_markdown()` = `208` lines.
   - [tests/test_llm_train_smoke.py](file:///k:/NLP/tests/test_llm_train_smoke.py): **`882` lines / `53,312 B`**.
   - [src/stance/llm/train.py](file:///k:/NLP/src/stance/llm/train.py): **`721` lines / `40,000 B`**, `train_qlora()` = `165` lines.
   - [tests/test_cloud_colab.py](file:///k:/NLP/tests/test_cloud_colab.py): **`659` lines / `36,817 B`**.
   - [src/stance/results.py](file:///k:/NLP/src/stance/results.py): **`620` lines / `31,322 B`**.
   - [src/stance/llm/model.py](file:///k:/NLP/src/stance/llm/model.py): **`596` lines / `30,524 B`**.
   - [colab/train_qlora_colab.py](file:///k:/NLP/colab/train_qlora_colab.py): **`510` lines / `26,911 B`**, `main()` = `112` lines.

2. **Cross-module function duplication (`39` duplicated function names)**
   - Reimplemented instead of shared: `paired_bootstrap` (`stats.py` & `error_analysis.py`), `file_sha256`/`_sha256` (`4` files), `check_file` & `check_gpu` (diverging allowlists between `kaggle/train_qlora_kaggle.py` & `colab/train_qlora_colab.py`), `append_lines` (`merge_cloud_runs.py` & `train_qlora_colab.py`), `limit_rows` (`llm/data.py` & `train_encoder.py`), `base_ids` (`calibrate.py` & `error_analysis.py`), `prob_columns` (`predict.py` & `error_analysis.py`), `_summary` (`3` files), `_counts` (`3` files), `load_parent` (`calibrate_runs.py` & `rescore_llm_dev.py`).

3. **Doc sprawl, contradictions & partial updates**
   - [CLAUDE.md](file:///k:/NLP/CLAUDE.md) was partially edited on `11-30 14:53` only for single-seed loop rules ([lines 24–26](file:///k:/NLP/CLAUDE.md#L24-L26)), leaving deleted `TF-IDF + SVM`, nonexistent `views/tfidf.py`, `heads.py`, `fusion.py`, and empty `docs/research/2026-11-17-research-brief.md` live in project instructions, while parallel truth files pile up (`handoff-indic-climate-stance.md` `27.2 KB`, `docs/handoff/CLAUDE.md`, `docs/handoff/audit-fixes-queue-2026-11-30.md`, `AGENTS.md`, `docs/TRD.md`, `ml_pipeline/PIPELINE.md` `45.9 KB`, `docs/research/2026-11-29-tech-2024plus.md` `60.8 KB`).


---

## Check #2 — `2026-12-01 01:37` IST (Delta since `01:23:53`)

### Fixes / Housekeeping Observed
- Deleted the `4` old unlogged/crashed `runs/` directories (`c073c4`, `9cecbe`, `0e737a`, `545e52`).
- Replaced stale [CLAUDE.md](file:///k:/NLP/CLAUDE.md) with LLM-era project rules (`LoRA+` training run `904eb0` actively saving `132.2 MB` `adapter_model.safetensors`, queued via [queue_2026-12-01.log](file:///k:/NLP/logs/queue_2026-12-01.log)).

### New Bugs, Mistakes & Slop Found in Delta

1. **New test failure: `test_shipped_config_set_is_complete` broken by newly added configs** (`OPEN`)
   - **Location:** [tests/test_llm_config.py](file:///k:/NLP/tests/test_llm_config.py#L20-L28,L55-L79), [qwen3_4b_qlora_en_hi_bn_cw.yaml](file:///k:/NLP/configs/llm/qwen3_4b_qlora_en_hi_bn_cw.yaml), [qwen3_4b_qlora_en_hi_bn_oversample.yaml](file:///k:/NLP/configs/llm/qwen3_4b_qlora_en_hi_bn_oversample.yaml)
   - **Flaw:** Claude added the `_cw` and `_oversample` YAML configs without updating `EXPECTED` or `SINGLE_SEED` in `test_llm_config.py`. Re-running `pytest tests/test_llm_config.py` fails immediately (`1 failed, 119 passed`). In addition, `test_qlora_configs_follow_the_brief` computes `steps_per_epoch` without accounting for `oversample: true` (`8,586` vs `6,699` rows).

2. **Copy-pasted contradictory step/eval comments in `_oversample.yaml`** (`OPEN`)
   - **Location:** [qwen3_4b_qlora_en_hi_bn_oversample.yaml](file:///k:/NLP/configs/llm/qwen3_4b_qlora_en_hi_bn_oversample.yaml#L4-L5,L27,L34)
   - **Flaw:** The file header correctly computes `537` optimizer steps and `6` dev evals on `8,586` oversampled rows, while inline comments at lines `27` and `34` still retain stale L1 text (`ceil(ceil(6699 / 2) / 8) = 419 optimizer steps` and `~4 selection-dev evaluations`). Keeping `eval_every: 105` also alters early-stopping dynamics (`6` eval opportunities vs `4` in L1).

3. **Class-weight ratio misstated under `label_head: full` in `_cw.yaml`** (`OPEN`)
   - **Location:** [qwen3_4b_qlora_en_hi_bn_cw.yaml](file:///k:/NLP/configs/llm/qwen3_4b_qlora_en_hi_bn_cw.yaml#L1-L2,L41), [train.py](file:///k:/NLP/src/stance/llm/train.py#L294-L315)
   - **Flaw:** Comment claims inverse-frequency class weights `2.006 : 0.820 : 0.780`, but the config uses `label_head: full`, where `sft_loss()` weights only the first answer subword while leaving `1`–`3` continuation/EOT tokens weighted `1.0` per sample (diluting class weighting unevenly across 3-token `FAVOUR`, 2-token `AGAINST`, and 1-token `NONE`).

4. **Future-dated clock timestamps in `PIPELINE.md` & premature `"tested"` claim in `CLAUDE.md`** (`OPEN`)
   - **Location:** [PIPELINE.md](file:///k:/NLP/ml_pipeline/PIPELINE.md#L183-L185), [CLAUDE.md](file:///k:/NLP/CLAUDE.md#L10)
   - **Flaw:** `PIPELINE.md` records `"2026-12-01 01:40 IST"` and `"2026-12-01 ~01:50 IST"` while actual local time at observation was `< 01:37` IST (`queue_2026-12-01.log` timestamp is `01:31:49`). Meanwhile `CLAUDE.md` states `"2024+ PEFT methods tested: LoRA+"` before `LoRA+` (`904eb0`) has finished or logged a single run in `runs.jsonl`.

5. **Leftover instruction divergence (`AGENTS.md` unupdated & incomplete `CLAUDE.md` layout)** (`OPEN`)
   - **Location:** [AGENTS.md](file:///k:/NLP/AGENTS.md), [CLAUDE.md](file:///k:/NLP/CLAUDE.md#L48-L49)
   - **Flaw:** Swapping [CLAUDE.md](file:///k:/NLP/CLAUDE.md) left [AGENTS.md](file:///k:/NLP/AGENTS.md) on the deleted pre-LLM TF-IDF/views spec, and `CLAUDE.md`'s layout omits live modules/dirs (`rescore.py`, `submission.py`, `report.py`, `runlog.py`, `split*.py`, `prediction_inputs.py`, `kaggle/`).



---

## Check #3 — `2026-12-01 01:47` IST (Delta since `01:38:28`: `0` added, `18` modified, `0` removed, `0` new `runs.jsonl` records)

### Fixes / Progress Observed
- Excluded the duplicate crashed/shared-GPU seed-42 mBERT run `d0eac9` in [configs/results.yaml](file:///k:/NLP/configs/results.yaml#L30-L34) and enforced `exclude.run_ids` in [src/stance/results.py](file:///k:/NLP/src/stance/results.py#L147-L164,L403-L409) and [scripts/compare_runs.py](file:///k:/NLP/scripts/compare_runs.py#L148-L162) prior to `latest_per_seed` dedup, switching Pair 7 and tables to canonical `f54ae9` (`0.6081` vs stale `0.6303`) across [results.md](file:///k:/NLP/ml_pipeline/results.md#L14,L63-L64), [comparisons.md](file:///k:/NLP/ml_pipeline/comparisons.md#L17,L188-L195), [main_results.md](file:///k:/NLP/docs/paper/tables/main_results.md#L12), and [main_results.tex](file:///k:/NLP/docs/paper/tables/main_results.tex#L17).
- Switched [scripts/make_report.py](file:///k:/NLP/scripts/make_report.py#L21-L39) to `stance.results.write_results()` and added unit tests in [tests/test_results.py](file:///k:/NLP/tests/test_results.py#L229-L313) and [tests/test_compare_runs.py](file:///k:/NLP/tests/test_compare_runs.py#L149-L170) (`21 passed` across both; `38 passed` across `test_report.py` + `test_stats.py`).
- Queued `LoRA+ s42` run `904eb0` continued saving checkpoints (`adapter/adapter_config.json`, `adapter/adapter_model.safetensors`, `adapter/README.md`) with [train_qwen3_4b_loraplus_s42.log](file:///k:/NLP/logs/train_qwen3_4b_loraplus_s42.log) showing only PEFT tokenizer `UserWarning`s.

### New / Remaining Bugs, Mistakes & Slop Found in Delta

1. **Pre-existing config test STILL broken (`1 failed, 140 passed`):** (`OPEN`)
   - **Location:** [tests/test_llm_config.py](file:///k:/NLP/tests/test_llm_config.py#L55-L56)
   - **Flaw:** Despite writing and running new tests in `test_results.py` and `test_compare_runs.py`, Claude left `test_shipped_config_set_is_complete` broken from Check #2 (`_cw` and `_oversample` missing from `EXPECTED` / `SINGLE_SEED`).

2. **Half-migrated orphan report pipeline & chart/table ordering mismatch** (`OPEN`)
   - **Location:** [scripts/make_report.py](file:///k:/NLP/scripts/make_report.py#L21-L39), [src/stance/report.py](file:///k:/NLP/src/stance/report.py#L90-L109,L124-L230), [src/stance/results.py](file:///k:/NLP/src/stance/results.py#L34,L115-L127,L433-L455,L659-L664), [12_dev_macro_f1.png](file:///k:/NLP/ml_pipeline/figures/12_dev_macro_f1.png)
   - **Flaw:** Switching `make_report.py` to `stance.results.write_results()` left `render_markdown()` and `write_report()` in `src/stance/report.py` (`230` lines) with zero production callers (only `tests/test_report.py`), while `src/stance/results.py` grew to `682` lines (`912` combined lines of overlapping reporting code with duplicated `stat`/`_mean_sd`, `fmt`/`_fmt`, and `_cell`). Worse, `write_results()` passes `collected.main_records` back into `stance.report.aggregate()` -> `plot_dev_macro_f1()` (`results.py:664`), re-running dedup/aggregation and sorting [12_dev_macro_f1.png](file:///k:/NLP/ml_pipeline/figures/12_dev_macro_f1.png) alphabetically by raw `config.name` (`qwen3_*` before `xlmr_*`, `qwen3_4b_fewshot` before `qwen3_4b_zeroshot`) instead of `configs/results.yaml` `family_order` and `display_names`.

3. **`configs/results.yaml` exclusions missed in `scripts/final_test.py` (plus encoder/LLM incompatibility)** (`OPEN`)
   - **Location:** [scripts/final_test.py](file:///k:/NLP/scripts/final_test.py#L32,L45-L66,L83-L106)
   - **Flaw:** `exclude.run_ids`, `exclude.config_keys`, `exclude.path_parts`, and `exclude.kinds` were wired into `results.py` and `compare_runs.py`, but omitted from `scripts/final_test.py::select_winner()`, which still uses raw `latest_per_seed(usable_runs(records)[0])`. `select_winner()` would also pick `qwen3_4b_qlora_en_hi_bn` (`3` seeds with `run_dir` set and `FULL_DEV_LANGS`), then fail in `main()` trying to load `train_config.yaml` and run encoder-only `stance.predict.predict()`.

4. **Upcoming paper-table row collision for `_cw` (`class_weighted: true`)** (`OPEN`)
   - **Location:** [src/stance/results.py](file:///k:/NLP/src/stance/results.py#L186-L219,L583-L599), [qwen3_4b_qlora_en_hi_bn_cw.yaml](file:///k:/NLP/configs/llm/qwen3_4b_qlora_en_hi_bn_cw.yaml#L40-L45), [main_results.md](file:///k:/NLP/docs/paper/tables/main_results.md#L7-L23), [main_results.tex](file:///k:/NLP/docs/paper/tables/main_results.tex#L8-L35)
   - **Flaw:** `method_of()` checks only `peft_method` and `optimizer`, and `train_of()` checks only `langs`, `extra_train`/`synthetic_files`, `role`, and `n_rows`. Because the generated paper tables omit `config_id` and `Run ids`, once queued `_cw` finishes it will print an identical `(Model, Method, Train data)` tuple (`Qwen3-4B-Instruct-2507 | QLoRA LoRA | en+hi+bn (6699)`) as baseline L1.

5. **Misleading single-seed `PASS` verdicts in `ml_pipeline/comparisons.md` (Pair 6 & Pair 8)** (`OPEN`)
   - **Location:** [comparisons.md](file:///k:/NLP/ml_pipeline/comparisons.md#L16,L18,L160-L187,L216-L242), [configs/comparisons.yaml](file:///k:/NLP/configs/comparisons.yaml#L36-L42,L53-L60), [results.md](file:///k:/NLP/ml_pipeline/results.md#L16-L17,L46,L48)
   - **Flaw:** Pair 6 compares `MuRIL+synth (E1) s42` (`0.6813`) against a different seed `MuRIL en+hi+bn s43` (`0.6639`) and flags `PASS` (`+0.0174`), whereas the 3-seed means in `results.md` (`0.6627 +- 0.0367` vs `0.6504 +- 0.0134`) gain `+0.0123 < 1 sd` and drop `dhoroni_bn` (`0.3201 (1/3) -> 0.3032 +- 0.0176`). Pair 8 flags cross-fitted `Qwen3-8B s42 temperature+bias` as `PASS (+0.0207)` with `Guard warnings: none`, ignoring `dhoroni_bn` (`0.3124 -> 0.2947`) and the negative 3-seed `Qwen3-4B` calibration effect (`0.7217 -> 0.7164`, `dhoroni_bn 0.3205 -> 0.3058`).



---

## Check #4 — `2026-12-01 01:58` IST (Delta since `01:50:19`: `9` added, `5` modified, `0` removed, `0` new `runs.jsonl` records)

### Fixes / Progress Observed
- Appended `Erratum 2026-12-01` to [grading_2026-11-30.md](file:///k:/NLP/ml_pipeline/grading_2026-11-30.md#L158-L222), cleanly re-grading E1 mBERT on canonical `f54ae9` (`0.6081`, gain `+0.0137 < 0.014`, `hi -0.0051`, `bn +0.0098`) and confirming `REJECT` stands.
- Ran `rescore_llm_dev.py` `--check-only` (`rc=0`) and `--limit 24` (`rc=0`, `100.00%` agreement, `3,735 MiB` peak) on the deployed 8B QLoRA run before starting `rescore8b_full` ([queue_2026-12-01.log](file:///k:/NLP/logs/queue_2026-12-01.log#L3-L10), [rescore8b_check.log](file:///k:/NLP/logs/rescore8b_check.log), [rescore8b_limit24.log](file:///k:/NLP/logs/rescore8b_limit24.log)).

### New / Remaining Bugs, Mistakes & Slop Found in Delta

1. **`LoRA+ s42` crashed with `EXIT 127` leaving an unlogged orphan dir & false `"tested"` claim** (`OPEN`)
   - **Location:** [queue_2026-12-01.log](file:///k:/NLP/logs/queue_2026-12-01.log#L2), [train_qwen3_4b_loraplus_s42.log](file:///k:/NLP/logs/train_qwen3_4b_loraplus_s42.log#L6), [CLAUDE.md](file:///k:/NLP/CLAUDE.md#L10)
   - **Flaw:** `LoRA+ s42` exited `127` at `01:55:57` after saving `adapter/` (`132.2 MB`) and `tokenizer/` files without writing `run.json`, `dev_predictions.csv`, or any `runs.jsonl` entry (`0` `LoRA+` runs logged). Right after deleting `4` crashed `runs/` directories, another unlogged partial directory (`runs/qwen3_4b_qlora_en_hi_bn_loraplus_s42_20261201-012029_904eb0/`) now sits on disk while `CLAUDE.md:10` still states `"2024+ PEFT methods tested: LoRA+"`.

2. **Broken & untested `deploy/` + `src/stance/serve*.py` bundle referencing nonexistent tests & files** (`OPEN`)
   - **Location:** [modal_app.py](file:///k:/NLP/deploy/modal_app.py#L7,L11,L70,L77), [engine.py](file:///k:/NLP/deploy/engine.py#L4,L87), [serve.py](file:///k:/NLP/src/stance/serve.py#L4), [deploy/config.yaml](file:///k:/NLP/deploy/config.yaml#L13,L85), [deploy/web/config.js](file:///k:/NLP/deploy/web/config.js#L4)
   - **Flaw:** `deploy/modal_app.py` (`L70`, `L77`) calls `pip_install_from_requirements()` on missing `deploy/requirements-modal.txt` and `deploy/requirements-web.txt`, breaking Modal image builds. Docstrings/YAML comments also point to missing `deploy/README.md` and `deploy/rescore_remote.py`. Worse, `serve.py:4` asserts `"unit-tested on CPU in tests/test_serve.py"` and `engine.py:4` asserts `"tests/test_deploy_engine.py runs it on CPU"`, yet zero `test_serve*` or `test_deploy*` files exist in `tests/` (`httpx` and `modal` are also missing from `.venv`).

3. **Concrete bugs inside `deploy/` & `src/stance/serve_api.py`** (`OPEN`)
   - **Location:** [serve_api.py](file:///k:/NLP/src/stance/serve_api.py#L114-L120), [modal_app.py](file:///k:/NLP/deploy/modal_app.py#L200-L204), [index.html](file:///k:/NLP/deploy/web/index.html#L7,L51), [app.js](file:///k:/NLP/deploy/web/app.js#L165-L166,L214-L216), [engine.py](file:///k:/NLP/deploy/engine.py#L169-L170)
   - **Flaw:**
     - `submit()` performs a non-atomic read-spawn-overwrite (`recent_submissions()` -> `submit()` -> `store_submissions()`) on a single `modal.Dict` list across up to `32` concurrent API inputs (`web_max_containers: 2`, `web_max_concurrent_inputs: 16`), letting concurrent requests drop timestamps or bypass rate limits if storage fails after spawn.
     - `index.html:7` restricts CSP `connect-src https://*.modal.run`, blocking `http://localhost` / `http://127.0.0.1` testing even though `serve_config.py:20` explicitly validates localhost origins.
     - Reloading `#job=fc-...` in `app.js:214-216` polls immediately before the user can type `#key` when `requires_key` is true (forcing an immediate `401`), `index.html:51` hardcodes `(id,label)` on `#dl-labels`, and `engine.py:170` re-tokenizes all prompts individually after `build_prompts()` solely to sum `prompt_tokens`.

4. **Parallel stack sprawl before fixing existing failures** (`OPEN`)
   - **Location:** [deploy/](file:///k:/NLP/deploy/modal_app.py), [app/server.py](file:///k:/NLP/app/server.py), [tests/test_llm_config.py](file:///k:/NLP/tests/test_llm_config.py#L55-L56), [scripts/final_test.py](file:///k:/NLP/scripts/final_test.py)
   - **Flaw:** Added `~1,700` lines across `deploy/` (`9` files) and `src/stance/serve*.py` (`3` files, `738` lines) as a separate web/serving stack alongside broken `app/server.py` while `tests/test_llm_config.py` remains failing (`1 failed, 140 passed` in Check #3) and `scripts/final_test.py` remains un-updated.



---

## Check #5 — `2026-12-01 02:09` IST (Delta since `01:59:50`: `25` added, `7` modified, `0` removed, `1` new `runs.jsonl` record `#78`)

### Fixes / Progress Observed
- **`rescore8b_full` PASSED (`ml_pipeline/runs.jsonl` `#78`):** Re-scored all `555` dev rows on local RTX 4050 (`configs/local_rtx4050.yaml`) with `100.00%` label agreement (`0` flips), Macro-F1 `0.7591 -> 0.7591` (`delta 0.0` overall and per language), `151.2 s`, `657.3 tok/s`, peak `3,742.9 MiB` ([rescore8b_full.log](file:///k:/NLP/logs/rescore8b_full.log), [rescore.json](file:///k:/NLP/runs/qwen3_8b_qlora_en_hi_bn_s42_20261129-234205_53e061/rescore_local/rescore.json)); queued `B1` (`qwen3_4b_qlora_en_hi_bn_cw s42`) started cleanly at `01:59:57` ([queue_2026-12-01.log](file:///k:/NLP/logs/queue_2026-12-01.log#L11-L13)).
- **Check #4 missing `deploy/` files & tests created:** Added [deploy/README.md](file:///k:/NLP/deploy/README.md), `requirements-modal.txt`, `requirements-web.txt`, `requirements-cli.txt`, [preflight.py](file:///k:/NLP/deploy/preflight.py), [rescore_remote.py](file:///k:/NLP/deploy/rescore_remote.py), [check_smoke.py](file:///k:/NLP/deploy/check_smoke.py), `examples/smoke_dev*`, and CPU test files `tests/test_{deploy_engine,deploy_files,serve,serve_api}.py` (`test_serve_api.py` + `test_deploy_files.py` + `test_submission.py`: `46 passed, 5 skipped` where `5` skips in `test_deploy_files.py:109` are `"no POSIX sh on PATH"` on Windows; `test_submission_check.py` + `test_prediction_inputs.py`: `45 passed`).
- **Root-caused `LoRA+ s42` `EXIT 127` honestly:** [PIPELINE.md](file:///k:/NLP/ml_pipeline/PIPELINE.md#L189) documented the `01:55:46` `nvlddmkm event 153` NVIDIA driver crash in Windows System logs, kept `904eb0` unlogged pending deletion approval, and queued a retry.

### New / Remaining Bugs, Mistakes & Slop Found in Delta

1. **`tests/test_llm_config.py::test_shipped_config_set_is_complete` STILL failing across 4 consecutive checks (`1 failed, 194 passed, 5 skipped`)** (`OPEN`)
   - **Location:** [tests/test_llm_config.py](file:///k:/NLP/tests/test_llm_config.py#L55-L56)
   - **Flaw:** Despite writing 5 new test files and 100+ new tests in Check #5, Claude left `_cw.yaml` and `_oversample.yaml` missing from `EXPECTED` / `SINGLE_SEED`, so targeted runs with `test_llm_config.py` continue to fail (`1 failed, 194 passed, 5 skipped`).

2. **Paper draft (`docs/paper/`) out of sync with repo state, missing `docs/paper/README.md`, and requiring manual table sync** (`OPEN`)
   - **Location:** [paper.tex](file:///k:/NLP/docs/paper/paper.tex#L2,L54,L115,L121,L123,L129,L131,L213,L248,L266-L273), [refs.bib](file:///k:/NLP/docs/paper/refs.bib#L12-L15,L97-L100), [main_results_ieee.tex](file:///k:/NLP/docs/paper/tables/main_results_ieee.tex#L7,L37-L42), [configs/paper_figures.yaml](file:///k:/NLP/configs/paper_figures.yaml)
   - **Flaw:**
     - Both `paper.tex:2` and `refs.bib:12` point to nonexistent `docs/paper/README.md`.
     - `paper.tex:213` still renders `\pending{8B local re-score on the 6\,GB GPU, configs/local\_rtx4050.yaml}` after `rescore8b_full` already passed at `01:59` (`STATUS.md:36`, `runs.jsonl` `#78`).
     - `paper.tex` embeds `13_confusions.png`, `13_cross_lingual.png`, and `12_dev_macro_f1.png` (leaving `13_f1_by_lang_class.png` unused), while `scripts/paper_figures.py` (added with `0` unit tests) generated `fig_{confusion_8b,data_balance,main_results,method}.{png,pdf}`, `captions.md`, and `fig_values.json` inside `docs/paper/figures/` without wiring them into `paper.tex`.
     - `main_results_ieee.tex:7` creates a **4th** results table requiring manual hand-syncing (`RE-SYNC THIS FILE BY HAND whenever scripts/make_report.py regenerates main_results.tex`).
     - `paper.tex` still contains `5` `\citeneeded{...}` placeholders (`L54`, `L121` x2, `L123`, `L129`), `gemma3_2025` (`refs.bib:97`) lacks an `author` field, and `paper.tex:115,129` omits that under `label_head: full`, `sft_loss()` weights only `answer_first` (`1.0` on continuation/EOT tokens).

3. **Repeated helper duplication & validation over-engineering (`deploy/` + `src/stance/submission_check.py`)** (`OPEN`)
   - **Location:** [deploy/preflight.py](file:///k:/NLP/deploy/preflight.py#L49), [deploy/engine.py](file:///k:/NLP/deploy/engine.py#L170), [deploy/make_smoke_csv.py](file:///k:/NLP/deploy/make_smoke_csv.py#L40), [submission_check.py](file:///k:/NLP/src/stance/submission_check.py#L1-L324), [validate_submission.py](file:///k:/NLP/scripts/validate_submission.py)
   - **Flaw:** `deploy/preflight.py:49` and `deploy/engine.py:170` both duplicate `len(tokenizer(p, add_special_tokens=False)["input_ids"])` instead of importing `stance.llm.prompt.n_tokens`, and `deploy/make_smoke_csv.py:40` duplicates `base_id` yet again. Separately, Claude added `446` lines across `configs/submission.yaml` (`35`), `src/stance/submission_check.py` (`324`), and `scripts/validate_submission.py` (`87`) for CSV schema checks (including a filename substring guard in `check_input_name` at `L142-147` that blocks any filename containing `"gold"` or `"holdout"`), while Check #4's `serve_api.py` rate-limit race, `index.html` localhost CSP mismatch, `app.js` `#job=` reload-with-key issue, and `scripts/final_test.py` remain unfixed.

4. **Continued doc sprawl & stale instructions** (`OPEN`)
   - **Location:** [docs/STATUS.md](file:///k:/NLP/docs/STATUS.md#L1-L74), [CLAUDE.md](file:///k:/NLP/CLAUDE.md#L10), [AGENTS.md](file:///k:/NLP/AGENTS.md), [docs/TRD.md](file:///k:/NLP/docs/TRD.md#L303)
   - **Flaw:** Added `docs/STATUS.md` as another hand-maintained status summary while keeping superseded `docs/handoff/CLAUDE.md`, keeping [AGENTS.md](file:///k:/NLP/AGENTS.md) on the deleted TF-IDF/views spec, leaving [CLAUDE.md](file:///k:/NLP/CLAUDE.md#L10) claiming `"2024+ PEFT methods tested: LoRA+"`, and leaving the Windows agent-memory hook path quoting failing at `02:00` IST ([TRD.md:303](file:///k:/NLP/docs/TRD.md#L303)).



---

## Check #6 — `2026-12-01 02:17` IST (Delta since `02:11:07`: `0` added, `1` modified (`docs/paper/paper.tex`); also audited `scripts/paper_figures.py` captured at `02:11:07`)

### Changes Observed
- Tightened [docs/paper/paper.tex](file:///k:/NLP/docs/paper/paper.tex) from `278` to `248` lines to fit IEEE conference length.

### New / Remaining Bugs, Mistakes & Slop Found

1. **`scripts/paper_figures.py` (`774` lines, `0` unit tests) reimplements `stance.results` & ignores `configs/results.yaml`** (`OPEN`)
   - **Location:** [paper_figures.py](file:///k:/NLP/scripts/paper_figures.py#L165-L228), [configs/paper_figures.yaml](file:///k:/NLP/configs/paper_figures.yaml#L75-L80), [src/stance/results.py](file:///k:/NLP/src/stance/results.py#L115-L175)
   - **Flaw:** `scripts/paper_figures.py` (`48` functions, `39.2 KB`, zero tests) duplicates `_config_name`, `_path_parts`, `exclusion_of` (`exclusion` omits `calib_dir`), `Stat`, and `stat()` from `src/stance/results.py`, duplicates exclusions inside `configs/paper_figures.yaml` instead of reading `configs/results.yaml`, uses `last_per_run_id()` rather than `(config_id, seed)` dedup (`report.latest_per_seed`), and skips `main_dev.fingerprint` checks inside `on_dev()`. This pushes plotting/reporting code (`error_analysis.py` `1,505` + `paper_figures.py` `774` + `results.py` `682` + `report.py` `230`) to **`3,191` lines**.

2. **All Check #5 `docs/paper/paper.tex` sync defects survived the `278 -> 248` compression pass** (`OPEN`)
   - **Location:** [paper.tex](file:///k:/NLP/docs/paper/paper.tex#L2,L52,L105,L107,L109,L111,L191,L199,L206,L240-L243)
   - **Flaw:**
     - `paper.tex:2` still references missing `docs/paper/README.md`.
     - `paper.tex:191` still lists `\pending{8B local re-score on the 6\,GB GPU}` after `rescore8b_full` passed (`runs.jsonl` `#78`).
     - `paper.tex:199,206,240-243` still embeds old `13_confusions.png`, `13_cross_lingual.png`, and `12_dev_macro_f1.png` while ignoring all `4` new `fig_{data_balance,main_results,confusion_8b,method}.{png,pdf}` figures generated in `docs/paper/figures/` by `scripts/paper_figures.py`.
     - `4` `\citeneeded{...}` prose call sites remain (`L52`, `L107`, `L109`, `L111`), and `L105,L111` still omit that `sft_loss()` weights only `answer_first` under `label_head: full`.



---

## Check #8 — `2026-12-01 02:37` IST (Delta since `02:18:30`: `0` added, `4` modified runtime checkpoint/log files, `0` removed, `0` new `runs.jsonl` records)

### Changes Observed
- **Runtime training progress only (no Claude code, config, test, or doc edits):** Queued `B1` (`qwen3_4b_qlora_en_hi_bn_cw s42`, `d1bbd7`) saved `adapter/adapter_model.safetensors` (`132,187,888` bytes at `02:30:41` IST), `adapter/adapter_config.json`, and `adapter/README.md`, with [train_qwen3_4b_cw_s42.log](file:///k:/NLP/logs/train_qwen3_4b_cw_s42.log) showing only two PEFT vocabulary `UserWarning`s (no errors).
- **New flaws / habits:** None (Claude made zero edits; open Check #1–#6 items remain open).



---

## Check #9 — `2026-12-01 02:47` IST (Delta since `02:37:23`: `0` added, `4` modified runtime checkpoint/log files, `0` removed, `0` new `runs.jsonl` records)

### Changes Observed
- **Runtime training progress only (no Claude code, config, test, or doc edits):** Queued `B1` (`qwen3_4b_qlora_en_hi_bn_cw s42`, `d1bbd7`) saved its 3rd checkpoint (`adapter/adapter_model.safetensors`, `132,187,888` bytes at `02:43:09` IST), `adapter/adapter_config.json`, and `adapter/README.md`, with [train_qwen3_4b_cw_s42.log](file:///k:/NLP/logs/train_qwen3_4b_cw_s42.log#L1-L7) showing three PEFT vocabulary `UserWarning`s and no errors.
- **New flaws / habits:** None (Claude made zero edits; open Check #1–#6 items remain open).



---

## Check #10 — `2026-12-01 02:57` IST (Delta since `02:47:27`: `2` added, `5` modified runtime run/log files, `0` removed, `1` new `runs.jsonl` record `#79`)

### Runtime Results & Active Observations (no Claude code/doc edits in this window)
- **Round B1 selection stage logged (`ml_pipeline/runs.jsonl` `#79`):** `qwen3_4b_qlora_en_hi_bn_cw_s42_20261201-020004_d1bbd7` finished training (`419/419` steps, `3,321.25 s` wall / `3,061.66 s` train, `390.2 tok/s`, peak `3,509.6 MiB`) and logged `record_stage: "selection"` while `dev_slices_pending: ["dhoroni_bn"]` still runs ([run.json](file:///k:/NLP/runs/qwen3_4b_qlora_en_hi_bn_cw_s42_20261201-020004_d1bbd7/run.json#L161-L320), [train_qwen3_4b_cw_s42.log](file:///k:/NLP/logs/train_qwen3_4b_cw_s42.log)):
  - **Dev Macro-F1:** **`0.7176`** (`0.717643`, below L1 3-seed mean `0.7217` and L1 `s42` `0.7244`, and well short of acceptance bar `> 0.7357`), Weighted-F1 `0.7328`, Bal. acc `0.7489`, Acc `0.7243`.
  - **Slices & recalls:** `en 0.8186`, `hi 0.6923`, `bn 0.6486`; recalls `FAVOUR 0.6800` (`-0.0500` vs L1 mean `0.7300`), `AGAINST 0.8000` (`60/75`, precision `0.6452`), `NONE 0.7667` (precision `0.5702`, `90` FAVOUR rows misclassified as NONE).
- **Check #3 Table Collision Bug Imminent:** [run.json](file:///k:/NLP/runs/qwen3_4b_qlora_en_hi_bn_cw_s42_20261201-020004_d1bbd7/run.json#L8-L74) confirms `class_weighted: true` with `peft_method: "lora"`, no `optimizer` (`adamw`), `n_rows: 6699`, and `synthetic_files: []`. As flagged in Check #3 (#4), `src/stance/results.py::method_of()` and `train_of()` ignore `class_weighted`, so the next `make_report.py` run will emit two indistinguishable `(Model, Method, Train data)` rows (`Qwen3-4B-Instruct-2507 | QLoRA LoRA | en+hi+bn (6699)`) in `docs/paper/tables/main_results.{md,tex}`.
- **New Claude edits / habits:** None in this window (open Check #1–#6 defects remain open).



---

## Check #11 — `2026-12-01 03:07` IST (Delta since `02:57:21`: `2` added, `4` modified runtime queue/run files, `0` removed, `1` new `runs.jsonl` record `#80`)

### Runtime Results & Active Observations (no Claude code/doc edits in this window)
- **Round B1 completed cleanly (`rc=0` at `03:05:47`, `ml_pipeline/runs.jsonl` `#80` `stage: "final"`):** `qwen3_4b_qlora_en_hi_bn_cw_s42_20261201-020004_d1bbd7` finished `dhoroni_bn` scoring (`wall_time_s: 3940.73`, peak `5,063.4 MiB`, [queue_2026-12-01.log](file:///k:/NLP/logs/queue_2026-12-01.log#L14), [train_qwen3_4b_cw_s42.log](file:///k:/NLP/logs/train_qwen3_4b_cw_s42.log#L10), [run.json](file:///k:/NLP/runs/qwen3_4b_qlora_en_hi_bn_cw_s42_20261201-020004_d1bbd7/run.json#L288-L387)):
  - **`dhoroni_bn` (`473` rows):** Macro-F1 `0.3283` (Weighted-F1 `0.5012`), `AGAINST` recall `0.0000` (`0/30`), `FAVOUR` recall `0.8222`, `NONE` recall `0.2254`.
  - **Same-second duplicate timestamp confirmed again (`runs.jsonl` `#79` vs `#80`):** Both `selection` (`#79`) and `final` (`#80`) share the exact timestamp `2026-11-30T21:25:26+00:00` even though `dhoroni_bn` ran `619.5` extra seconds (`3940.73 - 3321.25`), relying purely on file-order tie-breaking in `latest_per_seed()`.
- **Round B2 queued next:** `qwen3_4b_qlora_en_hi_bn_oversample s42` started at `03:05:47` (`PID 13308`, [train_qwen3_4b_oversample_s42.log](file:///k:/NLP/logs/train_qwen3_4b_oversample_s42.log#L1)). Note line `1` logs pre-oversample loaded counts (`{'en': 2233, 'hi': 2233, 'bn': 2233}`).
- **New Claude edits / habits:** None in this window (open Check #1–#6 defects remain open).



---

## Check #14 — `2026-12-01 03:24` IST (Delta since `03:07:15`: `3` added, `1` modified runtime checkpoint/log files, `0` removed, `0` new `runs.jsonl` records)

### Changes Observed
- **Runtime training progress only (no Claude code, config, test, or doc edits):** Queued `B2` (`qwen3_4b_qlora_en_hi_bn_oversample s42`, `7c4d23`) saved its first checkpoint (`adapter/adapter_model.safetensors`, `132,187,888` bytes at `03:20:33` IST), `adapter/adapter_config.json`, and `adapter/README.md`, with [train_qwen3_4b_oversample_s42.log](file:///k:/NLP/logs/train_qwen3_4b_oversample_s42.log#L1-L3) showing one PEFT vocabulary `UserWarning` and no errors.
- **New flaws / habits:** None (Claude made zero edits; open Check #1–#6 items remain open).



---

## Check #16 — `2026-12-01 03:34` IST (Delta since `03:24:41`: `0` added, `4` modified runtime checkpoint/log files, `0` removed, `0` new `runs.jsonl` records)

### Changes Observed
- **Runtime training progress only (no Claude code, config, test, or doc edits):** Queued `B2` (`qwen3_4b_qlora_en_hi_bn_oversample s42`, `7c4d23`) saved its 2nd checkpoint (`adapter/adapter_model.safetensors`, `132,187,888` bytes at `03:33:12` IST), `adapter/adapter_config.json`, and `adapter/README.md`, with [train_qwen3_4b_oversample_s42.log](file:///k:/NLP/logs/train_qwen3_4b_oversample_s42.log#L1-L5) showing two PEFT vocabulary `UserWarning`s and no errors.
- **New flaws / habits:** None (Claude made zero edits; open Check #1–#6 items remain open).



---

## Check #22 — `2026-12-01 04:04` IST (Delta since `03:34:48`: `0` added, `4` modified runtime checkpoint/log files, `0` removed, `0` new `runs.jsonl` records)

### Changes Observed
- **Runtime training progress only (no Claude code, config, test, or doc edits):** Queued `B2` (`qwen3_4b_qlora_en_hi_bn_oversample s42`, `7c4d23`) saved its 3rd checkpoint (`adapter/adapter_model.safetensors`, `132,187,888` bytes at `03:58:41` IST), `adapter/adapter_config.json`, and `adapter/README.md`, with [train_qwen3_4b_oversample_s42.log](file:///k:/NLP/logs/train_qwen3_4b_oversample_s42.log#L1-L7) showing three PEFT vocabulary `UserWarning`s and no errors.
- **New flaws / habits:** None (Claude made zero edits; open Check #1–#6 items remain open).



---

## Check #24 — `2026-12-01 04:14` IST (Delta since `04:04:40`: `2` added, `5` modified runtime run/log files, `0` removed, `1` new `runs.jsonl` record `#81`)

### Runtime Results & New Bug Observed (no Claude code/doc edits in this window)
- **Round B2 selection stage logged (`ml_pipeline/runs.jsonl` `#81`):** `qwen3_4b_qlora_en_hi_bn_oversample_s42_20261201-030642_7c4d23` finished `537/537` steps (`best_step: 525`, `wall_time_s: 4017.64`, `train_time_s: 3629.86`, `420.9 tok/s`, peak `3,508.1 MiB`) and logged `record_stage: "selection"` while `dev_slices_pending: ["dhoroni_bn"]` scores ([run.json](file:///k:/NLP/runs/qwen3_4b_qlora_en_hi_bn_oversample_s42_20261201-030642_7c4d23/run.json#L80-L334), [train_qwen3_4b_oversample_s42.log](file:///k:/NLP/logs/train_qwen3_4b_oversample_s42.log)):
  - **Dev Macro-F1:** **`0.7084`** (`0.708446`, below L1 3-seed mean `0.7217`, L1 `s42` `0.7244`, and `B1` `0.7176`), Weighted-F1 `0.7252`, Bal. acc `0.7130`, Acc `0.7171`.
  - **Slices & recalls:** `en 0.7857`, `hi 0.6761`, `bn 0.6614`; recalls `FAVOUR 0.6800` (`-0.0500` vs L1 mean), **`AGAINST` `0.6533`** (`49/75`, lower than L1 mean `0.7022` and L1 `s42` `0.6800`), `NONE 0.8056` (precision `0.5534`, `94` FAVOUR + `23` AGAINST misclassified as NONE).

1. **`results.py::train_of()` / `train.py` misreports `oversample` row count & collides all 3 configs (`L1`, `B1`, `B2`) in paper tables** (`OPEN`)
   - **Location:** [7c4d23/run.json](file:///k:/NLP/runs/qwen3_4b_qlora_en_hi_bn_oversample_s42_20261201-030642_7c4d23/run.json#L72-L86,L131-L140), [results.py](file:///k:/NLP/src/stance/results.py#L186-L219), [main_results_ieee.tex](file:///k:/NLP/docs/paper/tables/main_results_ieee.tex#L39)
   - **Flaw:** `train_qlora` logs `train.n_rows: 6699` (loaded rows before `oversample()`) while training on `label_counts_trained` summing to **`8,586`** (`2862 x 3`). Because `results.py::train_of()` reads `train["n_rows"]` (`6699`) and ignores `oversample: true`, and `method_of()` ignores both `class_weighted` and `oversample`, regenerating reports will display `en+hi+bn (6699)` instead of `8,586` (contradicting `main_results_ieee.tex:39`'s manual `en+hi+bn parity (8586)`) AND render **`L1`, `B1` (`_cw`), and `B2` (`_oversample`) with identical `(Model, Method, Train data)` columns** in `docs/paper/tables/main_results.{md,tex}`.
- **New Claude edits / habits:** None in this window (open Check #1–#6 defects remain open).



---

## Check #26 — `2026-12-01 04:24` IST (Delta since `04:14:39`: `2` added, `4` modified runtime queue/run files, `0` removed, `1` new `runs.jsonl` record `#82`)

### Runtime Results & Active Observations (no Claude code/doc edits in this window)
- **Round B2 completed cleanly (`rc=0` at `04:24:04`, `ml_pipeline/runs.jsonl` `#82` `stage: "final"`):** `qwen3_4b_qlora_en_hi_bn_oversample_s42_20261201-030642_7c4d23` finished `dhoroni_bn` scoring (`wall_time_s: 4640.6`, peak `5,063.5 MiB`, [queue_2026-12-01.log](file:///k:/NLP/logs/queue_2026-12-01.log#L17), [train_qwen3_4b_oversample_s42.log](file:///k:/NLP/logs/train_qwen3_4b_oversample_s42.log#L10), [run.json](file:///k:/NLP/runs/qwen3_4b_qlora_en_hi_bn_oversample_s42_20261201-030642_7c4d23/run.json#L312-L407)):
  - **`dhoroni_bn` (`473` rows):** Macro-F1 `0.3267` (Weighted-F1 `0.5015`), `AGAINST` recall `0.0000` (`0/30`), `FAVOUR` recall `0.8593`, `NONE` recall `0.2023`.
  - **Duplicate `selection`/`final` timestamp again (`runs.jsonl` `#81` vs `#82`):** Both share `2026-11-30T22:43:40+00:00` even though `dhoroni_bn` ran `623.0` extra seconds (`4640.6 - 4017.64`).
- **Round L3 queued next:** `qwen3_4b_qlora_en_hi_bn_synth s42` started at `04:24:04` (`PID 13657`, [queue_2026-12-01.log](file:///k:/NLP/logs/queue_2026-12-01.log#L18-L19), [train_qwen3_4b_synth_s42.log](file:///k:/NLP/logs/train_qwen3_4b_synth_s42.log#L1-L3)), loading `{'hi': 2533, 'bn': 2533, 'en': 2233}` (`clean_text changed 1` row in `synth_bn.csv`).
- **New Claude edits / habits:** None in this window (open Check #1–#6, #24 defects remain open).



---

## Check #30 — `2026-12-01 04:44` IST (Delta since `04:24:39`: `3` added, `1` modified runtime checkpoint/log files, `0` removed, `0` new `runs.jsonl` records)

### Changes Observed
- **Runtime training progress only (no Claude code, config, test, or doc edits):** Queued Round `L3` (`qwen3_4b_qlora_en_hi_bn_synth s42`, `cfc0b2`, [qwen3_4b_qlora_en_hi_bn_synth.yaml](file:///k:/NLP/configs/llm/qwen3_4b_qlora_en_hi_bn_synth.yaml#L1-L56)) saved its first LoRA adapter checkpoint (`adapter/adapter_model.safetensors`, [adapter_config.json](file:///k:/NLP/runs/qwen3_4b_qlora_en_hi_bn_synth_s42_20261201-042412_cfc0b2/adapter/adapter_config.json#L1-L52), and [README.md](file:///k:/NLP/runs/qwen3_4b_qlora_en_hi_bn_synth_s42_20261201-042412_cfc0b2/adapter/README.md)) and flushed one PEFT vocabulary `UserWarning` to [train_qwen3_4b_synth_s42.log](file:///k:/NLP/logs/train_qwen3_4b_synth_s42.log#L1-L5).
- **Reporting cross-check (`L3` vs `B1`/`B2`):** Unlike `class_weighted` and `oversample` in Check #24, [results.py](file:///k:/NLP/src/stance/results.py#L206-L219) (`train_of()`) checks `cfg.get("extra_train") or cfg.get("synthetic_files")`, so `L3` is already set up to label as `en+hi+bn+synth` once logged.
- **New flaws / habits:** None in this window (Claude made zero edits; previously logged Check #1–#6 and #24 defects remain open).



---

## Check #32 — `2026-12-01 04:54` IST (Delta since `04:44:49`: `0` added, `4` modified runtime checkpoint/log files, `0` removed, `0` new `runs.jsonl` records)

### Changes Observed
- **Runtime training progress only (no Claude code, config, test, or doc edits):** Queued Round `L3` (`qwen3_4b_qlora_en_hi_bn_synth s42`, `cfc0b2`) saved its 2nd LoRA adapter checkpoint ([adapter_model.safetensors](file:///k:/NLP/runs/qwen3_4b_qlora_en_hi_bn_synth_s42_20261201-042412_cfc0b2/adapter/adapter_model.safetensors), [adapter_config.json](file:///k:/NLP/runs/qwen3_4b_qlora_en_hi_bn_synth_s42_20261201-042412_cfc0b2/adapter/adapter_config.json), [adapter/README.md](file:///k:/NLP/runs/qwen3_4b_qlora_en_hi_bn_synth_s42_20261201-042412_cfc0b2/adapter/README.md)), appending a 2nd PEFT vocabulary `UserWarning` to [train_qwen3_4b_synth_s42.log](file:///k:/NLP/logs/train_qwen3_4b_synth_s42.log#L1-L7).
- **New flaws / habits:** None in this window (Claude made zero edits; open Check #1–#6 and #24 defects remain open).



---

## Check #37 — `2026-12-01 05:16` IST (Delta since `04:54:23`: `0` added, `4` modified runtime checkpoint/log files, `0` removed, `0` new `runs.jsonl` records)

### Changes Observed
- **Runtime training progress only (no Claude code, config, test, or doc edits):** Queued Round `L3` (`qwen3_4b_qlora_en_hi_bn_synth s42`, `cfc0b2`) saved its 3rd LoRA adapter checkpoint ([adapter_model.safetensors](file:///k:/NLP/runs/qwen3_4b_qlora_en_hi_bn_synth_s42_20261201-042412_cfc0b2/adapter/adapter_model.safetensors), [adapter_config.json](file:///k:/NLP/runs/qwen3_4b_qlora_en_hi_bn_synth_s42_20261201-042412_cfc0b2/adapter/adapter_config.json), [adapter/README.md](file:///k:/NLP/runs/qwen3_4b_qlora_en_hi_bn_synth_s42_20261201-042412_cfc0b2/adapter/README.md)), appending a 3rd PEFT vocabulary `UserWarning` to [train_qwen3_4b_synth_s42.log](file:///k:/NLP/logs/train_qwen3_4b_synth_s42.log#L1-L9).
- **New flaws / habits:** None in this window (Claude made zero edits; open Check #1–#6 and #24 defects remain open).



---

## Check #38 — `2026-12-01 05:24` IST (Delta since `05:17:01`: `2` added, `5` modified runtime run/log files, `0` removed, `1` new `runs.jsonl` record `#83`)

### Runtime Results & Observations (no Claude code/config/test/doc edits in this window)
- **Round L3 selection stage logged (`ml_pipeline/runs.jsonl` `#83`):** [qwen3_4b_qlora_en_hi_bn_synth_s42_20261201-042412_cfc0b2](file:///k:/NLP/runs/qwen3_4b_qlora_en_hi_bn_synth_s42_20261201-042412_cfc0b2/run.json#L1-L358) finished `457/457` steps (`evals: 5`, `best_step: 457`, `wall_time_s: 3403.06`, `train_time_s: 3082.97`, `431.5 tok/s`, peak `3,535.1 MiB`, `oom_retries: 0`, `nonfinite_losses: 0`, `truncated: {"train": 1, "dev": 0}`) and logged [runs.jsonl](file:///k:/NLP/ml_pipeline/runs.jsonl#L83) `record_stage: "selection"` while `dev_slices_pending: ["dhoroni_bn"]` scores (see [train_qwen3_4b_synth_s42.log](file:///k:/NLP/logs/train_qwen3_4b_synth_s42.log#L1-L11) and [dev_predictions.csv](file:///k:/NLP/runs/qwen3_4b_qlora_en_hi_bn_synth_s42_20261201-042412_cfc0b2/dev_predictions.csv)):
  - **Dev Macro-F1:** **`0.7107`** (`0.710727`, below `L1` 3-seed mean `0.7217`, `L1 s42` `0.7244`, `B1` `0.7176`, and acceptance threshold `> 0.7357`; marginally above `B2` `0.7084`), Weighted-F1 `0.7327`, Bal. acc `0.7193`, Acc `0.7261`.
  - **Class recalls:** `FAVOUR 0.6933` (`208/300`, prec `0.8966`, F1 `0.7820`, `86` misclassified as `NONE`), **`AGAINST 0.6533`** (`49/75`, prec `0.7000`, F1 `0.6759`, `21` misclassified as `NONE` — tied with `B2` below `L1 s42` `0.6800` / mean `0.7022`), `NONE 0.8111` (`146/180`, prec `0.5771`, F1 `0.6744`, `107` positive examples collapsed into `NONE`).
  - **Per-language divergence (`en` up, `hi`/`bn` regressed at final step):** Overall `en` jumped to `0.8297` at step `457` (up from `0.7762` at step `420`), which masked late-step regressions on both Indic dev slices that `synth_hi.csv` + `synth_bn.csv` were meant to improve (`hi`: `0.6789 -> 0.6684`, below `B2` `0.6761`; `bn`: `0.6391 -> 0.6343`, below `B1` `0.6486` and `B2` `0.6614`).
- **New Claude edits / habits:** None in this window (Claude made zero edits; open Check #1–#6 and #24 defects remain open).



---

## Check #40 — `2026-12-01 05:34` IST (Delta since `05:24:40`: `18` added, `4` modified runtime queue/run/log files, `0` removed, `2` new `runs.jsonl` records `#84`–`#85`)

### Runtime Results & Observations (no Claude code/config/test/doc edits in this window)
- **Round L3 completed cleanly (`rc=0` at `05:30:57`, `ml_pipeline/runs.jsonl` `#84` `stage: "final"`):** `qwen3_4b_qlora_en_hi_bn_synth_s42_20261201-042412_cfc0b2` finished `dhoroni_bn` scoring (`wall_time_s: 4003.67`, peak `5,063.35 MiB`, [queue_2026-12-01.log](file:///k:/NLP/logs/queue_2026-12-01.log#L20), [train_qwen3_4b_synth_s42.log](file:///k:/NLP/logs/train_qwen3_4b_synth_s42.log#L12), [run.json](file:///k:/NLP/runs/qwen3_4b_qlora_en_hi_bn_synth_s42_20261201-042412_cfc0b2/run.json#L345-L424)):
  - **`dhoroni_bn` (`473` rows):** Macro-F1 **`0.3834`** (`+0.0551` over `B1` `0.3283`, `+0.0567` over `B2` `0.3267`), Weighted-F1 `0.5627`, Bal. acc `0.3950`, Acc `0.5899`. The gain came from `NONE` recall (`0.4220`, `73/173` vs `B1` `0.2254` and `B2` `0.2023`) and `FAVOUR` recall (`0.7630`, `206/270`), while **`AGAINST` recall remained `0.0000` (`0/30`!)** (`confusion`: `[[206, 1, 63], [20, 0, 10], [99, 1, 73]]`), and **`426/473` (`90.1%`) `dhoroni_bn` articles were truncated** (`truncated: {"train": 1, "dev": 0, "dhoroni_bn": 426}`).
  - **Duplicate `selection`/`final` timestamp bug again (`runs.jsonl` `#83` vs `#84`):** Both lines share `2026-11-30T23:50:55+00:00` ([runs.jsonl](file:///k:/NLP/ml_pipeline/runs.jsonl#L83-L84)) even though `dhoroni_bn` took `600.61` extra seconds (`4003.67 - 3403.06`).
- **Gemma-3-4B queue advanced (`logs/queue_2026-12-01.log` `L21-28`):**
  1. **`gemma_probe` passed (`rc=0` at `05:32:15`):** [gemma_probe.log](file:///k:/NLP/logs/gemma_probe.log#L1-L52) confirmed `gemma3_4b_qlora_en_hi_bn.yaml` (`text_only: true`, `batch_size: 2`, `eval_batch_size: 2`, `29,802,496` trainable params) fits on the `6,140.5 MiB` GPU (`3,549.9 MiB` train peak, `3,438.0 MiB` infer peak, `3,994.0 MiB` max reserved; est. `2,354 s` / run).
  2. **`gemma_zeroshot_smoke` passed (`rc=0` at `05:32:46`):** `--limit 30` under `runs/smoke/` ([gemma_zeroshot_smoke.log](file:///k:/NLP/logs/gemma_zeroshot_smoke.log#L1-L3), [smoke run.json](file:///k:/NLP/runs/smoke/gemma3_4b_zeroshot_s42_20261201-053234_b83229/run.json#L1-L252)): `439` non-text checkpoint tensors unloaded via `text_only: true`; dev Macro-F1 `0.5905`, `dhoroni_bn` `0.3221` (`truncated: 1`).
  3. **`gemma3_4b_zeroshot` selection logged (`ml_pipeline/runs.jsonl` `#85`):** [run.json](file:///k:/NLP/runs/gemma3_4b_zeroshot_s42_20261201-053305_9070e8/run.json#L1-L185) scored the `555`-row selection dev (`dev_Macro-F1`: **`0.6071`**, Weighted-F1 `0.6316`, Bal. acc `0.6356`, Acc `0.6252`, `label_mass_mean: 1.0`, `truncated: {"dev": 0}`, `46.02 s`, `1,451.5 tok/s`, peak `2,944.5 MiB`; recalls `FAVOUR 0.6033`, `AGAINST 0.6533`, `NONE 0.6500`; slices `en 0.6649`, `hi 0.5849`, `bn 0.5658`) while `dev_slices_pending: ["dhoroni_bn"]` scores ([gemma_zeroshot.log](file:///k:/NLP/logs/gemma_zeroshot.log#L1)).
- **Minor sync note for upcoming report regen:** [configs/results.yaml](file:///k:/NLP/configs/results.yaml#L46-L53) (`display_names`) has entries for `qwen3-4b-instruct-2507` and `qwen3-8b` but not `gemma-3-4b-it`, so `results.py` will print raw lowercase `gemma-3-4b-it` in tables unless added.
- **New Claude edits / habits:** None in this window (open Check #1–#6 and #24 defects remain open).



---

## Check #41 — `2026-12-01 05:36` IST (Delta since `05:34:58`: `6` added, `4` modified runtime queue/run/log files, `0` removed, `1` new `runs.jsonl` record `#86`)

### Runtime Results & Observations (no Claude code/config/test/doc edits in this window)
- **`gemma3_4b_zeroshot` completed cleanly (`rc=0` at `05:36:21`, `ml_pipeline/runs.jsonl` `#86` `stage: "final"`):** `gemma3_4b_zeroshot_s42_20261201-053305_9070e8` finished `dhoroni_bn` scoring (`wall_time_s: 194.93`, `2,078.5 tok/s`, peak `3,268.0 MiB` / `3,346.0 MiB` reserved, [queue_2026-12-01.log](file:///k:/NLP/logs/queue_2026-12-01.log#L27-L29), [gemma_zeroshot.log](file:///k:/NLP/logs/gemma_zeroshot.log#L1-L2), [run.json](file:///k:/NLP/runs/gemma3_4b_zeroshot_s42_20261201-053305_9070e8/run.json#L160-L251)):
  - **`dhoroni_bn` (`473` rows):** Macro-F1 **`0.3889`** (higher than `B1` `0.3283`, `B2` `0.3267`, and `L3` `0.3834`), Weighted-F1 `0.5665`, Bal. acc `0.3993`, Acc `0.5877`; `NONE` recall `0.4682` (`81/173`), `FAVOUR` recall `0.7296` (`197/270`), **`AGAINST` recall `0.0000` (`0/30`)** (`confusion`: `[[197, 3, 70], [20, 0, 10], [91, 1, 81]]`), `truncated: {"dev": 0, "dhoroni_bn": 60}`.
  - **Duplicate `selection`/`final` timestamp bug confirmed in `llm_eval.py` too (`runs.jsonl` `#85` vs `#86`):** Both rows carry the exact same `timestamp: "2026-12-01T00:03:51+00:00"` ([runs.jsonl](file:///k:/NLP/ml_pipeline/runs.jsonl#L85-L86)) even though `dhoroni_bn` ran `148.91` extra seconds (`194.93 - 46.02`), showing the frozen-timestamp flaw affects both `llm_eval.py` and `train_qlora.py`.
- **`gemma_qlora_smoke` started (`05:36:21`, `PID 13961`):** `--limit 48` smoke run (`1a2bf4`, `{'en': 16, 'bn': 16, 'hi': 16}`, `dev: 48`, `dhoroni_bn: 48`, [queue_2026-12-01.log](file:///k:/NLP/logs/queue_2026-12-01.log#L30-L31), [gemma_qlora_smoke.log](file:///k:/NLP/logs/gemma_qlora_smoke.log#L1-L3)).
- **New Claude edits / habits:** None in this window (open Check #1–#6 and #24 defects remain open).



---

## Check #42 — `2026-12-01 05:44` IST (Delta since `05:37:01`: `11` added, `3` modified runtime smoke/training/queue files, `0` removed, `0` new `ml_pipeline/runs.jsonl` records)

### Runtime Progress & Observations (no Claude code/config/test/doc edits in this window)
- **`gemma_qlora_smoke` passed (`rc=0` at `05:37:19`, `1a2bf4`):** Isolated `--limit 48` smoke run ([gemma_qlora_smoke.log](file:///k:/NLP/logs/gemma_qlora_smoke.log#L1-L6), [smoke run.json](file:///k:/NLP/runs/smoke/gemma3_4b_qlora_en_hi_bn_s42_20261201-053628_1a2bf4/run.json#L1-L349)) completed `3/3` steps (`wall_time_s: 49.62`, `train_time_s: 15.37`, `386.1 tok/s`, peak `3,511.1 MiB` / `3,664.0 MiB` reserved, `skipped_updates: 0`, `nonfinite_losses: 0`, `oom_retries: 0`; smoke dev Macro-F1 `0.4883`, `dhoroni_bn` `0.3148`; isolated in `runs/smoke/runs.jsonl`).
- **Full `train_gemma3_4b_s42` started (`05:37:19`, `PID 13967`):** `gemma3_4b_qlora_en_hi_bn s42` (`e5529a`, [gemma3_4b_qlora_en_hi_bn.yaml](file:///k:/NLP/configs/llm/gemma3_4b_qlora_en_hi_bn.yaml#L1-L59)) launched from [queue_2026-12-01.log](file:///k:/NLP/logs/queue_2026-12-01.log#L32-L34) and [train_gemma3_4b_s42.log](file:///k:/NLP/logs/train_gemma3_4b_s42.log#L1-L2) (`{'en': 2233, 'hi': 2233, 'bn': 2233}`, `dev: 555`, `dhoroni_bn: 473`; `439` non-text checkpoint tensors left unloaded via `text_only: true`).
- **New flaws / habits:** None in this window (Claude made zero edits; open Check #1–#6, #24, and #41 defects remain open).



---

## Check #44 — `2026-12-01 05:54` IST (Delta since `05:44:33`: `3` added, `1` modified runtime checkpoint/log files, `0` removed, `0` new `ml_pipeline/runs.jsonl` records)

### Changes Observed
- **Runtime training progress only (no Claude code, config, test, or doc edits):** Queued `gemma3_4b_qlora_en_hi_bn s42` (`e5529a`) saved its first LoRA adapter checkpoint ([adapter_model.safetensors](file:///k:/NLP/runs/gemma3_4b_qlora_en_hi_bn_s42_20261201-053727_e5529a/adapter/adapter_model.safetensors), [adapter_config.json](file:///k:/NLP/runs/gemma3_4b_qlora_en_hi_bn_s42_20261201-053727_e5529a/adapter/adapter_config.json#L1-L52), [adapter/README.md](file:///k:/NLP/runs/gemma3_4b_qlora_en_hi_bn_s42_20261201-053727_e5529a/adapter/README.md)) and appended one PEFT vocabulary `UserWarning` to [train_gemma3_4b_s42.log](file:///k:/NLP/logs/train_gemma3_4b_s42.log#L1-L4).
- **New flaws / habits:** None in this window (Claude made zero edits; open Check #1–#6, #24, and #41 defects remain open).



---

## Check #45 — `2026-12-01 05:56` IST (Delta since `05:54:23`: `0` added, `4` modified runtime checkpoint/log files, `0` removed, `0` new `ml_pipeline/runs.jsonl` records)

### Changes Observed
- **Runtime training progress only (no Claude code, config, test, or doc edits):** Queued `gemma3_4b_qlora_en_hi_bn s42` (`e5529a`) saved its 2nd LoRA adapter checkpoint ([adapter_model.safetensors](file:///k:/NLP/runs/gemma3_4b_qlora_en_hi_bn_s42_20261201-053727_e5529a/adapter/adapter_model.safetensors), [adapter_config.json](file:///k:/NLP/runs/gemma3_4b_qlora_en_hi_bn_s42_20261201-053727_e5529a/adapter/adapter_config.json), [adapter/README.md](file:///k:/NLP/runs/gemma3_4b_qlora_en_hi_bn_s42_20261201-053727_e5529a/adapter/README.md)), appending a 2nd PEFT vocabulary `UserWarning` to [train_gemma3_4b_s42.log](file:///k:/NLP/logs/train_gemma3_4b_s42.log#L1-L6).
- **New flaws / habits:** None in this window (Claude made zero edits; open Check #1–#6, #24, and #41 defects remain open).



---

## Check #49 — `2026-12-01 06:16` IST (Delta since `05:56:55`: `2` added, `5` modified runtime run/log files, `0` removed, `1` new `runs.jsonl` record `#87`)

### Runtime Results & Observations (no Claude code/config/test/doc edits in this window)
- **`gemma3_4b_qlora_en_hi_bn s42` selection stage logged (`ml_pipeline/runs.jsonl` `#87`):** [run.json](file:///k:/NLP/runs/gemma3_4b_qlora_en_hi_bn_s42_20261201-053727_e5529a/run.json#L1-L318) finished `419/419` steps (`evals: 4`, `best_step: 419`, `wall_time_s: 2290.36`, `train_time_s: 2062.33`, `394.6 tok/s`, peak `3,557.69 MiB` / `3,744.0 MiB` reserved, `oom_retries: 0`, `nonfinite_losses: 0`, `skipped_updates: 0`, `truncated: {"train": 0, "dev": 0}`, `label_mass_mean: 0.9982`) and logged [runs.jsonl](file:///k:/NLP/ml_pipeline/runs.jsonl#L87) `record_stage: "selection"` while `dev_slices_pending: ["dhoroni_bn"]` scores (see [train_gemma3_4b_s42.log](file:///k:/NLP/logs/train_gemma3_4b_s42.log#L1-L8) and [dev_predictions.csv](file:///k:/NLP/runs/gemma3_4b_qlora_en_hi_bn_s42_20261201-053727_e5529a/dev_predictions.csv)):
  - **Dev Macro-F1:** **`0.7432`** (`0.743244` — clears the `> 0.7357` acceptance bar and beats `L1` 3-seed mean `0.7217`, `L1 s42` `0.7244`, `B1` `0.7176`, `B2` `0.7084`, `L3` `0.7107`, and `gemma3_4b_zeroshot` `0.6071`), Weighted-F1 `0.7664`, Bal. acc `0.7522`, Acc `0.7604`.
  - **Per-class breakdown (`555` rows):** `FAVOUR` prec `0.9109` / rec `0.7500` (`225/300`) / F1 `0.8227`, `AGAINST` prec `0.7162` / rec **`0.7067`** (`53/75`) / F1 `0.7114`, `NONE` prec `0.6154` / rec `0.8000` (`144/180`) / F1 `0.6957`.
  - **Per-language dev Macro-F1:** `en 0.8080`, **`hi 0.7313`**, **`bn 0.6913`** (both Indic slices rose sharply vs all prior Qwen3-4B rounds).
- **New Claude edits / habits:** None in this window (open Check #1–#6, #24, and #41 issues — plus missing `gemma-3-4b-it` in [configs/results.yaml](file:///k:/NLP/configs/results.yaml#L46-L53) — remain open).



---

## Check #50 — `2026-12-01 06:24` IST (Delta since `06:17:05`: `46` added, `9` modified runtime/calibration/report/doc files, `0` removed, `11` new `runs.jsonl` records `#88`–`#98`)

### Runtime Results & Post-Reset Claude Activity
- **Gemma-3-4B QLoRA `s42` finalized & GPU queue 1 finished (`rc=0` at `06:18:40`, `ml_pipeline/runs.jsonl` `#88`):** `e5529a` completed `dhoroni_bn` scoring (`0.3451`, Weighted-F1 `0.5198`, Bal. acc `0.3646`, Acc `0.5687`, `FAVOUR 0.8222`, `NONE 0.2717`, **`AGAINST 0.0000` (`0/30`)**, `truncated: {"train": 0, "dev": 0, "dhoroni_bn": 60}`, `wall_time_s: 2471.52`, [train_gemma3_4b_s42.log](file:///k:/NLP/logs/train_gemma3_4b_s42.log#L9), [run.json](file:///k:/NLP/runs/gemma3_4b_qlora_en_hi_bn_s42_20261201-053727_e5529a/run.json#L290-L384)).
- **Queue 2 started `LoRA+ s42` retry (`06:19:02`, `PID 14196`):** Launched [runs/qwen3_4b_qlora_en_hi_bn_loraplus_s42_20261201-061910_69cf0d](file:///k:/NLP/runs/qwen3_4b_qlora_en_hi_bn_loraplus_s42_20261201-061910_69cf0d/llm_config.yaml) ([queue_2026-12-01.log](file:///k:/NLP/logs/queue_2026-12-01.log#L35-L38), [train_qwen3_4b_loraplus_s42_retry.log](file:///k:/NLP/logs/train_qwen3_4b_loraplus_s42_retry.log#L1)).
- **`10` new `calibrated` records logged (`#89`–`#98` in `ml_pipeline/runs.jsonl`):** `scripts/calibrate_runs.py` calibrated the `5` newly completed runs (`B1`, `B2`, `L3`, `Gemma zeroshot`, `Gemma QLoRA`; `10` total under `runs/calibrated/`). On `temperature+bias`: `B1` (`d1bbd7`) jumped `0.7176 -> 0.7401` (`+0.0225`, `AGAINST -1.00`, `NONE -0.80`; `dhoroni_bn` dropped `0.3283 -> 0.3031`), whereas `Gemma QLoRA` (`0.7432 -> 0.7227`), `L3` (`0.7107 -> 0.6830`), and `Gemma zeroshot` (`0.6071 -> 0.5889`) all dropped; `B2` (`7c4d23`) moved `0.7084 -> 0.7138` ([ml_pipeline/results.md](file:///k:/NLP/ml_pipeline/results.md#L46-L61)).
- **Claude resumed after quota reset (`~02:30`–`06:10` IST, [PIPELINE.md](file:///k:/NLP/ml_pipeline/PIPELINE.md#L191-L199)):** Regenerated `ml_pipeline/results.md`, `docs/paper/tables/main_results.{md,tex}`, and `ml_pipeline/figures/12_dev_macro_f1.png` (`98` records read) and re-launched workflow agents.

### New / Manifested Defects Confirmed Live
1. **Check #24 table collision + misreported `8,586` row count materialized in paper tables** (`OPEN` / `REALIZED LIVE`)
   - **Location:** [docs/paper/tables/main_results.md](file:///k:/NLP/docs/paper/tables/main_results.md#L24-L26,L49-L51), [docs/paper/tables/main_results.tex](file:///k:/NLP/docs/paper/tables/main_results.tex#L32-L34,L71-L73), [ml_pipeline/results.md](file:///k:/NLP/ml_pipeline/results.md#L26-L28)
   - **Flaw:** Regenerating tables without fixing `src/stance/results.py` (`method_of()`, `train_of()`) and `train.py` produced **three identical-looking rows** labeled `Qwen3-4B-Instruct-2507 | QLoRA LoRA | en+hi+bn (6699)` with conflicting numbers (`0.722 +- 0.010`, `0.718`, `0.708`) in paper tables that have no `config_id` column (`L1`, `B1 _cw`, `B2 _oversample`), and still prints `6699` instead of `B2`'s `8,586` trained rows.
2. **Unformatted lowercase `gemma-3-4b-it` in paper tables & alphabetical model scrambling + clipped axis text in `12_dev_macro_f1.png`** (`OPEN` / `REALIZED LIVE`)
   - **Location:** [configs/results.yaml](file:///k:/NLP/configs/results.yaml#L46-L53), [main_results.md](file:///k:/NLP/docs/paper/tables/main_results.md#L20,L23,L45,L48), [main_results.tex](file:///k:/NLP/docs/paper/tables/main_results.tex#L26,L31,L65,L70), [12_dev_macro_f1.png](file:///k:/NLP/ml_pipeline/figures/12_dev_macro_f1.png)
   - **Flaw:** `gemma-3-4b-it` is absent from `display_names`, so both paper tables render raw lowercase `gemma-3-4b-it` alongside capitalized `Qwen3-4B-Instruct-2507`; meanwhile, regenerated `12_dev_macro_f1.png` still sorts alphabetically by raw model string instead of `family_order`, placing `gemma3_4b_qlora` (`0.743`) and `gemma3_4b_zeroshot` (`0.607`) between `mbert_en_only` (`0.487`) and `muril_en_hi_bn` (`0.650`) and slightly clipping `1` in bottom label `none when n=1`.
3. **`docs/paper/tables/main_results_ieee.tex` now stale vs regenerated `main_results.tex`** (`OPEN`)
   - **Location:** [docs/paper/tables/main_results_ieee.tex](file:///k:/NLP/docs/paper/tables/main_results_ieee.tex#L5,L37-L42)
   - **Flaw:** Hand-synced IEEE table still says `77 records read` and leaves `\textbf{[PENDING: ...]}` placeholders for `B1`, `B2`, `L3`, `Gemma zeroshot`, and `Gemma QLoRA` after `make_report.py` updated `main_results.tex` (`98 records read`).
4. **Same-second `selection`/`final` timestamp bug repeated on `Gemma QLoRA` (`#87` vs `#88`)** (`OPEN`)
   - **Location:** [ml_pipeline/runs.jsonl](file:///k:/NLP/ml_pipeline/runs.jsonl#L87-L88)
   - **Flaw:** Both lines share `timestamp: "2026-12-01T00:45:37+00:00"` despite `181.16` extra seconds of `dhoroni_bn` scoring (`2471.52 - 2290.36`).
5. **Pre-existing code/test/paper defects still unfixed across regen** (`OPEN`): Claude regenerated tables and restarted workflow agents ([PIPELINE.md](file:///k:/NLP/ml_pipeline/PIPELINE.md#L199)) without fixing `results.py` / `test_llm_config.py::test_shipped_config_set_is_complete` / `report.py` orphans / `paper.tex` missing `README.md` ref (`Habit 5` + `Habit 9` + `Habit 11`).



---

## Check #51 — `2026-12-01 06:27` IST (Delta since `06:25:17`: `0` added, `7` modified code/config/test/table/figure files, `0` removed, `0` new `runs.jsonl` records)

### Fixes Verified (Check #24 & Check #40 display bugs resolved in `results.py` / `results.yaml`)
- **Fixed colliding `L1` / `B1` / `B2` table labels & `gemma-3-4b-it` display name:**
  - [configs/results.yaml](file:///k:/NLP/configs/results.yaml#L54) added `gemma-3-4b-it: Gemma-3-4B-it` under `display_names`.
  - [src/stance/results.py](file:///k:/NLP/src/stance/results.py#L186-L225) updated `method_of()` (`+ ", class-weighted CE"` when `class_weighted` is truthy) and `train_of()` (`oversample` uses `label_counts_trained` -> `en+hi+bn oversampled (6699 -> 8586)`).
  - [tests/test_results.py](file:///k:/NLP/tests/test_results.py#L150-L165) added `test_imbalance_ablations_are_labelled_apart_from_their_twin()`, and regenerated [docs/paper/tables/main_results.md](file:///k:/NLP/docs/paper/tables/main_results.md#L20-L53), [docs/paper/tables/main_results.tex](file:///k:/NLP/docs/paper/tables/main_results.tex#L26-L75), and [ml_pipeline/results.md](file:///k:/NLP/ml_pipeline/results.md#L22-L30) now distinguish `QLoRA LoRA, class-weighted CE`, `en+hi+bn oversampled (6699 -> 8586)`, and `Gemma-3-4B-it`.
- **Targeted pytest run (`tests/test_results.py tests/test_report.py tests/test_compare_runs.py tests/test_llm_config.py`):** **`1 failed, 159 passed in 9.10s`** (`test_results.py` `14/14`, `test_report.py` `18/18`, and `test_compare_runs.py` `8/8` passed; `test_llm_config.py::test_shipped_config_set_is_complete` STILL fails).

### Remaining & Newly Observed Defects After Patch
1. **Regenerated [ml_pipeline/figures/12_dev_macro_f1.png](file:///k:/NLP/ml_pipeline/figures/12_dev_macro_f1.png) still scrambled alphabetically & right-clipped** (`OPEN`)
   - **Location:** [src/stance/results.py](file:///k:/NLP/src/stance/results.py#L670), [ml_pipeline/figures/12_dev_macro_f1.png](file:///k:/NLP/ml_pipeline/figures/12_dev_macro_f1.png)
   - **Flaw:** `write_results()` still passes `aggregate(collected.main_records)` to `plot_dev_macro_f1()`, which sorts by lowercase `model` slug instead of `family_order` (placing `gemma3_4b_qlora` `0.743` and `gemma3_4b_zeroshot` `0.607` between `mbert_en_only` `0.487` and `muril_en_hi_bn` `0.650`) and clips `1` in the bottom x-axis label `none when n=1`.
2. **[tests/test_llm_config.py](file:///k:/NLP/tests/test_llm_config.py#L55-L56) still failing after another results fix** (`OPEN`)
   - **Location:** [tests/test_llm_config.py](file:///k:/NLP/tests/test_llm_config.py#L55-L56)
   - **Flaw:** `test_shipped_config_set_is_complete` still rejects `_cw.yaml` and `_oversample.yaml` (`1 failed, 159 passed in 9.10s`).
3. **Hand-synced [docs/paper/tables/main_results_ieee.tex](file:///k:/NLP/docs/paper/tables/main_results_ieee.tex#L5,L37-L42) still stale after 2nd table regen** (`OPEN`)
   - **Flaw:** Still displays `77 records read` and `[PENDING]` rows for all 5 finished runs while `main_results.tex` regenerated cleanly at `98 records read`.



---

## Checks #52–#53 — `2026-12-01 06:34`–`06:37` IST (Delta since `06:27:42`: `3` added, `40` modified code/deploy/stats/error/test/checkpoint files, `0` removed, `0` new `runs.jsonl` records)

### Progress & Fixes Verified
- **Fixed Check #2–#51 config test failure & formula-escape caller:** [tests/test_llm_config.py](file:///k:/NLP/tests/test_llm_config.py#L26-L30) added `_cw` and `_oversample` to `EXPECTED` / `IMBALANCE` / `SINGLE_SEED`, and [tests/test_submission_check.py](file:///k:/NLP/tests/test_submission_check.py#L216) added `escape=True` to `labels_csv()`.
- **Updated comparisons, error analysis & deploy stack:**
  - [src/stance/stats.py](file:///k:/NLP/src/stance/stats.py#L36-L55), [configs/stats.yaml](file:///k:/NLP/configs/stats.yaml#L11-L12), and [scripts/compare_runs.py](file:///k:/NLP/scripts/compare_runs.py) added `pooled_slices` (`hi+bn`), generating Pairs `9`–`14` in [ml_pipeline/comparisons.md](file:///k:/NLP/ml_pipeline/comparisons.md#L19-L24,L280-L430).
  - [configs/error_analysis.yaml](file:///k:/NLP/configs/error_analysis.yaml#L30-L34,L50-L66), [scripts/error_analysis.py](file:///k:/NLP/scripts/error_analysis.py), [ml_pipeline/error_analysis_tables.md](file:///k:/NLP/ml_pipeline/error_analysis_tables.md), [ml_pipeline/error_analysis.md](file:///k:/NLP/ml_pipeline/error_analysis.md#L20), and `ml_pipeline/figures/13_*.png` integrated `B1`, `B2`, `L3`, `Gemma QLoRA`, and `Gemma zeroshot`.
  - [src/stance/serve.py](file:///k:/NLP/src/stance/serve.py#L125-L319), [src/stance/serve_api.py](file:///k:/NLP/src/stance/serve_api.py#L55-L231), [deploy/modal_app.py](file:///k:/NLP/deploy/modal_app.py#L181-L266), [deploy/engine.py](file:///k:/NLP/deploy/engine.py#L205-L208), and [deploy/preflight.py](file:///k:/NLP/deploy/preflight.py#L38-L50) hardened strict CSV parsing, OWASP formula-ID escaping, atomic `asyncio.Lock` admission (`ModalStore` / `ModalRunner` + `web_max_containers == 1`), `DELETE /jobs/{job_id}` cancellation, and removed duplicate `n_tokens()` (`Check #5`).
- **Runtime GPU progress:** Queued `train_qwen3_4b_loraplus_s42_retry` (`69cf0d`) saved its 1st LoRA adapter checkpoint (`adapter/adapter_model.safetensors`, [adapter_config.json](file:///k:/NLP/runs/qwen3_4b_qlora_en_hi_bn_loraplus_s42_20261201-061910_69cf0d/adapter/adapter_config.json), [adapter/README.md](file:///k:/NLP/runs/qwen3_4b_qlora_en_hi_bn_loraplus_s42_20261201-061910_69cf0d/adapter/README.md)) and flushed one PEFT vocabulary `UserWarning` to [train_qwen3_4b_loraplus_s42_retry.log](file:///k:/NLP/logs/train_qwen3_4b_loraplus_s42_retry.log#L1-L3).
- **Targeted pytest runs after the latest edits:**
  - Including `tests/test_serve_api.py`: **aborted at collection (`1 error in 7.75s`)** due to `ImportError` in `test_serve_api.py`.
  - Excluding `tests/test_serve_api.py` (`test_stats`, `test_compare_runs`, `test_error_analysis`, `test_submission_check`, `test_serve`, `test_deploy_engine`, `test_deploy_files`, `test_submission`, `test_llm_config`): **`3 failed, 306 passed, 5 skipped in 21.67s`** (`test_stats`, `test_compare_runs`, `test_error_analysis`, `test_submission_check`, `test_deploy_engine`, `test_deploy_files`, `test_submission`, and `test_llm_config` all passed cleanly; all `3` failures are in `tests/test_serve.py`).

### Bugs & Unresolved Defects Observed
1. **`tests/test_serve_api.py` crashes test collection after `serve_api.py` refactor** (`OPEN` / `NEW`)
   - **Location:** [src/stance/serve_api.py](file:///k:/NLP/src/stance/serve_api.py#L55-L83,L206), [tests/test_serve_api.py](file:///k:/NLP/tests/test_serve_api.py#L20,L30-L56,L163-L188)
   - **Flaw:** Refactored `JobBackend`/`JobPoll` into `JobStore` + `JobRunner` + `CallState` (`DELETE /jobs/{job_id}`, `id_bytes`-sized job IDs, `filename="labels.csv"`) without updating `tests/test_serve_api.py`, causing `ImportError: cannot import name 'JobPoll' from 'stance.serve_api'` and blocking suite runs that collect it (alongside stale `FakeJobs`, `"fc-job1"` short IDs, and `"{job}_labels.csv"` assertions).
2. **`tests/test_serve.py` fails 3 tests (+ latent 4th failure) after `serve.py` signature changes** (`OPEN` / `NEW`)
   - **Location:** [src/stance/serve.py](file:///k:/NLP/src/stance/serve.py#L154-L158,L266-L278,L309-L312), [tests/test_serve.py](file:///k:/NLP/tests/test_serve.py#L164,L208,L211,L227)
   - **Flaw:** `find_column()` now returns `int` (`0`, breaking `== "ID"` at `L164`), `labels_csv()` and `details_csv()` now require keyword-only `escape: bool` (failing `TypeError` at `L208`, with latent `TypeError` at `L211`), and `valid_job_id()` now requires `id_bytes: int` plus exact `job_id_length(id_bytes)` (failing `TypeError` at `L227` and incompatible with `"fc-01ABCdef"`).
3. **`deploy/web` reload key `401` and localhost-blocking CSP still present after `app.js` edit** (`OPEN`)
   - **Location:** [deploy/web/app.js](file:///k:/NLP/deploy/web/app.js#L263-L272), [deploy/web/index.html](file:///k:/NLP/deploy/web/index.html#L7)
   - **Flaw:** `app.js` added formula-escape counts, reload messaging, and `deleteJob()`, yet `#job=` hash reload (`L270-271`) still fires `GET /jobs/{jobId}` before any access key is entered (`key` stays empty on reload -> `401`), and `index.html:7` still keeps `connect-src https://*.modal.run` blocking local API testing.
4. **Prior open defects untouched:** [12_dev_macro_f1.png](file:///k:/NLP/ml_pipeline/figures/12_dev_macro_f1.png) alphabetical ordering/clipping, stale [main_results_ieee.tex](file:///k:/NLP/docs/paper/tables/main_results_ieee.tex#L5,L37-L42), stale `paper.tex` (`README.md` / `\pending{8B local re-score}`), and duplicate `runs.jsonl` `selection`/`final` timestamps remain open.

---

## Check #54 — `2026-12-01 06:44`–`06:46` IST (Delta since `06:37`: `1` added, `13` modified, `0` removed, `0` new `runs.jsonl` records; snapshot `files=3082, runs=98`)

### Progress & Fixes Verified
- **Fixed Checks #52–#53 `test_serve_api.py` collection crash & `test_serve.py` failures (`task-1381`):** Patched [src/stance/serve.py](file:///k:/NLP/src/stance/serve.py), [src/stance/serve_api.py](file:///k:/NLP/src/stance/serve_api.py), [src/stance/submission_check.py](file:///k:/NLP/src/stance/submission_check.py), `tests/test_serve_api.py`, `tests/test_serve.py`, `tests/test_submission_check.py`, and `tests/test_deploy_files.py`. Targeted verification across all `8` edited/affected suites (`test_serve_api`, `test_serve`, `test_submission_check`, `test_deploy_files`, `test_deploy_engine`, `test_submission`, `test_llm_config`, `test_results`) passed **`340 passed, 5 skipped in 24.69s`** (`345` collected; `5` skipped in `tests/test_deploy_files.py`).
- **Inspected new/updated Gate C & deploy files:** Verified [docs/runbook_gate_c.md](file:///k:/NLP/docs/runbook_gate_c.md) (`245` lines), [deploy/README.md](file:///k:/NLP/deploy/README.md#L101-L300) (`L126` `torch 2.14.1+cu130` matches pinned `torch==2.14.1` in [deploy/requirements-modal.txt](file:///k:/NLP/deploy/requirements-modal.txt#L6)), and [src/stance/submission_check.py](file:///k:/NLP/src/stance/submission_check.py#L101-L279).
- **Runtime GPU progress:** Queued `train_qwen3_4b_loraplus_s42_retry` (`69cf0d`) saved its 2nd LoRA adapter checkpoint (`adapter/adapter_model.safetensors`, [adapter_config.json](file:///k:/NLP/runs/qwen3_4b_qlora_en_hi_bn_loraplus_s42_20261201-061910_69cf0d/adapter/adapter_config.json)) and logged progress in [train_qwen3_4b_loraplus_s42_retry.log](file:///k:/NLP/logs/train_qwen3_4b_loraplus_s42_retry.log#L1-L5).

### Bugs & Unresolved Defects Observed
1. **Future/guessed IST timestamps written into [docs/runbook_gate_c.md](file:///k:/NLP/docs/runbook_gate_c.md#L3,L57)** (`OPEN` / `NEW` — `Habit 8`)
   - **Location:** [docs/runbook_gate_c.md](file:///k:/NLP/docs/runbook_gate_c.md#L3,L57)
   - **Flaw:** Line `3` asserts `"Prepared 2026-12-01 (about 07:15 IST)"` and line `57` references `"until about 07:30 IST"`, both in the future when written prior to `06:44` IST.
2. **Lingering duplicate `base_id` in [deploy/make_smoke_csv.py](file:///k:/NLP/deploy/make_smoke_csv.py#L41-L42)** (`OPEN`)
   - **Location:** [deploy/make_smoke_csv.py](file:///k:/NLP/deploy/make_smoke_csv.py#L41-L42)
   - **Flaw:** Duplicate `base_id` entry remains in `deploy/make_smoke_csv.py:41-42` after updating the file in Check #54.
3. **Prior open defects untouched:** [deploy/web/app.js](file:///k:/NLP/deploy/web/app.js#L263-L272) `#job=` reload firing `GET /jobs/{jobId}` before key entry (`401`), [deploy/web/index.html](file:///k:/NLP/deploy/web/index.html#L7) `connect-src https://*.modal.run` blocking local API testing, [12_dev_macro_f1.png](file:///k:/NLP/ml_pipeline/figures/12_dev_macro_f1.png) alphabetical ordering/clipping, stale [main_results_ieee.tex](file:///k:/NLP/docs/paper/tables/main_results_ieee.tex#L5,L37-L42), stale `paper.tex` (`README.md` / `\pending{8B local re-score}`), and duplicate `runs.jsonl` `selection`/`final` timestamps remain open.

---

## Check #56 — `2026-12-01 06:54`–`06:56` IST (Delta since `06:46:10`: `3` added, `12` modified, `0` removed, `0` new `runs.jsonl` records; snapshot `files=3085, runs=98`)

### Progress & Fixes Verified
- **Independent CPU grading completed ([ml_pipeline/grading_2026-12-01.md](file:///k:/NLP/ml_pipeline/grading_2026-12-01.md#L1-L249)):** Recomputed Macro-F1, per-language Macro-F1, per-class recall, confusion matrices (`|diff| = 0` across all `10` new runs), and independent base-id bootstraps (`10,000` resamples); cleanly rejected `B1` (`0.7176`), `B2` (`0.7084`, noting `537` vs `419` steps confounded 1-change parity), `L3` (`0.7107`), and post-hoc `B1` calibration (`0.7401`); accepted `Gemma-3-4B QLoRA` (`0.7432`) only as a qualified base-model comparison row while keeping `Qwen3-8B` (`0.7591`) deployed (`0.7432 < 0.7451`); noted Rule 6 waiver and stale [main_results_ieee.tex](file:///k:/NLP/docs/paper/tables/main_results_ieee.tex#L5,L37-L42) (`L245`).
- **Paper figures expanded & deduplicated against `stance.results` ([scripts/paper_figures.py](file:///k:/NLP/scripts/paper_figures.py#L52-L53,L1-L1213), [configs/paper_figures.yaml](file:///k:/NLP/configs/paper_figures.yaml#L1-L214)):** Replaced duplicated `Check #5` `exclusion`/`Stat`/`stat` helpers with direct imports from `stance.results`, added `fig_imbalance.{png,pdf}`, and regenerated all `5` `fig_*` figures (`fig_data_balance`, `fig_main_results`, `fig_imbalance`, `fig_confusion_8b`, `fig_method`), [captions.md](file:///k:/NLP/docs/paper/figures/captions.md#L1-L9), and [fig_values.json](file:///k:/NLP/docs/paper/figures/fig_values.json#L1-L1017). Visual inspection of all `5` `.png` plots confirms clean rendering without clipping/overlaps.

### Bugs & Unresolved Defects Observed
1. **`build_data_balance` `zip(r.files, r.per_file)` silently drops half of hidden test row counts in [fig_values.json](file:///k:/NLP/docs/paper/figures/fig_values.json#L248-L251)** (`OPEN` / `NEW`)
   - **Location:** [scripts/paper_figures.py](file:///k:/NLP/scripts/paper_figures.py#L361-L362,L1024), [docs/paper/figures/fig_values.json](file:///k:/NLP/docs/paper/figures/fig_values.json#L242-L253)
   - **Flaw:** For `hidden_rows`, `balance_rows()` sets `r.files = (str(r["stats_file"]),)` (length `1`) while `r.per_file = tuple(hidden.values())` (`(500, 500)`, length `2`). `build_data_balance()` then computes `dict(zip(r.files, r.per_file))`, silently discarding the second language's count and emitting `"n": 1000` alongside `"per_file": {"data/processed/build_tables.stats.json": 500}` in `fig_values.json`.
2. **[docs/paper/paper.tex](file:///k:/NLP/docs/paper/paper.tex#L2,L111-L124,L191-L208,L238-L243) still unlinked from all `5` `fig_*` figures & full of stale `\pending{...}` / table references** (`OPEN` — `Habit 11`)
   - **Location:** [docs/paper/paper.tex](file:///k:/NLP/docs/paper/paper.tex#L2,L111,L113,L124,L191,L199,L206,L241)
   - **Flaw:** Even after regenerating `fig_data_balance`, `fig_main_results`, `fig_imbalance`, `fig_confusion_8b`, and `fig_method`, `paper.tex` includes none of them (`\includegraphics` still points only to old `figures/13_confusions.png`, `figures/13_cross_lingual.png`, and commented `figures/12_dev_macro_f1.png`), still inputs un-updated [main_results_ieee.tex](file:///k:/NLP/docs/paper/tables/main_results_ieee.tex#L5,L37-L42) (`L124`), still marks `B1`, `B2`, `L3`, `Gemma-3-4B` (zero-shot & QLoRA), and `8B local re-score on the 6 GB GPU` as `\pending{...}` (`L111, L113, L191`), and still references nonexistent `docs/paper/README.md` (`L2`).
3. **Zero unit tests for `1,213`-line [scripts/paper_figures.py](file:///k:/NLP/scripts/paper_figures.py#L1-L1213)** (`OPEN`)
   - **Location:** [scripts/paper_figures.py](file:///k:/NLP/scripts/paper_figures.py#L1-L1213), `tests/`
   - **Flaw:** Expanded from `774` to `1,213` lines (`+439` lines), yet searching all files under `tests/` yields `[]` references/tests (`test hits: []`), leaving bugs like `zip(r.files, r.per_file)` uncovered.
4. **Grader-noted comparison drift & prior open items untouched:** [ml_pipeline/comparisons.md](file:///k:/NLP/ml_pipeline/comparisons.md#L6,L19-L22) still grades `Single-seed rule` in Pairs `9–12` against `L1 s42` (`0.7244`) rather than the pre-registered `L1` mean (`0.7217`), as flagged by [grading_2026-12-01.md](file:///k:/NLP/ml_pipeline/grading_2026-12-01.md#L247); [deploy/make_smoke_csv.py](file:///k:/NLP/deploy/make_smoke_csv.py#L41-L42), [deploy/web/app.js](file:///k:/NLP/deploy/web/app.js#L263-L272), [deploy/web/index.html](file:///k:/NLP/deploy/web/index.html#L7), [docs/runbook_gate_c.md](file:///k:/NLP/docs/runbook_gate_c.md#L3,L57), [12_dev_macro_f1.png](file:///k:/NLP/ml_pipeline/figures/12_dev_macro_f1.png), and duplicate `runs.jsonl` `selection`/`final` timestamps remain open.

---

## Check #57 — `2026-12-01 06:56`–`06:58` IST (`task-494`; Delta across figure polish + new test suite: `9` modified + `1` new test file [tests/test_paper_figures.py](file:///k:/NLP/tests/test_paper_figures.py#L1-L359); snapshot `files=3086, runs=98`)

### Progress & Fixes Verified
- **Closed Check #56 `0`-test gap on `scripts/paper_figures.py` ([tests/test_paper_figures.py](file:///k:/NLP/tests/test_paper_figures.py#L1-L359)):** Added a `359`-line test module (`37` tests covering record filtering, aggregation, layout clipping/rotation overlap detection, and full integration build of all `5` figures). Re-ran `pytest -B -p no:cacheprovider tests/test_paper_figures.py`: **`37 passed in 6.71s`** (`0` skipped).
- **Polished `fig_method` & `fig_confusion_8b` layout ([scripts/paper_figures.py](file:///k:/NLP/scripts/paper_figures.py#L975-L1017), [configs/paper_figures.yaml](file:///k:/NLP/configs/paper_figures.yaml#L154,L184)):** Added `_check_clear()` (`L975-983`) box-clearance check and white-masked elbow label (`L1008-1009`) plus `single_seed_note()` (`L1014-1017`), widened `method.layout.lane_gap_in: 0.30` (`fig_method.png` now `7.16 x 2.42 in`), and compacted `confusion.height_in: 2.32` ([captions.md](file:///k:/NLP/docs/paper/figures/captions.md#L8-L9), [fig_values.json](file:///k:/NLP/docs/paper/figures/fig_values.json#L998-L1016)).
- **Runtime GPU progress:** Queued `train_qwen3_4b_loraplus_s42_retry` (`69cf0d`) saved its 3rd LoRA adapter checkpoint (`adapter/adapter_model.safetensors`, [train_qwen3_4b_loraplus_s42_retry.log](file:///k:/NLP/logs/train_qwen3_4b_loraplus_s42_retry.log#L1-L7)).

### Bugs & Unresolved Defects Observed
1. **Check #56 `fig_values.json` hidden-row truncation bug unguarded by `tests/test_paper_figures.py`** (`OPEN`)
   - **Location:** [scripts/paper_figures.py](file:///k:/NLP/scripts/paper_figures.py#L361-L362), `build_data_balance` (`L1024-1026`), [tests/test_paper_figures.py](file:///k:/NLP/tests/test_paper_figures.py#L336-L359), [fig_values.json](file:///k:/NLP/docs/paper/figures/fig_values.json#L242-L253)
   - **Flaw:** `test_real_config_builds_every_figure` asserts `fig_main_results` and `fig_confusion_8b` values but does not inspect `fig_data_balance.values["Test, AISoMe 2026"]`, so `dict(zip(r.files, r.per_file))` still drops half the test count (`"n": 1000` vs `"per_file": {"data/processed/build_tables.stats.json": 500}`) while `test_paper_figures.py` passes `37/37`.
2. **Prior open defects untouched:** [docs/paper/paper.tex](file:///k:/NLP/docs/paper/paper.tex#L2,L111-L124,L191-L208,L241) (unlinked from all `5` `fig_*` files, stale [main_results_ieee.tex](file:///k:/NLP/docs/paper/tables/main_results_ieee.tex#L5,L37-L42), stale `\pending{...}`, missing `docs/paper/README.md`), [ml_pipeline/comparisons.md](file:///k:/NLP/ml_pipeline/comparisons.md#L6,L19-L22) `Single-seed rule` reference, [deploy/make_smoke_csv.py](file:///k:/NLP/deploy/make_smoke_csv.py#L41-L42), [deploy/web/app.js](file:///k:/NLP/deploy/web/app.js#L263-L272) `#job=` reload `401`, [deploy/web/index.html](file:///k:/NLP/deploy/web/index.html#L7) CSP, [docs/runbook_gate_c.md](file:///k:/NLP/docs/runbook_gate_c.md#L3,L57), [12_dev_macro_f1.png](file:///k:/NLP/ml_pipeline/figures/12_dev_macro_f1.png), and duplicate `runs.jsonl` `selection`/`final` timestamps remain open.

---

## Check #60 — `2026-12-01 07:14`–`07:15` IST (`task-854`; Delta since `06:58:53`: `2` added, `7` modified, `0` removed, `1` new `runs.jsonl` record `#99`; snapshot `files=3088, runs=99`)

### Progress & Fixes Verified
- **Synced [docs/paper/paper.tex](file:///k:/NLP/docs/paper/paper.tex#L1-L227) & [docs/paper/tables/main_results_ieee.tex](file:///k:/NLP/docs/paper/tables/main_results_ieee.tex#L1-L62) (`Habit 11` paper drift largely resolved):**
  - Updated `main_results_ieee.tex` (`L1-62`, explicitly annotated `98 records read on 2026-12-01`) with `Gemma-3-4B-it` zero-shot (`0.607`), `B1` (`0.718`), `B2` (`0.708`), `L3` (`0.711`), `Gemma-3-4B-it` QLoRA (`0.743`), and `\pending{qwen3_4b_qlora_en_hi_bn_loraplus}`, matching [ml_pipeline/results.md](file:///k:/NLP/ml_pipeline/results.md#L11-L30) cell for cell at 3 decimals.
  - Updated `paper.tex` (`248 -> 227` lines) to include all `5` `fig_*.pdf` figures (`fig_data_balance.pdf` `L65`, `fig_method.pdf` `L82`, `fig_main_results.pdf` `L129`, `fig_imbalance.pdf` `L173`, `fig_confusion_8b.pdf` `L192`), removed the `6` stale `\pending{...}` tags for finished runs, verified `33` `\cite{...}` keys (`0` missing in [refs.bib](file:///k:/NLP/docs/paper/refs.bib#L1-L160)), and aligned runtime (`34 to 61 minutes`, `L217`) and bootstrap intervals (`tab:boot`, `L139-163`) with logged runs and [grading_2026-12-01.md](file:///k:/NLP/ml_pipeline/grading_2026-12-01.md).
- **`LoRA+ s42` retry completed training & dev selection (`69cf0d`, [runs.jsonl](file:///k:/NLP/ml_pipeline/runs.jsonl#L99), [run.json](file:///k:/NLP/runs/qwen3_4b_qlora_en_hi_bn_loraplus_s42_20261201-061910_69cf0d/run.json#L1-L319)):** Finished all `419` steps (`train_time_s = 2,718.59`, `wall_time_s = 2,973.08`, peak `3,509.64 MiB`, `439.4 tokens/s`); `dhoroni_bn` scoring is still pending (`dev_slices_pending: ["dhoroni_bn"]`, `record_stage: "selection"`).

### Bugs, Result Failures & Unresolved Defects Observed
1. **`LoRA+ s42` (`loraplus_lr_ratio: 16.0`) severely regresses on dev Macro-F1 (`0.6680`, `#99`)** (`LOGGED FAILURE`)
   - **Location:** [ml_pipeline/runs.jsonl](file:///k:/NLP/ml_pipeline/runs.jsonl#L99), [run.json](file:///k:/NLP/runs/qwen3_4b_qlora_en_hi_bn_loraplus_s42_20261201-061910_69cf0d/run.json#L162-L288)
   - **Finding:** With base `lr = 2e-4` (`3.2e-3` on LoRA-`B`), step `105` collapsed to majority-class `0.1633` across all `3` languages and converged only to **`0.6680`** dev Macro-F1 (`-0.0537` vs `L1` mean `0.7217`, well below acceptance `> 0.7357` and failing every guard: `hi 0.6268` [`-0.0554`], `bn 0.5645` [`-0.1077`], `FAVOUR` recall `0.6400` [`-0.0900`; `103` `FAVOUR->NONE`], `AGAINST` recall `0.6400` [`-0.0622`]). Note `paper.tex` (`L184, L210, L222`) and `main_results_ieee.tex:44` still mark `LoRA+` `\pending{...}` because `#99` landed right around their update and `dhoroni_bn` (`final`) is still running.
2. **Dangling [docs/paper/README.md](file:///k:/NLP/docs/paper/paper.tex#L2) & incomplete BibTeX / `\citeneeded` stubs still in `paper.tex` / `refs.bib`** (`OPEN` — `Habit 11`)
   - **Location:** [docs/paper/paper.tex](file:///k:/NLP/docs/paper/paper.tex#L2,L106-L110), [docs/paper/refs.bib](file:///k:/NLP/docs/paper/refs.bib#L12,L96-L103), `docs/paper/figures/{12_dev_macro_f1,13_*}.png`
   - **Flaw:** `paper.tex:2` and `refs.bib:12` still point to nonexistent `docs/paper/README.md`, `gemma3_2025` in `refs.bib:97-103` still lacks its `author` field, `mBERT`/`SMOTE`/`temperature scaling` remain `\citeneeded{...}`, and the superseded `12_*.png` / `13_*.png` files remain unlinked in `docs/paper/figures/`.
3. **Prior open defects untouched:** [scripts/paper_figures.py](file:///k:/NLP/scripts/paper_figures.py#L361-L362,L1024) (`zip(r.files, r.per_file)` truncation in [fig_values.json](file:///k:/NLP/docs/paper/figures/fig_values.json#L248-L251)), [ml_pipeline/comparisons.md](file:///k:/NLP/ml_pipeline/comparisons.md#L6,L19-L22) `Single-seed rule` reference, [deploy/make_smoke_csv.py](file:///k:/NLP/deploy/make_smoke_csv.py#L41-L42), [deploy/web/app.js](file:///k:/NLP/deploy/web/app.js#L263-L272) `#job=` reload `401`, [deploy/web/index.html](file:///k:/NLP/deploy/web/index.html#L7) CSP, [docs/runbook_gate_c.md](file:///k:/NLP/docs/runbook_gate_c.md#L3,L57), [12_dev_macro_f1.png](file:///k:/NLP/ml_pipeline/figures/12_dev_macro_f1.png), and duplicate `runs.jsonl` `selection`/`final` timestamps remain open.

---

## Check #61 — `2026-12-01 07:16`–`07:17` IST (`task-494`; Delta since `07:15:22`: `0` added, `1` modified [docs/paper/paper.tex](file:///k:/NLP/docs/paper/paper.tex#L1-L226), `0` removed, `0` new `runs.jsonl` records; snapshot `files=3088, runs=99`)

- **Prose tightening in [docs/paper/paper.tex](file:///k:/NLP/docs/paper/paper.tex#L1-L226) (`227 -> 226` lines):** Tightened phrasing across Abstract, Intro, Data, Method, Experimental Setup, Results, and Conclusion with no numeric or structural regressions.
- **Unresolved items unchanged from Check #60:** [docs/paper/README.md](file:///k:/NLP/docs/paper/paper.tex#L2) remains missing, `gemma3_2025` lacks authors (`refs.bib:97-103`), `\citeneeded` stubs remain, `LoRA+` (`#99` `0.6680`) is still `\pending` (`L111, L183, L209, L221`) while `dhoroni_bn` finishes, and all prior code/doc/web defects remain open.

---

## Check #62 — `2026-12-01 07:24`–`07:25` IST (`task-854`; Delta since `07:17:02`: `3` added, `8` modified, `0` removed, `1` new `runs.jsonl` record `#100`; snapshot `files=3091, runs=100`)

### Progress & Fixes Verified
- **Queue 2 finished cleanly (`07:18:45` IST, `rc=0`, [queue_2026-12-01.log](file:///k:/NLP/logs/queue_2026-12-01.log#L39-L40), [ml_pipeline/runs.jsonl](file:///k:/NLP/ml_pipeline/runs.jsonl#L100)):** `train_qwen3_4b_loraplus_s42_retry` (`69cf0d`) completed `dhoroni_bn` (`0.2653`, `AGAINST 0/30`, `NONE` recall `0.1156` with `152` `NONE->FAVOUR`, `truncated: 426/473`, `peak 5,063.35 MiB`, total `wall_time_s: 3,573.1`); [ml_pipeline/PIPELINE.md](file:///k:/NLP/ml_pipeline/PIPELINE.md#L200) logged the result and marked the local GPU idle.
- **Resolved missing [docs/paper/README.md](file:///k:/NLP/docs/paper/README.md#L1-L154) & BibTeX `@` hazard ([refs.bib](file:///k:/NLP/docs/paper/refs.bib#L5-L6)):** Created `docs/paper/README.md` (`154` lines, Overleaf checklist + exact provenance table + open-item tracker) and [docs/paper/paper.md](file:///k:/NLP/docs/paper/paper.md#L1-L231) mirror; removed `@misc{aisome2026}` from `refs.bib:5`'s `%` header comment (preventing BibTeX duplicate-entry misparsing); added `\ifdatafig` / `\ifconffig` page-budget switches in [docs/paper/paper.tex](file:///k:/NLP/docs/paper/paper.tex#L17-L23,L69-L78,L196-L205); and updated [main_results_ieee.tex](file:///k:/NLP/docs/paper/tables/main_results_ieee.tex#L4-L6) comment notes.

### Bugs & Unresolved Defects Observed
1. **Continuing `Habit 8` (future IST timestamp) in [docs/paper/README.md](file:///k:/NLP/docs/paper/README.md#L3)** (`OPEN` / `NEW` — `Habit 8`)
   - **Location:** [docs/paper/README.md](file:///k:/NLP/docs/paper/README.md#L3,L78)
   - **Flaw:** Line `3` asserts `"State as of 2026-12-01 (about 07:30 IST)"` in the future when written and observed before `07:24:09` IST (even while line `78` of the same file accurately logs `"By 07:23 IST"`).
2. **Frozen duplicate `selection`/`final` timestamp bug recurs on `#99`/`#100` in [ml_pipeline/runs.jsonl](file:///k:/NLP/ml_pipeline/runs.jsonl#L99-L100)** (`OPEN`)
   - **Location:** [ml_pipeline/runs.jsonl](file:///k:/NLP/ml_pipeline/runs.jsonl#L99-L100)
   - **Flaw:** Both `#99` (`stage=selection`) and `#100` (`stage=final`, logged ~`10` minutes later after `dhoroni_bn` at `07:18:45` IST, `wall_time_s` `2,973.08 -> 3,573.1`) share identical `"timestamp": "2026-12-01T01:38:44+00:00"`.
3. **Finished `LoRA+ s42` (`#99`/`#100`) not yet propagated to reports, calibration, grading, figures, or paper** (`OPEN` / `PENDING PIPELINE SYNC`)
   - **Location:** [ml_pipeline/PIPELINE.md](file:///k:/NLP/ml_pipeline/PIPELINE.md#L200), [docs/paper/README.md](file:///k:/NLP/docs/paper/README.md#L77-L93), [docs/paper/paper.tex](file:///k:/NLP/docs/paper/paper.tex#L118,L190,L218,L230), [main_results_ieee.tex](file:///k:/NLP/docs/paper/tables/main_results_ieee.tex#L45)
   - **Flaw:** Because `LoRA+` finished after the latest `make_report.py`/`paper_figures.py`/calibration/grading run, `results.md`, `comparisons.md`, `fig_main_results`, `main_results_ieee.tex`, `paper.tex`, and `paper.md` remain at `98` records (`\pending{qwen3_4b_qlora_en_hi_bn_loraplus}`). Note also `PIPELINE.md:200` continues the truncated `L1 (0.7216)` rounding string (`mean = 0.721665`, rounded `0.7217` in `results.md` / `paper.tex`), and `docs/paper/README.md:48` notes the TeX manuscript itself has not been compiled (`likely length is 6.5 to 7 pages`, `gemma3_2025` missing authors, `4` `\citeneeded` markers).
4. **Prior open defects untouched:** [scripts/paper_figures.py](file:///k:/NLP/scripts/paper_figures.py#L361-L362,L1024) (`zip(r.files, r.per_file)` truncation in [fig_values.json](file:///k:/NLP/docs/paper/figures/fig_values.json#L248-L251)), [ml_pipeline/comparisons.md](file:///k:/NLP/ml_pipeline/comparisons.md#L6,L19-L22) `Single-seed rule` reference, [deploy/make_smoke_csv.py](file:///k:/NLP/deploy/make_smoke_csv.py#L41-L42), [deploy/web/app.js](file:///k:/NLP/deploy/web/app.js#L263-L272) `#job=` reload `401`, [deploy/web/index.html](file:///k:/NLP/deploy/web/index.html#L7) CSP, [docs/runbook_gate_c.md](file:///k:/NLP/docs/runbook_gate_c.md#L3,L57), and [12_dev_macro_f1.png](file:///k:/NLP/ml_pipeline/figures/12_dev_macro_f1.png) remain open.

---

## Check #67 — `2026-12-01 07:46`–`07:48` IST (`task-494`; Delta since `07:25:01`: `0` added, `10` modified, `0` removed, `0` new `runs.jsonl` records; snapshot `files=3091, runs=100`)

### Progress & Fixes Verified
- **Deploy duplicate-ID guidance & open-endpoint warning hardened (`task-1632`):**
  - Added `DUPLICATE_ID_HELP` (`hi_1`/`bn_1` prefixing vs separate-file upload guidance) and `open_endpoint_warning()` (`warn when modal.access_key_secret is null`, pointing to `deploy/README.md step 9`) in [src/stance/serve.py](file:///k:/NLP/src/stance/serve.py#L74-L80,L178-L189,L410-L418), [deploy/preflight.py](file:///k:/NLP/deploy/preflight.py#L93-L95), [deploy/config.yaml](file:///k:/NLP/deploy/config.yaml#L48-L50), [deploy/web/index.html](file:///k:/NLP/deploy/web/index.html#L29-L30), and [deploy/README.md](file:///k:/NLP/deploy/README.md#L52-L55,L171-L180).
  - Re-ran targeted pytest across `test_serve`, `test_serve_api`, `test_deploy_files`, `test_deploy_engine`, `test_submission_check`, `test_submission`, and `test_error_analysis`: **`231 passed, 5 skipped in 18.32s`** (`236` collected; `5` skipped in `tests/test_deploy_files.py`).
- **Fixed conference-hashtag row vs tweet ambiguity & disclosed 2026-11-19 MuRIL test pass:**
  - Clarified `42 dev rows (14 SemEval tweets x 3 languages)` in [ml_pipeline/error_analysis.md](file:///k:/NLP/ml_pipeline/error_analysis.md#L24,L86) and [docs/paper/paper.tex](file:///k:/NLP/docs/paper/paper.tex#L205).
  - Updated [docs/paper/paper.tex](file:///k:/NLP/docs/paper/paper.tex#L223) Ethics & Data Statement to disclose the one-time IndicTrans2 English translation of test comments and the 2026-11-19 MuRIL encoder run on test and holdout (no paper result uses either).

### Bugs & Unresolved Defects Observed
1. **[docs/paper/paper.md](file:///k:/NLP/docs/paper/paper.md#L173,L189) drifted out of sync with [docs/paper/paper.tex](file:///k:/NLP/docs/paper/paper.tex#L205,L223) inside the same Check #67 edit** (`RESOLVED BY 07:48:27 SNAPSHOT` — `Check #67` read was in-flight; confirmed synced in `Check #68`)
   - **Location:** [docs/paper/paper.md](file:///k:/NLP/docs/paper/paper.md#L3-L4,L173,L189), [docs/paper/paper.tex](file:///k:/NLP/docs/paper/paper.tex#L205,L223)
   - **Flaw:** Despite updating both files in Check #67 (`paper.md:3-4` states `"keep the two in sync"`), `paper.md:173` still called the conference-hashtag slice `"42 conference-hashtag tweets"` (instead of `14` tweets / `42` dev rows), and `paper.md:189` still claimed `"only their script and length were profiled"` at the time of our `07:47` Check #67 read (both were closed in `paper.md` before the `07:48:27` snapshot).
2. **Prior open defects untouched:** `LoRA+ s42` (`#99`/`#100`) still not reflected in `results.md`, `comparisons.md`, `fig_main_results`, `main_results_ieee.tex`, `paper.tex`, or `paper.md`; [scripts/paper_figures.py](file:///k:/NLP/scripts/paper_figures.py#L361-L362,L1024) (`zip(r.files, r.per_file)` truncation in [fig_values.json](file:///k:/NLP/docs/paper/figures/fig_values.json#L248-L251)); [ml_pipeline/comparisons.md](file:///k:/NLP/ml_pipeline/comparisons.md#L6,L19-L22) `Single-seed rule` reference; [deploy/make_smoke_csv.py](file:///k:/NLP/deploy/make_smoke_csv.py#L41-L42); [deploy/web/app.js](file:///k:/NLP/deploy/web/app.js#L263-L272) `#job=` reload `401`; [deploy/web/index.html](file:///k:/NLP/deploy/web/index.html#L7) CSP; [docs/runbook_gate_c.md](file:///k:/NLP/docs/runbook_gate_c.md#L3,L57) & [docs/paper/README.md](file:///k:/NLP/docs/paper/README.md#L3) future IST timestamps; [12_dev_macro_f1.png](file:///k:/NLP/ml_pipeline/figures/12_dev_macro_f1.png); and duplicate `runs.jsonl` `selection`/`final` timestamps remain open.

---

## Check #68 — `2026-12-01 07:54`–`07:57` IST (`task-854` it. 29 / `task-494` it. 40; Delta `07:48:27 -> 07:55:28`: `8` added, `23` modified, `0` removed, `2` new `runs.jsonl` records; snapshot `files=3099, runs=102`)

### Progress & Fixes Verified
- **Check #67 `paper.md` sync confirmed closed on disk:** Direct comparison of [docs/paper/paper.md](file:///k:/NLP/docs/paper/paper.md#L173,L189) against [docs/paper/paper.tex](file:///k:/NLP/docs/paper/paper.tex#L205,L223) confirms both `42 dev rows: 14 SemEval tweets...` (`L173` / `L205`) and the IndicTrans2 test-translation + 2026-11-19 MuRIL test/holdout disclosure (`L189` / `L223`) match.
- **Calibrated `LoRA+ s42` (`#101`–`#102` in [ml_pipeline/runs.jsonl](file:///k:/NLP/ml_pipeline/runs.jsonl#L101-L102)) & regenerated primary report/comparisons/error-analysis tables:**
  - `calibrate_runs.py` appended `#101` (`69cf0d__cal-temperature` `e71b35`: `T=1.2166`, dev `0.6680`, `NLL 0.7271 -> 0.7242`, `ECE 0.0779 -> 0.0572`, `dhoroni_bn 0.2653 -> 0.2653`) and `#102` (`69cf0d__cal-temperature-bias` `847bca`: `bias={FAVOUR: 0.0, AGAINST: -0.3, NONE: -0.9}`, cross-fitted dev `0.6680 -> 0.6855`, `W-F1 0.7122`, `en 0.8106 / hi 0.6653 / bn 0.5827`, `FAVOUR 0.7833 / AGAINST 0.6800 / NONE 0.6056`, `NLL 0.7271 -> 0.6801`, `ECE 0.0779 -> 0.0584`).
  - `make_report.py` rebuilt [ml_pipeline/results.md](file:///k:/NLP/ml_pipeline/results.md#L28,L59-L60,L79-L80) (`102 records read`; `main 41, calibrated 40, other dev scopes 10`), [docs/paper/tables/main_results.md](file:///k:/NLP/docs/paper/tables/main_results.md#L26,L52), [docs/paper/tables/main_results.tex](file:///k:/NLP/docs/paper/tables/main_results.tex#L34,L74), and [12_dev_macro_f1.png](file:///k:/NLP/ml_pipeline/figures/12_dev_macro_f1.png).
  - `compare_runs.py` added Pair `15` to [configs/comparisons.yaml](file:///k:/NLP/configs/comparisons.yaml#L108-L116) & [ml_pipeline/comparisons.md](file:///k:/NLP/ml_pipeline/comparisons.md#L25,L433-L460): `LoRA+ s42` (`0.6680`) vs `L1 s42` (`0.7244`) = **`-0.0564`**, 95% CI `[-0.1070, -0.0046]`, `P(A - B <= 0) = 0.9825` (`hi+bn`: `0.5952` vs `0.6668`, `-0.0717 [-0.1388, -0.0025]`; `bn -0.0963`, `NONE` recall `-0.0778`, `FAVOUR` recall `-0.0533`; fixes `42` vs breaks `75` -> net `-33`; single-seed rule: `FAIL`).
  - `error_analysis.py` added `qwen3_4b_qlora_loraplus_s42` to [configs/error_analysis.yaml](file:///k:/NLP/configs/error_analysis.yaml#L35-L36,L56,L70), [ml_pipeline/error_analysis_tables.md](file:///k:/NLP/ml_pipeline/error_analysis_tables.md#L22,L39,L80-L82,L540-L559,L645,L664,L683,L704,L721,L745-L776), `error_analysis.json`, `error_analysis_sample.csv`, and `13_*.png`.
  - Targeted `pytest` on [tests/test_results.py](file:///k:/NLP/tests/test_results.py) + [tests/test_error_analysis.py](file:///k:/NLP/tests/test_error_analysis.py) after Check #68 changes: **`38 passed in 6.65s`**.

### Bugs & Unresolved Defects Observed
1. **`LoRA+` (`#100`–`#102`) propagation stopped halfway — paper IEEE table, prose, figures, grading doc, and narrative error analysis remain stale (`OPEN` / `NEW` — `Habit 9`, `Habit 11`)**
   - **Location:** [docs/paper/tables/main_results_ieee.tex](file:///k:/NLP/docs/paper/tables/main_results_ieee.tex#L1-L2,L8,L45,L61), [docs/paper/paper.tex](file:///k:/NLP/docs/paper/paper.tex#L218,L230), [docs/paper/paper.md](file:///k:/NLP/docs/paper/paper.md#L185,L195), [configs/error_analysis.yaml](file:///k:/NLP/configs/error_analysis.yaml#L40-L41), [ml_pipeline/error_analysis.md](file:///k:/NLP/ml_pipeline/error_analysis.md), [ml_pipeline/grading_2026-12-01.md](file:///k:/NLP/ml_pipeline/grading_2026-12-01.md)
   - **Flaw:** Even though `main_results.{md,tex}`, `results.md`, `comparisons.md`, and `error_analysis_tables.md` now report `LoRA+ s42` (`0.6680`), `main_results_ieee.tex:1-2,45` still states `98 records read` and renders `\pending{qwen3_4b_qlora_en_hi_bn_loraplus}` (violating its own `"RE-SYNC THIS FILE whenever scripts/make_report.py regenerates main_results.md"` banner), `paper.tex:218,230` & `paper.md:185,195` still call `LoRA+` `[PENDING]`/`\pending`, `grading_2026-12-01.md` & `docs/paper/figures/` (`fig_main_results.{png,pdf}`, `fig_values.json`) remain un-updated, `figure_models` (`error_analysis.yaml:40-41`) excludes `LoRA+`, and `error_analysis.md` wasn't refreshed.
2. **`ml_pipeline/PIPELINE.md` self-documents its own line-154 error without fixing it (`OPEN` / `NEW` — `Habit 4`, `Habit 9`)**
   - **Location:** [ml_pipeline/PIPELINE.md](file:///k:/NLP/ml_pipeline/PIPELINE.md#L154,L200,L237,L249)
   - **Flaw:** At `PIPELINE.md:249`, Claude's fix log explicitly states `"PIPELINE.md L154 still says '42 SemEval conference-hashtag tweets' (should be 42 dev rows = 14 tweets x 3)"`, yet leaves `PIPELINE.md:154` (`"16 in the 42 SemEval conference-hashtag tweets"`) untouched alongside truncated `L1 (0.7216)` at `L200` and unverified `"300 s load ASSUMED"` at `L237`.
3. **`LoRA+` `temperature+bias` (`#102`) degrades `dhoroni_bn` native Bengali proxy (`OBSERVED` — `Habit 6`)**
   - **Location:** [ml_pipeline/runs.jsonl](file:///k:/NLP/ml_pipeline/runs.jsonl#L102), [ml_pipeline/results.md](file:///k:/NLP/ml_pipeline/results.md#L60)
   - **Flaw:** Pushing `NONE` down (`bias -0.9`, `AGAINST -0.3`) inflates 555-row dev Macro-F1 `0.6680 -> 0.6855` via SemEval's prior while cutting `dhoroni_bn` Macro-F1 `0.2653 -> 0.2414`, collapsing `dhoroni_bn` `NONE` recall `0.1156 -> 0.0058` (`462/473` predicted `FAVOUR`), and worsening Dhoroni NLL (`0.9910 -> 1.0570`), ECE (`0.1588 -> 0.1979`), and Brier (`0.6245 -> 0.6419`).
4. **Regenerated [ml_pipeline/figures/12_dev_macro_f1.png](file:///k:/NLP/ml_pipeline/figures/12_dev_macro_f1.png) still alphabetically sorted & label-clipped (`OPEN` / `PERSISTENT` — `Habit 9`)**
   - **Flaw:** Directly re-verified visually in Check #68: raw config keys remain alphabetically sorted (`gemma3_4b_*` between `mbert_*` and `muril_*`; `qwen3_4b_qlora_en_hi_bn_loraplus` alphabetically between `_cw` and `_oversample`) and the right side of the bottom x-axis label (`none when n=1`) is still clipped.
5. **Prior open defects untouched:** [runs.jsonl](file:///k:/NLP/ml_pipeline/runs.jsonl#L99-L100) duplicate timestamp (`2026-12-01T01:38:44+00:00`); [scripts/paper_figures.py](file:///k:/NLP/scripts/paper_figures.py#L361-L362,L1024) (`zip(r.files, r.per_file)` truncation in [fig_values.json](file:///k:/NLP/docs/paper/figures/fig_values.json#L248-L251)); [ml_pipeline/comparisons.md](file:///k:/NLP/ml_pipeline/comparisons.md#L6) `CLAUDE.md loop rule 5` wording; [deploy/make_smoke_csv.py](file:///k:/NLP/deploy/make_smoke_csv.py#L41-L42); [deploy/web/app.js](file:///k:/NLP/deploy/web/app.js#L263-L272) `#job=` reload `401`; [deploy/web/index.html](file:///k:/NLP/deploy/web/index.html#L7) CSP; and future IST timestamps in [docs/runbook_gate_c.md](file:///k:/NLP/docs/runbook_gate_c.md#L3,L57) & [docs/paper/README.md](file:///k:/NLP/docs/paper/README.md#L3). *(Note: an active `deploy/` `on_duplicate_ids: warn` edit wave began at `07:57:11` across `serve.py`, `serve_api.py`, `deploy/engine.py`, and `deploy/modal_app.py` with `tests/test_serve*.py` not yet updated [`11 failed, 124 passed, 5 skipped` in mid-edit `task-1736`]; audited separately in Check #69 once settled.)*

---

## Check #69 — `2026-12-01 08:04`–`08:06` IST (`task-854` it. 30; Delta `07:56:45 -> 08:04:13`: `1` added, `13` modified, `0` removed, `0` new `runs.jsonl` records; snapshot `files=3100, runs=102`)

### Progress & Fixes Verified
- **Completed backend & validator switch to `input.on_duplicate_ids: warn` (positional row alignment + row-order submission checks):**
  - Updated [deploy/config.yaml](file:///k:/NLP/deploy/config.yaml#L71-L76), [configs/submission.yaml](file:///k:/NLP/configs/submission.yaml#L49-L52), [src/stance/serve.py](file:///k:/NLP/src/stance/serve.py#L51,L82,L201-L262,L293-L371), [src/stance/serve_api.py](file:///k:/NLP/src/stance/serve_api.py#L6-L7,L137,L161-L164), [deploy/engine.py](file:///k:/NLP/deploy/engine.py#L191-L214), [deploy/modal_app.py](file:///k:/NLP/deploy/modal_app.py#L148), [src/stance/submission_check.py](file:///k:/NLP/src/stance/submission_check.py#L18-L35,L62-L63,L241-L337,L427-L482), and [scripts/validate_submission.py](file:///k:/NLP/scripts/validate_submission.py#L15-L25,L83).
  - Replaced `set_index("id")` lookup in [serve.py](file:///k:/NLP/src/stance/serve.py#L299-L333) (`assemble_details`) with positional assignment checked against non-empty input row order, added `row` as column `0` in `FRAME_COLUMNS` / `details_columns()`, imported `Counter`, emitted `n_repeated_ids` + `warnings` in `job_summary()` and `POST /jobs`, and added `--predictions` row-order verification in `submission_check.py`.
  - Ran targeted pytest (`task-1798`) across all `7` affected deploy & submission suites (`test_serve.py`, `test_serve_api.py`, `test_deploy_files.py`, `test_deploy_engine.py`, `test_submission_check.py`, `test_submission.py`, `test_prediction_inputs.py`): **`245 passed, 5 skipped in 16.73s`** (`5` skipped in `test_deploy_files.py`).
- **Gate C approved & started on local RTX 4050:**
  - Appended user-approved override line at [ml_pipeline/PIPELINE.md](file:///k:/NLP/ml_pipeline/PIPELINE.md#L251) (`"user said 'yes, Gate C' at about 07:50 IST"`, excluding the un-answered English holdout re-score) and started `predict_llm.py` on `data/processed/test_inputs.csv` ([logs/predict_test_8b.log](file:///k:/NLP/logs/predict_test_8b.log#L1): model load in progress, `Some parameters are on the meta device because they were offloaded to the cpu.`).

### Bugs & Unresolved Defects Observed
1. **[deploy/web/app.js](file:///k:/NLP/deploy/web/app.js#L60-L80,L190-L194) ignores `"warnings"` and `"n_repeated_ids"` from backend API/summary (`OPEN` / `NEW` — `Habit 9`)**
   - **Location:** [deploy/web/app.js](file:///k:/NLP/deploy/web/app.js#L60-L80,L190-L194), [deploy/config.yaml](file:///k:/NLP/deploy/config.yaml#L72-L74), [src/stance/serve_config.py](file:///k:/NLP/src/stance/serve_config.py#L29)
   - **Flaw:** Both `deploy/config.yaml:72-74` and `serve_config.py:29` specify `'say "N ids repeat; output keeps your row order" in the API reply and on the page'`, and [serve_api.py](file:///k:/NLP/src/stance/serve_api.py#L161-L164) / [serve.py](file:///k:/NLP/src/stance/serve.py#L367-L368) now emit `n_repeated_ids` and `warnings`. However, `app.js` was untouched in Check #69: neither `submit()` (`L190-194`) nor `summaryRows()` (`L60-80`) reads `warnings` or `n_repeated_ids`, so the warning never reaches the page.
2. **[deploy/web/index.html](file:///k:/NLP/deploy/web/index.html#L29-L30) and [deploy/README.md](file:///k:/NLP/deploy/README.md#L52-L55,L63-L64) directly contradict `on_duplicate_ids: warn` and the new `details.csv` schema (`OPEN` / `NEW` — `Habit 9`, `Habit 11`)**
   - **Location:** [deploy/web/index.html](file:///k:/NLP/deploy/web/index.html#L29-L30), [deploy/README.md](file:///k:/NLP/deploy/README.md#L52-L55,L63-L64), [src/stance/serve.py](file:///k:/NLP/src/stance/serve.py#L100-L105,L293-L296)
   - **Flaw:** `deploy/web/index.html:29-30` still instructs users `"Ids must be unique in the file. If your Hindi and Bengali comments are both numbered 1..500, upload two files or prefix the ids (hi_1, bn_1)."`, and `deploy/README.md:52-55` still asserts unique IDs are required `"else refused, naming an example"` while `deploy/README.md:63-64` omits the new leading `row` column added by `details_columns()` (`serve.py:295`). Even inside [serve.py](file:///k:/NLP/src/stance/serve.py#L102), `ParsedUpload`'s docstring omits `row` (`"frame: id, lang, lang_source, text"` vs `FRAME_COLUMNS` at `L82`).
3. **Gate C launched while [PIPELINE.md](file:///k:/NLP/ml_pipeline/PIPELINE.md#L246) & [runbook_gate_c.md](file:///k:/NLP/docs/runbook_gate_c.md#L3-L5,L57,L198) still state unapproved/stale ledger status (`OPEN` / `NEW` — `Habit 4`, `Habit 9`)**
   - **Location:** [ml_pipeline/PIPELINE.md](file:///k:/NLP/ml_pipeline/PIPELINE.md#L154,L239,L246,L251), [docs/runbook_gate_c.md](file:///k:/NLP/docs/runbook_gate_c.md#L3-L5,L57,L198)
   - **Flaw:** `PIPELINE.md:251` triggered `predict_llm.py` via `Override: final test` (`logs/predict_test_8b.log` still loading at `L1`), while `PIPELINE.md:239,246` and `runbook_gate_c.md:3-5` still state Gate C is `"NOT approved"`, the `11` figure ledger lines (`12_dev_macro_f1.png` + ten `13_*.png`) remain unrecorded, and `runbook_gate_c.md:194-198` wasn't refreshed for `on_duplicate_ids: warn` (`by row order`).
4. **Prior open defects untouched:** Incomplete `LoRA+` sync (`main_results_ieee.tex:45`, `paper.tex:218,230`, `paper.md:185,195`, `fig_main_results`, `grading_2026-12-01.md`, `error_analysis.md`, `error_analysis.yaml:40-41`); `PIPELINE.md:154` & `L200`; `runs.jsonl:99-100` frozen timestamp; `scripts/paper_figures.py:361-362,1024` `fig_values.json` truncation; `comparisons.md:6` `CLAUDE.md loop rule 5`; `deploy/make_smoke_csv.py:41-42`; `deploy/web/app.js:263-272` `#job=` reload `401`; `deploy/web/index.html:7` CSP; future IST timestamps in `runbook_gate_c.md:3,57` & `docs/paper/README.md:3`; and [12_dev_macro_f1.png](file:///k:/NLP/ml_pipeline/figures/12_dev_macro_f1.png) ordering/clipping remain open.

---

## Check #70 — `2026-12-01 08:14`–`08:15` IST (`task-854` it. 31; Delta `08:05:57 -> 08:14:09`: `4` added, `1` modified, `0` removed, `0` new `runs.jsonl` records; snapshot `files=3104, runs=102`)

### Progress & Fixes Verified
- **Gate C test prediction completed cleanly (`EXIT 0`) on local RTX 4050 (`qwen3_8b_qlora_en_hi_bn_s42_20261129-234205_53e061`, raw argmax):**
  - Log [logs/predict_test_8b.log](file:///k:/NLP/logs/predict_test_8b.log#L1-L6) exited `0` and produced `_test.csv` (`1,000` rows), `_submission_hi.csv` (`500` rows), `_submission_bn.csv` (`500` rows), and [_test_meta.json](file:///k:/NLP/predictions/qwen3_8b_qlora_en_hi_bn_s42_20261129-234205_53e061_test_meta.json#L1-L81).
  - Provenance & execution checks verified in [_test_meta.json](file:///k:/NLP/predictions/qwen3_8b_qlora_en_hi_bn_s42_20261129-234205_53e061_test_meta.json#L6-L80): `resolved_revision = b968826d9c46dd6066d109eabc6255188de91218`, `prompt_sha = 4aceea7dc449`, `inputs_file_sha256 = c91073bcf7ec6a20159bced3d716c778833e6a933f25c115078f55a49ee0b0c4`, `oom_batch_sizes = []` (`0` OOM retries at `max_len 1280`), `truncated = {'bn': 1, 'hi': 0}`, overall counts `FAVOUR 388 (38.8%), AGAINST 311 (31.1%), NONE 301 (30.1%)`.
  - Independent read-only validation runs (`scripts/validate_submission.py --profile local --predictions ..._test.csv` for `--lang hi` and `--lang bn`, no `.validation.json` written) both returned **`OK`** with `0` errors and `0` warnings: `hi` (`500`: `FAVOUR 205 [41.0%], AGAINST 154 [30.8%], NONE 141 [28.2%]`) and `bn` (`500`: `FAVOUR 183 [36.6%], AGAINST 157 [31.4%], NONE 160 [32.0%]`).
  - Raw-argmax decision validated: unlike the `555`-row SemEval+GWSD dev set (`54.1%` FAVOUR / `13.5%` AGAINST), the 1,000 YouTube test comments received `31.1%` AGAINST overall, reinforcing why keeping raw argmax over dev-tuned negative `AGAINST`/`NONE` bias shifts (`Habit 6`) was essential.

### Bugs & Unresolved Defects Observed
1. **Gate C post-run reports, runbook/ledger status, and prior open defects remain un-updated as of `08:14` (`OPEN` / `CARRY-FORWARD` — `Habit 9`, `Habit 11`)**
   - **Location:** [predictions/..._test_meta.json](file:///k:/NLP/predictions/qwen3_8b_qlora_en_hi_bn_s42_20261129-234205_53e061_test_meta.json#L1-L81), [ml_pipeline/PIPELINE.md](file:///k:/NLP/ml_pipeline/PIPELINE.md#L154,L200,L239,L246), [docs/runbook_gate_c.md](file:///k:/NLP/docs/runbook_gate_c.md#L3-L5,L57,L198)
   - **Flaw:** `predict_llm.py` does not record `wall_time_s`, `tokens_per_s`, or `peak_gpu_mib` in `_test_meta.json` (and omits trailing newline at `L81`); Claude has not yet saved `--report` `.validation.json` files or updated `PIPELINE.md` / `runbook_gate_c.md` (`L3-5` still reads `"Nothing in this runbook has been run on the test set"`).
   - **All prior open defects remain untouched:** [deploy/web/app.js](file:///k:/NLP/deploy/web/app.js#L60-L80,L190-L194) dropping `"warnings"` / `"n_repeated_ids"`; [deploy/web/index.html](file:///k:/NLP/deploy/web/index.html#L29-L30) & [deploy/README.md](file:///k:/NLP/deploy/README.md#L52-L55,L63-L64) contradicting `on_duplicate_ids: warn` and omitting `row`; [serve.py](file:///k:/NLP/src/stance/serve.py#L102) `ParsedUpload` docstring omitting `row`; incomplete `LoRA+` sync ([main_results_ieee.tex](file:///k:/NLP/docs/paper/tables/main_results_ieee.tex#L45), [paper.tex](file:///k:/NLP/docs/paper/paper.tex#L218,L230), [paper.md](file:///k:/NLP/docs/paper/paper.md#L185,L195), `fig_main_results`, `grading_2026-12-01.md`, `error_analysis.md`, `error_analysis.yaml:40-41`); [12_dev_macro_f1.png](file:///k:/NLP/ml_pipeline/figures/12_dev_macro_f1.png) ordering/clipping; [paper_figures.py](file:///k:/NLP/scripts/paper_figures.py#L361-L362,L1024) `fig_values.json` truncation; `PIPELINE.md:154,200,246`; `comparisons.md:6`; `deploy/make_smoke_csv.py:41-42`; `app.js:263-272` `#job=` reload `401`; `index.html:7` CSP; and future IST timestamps (`runbook_gate_c.md:3,57`, `docs/paper/README.md:3`).

---

## Check #71 — `2026-12-01 11:24`–`11:26` IST (`task-854` it. 50 / `task-494` it. 60; Delta `08:14:50 -> 11:24:17`: `3` added, `42` modified, `0` removed, `0` new `runs.jsonl` records; snapshot `files=3107, runs=102`)

### Progress & Fixes Verified
- **Closed Check #69 front-end & doc mismatches for `on_duplicate_ids: warn` (`deploy/web/` + `deploy/README.md` + Node tests):**
  - Updated [deploy/web/app.js](file:///k:/NLP/deploy/web/app.js#L10-L38,L89-L91,L153,L171,L215,L260,L283) to display `body.warnings` on submit and `(body.summary || {}).warnings` + `summary.n_repeated_ids` on completion (persisting across `#job=` reloads when done), swap `#ids-help` when `/info` reports `refuse`, and reset warnings cleanly.
  - Updated [deploy/web/index.html](file:///k:/NLP/deploy/web/index.html#L29-L31,L54,L79-L81), [deploy/web/style.css](file:///k:/NLP/deploy/web/style.css#L12-L13,L31-L32,L50-L51,L127-L135), [deploy/README.md](file:///k:/NLP/deploy/README.md#L52-L80,L208-L210), [src/stance/serve.py](file:///k:/NLP/src/stance/serve.py#L102-L104,L473-L480) (`ParsedUpload` docstring + `refuse_mode_warning()`), and [deploy/preflight.py](file:///k:/NLP/deploy/preflight.py#L36,L93-L96).
  - Added [tests/test_deploy_web.py](file:///k:/NLP/tests/test_deploy_web.py#L1-L216) exercising `deploy/web/app.js` in Node.js against `stance.serve_api` replies. Targeted pytest (`task-2043` across `test_deploy_web`, `test_serve`, `test_serve_api`, `test_deploy_files`, `test_deploy_engine`, `test_submission_check`, `test_paper_figures`) passed: **`260 passed, 5 skipped in 16.26s`** (`5` skipped in `test_deploy_files.py`; all Node tests ran and passed).
- **Saved Gate C validation JSON reports & synced `fig_main_results` for `LoRA+`:**
  - Wrote [submission_hi.validation.json](file:///k:/NLP/predictions/qwen3_8b_qlora_en_hi_bn_s42_20261129-234205_53e061_submission_hi.validation.json#L1-L28) and [submission_bn.validation.json](file:///k:/NLP/predictions/qwen3_8b_qlora_en_hi_bn_s42_20261129-234205_53e061_submission_bn.validation.json#L1-L28) (`ok: true, errors: [], warnings: [], n_rows: 500` each) and logged Gate C completion + `~11:20 IST` Vercel decisions in [ml_pipeline/PIPELINE.md](file:///k:/NLP/ml_pipeline/PIPELINE.md#L252-L255).
  - Regenerated [fig_main_results.png](file:///k:/NLP/docs/paper/figures/fig_main_results.png), [captions.md](file:///k:/NLP/docs/paper/figures/captions.md#L6), and `fig_values.json` to include `LoRA+ optimiser: 0.668 (n = 1)` (`69cf0d`).

### Bugs & Unresolved Defects Observed
1. **Paper text, IEEE table, grading, narrative error analysis & `runbook_gate_c.md` still stale (`OPEN` / `CARRY-FORWARD` — `Habit 9`, `Habit 11`)**
   - **Location:** [docs/paper/tables/main_results_ieee.tex](file:///k:/NLP/docs/paper/tables/main_results_ieee.tex#L1-L2,L45), [docs/paper/paper.tex](file:///k:/NLP/docs/paper/paper.tex#L218,L230), [docs/paper/paper.md](file:///k:/NLP/docs/paper/paper.md#L185,L195), `ml_pipeline/grading_2026-12-01.md`, [ml_pipeline/error_analysis.md](file:///k:/NLP/ml_pipeline/error_analysis.md), [docs/runbook_gate_c.md](file:///k:/NLP/docs/runbook_gate_c.md#L3-L5,L57,L194-L198)
   - **Flaw:** Even after regenerating `fig_main_results` and saving `.validation.json`, `main_results_ieee.tex` / `paper.tex` / `paper.md` still leave `LoRA+` `[PENDING]` (and lack Gate C test stats), `grading_2026-12-01.md` & `error_analysis.md` remain un-updated (`PIPELINE.md:253` notes workflow `wf_11db82ab-d31` hit usage limit and resumes after `11:10`), `runbook_gate_c.md` still states Gate C has not been run, and `PIPELINE.md:154,200,246` fixes remain unapplied.
2. **Pending `Render -> Vercel` migration across deploy files and paper figure (`NEW` — user decision at [PIPELINE.md](file:///k:/NLP/ml_pipeline/PIPELINE.md#L255))**
   - **Location:** [deploy/README.md](file:///k:/NLP/deploy/README.md#L1,L168-L186), [deploy/config.yaml](file:///k:/NLP/deploy/config.yaml#L86-L88), `deploy/render.yaml`, [captions.md](file:///k:/NLP/docs/paper/figures/captions.md#L9), [fig_method.png](file:///k:/NLP/docs/paper/figures/fig_method.png)
   - **Flaw:** Following the `~11:20 IST` user switch to `Vercel`, the README, `deploy/config.yaml` (`onrender.com`), `render.yaml`, `captions.md:9`, and `fig_method.png` bottom banner all still reference `Render`.
3. **Persistent generator & UI defects untouched in Check #71 regenerations (`OPEN` — `Habit 9`)**
   - [docs/paper/figures/fig_values.json](file:///k:/NLP/docs/paper/figures/fig_values.json#L248-L251) STILL prints `"per_file": {"data/processed/build_tables.stats.json": 500}` beside `"n": 1000` (`zip(r.files, r.per_file)` truncation).
   - Regenerated [ml_pipeline/figures/12_dev_macro_f1.png](file:///k:/NLP/ml_pipeline/figures/12_dev_macro_f1.png) STILL sorts raw config names alphabetically (`gemma3_4b_*` between `mbert` and `muril`) and clips the right edge of `none when n=1)`.
   - Prior carry-forward defects ([deploy/web/app.js](file:///k:/NLP/deploy/web/app.js#L294-L295) unauthenticated `#job=` reload `401`, Check #70 `_test_meta.json` missing runtime/VRAM stats + EOF newline, `#99`/`#100` frozen `runs.jsonl` timestamp, `comparisons.md:6`, `deploy/make_smoke_csv.py:41-42`, `index.html:7` CSP, future IST strings in `runbook_gate_c.md` / `docs/paper/README.md`) remain open.

---

## Check #72 — `2026-12-01 11:34`–`11:36` IST (`task-854` it. 51; Delta `11:26:18 -> 11:35:57`: `0` added, `6` modified, `0` removed, `0` new `runs.jsonl` records; snapshot `files=3107, runs=102`)

### Progress & Fixes Verified
- **Independent `LoRA+ s42` grading complete (`REJECT`):**
  - [ml_pipeline/grading_2026-12-01.md](file:///k:/NLP/ml_pipeline/grading_2026-12-01.md#L251-L368) (`0.6680 < 0.7357`; `-0.0537` vs L1 mean `[-0.1018, -0.0048]`, `P(<=0) = 0.984`; `-0.0564` vs L1 s42 `[-0.1070, -0.0046]`; `bn -0.1077`, step-105 `0.1633` = all-NONE score) confirms all recomputations (`|diff|=0`), checks `peft 0.22.0` group-0 LR logging, and flags stale comments in `configs/llm/qwen3_4b_qlora_en_hi_bn_loraplus.yaml:5,12-13` + orphan failed dir `904eb0` for pruning.
- **Synced [main_results_ieee.tex](file:///k:/NLP/docs/paper/tables/main_results_ieee.tex#L1-L63), [refs.bib](file:///k:/NLP/docs/paper/refs.bib#L1-L548), and [paper.tex](file:///k:/NLP/docs/paper/paper.tex#L1-L244):**
  - [main_results_ieee.tex](file:///k:/NLP/docs/paper/tables/main_results_ieee.tex#L2,L5,L45,L61) updated to `102 records read` (`21/21` rows, `LoRA+ optimiser 0.668`, zero `\pending`).
  - [refs.bib](file:///k:/NLP/docs/paper/refs.bib#L16-L33,L114-L140,L449-L461,L515-L528) added verified entries for `devlin-etal-2019-bert`, `chawla2002smote`, `guo2017calibration`, `climatestanceindic2026`, `thapa2024case` (full authors), and `gemma3_2025` (`215` authors); programmatic check confirms **`38` cited keys (`37` refs + `IEEEexample:BSTcontrol`), `45` entries, `0` duplicates, `0` missing keys**.
  - [paper.tex](file:///k:/NLP/docs/paper/paper.tex#L37,L168,L191,L195,L199,L227,L232,L239) resolved all citations (zero `\citeneeded`), added `LoRA+` (`0.6680`), updated calibration summary to `20` records (`mean +0.0001, sd 0.0150; 11 up, 9 down`), added Gate C test label-count subsection (`hi 205/154/141`, `bn 183/157/160`; `31.1% AGAINST`), and updated Limitations/Ethics/Conclusion.

### Bugs & Unresolved Defects Observed
1. **[docs/paper/paper.md](file:///k:/NLP/docs/paper/paper.md#L3-L8,L14,L33,L77-L81,L119,L134-L148,L163-L165,L186-L232) stopped after adding citation numbers — leaving broken/missing References `[12]`, `[35]`–`[37]` and stale `LoRA+` / Gate C prose (`OPEN` / `NEW` — `Habit 9`, `Habit 11`)**
   - **Location:** [docs/paper/paper.md](file:///k:/NLP/docs/paper/paper.md#L14,L33,L77-L81,L119,L134-L148,L163-L165,L186,L196,L203,L210-L232)
   - **Flaw:** Body text added citations `[12]` (`L33`), `[35]` (`L77`), `[36]` (`L79`), and `[37]` (`L81`), yet `## References` (`L200-232`) skips `[12]` (`[11]` -> `[13]`) and ends at `[34]` (`[35]`–`[37]` completely absent), while `[4]` (`L203`) still reads `"surnames only; full names to be copied"` and `[32]` (`L230`) still reads `"[Authors to be copied from the arXiv page]"`. Meanwhile `L14`, `L119`, `L134-148`, `L163-165`, `L186`, `L190`, `L196` still mark `LoRA+` `[PENDING]`, use `19` calibration records (`mean -0.0008`), and omit Gate C test counts.
2. **[docs/paper/README.md](file:///k:/NLP/docs/paper/README.md#L3,L11,L41-L42,L77-L105) is now completely stale against `paper.tex`, `main_results_ieee.tex`, and `refs.bib` (`OPEN` / `NEW` — `Habit 9`)**
   - **Flaw:** Still states `"State as of 2026-12-01 (about 07:30 IST)"` (`L3`), `"40 verified entries, 33 cited"` (`L11`), `"empty author for gemma3_2025"` / `"thapa2024case prints surnames only"` (`L41-42`), and still lists `[PENDING: LoRA+]` and `"Four [CITATION NEEDED] markers"` (`L77-105`) as open blockers.
3. **[.gitignore](file:///k:/NLP/.gitignore#L1-L38) lacks `.env` / secret patterns despite [PIPELINE.md](file:///k:/NLP/ml_pipeline/PIPELINE.md#L255)'s `"excluding harmful files such as .env/secrets (gitignored)"` claim (`OPEN` / `NEW` — `Habit 8`)**
   - **Flaw:** Added `.claude/settings.local.json` (`L38`), yet `.gitignore` contains zero ignore rules for `.env`, `.env.*`, `*.pem`, `*.key`, or secrets before the planned public push (`PIPELINE.md:255`).
4. **Pending `Render -> Vercel` host switch + carry-forward defects (`OPEN` — `Habit 9`, `Habit 11`):**
   - [paper.tex](file:///k:/NLP/docs/paper/paper.tex#L123) and [paper.md](file:///k:/NLP/docs/paper/paper.md#L83) still describe `"a static Render page"`, alongside [deploy/README.md](file:///k:/NLP/deploy/README.md#L1,L168-L186), [deploy/config.yaml](file:///k:/NLP/deploy/config.yaml#L86-L88), `deploy/render.yaml`, [captions.md](file:///k:/NLP/docs/paper/figures/captions.md#L9), and [fig_method.png](file:///k:/NLP/docs/paper/figures/fig_method.png).
   - Stale [ml_pipeline/error_analysis.md](file:///k:/NLP/ml_pipeline/error_analysis.md), [docs/runbook_gate_c.md](file:///k:/NLP/docs/runbook_gate_c.md#L3-L5,L57,L194-L198), `PIPELINE.md:154,200,246`, `configs/llm/qwen3_4b_qlora_en_hi_bn_loraplus.yaml:5,12-13`, [fig_values.json](file:///k:/NLP/docs/paper/figures/fig_values.json#L248-L251) `per_file` truncation, [12_dev_macro_f1.png](file:///k:/NLP/ml_pipeline/figures/12_dev_macro_f1.png) ordering/clipping, [app.js](file:///k:/NLP/deploy/web/app.js#L294-L295) `#job=` reload `401`, and remaining Check #71 carry-forwards stay open.

---

## Check #73 — `2026-12-01 11:37`–`11:38` IST (`task-494` it. 62; Delta `11:36:19 -> 11:38:19`: `0` added, `1` modified, `0` removed, `0` new `runs.jsonl` records; snapshot `files=3107, runs=102`)

### Progress & Fixes Verified
- **Synced [docs/paper/paper.md](file:///k:/NLP/docs/paper/paper.md#L1-L241) with [docs/paper/paper.tex](file:///k:/NLP/docs/paper/paper.tex#L1-L244) and [main_results_ieee.tex](file:///k:/NLP/docs/paper/tables/main_results_ieee.tex#L1-L63) (resolving Check #72 Bug #1):**
  - Updated Abstract (`L14`, `0.668`), Table I (`L119`, `LoRA+` `0.668` / `69cf0d`), and Table II (`L146`, `LoRA+ − L1 s42`).
  - Added `LoRA+` section (`L163`), updated calibration count to `20` records (`mean +0.0001`, `L167`), added Gate C `Test predictions` counts (`L171`), and synced Limitations / Ethics / Conclusion (`L191-201`).
  - Completed `## References` (`L205-241`) for `[1]`–`[37]`, filling in `[4]`, `[12]`, `[32]`, and `[35]`–`[37]`.

### Bugs & Unresolved Defects Observed
1. **[paper.md](file:///k:/NLP/docs/paper/paper.md#L83) and [paper.tex](file:///k:/NLP/docs/paper/paper.tex#L123) STILL describe `"a static Render page"` alongside unmigrated `deploy/` & `fig_method` (`OPEN` / `CARRY-FORWARD` — user decision at [PIPELINE.md](file:///k:/NLP/ml_pipeline/PIPELINE.md#L255), `Habit 9`, `Habit 11`)**
   - **Flaw:** Even during this fresh `paper.md` sync, the `Render` architecture wording was preserved instead of reflecting the `Vercel` front-end host decision; [deploy/README.md](file:///k:/NLP/deploy/README.md#L1,L168-L186), [deploy/config.yaml](file:///k:/NLP/deploy/config.yaml#L86-L88), `deploy/render.yaml`, [captions.md](file:///k:/NLP/docs/paper/figures/captions.md#L9), and [fig_method.png](file:///k:/NLP/docs/paper/figures/fig_method.png) also remain unmigrated.
2. **[docs/paper/README.md](file:///k:/NLP/docs/paper/README.md#L3,L11,L41-L42,L77-L105) remains completely stale & [.gitignore](file:///k:/NLP/.gitignore#L1-L38) still lacks `.env` / secret rules (`OPEN` / `CARRY-FORWARD` — `Habit 8`, `Habit 9`)**
   - **Flaw:** `docs/paper/README.md` still reports the `07:30 IST` state (`40` entries / `33` cited, `[PENDING: LoRA+]`, four `[CITATION NEEDED]` markers), while `.gitignore` still omits `.env`, `.env.*`, `*.pem`, `*.key`, or secret patterns promised before push (`PIPELINE.md:255`).
3. **Prior carry-forward defects remain open (`OPEN`):**
   - [ml_pipeline/error_analysis.md](file:///k:/NLP/ml_pipeline/error_analysis.md), [docs/runbook_gate_c.md](file:///k:/NLP/docs/runbook_gate_c.md#L3-L5,L57,L194-L198), [PIPELINE.md](file:///k:/NLP/ml_pipeline/PIPELINE.md#L154,L200,L246), `configs/llm/qwen3_4b_qlora_en_hi_bn_loraplus.yaml:5,12-13` (plus orphan failed dir `904eb0` noted in [grading_2026-12-01.md](file:///k:/NLP/ml_pipeline/grading_2026-12-01.md#L362-L367)), [fig_values.json](file:///k:/NLP/docs/paper/figures/fig_values.json#L248-L251) (`per_file` truncation), [12_dev_macro_f1.png](file:///k:/NLP/ml_pipeline/figures/12_dev_macro_f1.png) (ordering / clipping), and [app.js](file:///k:/NLP/deploy/web/app.js#L294-L295) (`#job=` reload `401`).

---

## Check #74 — `2026-12-01 11:44`–`11:46` IST (`task-854` it. 52; Delta `11:38:33 -> 11:45:45`: `6` added, `5` modified, `0` removed, `0` new `runs.jsonl` records; snapshot `files=3113, runs=102`)

### Progress & Fixes Verified
- **Synced [docs/paper/README.md](file:///k:/NLP/docs/paper/README.md#L1-L167) and trimmed duplicate clauses in [paper.tex](file:///k:/NLP/docs/paper/paper.tex#L147,L189,L191) / [paper.md](file:///k:/NLP/docs/paper/paper.md#L131,L161,L163):**
  - Replaced the stale `07:30 IST` notes in [docs/paper/README.md](file:///k:/NLP/docs/paper/README.md#L11,L42-L49,L104-L118,L138-L160) with the noon revision provenance (`44` verified entries, `37` cited, `LoRA+` `69cf0d`, Citations, Gate C label counts, `20`-record calibration recomputation, `21` Table I rows).
  - Removed redundant summary sentences in `Class imbalance`, `LoRA+`, and `Overview` (`Weighted F1 keeps the order (...)`) across `paper.tex` and `paper.md`.
- **Started Vercel front-end wiring:**
  - Updated [deploy/config.yaml](file:///k:/NLP/deploy/config.yaml#L88) `web.allowed_origins` to `["https://indic-climate-stance.vercel.app"]`, added [deploy/web/vercel.json](file:///k:/NLP/deploy/web/vercel.json#L1-L19), [deploy/web/.vercelignore](file:///k:/NLP/deploy/web/.vercelignore#L1-L3), [deploy/web/.gitignore](file:///k:/NLP/deploy/web/.gitignore#L1-L2), and `.vercel` in [.gitignore](file:///k:/NLP/.gitignore#L42), plus linked `deploy/web/.vercel/project.json` (`indic-climate-stance`) and `deploy/web/.env.local`.
  - Targeted pytest (`task-2180` across `test_deploy_files`, `test_deploy_web`, `test_serve`, `test_serve_api`, `test_deploy_engine`, `test_submission_check`, `test_paper_figures`): **`260 passed, 5 skipped in 19.66s`** (`5` skipped in `test_deploy_files.py:219-226` due to no POSIX `sh` on `PATH`).

### Bugs & Unresolved Defects Observed
1. **Vercel deploy config silently breaks `STANCE_API_URL` wiring and drops `Content-Security-Policy` headers (`NEW` — `Habit 9`, `Habit 11`)**
   - **Location:** [deploy/web/vercel.json](file:///k:/NLP/deploy/web/vercel.json#L1-L19), [deploy/web/.vercelignore](file:///k:/NLP/deploy/web/.vercelignore#L1-L3), [deploy/web/config.js](file:///k:/NLP/deploy/web/config.js#L1-L5), [deploy/web/build.sh](file:///k:/NLP/deploy/web/build.sh#L1-L23), [deploy/web/app.js](file:///k:/NLP/deploy/web/app.js#L266-L267)
   - **Flaw 1 (`config.js` empty while `build.sh` is ignored):** [deploy/web/.vercelignore](file:///k:/NLP/deploy/web/.vercelignore#L1-L2) excludes `build.sh` and `public/`, [deploy/web/vercel.json](file:///k:/NLP/deploy/web/vercel.json#L1-L19) defines no `buildCommand` or `outputDirectory`, and committed [deploy/web/config.js](file:///k:/NLP/deploy/web/config.js#L5) still sets `window.STANCE_API_URL = "";`. Deployed as-is on Vercel, [app.js](file:///k:/NLP/deploy/web/app.js#L267) hits `"This page is not connected to a model server (no API address configured)."` unless `deploy/web/config.js` is manually edited with the Modal API URL before deploy.
   - **Flaw 2 (Missing CSP HTTP header & zero Vercel tests):** Unlike [deploy/render.yaml](file:///k:/NLP/deploy/render.yaml#L16-L18), [deploy/web/vercel.json](file:///k:/NLP/deploy/web/vercel.json#L4-L18) omits `Content-Security-Policy` (so browsers enforce only `<meta http-equiv="Content-Security-Policy">` in [index.html](file:///k:/NLP/deploy/web/index.html#L6-L7), which ignores `frame-ancestors 'none'`, relying solely on `X-Frame-Options: DENY`). Meanwhile [tests/test_deploy_files.py](file:///k:/NLP/tests/test_deploy_files.py#L207-L214) only tests `render.yaml` and has zero validation of `vercel.json` or `.vercelignore`.
2. **Root [.gitignore](file:///k:/NLP/.gitignore#L1-L42) STILL lacks `.env` / secret patterns while `deploy/web/.env.local` holds a live Vercel OIDC token (`OPEN` / `PARTIAL` — `Habit 8`)**
   - **Location:** [.gitignore](file:///k:/NLP/.gitignore#L38-L42), [deploy/web/.gitignore](file:///k:/NLP/deploy/web/.gitignore#L1-L2), `deploy/web/.env.local` (`L1-2`), `git status`
   - **Flaw:** Root `.gitignore` only added `.vercel` (`L42`), NOT `.env`, `.env.*`, `*.pem`, or `*.key` (despite [PIPELINE.md](file:///k:/NLP/ml_pipeline/PIPELINE.md#L255)). `deploy/web/.env.local` (which holds a live `VERCEL_OIDC_TOKEN` JWT created by Vercel CLI) is currently ignored only by nested `deploy/web/.gitignore` (`.env*`), leaving any `.env*` / secret file outside `deploy/web/` unignored. Meanwhile orphan failed run dir `runs/qwen3_4b_qlora_en_hi_bn_loraplus_s42_20261201-012029_904eb0/` still leaves untracked files in `git status`.
3. **Half-migrated `Render -> Vercel` state & self-contradictory docs (`OPEN` / `WORSE` — `Habit 8`, `Habit 9`, `Habit 11`)**
   - **Location:** [deploy/config.yaml](file:///k:/NLP/deploy/config.yaml#L1,L86-L88), [deploy/README.md](file:///k:/NLP/deploy/README.md#L1,L11,L32,L96,L168-L186,L269,L349-L355), [deploy/render.yaml](file:///k:/NLP/deploy/render.yaml#L1-L30), [deploy/web/build.sh](file:///k:/NLP/deploy/web/build.sh#L2-L4), [deploy/web/config.js](file:///k:/NLP/deploy/web/config.js#L3), [paper.tex](file:///k:/NLP/docs/paper/paper.tex#L123), [paper.md](file:///k:/NLP/docs/paper/paper.md#L83), [docs/paper/README.md](file:///k:/NLP/docs/paper/README.md#L3,L93-L97), [captions.md](file:///k:/NLP/docs/paper/figures/captions.md#L9), [fig_method.png](file:///k:/NLP/docs/paper/figures/fig_method.png)
   - **Flaw:** [deploy/config.yaml](file:///k:/NLP/deploy/config.yaml#L86-L88) updated `allowed_origins` to `.vercel.app` while leaving lines `1` and `86-87` calling it `"Render static front-end"` / `"The Render static site origin(s)"`; [docs/paper/README.md](file:///k:/NLP/docs/paper/README.md#L93-L94) claims `"deploy/ still targets Render"` (and stamps `"about 12:00 IST"` at `L3` before `11:44 IST`) at the exact moment Vercel config/link files landed in `deploy/web/`; and `paper.tex:123`, `paper.md:83`, `deploy/README.md`, `render.yaml`, `build.sh`, `config.js:3`, `captions.md:9`, and `fig_method.png` all still reference `Render`.
4. **Prior carry-forward defects remain open (`OPEN`):**
   - [ml_pipeline/error_analysis.md](file:///k:/NLP/ml_pipeline/error_analysis.md), [docs/runbook_gate_c.md](file:///k:/NLP/docs/runbook_gate_c.md#L3-L5,L57,L194-L198), [PIPELINE.md](file:///k:/NLP/ml_pipeline/PIPELINE.md#L154,L200,L246), `configs/llm/qwen3_4b_qlora_en_hi_bn_loraplus.yaml:5,12-13`, [fig_values.json](file:///k:/NLP/docs/paper/figures/fig_values.json#L248-L251) (`per_file` truncation), [12_dev_macro_f1.png](file:///k:/NLP/ml_pipeline/figures/12_dev_macro_f1.png) (ordering / clipping), and [app.js](file:///k:/NLP/deploy/web/app.js#L294-L295) (`#job=` reload `401`).

---

## Check #75 — `2026-12-01 11:54`–`11:55` IST (`task-854` it. 53; Delta `11:46:12 -> 11:54:09`: `0` added, `2` modified, `0` removed, `0` new `runs.jsonl` records; snapshot `files=3113, runs=102`)

### Progress & Fixes Verified
- **Protected `{Gemma Team}` corporate author formatting in [refs.bib](file:///k:/NLP/docs/paper/refs.bib#L29-L30,L118) and [docs/paper/README.md](file:///k:/NLP/docs/paper/README.md#L56-L58,L84-L85):**
  - Braced `author={{Gemma Team} and ...}` in `gemma3_2025` (`refs.bib:118`) so `IEEEtran.bst` does not split `"Gemma Team"` into `"G. Team"`, and added explicit `.bbl` check instructions in [docs/paper/README.md](file:///k:/NLP/docs/paper/README.md#L84-L85) pointing to `[32]` in [paper.md](file:///k:/NLP/docs/paper/paper.md#L236).
  - Verified parity: `cites: 38`, `entries: 45`, `dupes: 0`, `missing: []`, `brace_diff: 0`, `gemma_team_braced: True`.

### Bugs & Unresolved Defects Observed
1. **[docs/paper/README.md](file:///k:/NLP/docs/paper/README.md#L3,L97-L98) still leaves `"deploy/ still targets Render"` contradicting [deploy/config.yaml](file:///k:/NLP/deploy/config.yaml#L88) (`OPEN` / `CARRY-FORWARD` — `Habit 8`, `Habit 9`)**
   - **Flaw:** Even when re-editing `docs/paper/README.md` at `11:53:10` IST (`L56-58`, `L84-85`), left `L97-98` stating `"deploy/ still targets Render"` (and `L3` at `"about 12:00 IST"`) despite Vercel artifacts and `allowed_origins: ["https://indic-climate-stance.vercel.app"]` already sitting in `deploy/`.
2. **All Check #74 Vercel, `.gitignore`, `Render` wording & carry-forward defects remain open (`OPEN`):**
   - [deploy/web/.vercelignore](file:///k:/NLP/deploy/web/.vercelignore#L1-L2) excludes `build.sh` & `public/` while [deploy/web/config.js](file:///k:/NLP/deploy/web/config.js#L5) has `window.STANCE_API_URL = "";` and [deploy/web/vercel.json](file:///k:/NLP/deploy/web/vercel.json#L1-L19) lacks `buildCommand`, `Content-Security-Policy` headers, and tests in `tests/test_deploy_files.py`.
   - Root [.gitignore](file:///k:/NLP/.gitignore#L1-L42) still lacks `.env*` / secret patterns (`deploy/web/.env.local` OIDC JWT ignored only by nested `deploy/web/.gitignore:2`); orphan `..._904eb0` files remain untracked in `git status`.
   - Remaining `"Render"` references ([deploy/config.yaml](file:///k:/NLP/deploy/config.yaml#L1,L86-L87), [deploy/README.md](file:///k:/NLP/deploy/README.md), [paper.tex](file:///k:/NLP/docs/paper/paper.tex#L123), [paper.md](file:///k:/NLP/docs/paper/paper.md#L83), [captions.md](file:///k:/NLP/docs/paper/figures/captions.md#L9), [fig_method.png](file:///k:/NLP/docs/paper/figures/fig_method.png)) and carry-forwards ([ml_pipeline/error_analysis.md](file:///k:/NLP/ml_pipeline/error_analysis.md), [docs/runbook_gate_c.md](file:///k:/NLP/docs/runbook_gate_c.md#L3-L5,L57,L194-L198), [PIPELINE.md](file:///k:/NLP/ml_pipeline/PIPELINE.md#L154,L200,L246), `configs/llm/qwen3_4b_qlora_en_hi_bn_loraplus.yaml:5,12-13`, [fig_values.json](file:///k:/NLP/docs/paper/figures/fig_values.json#L248-L251), [12_dev_macro_f1.png](file:///k:/NLP/ml_pipeline/figures/12_dev_macro_f1.png), [app.js](file:///k:/NLP/deploy/web/app.js#L294-L295)) remain open.
