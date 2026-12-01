# Audit-fix queue (verified 2026-11-30)

Source: Gemini audit `audit-2026-11-29.md`, re-verified by two independent agents per finding. Only the items below are real. Line numbers in the audit are stale: locate code by symbol name.

## Preconditions (check first, stop if any fails)
1. The other session is finished: no uncommitted edits it is still making. Run `git status` and `git log -3`, read the tail of `ml_pipeline/PIPELINE.md`, and confirm it states no step is in progress. If unsure, ask the user.
2. Baseline: `k:\NLP\.venv\Scripts\python.exe -m pytest -q` and record the result. Known failure before any fix: `tests/test_llm_config.py` file-count lock and its `data/processed/train.csv` read (task 5).
3. Work on a new branch `audit-fixes`. One commit per task. Commit message ends with the attribution line from the session reminder.

## Rules
- Do not run training, eval, prediction or `vram_probe` on GPU. Do not append to `ml_pipeline/runs.jsonl`. Do not touch AISoMe test data or labels.
- Do not edit or invent any score. Do not touch `runs/`, `data/external/*/raw/`.
- Each task: failing test first where code changes (TDD), minimal change, run the full suite, then commit.
- `ml_pipeline/PIPELINE.md` must stay cp1252-safe (ASCII only): write non-ASCII as `<U+XXXX>`. Edit it in place with small edits, never replace the file.
- Do not `pip install` anything (project gate: ask first). Task 4 only edits `pyproject.toml`.
- Deleting or replacing `CLAUDE.md`, `PIPELINE.md` or tracked files other than `src/stance.egg-info` (index-only removal) needs explicit approval with the target listed first.
- Tasks marked DECISION need the user's explicit answer. Skip them and list them in the final report if unanswered.

## Tasks, in order

### 1. Docs: `CLAUDE.md` and `AGENTS.md` are stale (#20), DECISION on overwrite
- Both still specify TF-IDF as a baseline, and `views/tfidf.py`, `heads.py`, `fusion.py` (never built or since deleted).
- Draft an updated version based on `docs/handoff/CLAUDE.md` and the real `src/stance/` tree (`ls src/stance src/stance/llm`). Show the user the diff. Do not overwrite until approved. `CLAUDE.md` holds the user's recorded decisions, so do not alter any decision, only the stale structure and baseline text.
- Do NOT edit `docs/handoff/CLAUDE.md` L61 or `docs/TRD.md` L174-182: they were accurate when written.

### 2. Docs: stale draft text (#21)
- `ml_pipeline/01_eda.py` ~L388-407: remove or mark as superseded the "Step 3 DRAFT" contract, two-stage gate, TF-IDF baseline, "Gate A is not approved".
- `ml_pipeline/PIPELINE.md` ~L11: the heading "Step 3 problem contract (DRAFT...)" and the two-stage/TF-IDF text. Mark as superseded by the current contract.
- Leave the quoted "208 blank rows" in the PIPELINE.md correction note.

### 3. Docs: research brief stub (#19)
- `docs/research/2026-11-17-research-brief.md` is 159 B and the raw JSON is 0 B (both gitignored).
- Repoint `docs/TRD.md` ~L105, `ml_pipeline/PIPELINE.md` ~L51 and the "Research" line in `CLAUDE.md` to `docs/research/2026-11-17-dataset-hunt.md` and `docs/research/2026-11-29-llm-sources.md`. Do not fabricate brief content.

### 4. Packaging (#16)
- `pyproject.toml`: add `peft`, `bitsandbytes`, `accelerate` (check the versions installed in `.venv` with `pip list`). CLAUDE.md says "add nothing without a stated reason": the reason is that they are imported under `src/stance/llm/`.
- `git rm -r --cached src/stance.egg-info` and add `*.egg-info/` to `.gitignore`.
- `scripts/download_external.py` and `scripts/inspect_external.py`: replace hardcoded `k:\NLP\data\external` with `Path(__file__).resolve().parents[1] / "data" / "external"`.
- Do NOT change the `.gitignore` adapter rules: `adapter_model.safetensors` and `pissa_init/` are already covered.

### 5. Test portability (#15)
- `tests/test_llm_config.py`: the config-directory file-count lock currently fails. Replace the hard-coded count with property checks (every shipped config loads, has a unique name, follows the brief). The test that reads `data/processed/train.csv` must skip with a clear message when the file is missing, or use a small fixture marked synthetic.
- Do NOT add ablation rows 6/7: the TRD schedules them after rows 4-5.

### 6. `final_test.py` winner selection (#2)
- `scripts/final_test.py` `select_winner()`: skip runs whose `run_dir` does not exist and runs whose `kind` is not the encoder kind handled by that script. If an LLM run is the best, fail with a clear message pointing at `predict_llm.py` rather than crash reading `train_config.yaml`.
- Tests next to `tests/test_final_and_app.py` and `tests/test_calibrate_scripts.py`: add cases for missing dir and LLM kind.
- Note: pre-registered rule from 2026-11-19 stays unchanged. Only add guards.

### 7. Submission header, DECISION (#3)
- Three headers disagree: `configs/default.yaml` `[ID, Label]`, `docs/TRD.md` `id,label`, `data/external/aisome2026_test/SOURCE.md` `ID, Predicted Label`.
- Ask the user which one the submission must use (check the FIRE 2026 AISoMe task page if reachable). Then set it in config and docs and add a test that the written CSV header matches it.
- Same task: in `scripts/predict_llm.py`, `--device cpu` with `load_in_4bit: true` should give an explicit message (it already raises `ValueError`, keep that unless the user wants auto-disable). Keep the strict 4-column input check.

### 8. Script guards (#4, #5)
- `if args.limit:` becomes `if args.limit is not None:` with `args.limit < 1` rejected, in `scripts/llm_eval.py`, `scripts/train_qlora.py`, `scripts/train_encoder.py`, `kaggle/train_qlora_kaggle.py`. Add a small argparse test.
- `scripts/vram_probe.py`: reject `--steps < 1` right after parsing, before model load. Pass `class_weights` when `cfg.class_weighted`. Leave the "longest real rows" worst-case measurement as is.

### 9. Reporting (#14)
- `src/stance/report.py`: surface `weighted_f1`, `kind`, and `dev_slices.dhoroni_bn`. Remove the duplicate `usable_runs()` / `latest_per_seed()` calls in `write_report()`. Keep `tfidf` in `BASELINE_MODELS` (9 records remain in `runs.jsonl`).
- `tests/test_metrics.py`: assert `weighted_f1`.
- Regenerate `ml_pipeline/results.md` from logged runs only, with the repo's report command. Never type numbers by hand.

### 10. Dead code (#17)
- Remove `to_stage1`, `to_stage2`, `decode` from `src/stance/labels.py` and their tests. Fix the `canonical()` docstring. Keep the label-scheme guard.

### 11. Small items
- `tests/test_final_and_app.py` `_call()`: use `urllib.request.ProxyHandler({})`, and make `test_predict_rejects_bad_input` assert the JSON error body (#6).
- `docs/TRD.md` ~L126: change "unparseable output is NONE" to say that `parse_answer` returns `None` and the caller counts it (#18).

## Not to change (verified as wrong or by design)
#9 first-token scoring, #12 mandatory `en`, #13 config round-trip, #22 generator model id, #10 oversample order, #7/#8 latent only (optional later: key hashes by relative path), #1 app is encoder-only until deployment (user deferred), #11 Dhoroni truncation (optional: head+tail truncation, only if the user wants a new eval round).

## Final report (to the user)
List per task: done / skipped / needs decision, test counts before and after, and the commit hashes. Do not merge or push without the user's yes.
