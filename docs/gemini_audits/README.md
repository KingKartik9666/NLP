# Gemini Continuous Audit Ledger

Read-only continuous evaluation log created alongside the active Claude Code session. **Zero project or Claude files are modified by this audit.**

## Files
- [findings_log.md](file:///k:/NLP/docs/gemini_audits/findings_log.md) — Chronological record of concrete bugs, wrong approaches, misinterpreted logics/values, wrong/stale results, bloated/duplicated code, and AI slop.
- [habit_tracker.md](file:///k:/NLP/docs/gemini_audits/habit_tracker.md) — Cross-session record of Claude's recurring behavioral tendencies, engineering habits, and failure patterns.
- Baseline prior snapshot: [audit-2026-11-29.md](file:///k:/NLP/docs/audit-2026-11-29.md).

## Latest Snapshot (`2026-12-01 11:26` IST)
- **Tracked workspace files (excluding `.venv`, `.git`, caches, `docs/gemini_audits/`)**: `3,107` (`Check #71` delta: `3` added [`submission_{hi,bn}.validation.json`, `tests/test_deploy_web.py`], `42` modified across `deploy/{web/*,README.md,engine.py,preflight.py}`, `src/stance/{serve,submission_check}.py`, `tests/test_{deploy_engine,serve}.py`, `docs/paper/figures/*`, `ml_pipeline/{PIPELINE,results,comparisons,error_analysis_tables}.md`, `ml_pipeline/figures/{12_*,13_*}.png`; `update_snapshot.py` synced at `11:26:18`)
- **Test suite**: full suite last ran at `01:22` (`3 failed, 943 passed, 6 skipped, 2 deselected`); Check #68 (`test_results.py` + `test_error_analysis.py`): **`38 passed in 6.65s`**; Check #71 (`task-2043` across `test_deploy_web`, `test_serve`, `test_serve_api`, `test_deploy_files`, `test_deploy_engine`, `test_submission_check`, `test_paper_figures`): **`260 passed, 5 skipped in 16.26s`** (`5` skipped in `test_deploy_files.py`; Node `app.js` tests ran and passed)
- **`ml_pipeline/runs.jsonl` records**: `102` (`#88` `Gemma-3-4B QLoRA s42`: dev **`0.7432`**; `#100` `LoRA+ s42` `69cf0d`: dev **`0.6680`**, `dhoroni_bn` `0.2653`; `#101` `T=1.2166`: **`0.6680`**; `#102` `T+bias`: dev **`0.6855`**, `dhoroni_bn` **`0.2414`**)
- **GPU queue & Gate C ([queue_2026-12-01.log](file:///k:/NLP/logs/queue_2026-12-01.log), [predict_test_8b.log](file:///k:/NLP/logs/predict_test_8b.log))**: **ALL DONE (`EXIT 0`)** — Gate C complete and both `.validation.json` reports saved (`ok: true`, `500` rows each); user switched front-end host decision to **Vercel** (`11:20` IST) pending sync across `deploy/` & `fig_method`
