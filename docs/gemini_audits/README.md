# Gemini Continuous Audit Ledger

Read-only continuous evaluation log created alongside the active Claude Code session. **Zero project or Claude files are modified by this audit.**

## Files
- [findings_log.md](file:///k:/NLP/docs/gemini_audits/findings_log.md) — Chronological record of concrete bugs, wrong approaches, misinterpreted logics/values, wrong/stale results, bloated/duplicated code, and AI slop.
- [habit_tracker.md](file:///k:/NLP/docs/gemini_audits/habit_tracker.md) — Cross-session record of Claude's recurring behavioral tendencies, engineering habits, and failure patterns.
- Baseline prior snapshot: [audit-2026-11-29.md](file:///k:/NLP/docs/audit-2026-11-29.md).

## Latest Snapshot (`2026-12-01 11:55` IST)
- **Tracked workspace files (excluding `.venv`, `.git`, caches, `docs/gemini_audits/`)**: `3,113` (`Check #75` delta: `0` added, `2` modified [`docs/paper/README.md`, `docs/paper/refs.bib`]; `update_snapshot.py` synced at `11:55:04`)
- **Test suite**: full suite last ran at `01:22` (`3 failed, 943 passed, 6 skipped, 2 deselected`); Check #68 (`test_results.py` + `test_error_analysis.py`): **`38 passed in 6.65s`**; Check #74 (`task-2180` across `test_deploy_files`, `test_deploy_web`, `test_serve`, `test_serve_api`, `test_deploy_engine`, `test_submission_check`, `test_paper_figures`): **`260 passed, 5 skipped in 19.66s`** (`5` skipped in `test_deploy_files.py:219-226`; Node `app.js` tests ran and passed)
- **`ml_pipeline/runs.jsonl` records**: `102` (`#88` `Gemma-3-4B QLoRA s42`: dev **`0.7432`**; `#100` `LoRA+ s42` `69cf0d`: dev **`0.6680`**, `dhoroni_bn` `0.2653`; `#101` `T=1.2166`: **`0.6680`**; `#102` `T+bias`: dev **`0.6855`**, `dhoroni_bn` **`0.2414`**)
- **GPU queue & Gate C ([queue_2026-12-01.log](file:///k:/NLP/logs/queue_2026-12-01.log), [predict_test_8b.log](file:///k:/NLP/logs/predict_test_8b.log))**: **ALL DONE (`EXIT 0`)** — `LoRA+ s42` independently graded `REJECT` (`grading_2026-12-01.md:305`); Gate C validation reports saved (`ok: true`, `500` rows each); `paper.tex` + `paper.md` + `docs/paper/README.md` + `main_results_ieee.tex` + `refs.bib` synced (`38` cites, `45` entries, `0` missing, `{Gemma Team}` braced); `Render -> Vercel` migration remains half-applied (`deploy/config.yaml:88` + `deploy/web/vercel.json` added, `config.js` empty with `build.sh` `.vercelignore`-d, `vercel.json` lacks CSP, root `.gitignore` lacks `.env*`, and `docs/paper/README.md:97-98` / `deploy/` / `paper.*` / `fig_method` still say Render)
