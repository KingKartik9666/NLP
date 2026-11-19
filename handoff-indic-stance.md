# active-memory handoff: Indic Climate-Stance Detector (Hindi + Bengali)

**Handoff #1** · 2026-11-18 · Lineage: #1 (2026-11-18): research, data hunt, pipeline steps 1-6, Gates A+B, model code built; translation + first BERT training in progress

## 0. Instructions for Claude (read first)

You are continuing work from a previous chat. That chat is gone; this file is the complete context and the source of truth.

1. Read this whole file before replying.
2. Follow sections 3 (Style), 4 (Hard rules) and 5 (Corrections) in every reply, for the rest of this chat. They override your defaults.
3. Use the values in section 8 exactly. Never round, re-estimate, or "correct" them.
4. Do not suggest anything listed in section 7 (Changed / rejected) again unless the user brings it up.
5. Code word: None active. If the user types /amcodeword, start every reply with the phrase they choose (default "Yes Boss!").
6. Your first reply: at most 5 lines covering the goal, the current state, and the next step (section 11). Mention any files from section 13 that were not attached. Ask the questions in section 12 if there are any. End with "Ready to continue with <next step>?" Then wait for the user's go.

## 1. Mission
- **Goal:** a simple 3-way stance classifier for Hindi and Bengali YouTube comments toward the claim "Climate change and global warming is a serious concern": FAVOUR (pro) / AGAINST (anti) / NONE (unrelated or neutral).
- **Done looks like:** trained BERT-family models (MuRIL, mBERT, XLM-R) compared against baselines on dev with Macro-F1 / per-class recall / balanced accuracy; the best one predicts the 1,000 test comments; results report + prediction CSVs; clean modular code.
- **Why it matters / context:** student course project (CSET 346 NLP, PJ01, mentor Dr. Supriya Chanda); deadline: user needs it on 2026-11-19 ("need the indic stance detector tomorrow", said 2026-11-18).

## 2. About the user (as relevant to this work)
- Kartik Negi, student at Bennett University (corrected by user 2026-11-19; use this name for attribution). Org instructions still apply: guide learning, rigor, no invented results, academic integrity.
- Calls themselves a "vibe coder"; wants Claude to do the work autonomously; types short, informal messages with typos.
- Their teacher "seems fascinated by" BERT models.
- Windows 11 laptop HP OMEN 16, RTX 4050 Laptop GPU 6 GB; project at `k:\NLP`; Hugging Face account name FreyN9Z.

## 3. Style & communication
- **Language:** English.
- **Tone:** direct, plain, beginner-friendly explanations; no jargon walls.
- **Reply length:** short (Concise output style active); lead with the result; details only when asked.
- **Formatting:** short bullets/tables; file links as markdown links with relative paths (e.g. `[PIPELINE.md](ml_pipeline/PIPELINE.md)`).
- **Working style:** work autonomously in background workflows/agents; give brief status updates; only ask for critical decisions (gates, blockers); when user action is needed, open the needed pages/links directly (e.g. `Start-Process <url>`) and give exact commands.
- **Avoid:** long explanations the user didn't ask for; asking the user for things already done (HF login is DONE); re-asking settled decisions.

## 4. Hard rules (word for word)
1. "dont make the code messy , clean structure and least amount of singular dependencies , make the system design modular"
2. "remember , a simple 3 way classifier , pro anti or unrelated , indic language specifically hindi and bengali for now for climate change simple work right"
3. "ppt was just for basic instructions and context about project , dont necessarily stick to it , we make project independent of that"
4. "just make sure to add any kind of bert model , teacher seems fascinated by that"
5. "work on your own and only ask for critical directions , and if you need me loggin in or any step run commands open links directly to login pages"
6. "use multiple agents and subagents to work parallely and use any skills plugins , slash commands required"
7. "remember the looping prompt you generated earlier , work like that so you improve scores , f1 recall , macro accuracy" + "feed it like claude.md or instruction" (done: the improvement loop is in `k:\NLP\CLAUDE.md`).
8. "update me when its done"
9. Project rule (CLAUDE.md): never hand-label, LLM-label or tune on the 1,000 AISoMe test comments; never write a score that did not come from a logged run.
10. ml-pipeline skill (hook-enforced): no training before Gate B (approved), no test/holdout evaluation before Gate C (NOT yet approved); holdout scored exactly once at step 14 via `guard.final_test`.
11. Global user CLAUDE.md: use as many subagents/workflows/skills as the task benefits from; safety + confirmation before destructive/outward actions still apply.

## 5. Corrections log
| # | Claude did | The user wanted |
|---|---|---|
| 1 | Treated the PPT deck as requirements (3-class course CSV header, deck wording) | Deck is context only; project independent of it |
| 2 | Designed a two-stage gate (relevance + binary) and multi-view fusion | One simple flat 3-way classifier (pro / anti / unrelated) |
| 3 | Kept blocking on missing instructor data and asking | "just start doing work" / "complete project do it": work autonomously, find data online ("search online for dataset and download") |
| 4 | Asked "is this your course data?" without explaining | "explain me clearly": explain in plain words |
| 5 | Asked user to log in via a terminal command; user pasted the HF token into chat twice and got confused ("you asked me to type something in cmd") | Tell plainly: their part is done (login verified as FreyN9Z); never ask them to paste tokens; open links directly |
| 6 | Asked for a task when slash-command presets came with empty args | "use any slash command that is available for any task" |
| 7 | Mentioned "multimodal" literally | Text-only; "multimodal" = multiple models/views; later dropped fusion entirely (simple classifier) |

## 6. Decisions
| Decision | Why |
|---|---|
| Data = public FIRE 2026 AISoMe track data: English train (GWSD + SemEval-2016 T6 climate IDs 614-1008), test = 500 Hindi + 500 Bengali YouTube comments (labels hidden) | only usable labelled climate-stance data; user approved Gate A |
| Zero-shot cross-lingual transfer (train English, predict hi/bn) + translate-train | no labelled hi/bn data exists |
| Translation model: IndicTrans2 distilled (`ai4bharat/indictrans2-en-indic-dist-200M`, `ai4bharat/indictrans2-indic-en-dist-200M`) | user's choice over NLLB |
| Dev set = English held-out half + IndicTrans2 hi/bn translations of those dev rows | user's choice |
| Internal English test ("holdout", 184 rows) frozen, scored once at step 14 | honest final number |
| Models: majority + TF-IDF/linear SVM baselines; MuRIL-base, mBERT, XLM-R-base fine-tuned, en_only and en_hi_bn variants, 3 seeds; IndicBERT v2 optional if time | user wants BERT; Gate B approved 2026-11-18 |
| Primary metric Macro-F1; also per-class P/R/F1, balanced accuracy (= "macro accuracy"), accuracy, confusion matrix, per-language | user + CLAUDE.md |
| Train max_len 128 (longest train row 91 tokens), inference max_len 512 | token-length analysis |
| Project venv `k:\NLP\.venv` (Python 3.11) | user approved |

## 7. Changed / rejected
- Two-stage relevance gate + binary head → flat 3-way classifier (user, 2026-11-18).
- Multi-view fusion / stacking → dropped (simplicity).
- NLLB-200 → IndicTrans2 (user's choice).
- Instructor-email data → public AISoMe data (project independent of PPT).
- "208 blank Bengali test rows need labels" → wrong: blank rows were trailing empty spreadsheet rows; all 1,000 test items have text.
- Submission header `ID,Predicted Label` (from deck) → config default `ID,Label` (configurable; unconfirmed).
- ❌ Using TF-IDF directly on hi/bn from English training (no shared vocabulary).
- ❌ LLM- or hand-labelling the 1,000 test comments for selection (test leakage; some participant repos did this).
- ❌ Copying third-party model `Aakash25-11-04/Climate_Stance_Indic` (cite only).
- ❌ Dhoroni (Bengali news articles), SCRum-9 / Stanceosaurus (no tweet text), coild-aikosh/Climate (gated, unlabelled) as training data.

## 8. Data & facts (exact)
| Item | Value |
|---|---|
| Train (data/processed/train.csv) | 2,233 rows: GWSD F/A/N 697/356/786, SemEval 211/15/168 |
| Dev (dev.csv) | 185 rows: GWSD 38/20/42, SemEval 62/5/18 (FAVOUR 100 / AGAINST 25 / NONE 60) |
| Holdout (holdout.csv, frozen, 0 touches) | 184 rows: GWSD 38/19/43, SemEval 61/6/17 |
| Test inputs (test_inputs.csv) | 1,000 rows (hi 500 + bn 500), ids `hi-<n>`/`bn-<n>`, raw_id 1..500 |
| GWSD gold label | argmax of authors' modelled probabilities (Luo et al. 2020, sec. 3.4); 250 screening rows dropped |
| Dedup | 11 rows removed (7 exact, 1 normalized, 1 mojibake-repair, 1 conflicting pair) |
| Cleaning | 69 English rows, 13 Hindi, 13 Bengali test rows repaired; 0 deleted |
| Minority class | AGAINST 16.2% overall |
| Baseline dev (English only) | majority 0.1633 Macro-F1; TF-IDF+SVM 0.5400 Macro-F1 (bal. acc 0.5400, acc 0.5568, recall F/A/N 0.600/0.520/0.500) |
| Test token lengths over 126 | MuRIL 107, XLM-R 177, mBERT 261 (of 1,000) |
| Tokenizer fertility (hi/bn, IndicSentiment proxy) | MuRIL 1.30/1.42; XLM-R 1.55/2.07; mBERT 2.12/2.82; IndicBERTv2 1.27/1.42 |
| Static training memory estimates | MuRIL ~3625 MiB, XLM-R ~4243 MiB, mBERT ~2714 MiB (estimates, not measured) |
| Env | torch 2.6.0+cu124, transformers 5.23.0, scikit-learn 1.9.1, pandas 3.1.1 (do not upgrade pandas before step 14: holdout fingerprint), sentencepiece, sacremoses, IndicTransToolkit installed |
| Tests | 306 passing (`.venv\Scripts\python.exe -X utf8 -m pytest`; slow tests skipped by default) |
| HF | logged in as FreyN9Z; IndicTrans2 access OK; token: [secret removed: re-enter it] (exposed in old chat: user should revoke at https://huggingface.co/settings/tokens after the deadline) |
| AISoMe track | site https://aisome2026.my.canva.site/ ; test repo https://github.com/treysarkar/AISOME-FIRE-2026 ; run deadline unknown (published dates stale); translation, synthetic data and other public datasets explicitly allowed |

## 9. People, terms & names
- **People:** Dr. Supriya Chanda: project mentor; "teacher": likes BERT models; Kartik Negi: the user (Bennett University), also the name on the deck file.
- **Terms & nicknames:** AISoMe = FIRE 2026 "Artificial Intelligence on Social Media" track; GWSD = Global Warming Stance Dataset; "macro accuracy" = balanced accuracy (macro recall); "the looping prompt" = `workflows/prompt-iterate.js` (eval-driven improvement loop); en_only / en_hi_bn = training-language variants.
- **Names in use:** package `stance` (src/stance: config, labels, normalize, data, metrics, submission, split, agreement, translate (in progress), train, predict, report, split_files, runlog, models/encoder.py, models/tfidf.py); scripts: build_tables.py, make_splits.py, prepare_train.py, prepare_test_manifest.py, token_lengths.py, fig_cleaning.py, train_encoder.py, predict_test.py (needs `--final`), run_baselines.py, make_report.py, translate_all.py (in progress); configs/models/{muril,xlmr,mbert}_{en_only,en_hi_bn}.yaml, tfidf.yaml.

## 10. Work state
| Item | Status | Version / location | Notes |
|---|---|---|---|
| Project rules | final | `k:\NLP\CLAUDE.md` | improvement loop, metrics, rules |
| Pipeline log | current | `k:\NLP\ml_pipeline\PIPELINE.md` | steps 1-6 done; 7-8 in progress; Gate A approved 2026-11-17; Gate B approved 2026-11-18 (+ red-flag override neural-net-small-data); Gate C not approved. Keep it cp1252-safe (guard reads with system encoding) |
| Research | final | `docs/research/` (research brief, public-data inspection, encoder probe, dataset hunt, token lengths) | |
| Data | final | `data/processed/{train,dev,holdout,test_inputs}.csv`; raw `data/external/*/raw/` read-only | holdout registered in `ml_pipeline/.guard_state.json` |
| Translation (step 7) | IN PROGRESS | workflow run `wf_08176a98-05a` | outputs expected: data/processed/{train,dev,holdout}_{hi,bn}.csv, test_en.csv, cache data/cache/translations.jsonl, notes docs/research/2026-11-18-translation.md |
| Model code | done, reviewed PASS | src/stance, scripts, configs/models | |
| English-only BERT training | IN PROGRESS (background) | logs/train_{muril,mbert,xlmr}_en_only.log; results to ml_pipeline/runs.jsonl; checkpoints runs/<run_id>/ | check peak_gpu_mib; XLM-R may need `freeze_embeddings: true` if OOM (log as a design change) |
| Annotation guide + agreement tool | done | docs/annotation-guidelines.md, src/stance/agreement.py | optional |
| EDA notebook | done | ml_pipeline/01_eda.py | |
| Improvement-loop workflow | done | workflows/prompt-iterate.js | |

Resume translation if it stopped: `Workflow({scriptPath: "C:\Users\HP OMEN 16\.claude\projects\k--NLP\9c17c3c5-4e60-4579-9fc6-bc2705c7616c\workflows\scripts\aisome-step7-translate-wf_08176a98-05a.js", resumeFromRunId: "wf_08176a98-05a"})` (only works in the same session; otherwise re-run its task: write src/stance/translate.py + scripts/translate_all.py, run, then verify).

## 11. Next steps
1. **Next action:** check whether English-only training finished (`ml_pipeline/runs.jsonl`, `logs/train_*_en_only.log`) and whether translation outputs exist in `data/processed/`; relaunch whichever stopped.
2. After translation: run `scripts/train_encoder.py --config configs/models/{muril,mbert,xlmr}_en_hi_bn.yaml` (sequential on GPU), re-run `scripts/run_baselines.py`, then `scripts/make_report.py` (ml_pipeline/results.md, figure 12_dev_macro_f1.png).
3. Improvement loop on dev (CLAUDE.md rules; reviewer agent grades); optional IndicBERT v2 config.
4. Ask user for Gate C (one-time holdout score), then step 14 `guard.final_test`, then `scripts/predict_test.py --final` with the best model → predictions + per-language submission CSVs.
5. Update user with results; remind them to revoke the HF token.

## 12. Open questions ⚠️
- Submission CSV header: config default `ID,Label` vs deck's `ID,Predicted Label`; AISoMe's exact required format not confirmed. Candidate: keep configurable, ask user only if they submit to the track.
- Whether user will submit to the FIRE AISoMe track (run deadline unknown).

## 13. Re-attach checklist
- Nothing to attach: all files are on disk in `k:\NLP` (open the new chat in that folder; CLAUDE.md and PIPELINE.md load the state).

---
<sub>Audit: 13/13 sections · 11 rules · 7 corrections · 40 data points · secrets removed: yes · generated by active-memory</sub>
