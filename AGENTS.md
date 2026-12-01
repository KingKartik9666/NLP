# Indic Climate-Stance Detector (Hindi + Bengali) — project instructions

Origin: CSET 346 NLP, PJ01 (mentor: Dr. Supriya Chanda). The course deck is background context only; the user decided (2026-11-17) the project is independent of it, so deck details (CSV header, milestone wording, model list) are not requirements. Read `ml_pipeline/PIPELINE.md` first every session and resume from the first unfinished step.

## Decisions already made (do not re-litigate)
- **Task**: stance of a YouTube comment toward ONE fixed claim: "Climate change and global warming is a serious concern."
- **Labels (user, 2026-11-18: keep it simple)**: ONE flat 3-way classifier: FAVOUR (pro) / AGAINST (anti) / NONE (unrelated or neutral). No two-stage gate, no fusion. Label scheme lives in config, not in code. Prediction CSV header configurable.
- **Models compared**: TF-IDF + linear SVM (via translate-test) as baseline; fine-tuned MuRIL-base, XLM-R-base, mBERT; best single model on dev wins. Text only.
- **Hardware**: RTX 4050, 6 GB VRAM. Base-size encoders only, fp16/bf16 autocast, max_len 128, gradient accumulation. Verify before claiming XLM-R-large fits.
- **Data (chosen as the project's own data source, since the project no longer depends on instructor files)**: public FIRE 2026 AISoMe track data (`docs/research/2026-11-17-dataset-hunt.md`). Training data is ENGLISH only: GWSD (Luo et al. 2020, 2,050 news sentences, same target claim) + SemEval-2016 T6 climate target (IDs 614-1008). Test = 500 Hindi + 500 Bengali YouTube comments in `data/external/aisome2026_test/`, labels hidden. So this is **zero-shot cross-lingual transfer**: multilingual encoders (MuRIL, XLM-R) are the core; TF-IDF only works via translate-test. Raw files in `data/external/*/raw/` are read-only.
- **Test-set rule**: never hand-label, LLM-label or tune on the 1,000 AISoMe test comments. Profiling their inputs (script, length, Romanized share) is allowed; they are predicted once for submission.
- **Model selection** (user decision 2026-11-17): English held-out (GWSD in_held_out_test + SemEval climate test gold) plus IndicTrans2 translations of those same held-out rows. Translation model: IndicTrans2 distilled (user decision). Per-language acceptance rules below apply only once such a dev set exists.
- **Research**: `docs/research/2026-11-17-research-brief.md` (verified findings, open questions). No public Hindi/Bengali climate-stance dataset was found. A third-party model card for this exact claim exists (`Aakash25-11-04/Climate_Stance_Indic`): cite as related work only; never copy its code, data or numbers as ours.

## Metrics (what "better" means)
- **Primary: Macro-F1** (3-class final; also report binary pro/anti Macro-F1 for stage 2).
- **Always report together**: per-class precision/recall/F1, **balanced accuracy (= macro recall, what we mean by "macro accuracy")**, plain accuracy, confusion matrix, Hindi vs Bengali split.
- Every number is relative to two baselines: majority-class and TF-IDF + linear SVM. A model that cannot beat TF-IDF is reported as such.
- Never write a score into code, docs or slides that did not come from a logged run.

## Improvement loop (adapted from `workflows/prompt-iterate.js`; applies to every model/design change)
1. **Freeze evals first**: dedup, then language-stratified train / val / test split. Seed fixed, fingerprint recorded. Test is touched ONCE at pipeline step 14.
2. **One hypothesis per round**, written down before running, and citing specific failing val/dev examples or a measured slice (e.g. "NONE recall 0.41; errors are Romanized comments"). Generic advice ("tune more") is invalid.
3. **Change one thing** (loss, head, view, threshold, augmentation, fusion). Run with >= 3 seeds; log config + metrics to `ml_pipeline/runs.jsonl`.
4. **Grade on validation only**, with graders separate from the author of the change: a reviewer agent that sees metrics and predictions, not the author's reasoning.
5. **Accept** only if val Macro-F1 improves by more than seed noise (mean gain > 1 sd and > 0.01) AND no class recall drops > 0.05 AND neither language regresses > 0.03. Otherwise reject and log why.
6. **Stop** after 2 consecutive rejected rounds or 5 rounds total, then error-analyse (step 13) and ask the user before continuing.
7. Tune thresholds, class weights and fusion weights on validation (stacking: meta-learner on out-of-fold predictions only). Never on test. Val is reused each round, so it leaks slowly; test is the only unbiased number.
8. **Imbalance** levers in order: class-weighted CE, threshold tuning, focal loss, resampling train only. Resample after the split, never before.

## Process rules
- Follow the `ml-pipeline` skill: no fitting before Gate A, no training before Gate B, no test evaluation before Gate C. Stop at each gate and ask for an explicit yes. Hooks enforce this; do not route around them.
- Research claims need a primary URL (HF card, arXiv, ACL Anthology). Say "not found / unverified" rather than guess. Never invent datasets, citations or results.
- Use subagents for parallel work, but freeze interfaces first (one agent writes the protocols; others implement against them; a reviewer runs last).
- Challenge weak reasoning; technology (BERT, ensembles) is not novelty by itself. Say who the user is, what the alternatives are and how success is measured.

## Code structure (keep it clean)
```
src/stance/
  config.py        # typed dataclasses loaded from configs/*.yaml
  data.py          # schema: id, text, label, lang; loaders; split via guard
  normalize.py     # NFC, script detection, URL/emoji/hashtag, elongation (no fitting)
  views/           # one file per view: tfidf.py, encoder.py (MuRIL/mBERT/XLM-R)
  heads.py         # relevance gate + binary pro/anti head
  fusion.py        # late fusion, OOF stacking
  train.py         # one loop for encoders; seeds; fp16; early stopping
  evaluate.py      # all metrics above, per-language slices
  predict.py       # ID, Predicted Label CSV
configs/           # yaml only; no magic numbers in code
tests/             # pytest; synthetic fixtures clearly marked, never reported as results
ml_pipeline/       # PIPELINE.md, notebooks, figures, runs.jsonl
```
- Small typed functions, `Protocol` interfaces for View / Head / Fusion, no global state, no copy-paste between views.
- **Dependencies (keep minimal)**: torch, transformers, scikit-learn, pandas, pyyaml. Dev only: pytest, matplotlib, marimo. Add nothing else without a stated reason.
- Env: `py -3.11 -m venv k:\NLP\.venv`; run with `k:\NLP\.venv\Scripts\python.exe`.
