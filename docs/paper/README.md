# IEEE conference paper: build notes and open items

State as of 2026-12-02 (about 02:30 IST). The source of truth is `paper.tex`; `paper.md` mirrors it
in readable form (same text and numbers, IEEE-order citation numbers, figures numbered as in the PDF with
`\datafigfalse`). Keep the two in sync.

## Files

| File | Needed to compile? | What it is |
|---|---|---|
| `paper.tex` | yes | The paper (`\documentclass[conference]{IEEEtran}`), sections I-X plus references; Tables II (paired dev bootstrap) and III (held-out evaluation) are inline |
| `refs.bib` | yes | 44 verified entries (37 cited) plus one IEEEtran control entry (`IEEEexample:BSTcontrol`). 37 entries are copied field for field from the BibTeX in `docs/research/2026-11-29-llm-sources.md` and `docs/research/2026-11-29-tech-2024plus.md`; `aisome2026` is built from the verified track URL; six entries were added or replaced on 2026-12-01 from official sources (listed in the `refs.bib` header) |
| `tables/main_results_ieee.tex` | yes | Table I, `\input` by `paper.tex`. Hand-adapted from `tables/main_results.md` (regrouped rows, recall columns merged); every value checked against that file |
| `figures/fig_method.pdf` | yes | Fig. 1 (method; Fig. 2 if the data figure is switched back on) |
| `figures/fig_data_balance.pdf` | only with `\datafigtrue` (currently off) | Class balance per data set (Fig. 1 when on) |
| `figures/fig_main_results.pdf` | yes | Fig. 2 (dev Macro-F1 per model; includes the LoRA+ row) |
| `figures/fig_imbalance.pdf` | yes | Fig. 3 (per-class recall of the imbalance rounds) |
| `figures/fig_confusion_8b.pdf` | yes, unless switched off | Fig. 4 (8B confusion matrices) |
| `paper.md` | no | Readable mirror for review (uses the `.png` versions of the figures) |
| `figures/*.png`, `figures/12_*`, `figures/13_*`, `captions.md`, `fig_values.json`, `tables/main_results.{md,tex}` | no | Sources and provenance; harmless if uploaded |

## Compile on Overleaf (no local TeX install needed)

1. Overleaf, then New Project, then Blank Project. Delete the default `main.tex`.
2. Upload `paper.tex` and `refs.bib` to the project root.
3. Create a folder `tables` and upload `tables/main_results_ieee.tex` into it.
4. Create a folder `figures` and upload the five `figures/fig_*.pdf` files into it. Folder and file
   names must match exactly, because the paths are case-sensitive on Overleaf.
5. Menu, then Settings: Compiler `pdfLaTeX`, Main document `paper.tex`. `IEEEtran.cls` and
   `IEEEtran.bst` are part of Overleaf's TeX Live, so do not upload them.
6. Click Recompile. Overleaf runs latexmk, which runs BibTeX and the extra LaTeX passes itself. If the
   references show as `[?]`, use Recompile from scratch (in the Recompile drop-down).

Alternative: zip `paper.tex`, `refs.bib`, `tables/` and `figures/` with their folder structure, then
New Project, then Upload Project.

The paper holds no test comments and no gold labels (only the deployed model's predicted label counts on
the test inputs), so uploading it to Overleaf does not touch the data rules. It is still the user's upload
to make.

## Author lists in the references

`paper.tex` calls `\bstctlcite{IEEEexample:BSTcontrol}` right after `\begin{document}`, and the last entry
of `refs.bib` sets `CTLuse_forced_etal = "yes"`, `CTLmax_names_forced_etal = "6"`,
`CTLnames_show_etal = "1"`. IEEEtran.bst then prints any author list longer than six names as the first
author plus "et al." This matters for `gemma3_2025` (215 authors), and it also shortens `gala2023indictrans`,
`khanuja2021muril`, `conneau-etal-2020-unsupervised`, `thapa2024case`, `hu2022lora`, `wang2024myanswer`,
`liu2024dora` and `zhou2024batchcal`. To print every name instead, delete the `\bstctlcite` line and the
control entry. This was not compiled here (no TeX on this machine); if BibTeX reports an error about the
control entry, delete both and expect a long Gemma 3 reference.

## Expected warnings (not errors)

- Overfull or underfull boxes in Table II (`tab:boot`, single column, `\scriptsize`, now 13 rows). If an
  overfull box is reported there, widen `p{2.55cm}` to `p{2.4cm}` or shorten a row label.
- `gemma3_2025` contains UTF-8 letters (for example in Ramé, Rivière, Klimczak-Plucińska, Põder). pdfLaTeX
  reads UTF-8 by default since 2018, and with forced et al. only "Gemma Team" is printed. That relies
  on the braces in `author={{Gemma Team} and ...}`: unbraced, BibTeX reads first name "Gemma" and last
  name "Team", and IEEEtran prints "G. Team".

## Page budget (target: about 6 IEEE pages)

The text was not compiled here. The 2026-12-01 noon revision added about 170 words (the LoRA+ and
test-prediction paragraphs, the ethics sentence) and removed about 60 (pending lists, two redundant
clauses, the bold citation markers). It also added four references, while forced et al. shortens nine
long author lists. The estimate then was 6.5 to 7 pages with every figure.

The 2026-12-02 revision added about 370 words (the "Held-out evaluation" paragraph, one holdout sentence
each in the abstract, Section V, Limitations (2) and the Conclusion, and the Modal re-score sentence) and the
single-column Table III. To compensate it shortened the calibration paragraph (B1 sentence) and the ethics
test-use sentence, and switched the data-balance figure off. That is roughly page-neutral against the earlier
estimate, so expect about 6.5 to 7 pages until it is compiled. The review fixes later that day (held-out
paragraph, Modal re-score sentence, Section III cleaning clause) add about 47 words to the body and cut 6 from
the abstract, a few lines in all.

Abstract length: 249 words (IEEE asks for 150 to 250). Counting rule: whitespace-separated tokens of the
rendered text, i.e. `paper.md`, or `paper.tex` with `\,` read as a space, so `±` counts as a word and a range
such as `0.715–0.825` as one; 247 if only tokens containing a letter or digit count. A raw split of the LaTeX
source gives 244 and undercounts (it treats `6\,GB` as one word). Recount after any abstract edit.

The two switches at the top of `paper.tex`:

```latex
\datafigfalse   % set 2026-12-02; \datafigtrue brings back the data-balance figure (its numbers are in Section III)
\conffigtrue    % -> \conffigfalse : drops the 8B confusion figure (Fig. 4); its key cells are in Section VII
```

The figure references in the text are wrapped in the same switches, so no `??` appears. Recheck the
page count after each change. If it is still over about 6 pages, the next candidates to cut are
`\conffigfalse`, the "Instability and confidence" paragraph and the English-only encoder rows of Table I
(they are also in `ml_pipeline/results.md`). If `\datafigtrue` is restored, `paper.md` needs its Fig. 1 back
(the HTML comment in Section III holds the caption) and the other figures renumbered.

## After the first compile, check

- Page count, and that no `??` or `[?]` remains.
- Table I is legible (it is `\resizebox`-ed to the text width).
- Table II fits the column.
- Table III (`tab:hold`, 8 columns, `\scriptsize`, `\tabcolsep` 2pt) fits the column. If an overfull box is
  reported, prefer wrapping the `tabular` in `\resizebox{\columnwidth}{!}{...}`. Only Macro-F1 0.1639 on all
  rows is also in Section VI; the per-slice and weighted majority values are only in the "Maj." column. So if
  that column is dropped, add "Majority class (always NONE): Macro-F1 0.164 on every slice, weighted F1 0.160"
  to the Table III caption (and to `paper.md`), because every number must stay relative to the majority baseline.
- 37 references are printed, none is empty, and long author lists end in "et al."
- The Gemma 3 reference (`gemma3_2025`, [32] in `paper.md`) starts with "Gemma Team et al.", not
  "G. Team et al." (the `.bbl` must not contain `G.~Team`).
- The `[PENDING: ...]` markers print in bold. They must all be gone before submission (see below).

## Open items before submission

Blocking: none. No `[PENDING]` or `[CITATION NEEDED]` marker is left in `paper.tex` or `paper.md`.

Resolved on 2026-12-02 (afternoon): the three teacher-grading markers (Section VI "Test predictions",
Limitations item 2, Conclusion) now say the blind score "was not available at submission", as this list
prescribed; the instructor grades after the deadline. If the instructor later gives a score, it may replace
that wording; never write a test score that did not come from the instructor.

Resolved on 2026-12-02 (afternoon, user's answer): the author block is `\IEEEauthorblockN{Kartik}`
("just say kartik"; `paper.md` matches), and the Section IX AI-assistance statement names Claude
(Anthropic) ("ai used claude"); both markers removed.

Resolved on 2026-12-02 (about 02:30 IST):

- **Held-out evaluation** (holdout touch 2, run `..._53e061__holdout_touch2`, runs.jsonl line 103, scored
  2026-12-02 about 02:06-02:09 IST under the user's yes of 2026-12-01 about 12:21 IST). Added: the "Held-out
  evaluation" paragraph and Table III (`tab:hold`) in Section VI, and one holdout sentence each in the
  abstract, Section III (the holdout is no longer "unused"; its translations are counted), Section V
  ("Metrics", "Seeds and uncertainty"), Limitations (2) and the Conclusion. The ethics paragraph no longer
  says the holdout is unused. Every value was recomputed from the saved prediction CSVs with
  `stance.metrics.evaluate` and `stance.stats` (configs/stats.yaml): Macro-F1, weighted F1, per-class
  P/R/F1, the 8B bootstrap intervals and the paired 8B - MuRIL intervals and P(diff <= 0) all equal the
  logged record.
- **Modal re-score** (formerly `[PENDING: remote dev re-score before the URL is shared]`, Section IV
  "Serving"). `deploy/rescore_remote.py` on the Modal T4 through the upload path reproduced 555/555 labels and
  Macro-F1 0.7591 (`runs/<8B run id>/rescore_modal/rescore.json`, 2026-12-01 about 11:56 IST).
- **Front-end host.** Section IV and the Fig. 1 diagram already said Vercel; the `fig_method` caption in
  `figures/captions.md` still said "Render static front-end ... deploy/render.yaml". The caption's serving
  clause now comes from `configs/paper_figures.yaml` (`method.serving_caption`, next to the diagram's
  `serving` text), and `scripts/paper_figures.py` was re-run: `fig_values.json` and every PNG/PDF are
  byte-identical, only `captions.md` changed. `tests/test_paper_figures.py` checks that the caption carries
  that clause and that the deploy files it names exist.

Resolved on 2026-12-01 (noon):

- **LoRA+** (`qwen3_4b_qlora_en_hi_bn_loraplus_s42_20261201-061910_69cf0d`, runs.jsonl lines 99-100).
  The independent grader rejected it (`ml_pipeline/grading_2026-12-01.md`, section "LoRA+ s42"). Filled
  in: the Table I row (values from `tables/main_results.md`, checked by the grader against runs.jsonl
  line 100), the run id in the Table I note, a "LoRA+ − L1 s42" row in Table II (`comparisons.md` pair 15,
  rounded from `comparisons.json`), a "LoRA+" paragraph in Section VI, and the Method, Limitations (8, 9),
  Conclusion and abstract sentences. The killed first attempt (`..._012029_904eb0`) has no record and no
  predictions, so the paper does not mention it.
- **Citations.** mBERT (`devlin-etal-2019-bert`), SMOTE (`chawla2002smote`), temperature scaling
  (`guo2017calibration`) and the model card (`climatestanceindic2026`) are cited; `gemma3_2025` and
  `thapa2024case` now have full author lists. No `[CITATION NEEDED]` marker is left.
- **Gate C test prediction** (PIPELINE.md, 2026-12-01 ~07:58-08:11 IST). Section VI "Test predictions"
  gives only the predicted label counts (no score; no labels exist for us), and the ethics statement lists
  every use of the test inputs (translation once, MuRIL once on 2026-11-19, the 8B once on 2026-12-01).

Non-blocking:

6. `gemma3_2025`: the arXiv record and the paper both list Alex Feng, Noveen Sachdeva, Kat Black and
   Nabila Babar twice. With forced et al. this is invisible; remove the second occurrences only if all
   names are printed.
7. 7 verified `refs.bib` entries are not cited. BibTeX does not print them; keep them or delete them.
8. Never write an `@` in the `%` header lines of `refs.bib`. BibTeX does not treat `%` as a comment, and
   a stray `@misc{...}` in a comment would be parsed as an entry.
9. Optional: the official mBERT card links to the multilingual notes in the google-research/bert GitHub
   repository; a second mBERT citation to that page was not verified and is not included.

## Where the numbers come from

Every number is copied from a logged artefact or recomputed from one; nothing was trained or scored for
the paper.

| Paper part | Source |
|---|---|
| Table I, Section VI "Overview" | `tables/main_results.md` (generated by `scripts/make_report.py` from `ml_pipeline/runs.jsonl`; 102 records, 21 main configurations) |
| Table II, bootstrap intervals in Section VI | `ml_pipeline/comparisons.md` pairs 1, 4-6, 8-11, 13, 14 and 15 (3-decimal roundings from `ml_pipeline/comparisons.json`); the `†` rows come from `grading_2026-11-30.md` (8B − L1 mean) and `grading_2026-12-01.md` (Gemma − L1 mean) |
| Verdicts for B1, B2, L3, Gemma and LoRA+, the switch rule, the B1 calibration | `ml_pipeline/grading_2026-12-01.md` |
| LoRA+ paragraph (L1-mean gap, FAVOUR→NONE 103, training history) | `grading_2026-12-01.md` section "LoRA+ s42"; history from runs.jsonl lines 100 (LoRA+) and 37 (L1 s42) |
| Calibration: "all 20 temperature+bias records, mean +0.0001, sd 0.0150, 11 up, 9 down" | Recomputed from the 20 `kind = calibrated`, `method = temperature+bias` records in runs.jsonl (cross-fitted minus parent dev Macro-F1); without the LoRA+ record it reproduces the earlier 19-record figures (−0.0008, 0.0148, 10 up, 9 down) exactly |
| L1, E1, calibration of the 8B, model selection | `ml_pipeline/grading_2026-11-30.md` (with its 2026-12-01 erratum for E1 mBERT) and `ml_pipeline/results.md` (calibrated block) |
| Table III, Section VI "Held-out evaluation", the holdout sentences in the abstract, Section V, Limitations (2) and the Conclusion | `predictions/qwen3_8b_qlora_en_hi_bn_s42_20261129-234205_53e061_holdout_meta.json` (identical to runs.jsonl line 103, `kind = final_test`: 8B metrics, `bootstrap`, `comparison.other_metrics` for MuRIL, `comparison.paired_bootstrap`). Recomputed from the saved `predictions/<8B run id>_holdout.csv` and `predictions/muril_en_hi_bn_s43_20261119-043226_33af8e_holdout.csv`: MuRIL hi+bn weighted F1 (0.7288), majority class (always NONE: Macro-F1 0.1639, weighted 0.1604), 127 errors. MuRIL s43 dev Macro-F1 0.6639: `ml_pipeline/final_test.json` (`winner.dev_metrics`). Dev-to-holdout changes (8B +0.015 = 0.7741 − 0.7591, runs.jsonl lines 103 and 39; MuRIL +0.048 = 0.7116 − 0.6639); the dev lead +0.095 is Table II (`comparisons.md` pair 4); "best of its four dev checkpoint evaluations" is runs.jsonl line 39 `history` (steps 105/210/315/419: 0.6808/0.7214/0.6577/0.7591). Scoring settings ("re-scoring settings", "no prompt cut"): the meta file's `overrides`, `inference` and `truncated` (0). Touch dates: `ml_pipeline/PIPELINE.md` (step 14; 2026-12-02 holdout bullet) |
| Section IV "Serving", Modal re-score | `runs/qwen3_8b_qlora_en_hi_bn_s42_20261129-234205_53e061/rescore_modal/rescore.json` (`record.slices.dev`: 555/555 labels, delta 0, 97.3 s, `prob_abs_delta` means 0.0005/0.00002/0.0005 and maxima 0.173/0.007/0.166 for FAVOUR/AGAINST/NONE; `upload_info.n_text_changed_by_cleaning` 4; `record.inference`: NF4 4-bit, fp16 compute, batch 4, full head). "Less than 0.01 except on four translated dev rows": recomputed from `rescore_modal/dev_predictions.csv` against the run's `dev_predictions.csv` (the four rows over 0.01 are `semeval:10312` and `semeval:10377`, `#hi` and `#bn`, the rows `clean_text` changes; every other row differs by less than 0.004) |
| Section VI "Test predictions" (label counts only, no score) | `predictions/qwen3_8b_qlora_en_hi_bn_s42_20261129-234205_53e061_test_meta.json` (`label_counts`, `truncated`) and the label column of `..._submission_hi.csv` / `..._submission_bn.csv`; training share 1,113 / 6,699 AGAINST from `data/processed/train*.csv` |
| Section VII, the B1/B2 mechanism | `ml_pipeline/error_analysis.md` (sections 1-11, 7b) |
| Data counts, translation fix, test-input profile | `ml_pipeline/PIPELINE.md` steps 1-7, `docs/research/2026-11-18-translation.md`, `data/synthetic/README.md` |
| Section III "IndicTrans2 output is not re-cleaned" | `clean_text` applied to `data/processed/{train,dev}_{hi,bn}.csv` (read only, 2026-12-02): train 10 + 10 and dev 2 + 2 translated rows would change (a translated `@`-token becomes `<user>`); `train.csv` and `dev.csv` are fixed points. The loader uses the processed splits as stored (`src/stance/llm/data.py`, `src/stance/split_files.py`). Holdout and test files were not opened |
| Training time, throughput, peak memory, trainable parameters, label mass, versions | `ml_pipeline/runs.jsonl` records of `d2ec16`, `e5529a` and `53e061` (fields `train_time_s`, `tokens_per_s`, `peak_gpu_mib_train`, `trainable_params`, `dev.label_mass_mean`, `versions`) |
| DoRA probe, local 8B re-score | `ml_pipeline/PIPELINE.md` (2026-11-30 vram_probe; 2026-12-01 01:56-01:59 re-score) |
| Gemma tokenizer fertility | `docs/research/2026-11-29-tech-2024plus.md` section 3 |
| Figures | `figures/fig_values.json` and `figures/captions.md` (written by `scripts/paper_figures.py`) |

Checks run for the 2026-12-02 revision (CPU only; scratch scripts, not in the repo; nothing was scored by a
model, and the holdout was not touched again: only the saved prediction CSVs were read):

- Holdout recomputation from the saved CSVs: 552 rows, per language FAVOUR 99 / AGAINST 25 / NONE 60; every
  logged value reproduced (see "Where the numbers come from").
- Static LaTeX checks as below (ASCII-only, balanced braces, environments and `\if`/`\fi`, every `\ref` has a
  `\label`, 37 cited keys in `refs.bib`, all figure files present). The abstract was then reported as 250 words
  from a raw split of the LaTeX source; rendered it was 255 (see "Page budget" for the rule).
- Review fixes, same day (Section III cleaning clause, Section IV Modal probability sentence, the held-out
  paragraph's scoring settings and dev-to-holdout reading, abstract cut to 249 rendered words, LoRA+ claim
  narrowed to "one LoRA+ run"; `docs/STATUS.md` mirrored): every new value was recomputed from the files in
  "Where the numbers come from"; static checks re-run (ASCII-only, braces, environments, `\if`/`\fi`, refs,
  49 citations / 37 keys); `paper.md` and `paper.tex` share the same decimal numbers apart from `p{2.55cm}`;
  `tests/test_paper_figures.py`, `tests/test_normalize.py` and `tests/test_results.py`: 149 passed.
- `paper.md` against `paper.tex` (with the `\ifdatafig` blocks removed, as in the PDF): the same 49-citation
  sequence and the same decimal numbers (apart from the `p{2.55cm}` column width).
- `tests/test_paper_figures.py`: 38 passed.

Checks run for the 2026-12-01 revision:

- Static LaTeX checks: environments and braces balance; `\if...`/`\fi` balance; every `\ref` has a
  `\label`; all 37 cited keys and the `\bstctlcite` key are in `refs.bib`; no duplicate keys; no stray `@`
  outside entry heads; every `\includegraphics` and `\input` file exists; `paper.tex` and the table are
  ASCII-only, with no unescaped `_`, `#` or `&` in prose.
- `paper.md` has the same citation sequence as `paper.tex` (49 citations, 37 references in IEEE order)
  and the same decimal numbers.
- Table I has 21 rows, matching `tables/main_results.md` (21 of 21; LoRA+ added).

## Re-sync after any new logged run

1. Re-run `scripts/make_report.py` and `scripts/paper_figures.py`.
2. Diff `tables/main_results.md` against `tables/main_results_ieee.tex` row by row, and update the
   `.tex` by hand: it is not generated.
3. Update the prose numbers in `paper.tex`, then mirror them in `paper.md`.
