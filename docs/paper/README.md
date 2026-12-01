# IEEE conference paper: build notes and open items

State as of 2026-12-01 (about 12:00 IST). The source of truth is `paper.tex`; `paper.md` mirrors it
in readable form (same text and numbers, IEEE-order citation numbers). Keep the two in sync.

## Files

| File | Needed to compile? | What it is |
|---|---|---|
| `paper.tex` | yes | The paper (`\documentclass[conference]{IEEEtran}`), sections I-X plus references |
| `refs.bib` | yes | 44 verified entries (37 cited) plus one IEEEtran control entry (`IEEEexample:BSTcontrol`). 37 entries are copied field for field from the BibTeX in `docs/research/2026-11-29-llm-sources.md` and `docs/research/2026-11-29-tech-2024plus.md`; `aisome2026` is built from the verified track URL; six entries were added or replaced on 2026-12-01 from official sources (listed in the `refs.bib` header) |
| `tables/main_results_ieee.tex` | yes | Table I, `\input` by `paper.tex`. Hand-adapted from `tables/main_results.md` (regrouped rows, recall columns merged); every value checked against that file |
| `figures/fig_method.pdf` | yes | Fig. 2 (method) |
| `figures/fig_data_balance.pdf` | yes, unless switched off | Fig. 1 (class balance per data set) |
| `figures/fig_main_results.pdf` | yes | Fig. 3 (dev Macro-F1 per model; includes the LoRA+ row) |
| `figures/fig_imbalance.pdf` | yes | Fig. 4 (per-class recall of the imbalance rounds) |
| `figures/fig_confusion_8b.pdf` | yes, unless switched off | Fig. 5 (8B confusion matrices) |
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
long author lists. The previous estimate was 6.5 to 7 pages with every figure. Two switches at the top
of `paper.tex` trim it without touching the text:

```latex
\datafigtrue    % -> \datafigfalse : drops Fig. 1 (data balance); its numbers are also in Section III
\conffigtrue    % -> \conffigfalse : drops Fig. 5 (8B confusion); its key cells are in Section VII
```

The figure references in the text are wrapped in the same switches, so no `??` appears. Recheck the
page count after each change. After that, the next candidates to cut are the "Instability and
confidence" paragraph and the English-only encoder rows of Table I (they are also in
`ml_pipeline/results.md`).

## After the first compile, check

- Page count, and that no `??` or `[?]` remains.
- Table I is legible (it is `\resizebox`-ed to the text width).
- Table II fits the column.
- 37 references are printed, none is empty, and long author lists end in "et al."
- The Gemma 3 reference (`gemma3_2025`, [32] in `paper.md`) starts with "Gemma Team et al.", not
  "G. Team et al." (the `.bbl` must not contain `G.~Team`).
- The `[PENDING: ...]` markers print in bold. They must all be gone before submission (see below).

## Open items before submission

Blocking (each is a bold marker in the PDF, except item 3):

1. **Authors.** Replace `\author{[Authors]}` with IEEEtran author blocks
   (`\IEEEauthorblockN{...}\IEEEauthorblockA{...}`), and update `paper.md` to match.
2. **`[PENDING: remote dev re-score before the URL is shared]`** (Section IV "Serving"). After
   `modal deploy`, `deploy/rescore_remote.py` must exit 0 before the URL is shared (TRD section 9). Then
   state the result in Section IV "Serving".
3. **Front-end host** (no marker). The user chose Vercel instead of Render on 2026-12-01 (about
   11:20 IST); `deploy/` still targets Render. Once the deploy code switches, update the word "Render" in
   Section IV "Serving" (`paper.tex` and `paper.md`) and the serving label of Fig. 2
   (`configs/paper_figures.yaml`, key `serving`), then re-run
   `CUDA_VISIBLE_DEVICES= .venv/Scripts/python.exe -X utf8 scripts/paper_figures.py`.
4. **`[PENDING: teacher grading ...]`** (Section VI "Test predictions", Limitations item 2, Conclusion).
   The blind score comes only from the instructor. If it is not known by submission, reword these as "not
   available at submission" instead of leaving a marker. Never write a test score that did not come from
   the instructor.
5. **`[PENDING: authors to confirm the disclosure wording ...]`** in Section IX (AI-assistance statement).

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
| Section VI "Test predictions" (label counts only, no score) | `predictions/qwen3_8b_qlora_en_hi_bn_s42_20261129-234205_53e061_test_meta.json` (`label_counts`, `truncated`) and the label column of `..._submission_hi.csv` / `..._submission_bn.csv`; training share 1,113 / 6,699 AGAINST from `data/processed/train*.csv` |
| Section VII, the B1/B2 mechanism | `ml_pipeline/error_analysis.md` (sections 1-11, 7b) |
| Data counts, translation fix, test-input profile | `ml_pipeline/PIPELINE.md` steps 1-7, `docs/research/2026-11-18-translation.md`, `data/synthetic/README.md` |
| Training time, throughput, peak memory, trainable parameters, label mass, versions | `ml_pipeline/runs.jsonl` records of `d2ec16`, `e5529a` and `53e061` (fields `train_time_s`, `tokens_per_s`, `peak_gpu_mib_train`, `trainable_params`, `dev.label_mass_mean`, `versions`) |
| DoRA probe, local 8B re-score | `ml_pipeline/PIPELINE.md` (2026-11-30 vram_probe; 2026-12-01 01:56-01:59 re-score) |
| Gemma tokenizer fertility | `docs/research/2026-11-29-tech-2024plus.md` section 3 |
| Figures | `figures/fig_values.json` and `figures/captions.md` (written by `scripts/paper_figures.py`) |

Checks run for this revision (CPU only; scratch scripts, not in the repo):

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
