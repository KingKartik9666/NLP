# IEEE conference paper: build notes and open items

State as of 2026-12-01 (about 07:30 IST). The source of truth is `paper.tex`; `paper.md` mirrors it
in readable form (same text and numbers, IEEE-order citation numbers). Keep the two in sync.

## Files

| File | Needed to compile? | What it is |
|---|---|---|
| `paper.tex` | yes | The paper (`\documentclass[conference]{IEEEtran}`), sections I-X plus references |
| `refs.bib` | yes | 40 verified entries, 33 cited. Copied field for field from the BibTeX in `docs/research/2026-11-29-llm-sources.md` and `docs/research/2026-11-29-tech-2024plus.md`; `aisome2026` is built from the verified track URL |
| `tables/main_results_ieee.tex` | yes | Table I, `\input` by `paper.tex`. Hand-adapted from `tables/main_results.md` (regrouped rows, recall columns merged); every value checked against that file |
| `figures/fig_method.pdf` | yes | Fig. 2 (method) |
| `figures/fig_data_balance.pdf` | yes, unless switched off | Fig. 1 (class balance per data set) |
| `figures/fig_main_results.pdf` | yes | Fig. 3 (dev Macro-F1 per model) |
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

The paper holds no test comments and no gold labels, so uploading it to Overleaf does not touch the
data rules. It is still the user's upload to make.

## Expected warnings (not errors)

- BibTeX: `empty author` for `gemma3_2025` (the verified sweep did not capture its authors; see the open
  items below). `thapa2024case` prints surnames only.
- Overfull or underfull boxes in Table II (`tab:boot`, single column, `\scriptsize`). If an overfull box
  is reported there, widen `p{2.55cm}` to `p{2.4cm}` or shorten a row label.

## Page budget (target: about 6 IEEE pages)

The text was not compiled here. The body is about 4,700 words including captions and Table II; Table I is
full width; there are five figures (four full width). The likely length is 6.5 to 7 pages with every
figure. Two switches at the top of `paper.tex` trim it without touching the text:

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
- 33 references are printed, and none is empty apart from the missing Gemma 3 authors.
- The `[PENDING: ...]` and `[CITATION NEEDED: ...]` markers print in bold. They must all be gone before
  submission (see below).

## Open items before submission

Blocking (each is a bold marker in the PDF):

1. **Authors.** Replace `\author{[Authors]}` with IEEEtran author blocks
   (`\IEEEauthorblockN{...}\IEEEauthorblockA{...}`), and update `paper.md` to match.
2. **`[PENDING: qwen3_4b_qlora_en_hi_bn_loraplus]`.** At 07:01 IST runs.jsonl had 98 lines and no
   LoRA+ record. By 07:23 IST run `qwen3_4b_qlora_en_hi_bn_loraplus_s42_20261201-061910_69cf0d` had
   logged lines 99-100 (selection and final; dev Macro-F1 0.6680, weighted F1 0.6834). It is NOT yet
   graded, calibrated, or in `results.md`, `comparisons.md` or the figures, so the paper still marks it
   pending. The independent grader applies the rule fixed in
   `ml_pipeline/grading_2026-12-01.md` (accept if dev Macro-F1 > 0.7357; switch only if >= 0.7451
   on all rows AND >= 0.7106 on hi+bn). Then:
   - run `CUDA_VISIBLE_DEVICES= .venv/Scripts/python.exe -X utf8 scripts/make_report.py` and
     `... scripts/paper_figures.py` (Fig. 3 then plots LoRA+ automatically);
   - replace the pending `\multicolumn{11}` row in `tables/main_results_ieee.tex` with the 11 values
     from the new LoRA+ row of `tables/main_results.md` (Table 1 plus the Table 2 recalls; 3 decimals;
     Dhoroni last), and add its run-id suffix to the table note;
   - add a "LoRA+ − L1 s42" row to Table II from `ml_pipeline/comparisons.md`, once the pair is added to
     `configs/comparisons.yaml`;
   - replace the LoRA+ markers and mentions in `paper.tex` with the grader's verdict and numbers
     (Section IV "Calibration and PEFT variants", Section VI "Dhoroni and pending items", Limitations
     items 8 and 9, Conclusion), and mirror the changes in `paper.md`.
3. **`[PENDING: remote dev re-score ...]`.** After `modal deploy`, `deploy/rescore_remote.py` must exit 0
   before the URL is shared (TRD section 9). Then state the result in Section IV "Serving".
4. **`[PENDING: teacher grading ...]`** (abstract, Sections VI and VIII, Conclusion). The blind score
   comes only from the instructor. If it is not known by submission, reword these as "not available at
   submission" instead of leaving a marker.
5. **`[PENDING: authors to confirm the disclosure wording ...]`** in Section IX (AI-assistance statement).
6. **Four `[CITATION NEEDED: ...]` markers.** No verified primary source exists in the allowed research
   files. For each one, open the primary page, copy its official BibTeX into `refs.bib`, and replace the
   marker with `\cite{key}`; or delete the claim.
   - mBERT / BERT (Devlin et al.), in Section IV "Baselines". `docs/research/2026-11-19-public-sources-check.md`
     lists the arXiv ID 1810.04805; the BibTeX was not verified.
   - SMOTE (Chawla et al.), in Section IV "Class imbalance".
   - Temperature scaling (Guo et al.), in Section IV "Calibration and PEFT variants".
   - The Hugging Face model card `Aakash25-11-04/Climate_Stance_Indic`, in Section II. The URL
     `https://huggingface.co/Aakash25-11-04/Climate_Stance_Indic` appears in
     `docs/research/2026-11-19-public-sources-check.md` but was not re-opened. Cite it as related work
     only (CLAUDE.md), for example as a footnote URL.

Non-blocking:

7. `gemma3_2025` has no author field and `thapa2024case` has surnames only. Copy the authors from
   https://arxiv.org/abs/2503.19786 and from the Anthology `.bib` of https://aclanthology.org/2024.case-1.33/.
8. 7 verified `refs.bib` entries are not cited. BibTeX does not print them; keep them or delete them.
9. Never write an `@` in the `%` header lines of `refs.bib`. BibTeX does not treat `%` as a comment, and
   the earlier header's `@misc{aisome2026}` would have been parsed as an empty duplicate entry, which
   would have made BibTeX skip the real one. This is fixed.

## Where the numbers come from

Every number is copied from a logged artefact; nothing was recomputed for the paper except roundings of
logged fields.

| Paper part | Source |
|---|---|
| Table I, Section VI "Overview" | `tables/main_results.md` (generated by `scripts/make_report.py` from `ml_pipeline/runs.jsonl`) |
| Table II, bootstrap intervals in Section VI | `ml_pipeline/comparisons.md` pairs 1, 4-6, 8-11, 13 and 14; the `†` rows come from `grading_2026-11-30.md` (8B − L1 mean) and `grading_2026-12-01.md` (Gemma − L1 mean) |
| Verdicts for B1, B2, L3 and Gemma, the switch rule, the B1 calibration | `ml_pipeline/grading_2026-12-01.md` |
| L1, E1, calibration of the 8B, model selection | `ml_pipeline/grading_2026-11-30.md` (with its 2026-12-01 erratum for E1 mBERT) and `ml_pipeline/results.md` (calibrated block) |
| Section VII, the B1/B2 mechanism | `ml_pipeline/error_analysis.md` (sections 1-11, 7b) |
| Data counts, translation fix, test-input profile | `ml_pipeline/PIPELINE.md` steps 1-7, `docs/research/2026-11-18-translation.md`, `data/synthetic/README.md` |
| Training time, throughput, peak memory, trainable parameters, label mass, versions | `ml_pipeline/runs.jsonl` records of `d2ec16`, `e5529a` and `53e061` (fields `train_time_s`, `tokens_per_s`, `peak_gpu_mib_train`, `trainable_params`, `dev.label_mass_mean`, `versions`) |
| DoRA probe, local 8B re-score | `ml_pipeline/PIPELINE.md` (2026-11-30 vram_probe; 2026-12-01 01:56-01:59 re-score) |
| Gemma tokenizer fertility | `docs/research/2026-11-29-tech-2024plus.md` section 3 |
| Figures | `figures/fig_values.json` and `figures/captions.md` (written by `scripts/paper_figures.py`) |

Checks run for this revision (CPU only; scratch scripts, not in the repo):

- Every value of `tables/main_results_ieee.tex` was compared with `tables/main_results.md`: 20 of 20
  rows match, plus the LoRA+ row marked pending.
- Every decimal number in `paper.tex` was traced to the files above.
- Static LaTeX checks pass: braces and environments balance; every `\ref` has a `\label`; all 33 cited
  keys are in `refs.bib`; every `\includegraphics` and `\input` file exists; there are no non-ASCII
  characters and no unescaped `_`, `#` or `&` outside math or tables.
- `paper.md` has the same citation sequence (45 citations) and the same decimal numbers as `paper.tex`.

## Re-sync after any new logged run

1. Re-run `scripts/make_report.py` and `scripts/paper_figures.py`.
2. Diff `tables/main_results.md` against `tables/main_results_ieee.tex` row by row, and update the
   `.tex` by hand: it is not generated.
3. Update the prose numbers in `paper.tex`, then mirror them in `paper.md`.
