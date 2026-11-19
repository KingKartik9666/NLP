# Token lengths and max_len: English train vs AISoMe test inputs (2026-11-17)

Script: `scripts/token_lengths.py` (deterministic, no randomness). Pipeline step 8 support analysis.
Nothing was fitted, trained or tuned. Test rows have no labels; only their token counts were measured,
and no prediction or score was computed on them.

Outputs:
- all numbers: `ml_pipeline/token_lengths.json`
- figure: `ml_pipeline/figures/08_token_lengths.png`

The first three tables in section 2 are the script's own stdout, pasted verbatim. The "combined" table and the side-choice counts in section 6 are sums of the hi and bn rows of those tables.

## 1. Setup

- **Tokenizers.** These are loaded from the local HF cache only (`HF_HUB_OFFLINE=1`, `local_files_only=True`). The revisions are pinned in `scripts/probe_encoders.py`, and the script reads them from there:
  - google/muril-base-cased `afd9f36`
  - FacebookAI/xlm-roberta-base `e73636d`
  - google-bert/bert-base-multilingual-cased `3f076fd`
- **Software.** Python 3.11.9, transformers 5.23.0; the exact tokenizers/numpy/pandas versions are in the JSON.
- **How tokens were counted.** `tok(text, add_special_tokens=False, truncation=False)`, giving the token count of each text with no special tokens.
- **Budgets.** Budget = `max_len - tok.num_special_tokens_to_add(pair=False)`. All three tokenizers add 2 special tokens, so the budget is 126 at max_len 128 and 254 at max_len 256 (the script asserts this).
  - "Over" means strictly greater than the budget.
- **Position limit.** It is 512 for all three (`tokenizer.model_max_length`), which gives a budget of 510.
- **Percentiles.** `numpy.percentile(method="linear")`.
- **Train data.** `data/interim/train_en.csv`, all 2,603 rows (GWSD 2,040, SemEval climate 563). This includes the rows planned as the English dev set (GWSD held-out + SemEval test gold).
- **Test data.** `data/interim/aisome_test_inputs.csv`, 500 hi + 500 bn. The script asserts that all 1,000 rows are non-blank.
  - The "5 / 208 blank rows" mentioned in the PIPELINE contract are trailing empty rows of the raw xlsx files, and `prepare_test_manifest.py` already drops them. They are not comments.
- **Text.** It is already `stance.normalize`d, but the emoji mojibake that step 4 is meant to repair is still in the text. Repairing it will change the length of a few test rows (not quantified here).

## 2. Results

### Percentiles (tokens, no special tokens; numpy linear interpolation)

| Model | Slice | n | mean | p50 | p90 | p95 | p99 | max | > 126 | > 254 | > position budget |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| MuRIL | train_en | 2603 | 23.15 | 22.0 | 36.0 | 42.0 | 56.0 | 78 | 0 (0.0%) | 0 (0.0%) | 0 (> 510) |
| MuRIL | train_gwsd | 2040 | 22.89 | 21.0 | 38.0 | 44.0 | 57.6 | 78 | 0 (0.0%) | 0 (0.0%) | 0 (> 510) |
| MuRIL | train_semeval | 563 | 24.06 | 24.0 | 32.0 | 34.0 | 37.4 | 48 | 0 (0.0%) | 0 (0.0%) | 0 (> 510) |
| MuRIL | test_hi | 500 | 56.03 | 34.0 | 137.2 | 180.1 | 228.2 | 296 | 60 (12.0%) | 3 (0.6%) | 0 (> 510) |
| MuRIL | test_bn | 500 | 50.16 | 32.0 | 125.0 | 146.0 | 196.0 | 390 | 47 (9.4%) | 2 (0.4%) | 0 (> 510) |
| XLM-R | train_en | 2603 | 25.86 | 24.0 | 41.0 | 48.0 | 64.0 | 91 | 0 (0.0%) | 0 (0.0%) | 0 (> 510) |
| XLM-R | train_gwsd | 2040 | 26.08 | 24.0 | 43.0 | 50.0 | 66.6 | 91 | 0 (0.0%) | 0 (0.0%) | 0 (> 510) |
| XLM-R | train_semeval | 563 | 25.05 | 26.0 | 33.0 | 34.0 | 38.4 | 44 | 0 (0.0%) | 0 (0.0%) | 0 (> 510) |
| XLM-R | test_hi | 500 | 65.36 | 40.0 | 160.1 | 208.4 | 279.1 | 364 | 81 (16.2%) | 12 (2.4%) | 0 (> 510) |
| XLM-R | test_bn | 500 | 74.99 | 47.0 | 188.3 | 224.1 | 305.1 | 460 | 96 (19.2%) | 17 (3.4%) | 0 (> 510) |
| mBERT | train_en | 2603 | 24.68 | 24.0 | 39.0 | 44.0 | 58.0 | 78 | 0 (0.0%) | 0 (0.0%) | 0 (> 510) |
| mBERT | train_gwsd | 2040 | 24.56 | 22.0 | 41.0 | 47.0 | 61.6 | 78 | 0 (0.0%) | 0 (0.0%) | 0 (> 510) |
| mBERT | train_semeval | 563 | 25.14 | 26.0 | 33.0 | 35.0 | 39.0 | 52 | 0 (0.0%) | 0 (0.0%) | 0 (> 510) |
| mBERT | test_hi | 500 | 90.06 | 56.0 | 218.3 | 291.1 | 364.2 | 445 | 116 (23.2%) | 37 (7.4%) | 0 (> 510) |
| mBERT | test_bn | 500 | 106.35 | 68.0 | 267.0 | 305.0 | 415.1 | 596 | 145 (29.0%) | 57 (11.4%) | 1 (> 510) |

### Truncation load (only rows over the budget)

| Model | Slice | max_len | rows over | over by <= 10% | tokens dropped | share of slice tokens dropped | median excess | median kept fraction |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| MuRIL | train_en | 128 | 0 | 0 | 0 | 0.0% | 0 | - |
| MuRIL | train_en | 256 | 0 | 0 | 0 | 0.0% | 0 | - |
| MuRIL | test_hi | 128 | 60 | 10 | 3107 | 11.1% | 40.5 | 0.76 |
| MuRIL | test_hi | 256 | 3 | 2 | 81 | 0.3% | 20 | 0.93 |
| MuRIL | test_bn | 128 | 47 | 14 | 1722 | 6.9% | 24 | 0.84 |
| MuRIL | test_bn | 256 | 2 | 1 | 138 | 0.5% | 69 | 0.82 |
| XLM-R | train_en | 128 | 0 | 0 | 0 | 0.0% | 0 | - |
| XLM-R | train_en | 256 | 0 | 0 | 0 | 0.0% | 0 | - |
| XLM-R | test_hi | 128 | 81 | 16 | 5204 | 15.9% | 53 | 0.70 |
| XLM-R | test_hi | 256 | 12 | 7 | 427 | 1.3% | 23 | 0.92 |
| XLM-R | test_bn | 128 | 96 | 15 | 7072 | 18.9% | 67 | 0.65 |
| XLM-R | test_bn | 256 | 17 | 8 | 781 | 2.1% | 27 | 0.90 |
| mBERT | train_en | 128 | 0 | 0 | 0 | 0.0% | 0 | - |
| mBERT | train_en | 256 | 0 | 0 | 0 | 0.0% | 0 | - |
| mBERT | test_hi | 128 | 116 | 15 | 11321 | 25.1% | 75 | 0.63 |
| mBERT | test_hi | 256 | 37 | 9 | 2451 | 5.4% | 61 | 0.81 |
| mBERT | test_bn | 128 | 145 | 11 | 15692 | 29.5% | 78 | 0.62 |
| mBERT | test_bn | 256 | 57 | 11 | 4148 | 7.8% | 49 | 0.84 |

How to read the columns:
- **"over by <= 10%"** counts rows with budget < length <= 1.1 x budget. For these rows the truncation side barely matters.
- **"share of slice tokens dropped"** is the number of dropped tokens divided by all tokens in that slice.
- **"median kept fraction"** is budget / length, taken over the over-length rows only.

### Tokenizer facts

| Model | Revision | Class | Special tokens | Budget @128 | Budget @256 | Position limit (source) |
|---|---|---|---:|---:|---:|---|
| MuRIL | `afd9f36` | BertTokenizer | 2 | 126 | 254 | 512 (tokenizer.model_max_length) |
| XLM-R | `e73636d` | XLMRobertaTokenizer | 2 | 126 | 254 | 512 (tokenizer.model_max_length) |
| mBERT | `3f076fd` | BertTokenizer | 2 | 126 | 254 | 512 (tokenizer.model_max_length) |

**Combined over the 1,000 test comments** (sums of the hi and bn rows above):

| Model | Over 126 | Over 254 | Comments untruncated by moving 128 -> 256 |
|---|---:|---:|---:|
| MuRIL | 107 (10.7%) | 5 (0.5%) | 102 |
| XLM-R | 177 (17.7%) | 29 (2.9%) | 148 |
| mBERT | 261 (26.1%) | 94 (9.4%) | 167 |

## 3. What the numbers say

1. **English training text never reaches either budget.**
   - The longest training row is 78 tokens under MuRIL and mBERT, and 91 under XLM-R. No row is over 126.
   - For the English training rows, max_len only sets a cap, and they never hit it.
   - **With dynamic padding** (pad to the longest row in each batch), setting max_len to 128 or 256 gives the same English training batches, so the same training memory.
   - **With fixed padding to max_len** (as the encoder probe did), 256 doubles the sequence length of every batch for no gain.
2. **The test comments are much longer than the training text, and the tokenizer matters a lot.**
   - Median test length is 1.4-2.8x the English median (MuRIL 34/32 vs 22; mBERT 56/68 vs 24).
   - At max_len 128, the share of test comments truncated is:
     - 10.7% for MuRIL
     - 17.7% for XLM-R
     - 26.1% for mBERT
   - Under mBERT, truncation removes 25-30% of all test tokens.
   - This matches the fertility ordering found on IndicSentiment in `2026-11-17-encoder-probe.md` (MuRIL < XLM-R < mBERT). On these comments the gap is larger than on that proxy, where at most 8/300 sentences went over 126.
3. **max_len 256 removes most truncation for MuRIL and XLM-R, but not for mBERT.**
   - Over 254 tokens: 5/1,000 for MuRIL, 29/1,000 for XLM-R, 94/1,000 for mBERT. mBERT still truncates 7.4% of hi and 11.4% of bn comments.
   - This adds to the probe's case for XLM-R over mBERT as the second view. It is a statement about input coverage, not accuracy.
   - Only one comment (mBERT, bn) exceeds the 510-token position budget, so 512 is not a binding limit for any model.
4. **The dev set cannot test long inputs.**
   - The English dev rows (GWSD held-out + SemEval test gold) are part of `train_en` above, and none is over 126 tokens.
   - Their hi/bn IndicTrans2 translations do not exist yet, so their token lengths are **unmeasured**. They will be longer than the English originals, but by how much is unknown.
   - So neither max_len nor truncation side can be validated on dev. Both are prior choices, and the test set must not be used to choose them.

## 4. Memory trade-off (what is measured and what is not)

**Measured** (forward-only, `eval()` + `no_grad`, bf16 autocast, fp32 weights, inputs padded to exactly 128):
- Source: `2026-11-17-encoder-probe.md`, section 4, run 2. 5080 MiB was free after the CUDA context was created.
- Peak allocated at batch 16:
  - MuRIL 1153 MiB (forward delta 235 MiB above the weights)
  - XLM-R 1307 MiB (delta 237)
  - mBERT 926 MiB (delta 237)
- Peak allocated at batch 32: MuRIL 1194, XLM-R 1349, mBERT 967 MiB.
- **No measurement exists at max_len 256.** Activation memory grows with sequence length, so the forward delta at 256 will be larger than at 128. The probe does not show by how much, and no number is claimed here.
- For inference the forward deltas are small next to the 5080 MiB free. At 256, the batch size can also be lowered if needed.

**Not measured: training memory.** It needs gradients and optimizer states, which counts as training. It can only be measured after Gate B, as the first step of the training phase.
- The probe's static estimates (section 5, arithmetic only) leave about 837 MiB for activations for XLM-R and about 1455 MiB for MuRIL under full fine-tuning at 128. These are estimates, not measurements.
- For the English training text, the max_len setting adds nothing under dynamic padding (point 1 above).
- For translate-train rows (hi/bn translations of training rows), lengths are unmeasured.
  - These rows are what could make training at 256 cost more than at 128.
  - XLM-R is already "very tight" by the static estimate, so XLM-R is the model at risk.

## 5. Recommendation (evidence for the user to decide; CLAUDE.md fixes max_len 128)

- **Training: keep max_len 128 and use dynamic padding.**
  - On the current English data it truncates nothing (max 91 tokens), and dynamic padding keeps memory at the short-text level.
  - Re-check after the translate-train rows exist, by re-running this script on them.
- **Inference on AISoMe test (and on translated dev rows): consider max_len 256.**
  - It cuts truncated test comments from 107 to 5 (MuRIL) and from 177 to 29 (XLM-R).
  - Cost: forward-only memory at 256, which is unmeasured but forward-only and batch-size adjustable. Measure it with the probe before relying on it.
  - Risk: fine-tuning on English rows of at most 91 tokens never trains positions past about 93. The model has seen those positions only in pre-training, so long-comment behaviour is untested and cannot be checked on dev (section 3, point 4).
  - Changing the inference max_len departs from the recorded "max_len 128" decision, so the user should approve it first. Until then, 128 stands.
- **If mBERT is used at all**, 256 still truncates 9.4% of comments. That is one more input-coverage reason to prefer XLM-R as the second view.

## 6. Truncation side: head vs head+tail

How many comments the side choice can affect: those over the budget.

| max_len | MuRIL | XLM-R | mBERT |
|---|---:|---:|---:|
| 128 | 107 | 177 | 261 |
| 256 | 5 | 29 | 94 |

Of these, the rows over the budget by at most 10% (where the side hardly matters) number:
- 24 / 31 / 26 at max_len 128 (MuRIL / XLM-R / mBERT)
- 3 / 15 / 20 at max_len 256

What follows from this:
- **At max_len 256 with MuRIL, the side choice can change the input of at most 5 of 1,000 comments.** The choice is practically moot, and head-only (the tokenizer default) is the simplest.
- **At max_len 128, the choice affects 10.7-26.1% of comments,** losing a median of 24-78 tokens each. Here it could matter, but nothing in this project can measure whether it does: test labels must never be used, and the dev set has no over-length rows.
- **Prior from the literature.** Sun, Qiu, Xu and Huang (2019), "How to Fine-Tune BERT for Text Classification?" (arXiv:1905.05583, https://arxiv.org/abs/1905.05583).
  - The arXiv abstract page, checked 2026-11-17, confirms the title and authors.
  - The abstract does not mention truncation. The claim that head+tail truncation did best on long IMDb/Sogou reviews comes from the paper body as I recall it, and was not re-checked in this session. Verify it in the PDF before citing.
  - That result, if confirmed, is for a different domain and task.
  - YouTube stance can sit anywhere in a comment, so there is no project-specific evidence either way.
- **Untested alternative with no truncation at all:** split long comments into overlapping 126-token windows and average the window probabilities. This costs extra inference only, applies to just the over-length rows, and also cannot be validated on dev.
- **Conditional suggestion (the plan stays at 128 until the user decides):**
  - If the user approves max_len 256 for inference, use head-only truncation. That leaves at most 5 (MuRIL) or 29 (XLM-R) comments truncated.
  - If 128 is kept, head+tail is an unvalidated fallback option, chosen as a prior and not from any measurement here.

## 7. Limitations

- **Translations are not covered.** Translate-train and translated-dev token lengths are not measured because the translations do not exist yet.
- **Mojibake.** Test text still contains the emoji mojibake scheduled for step-4 repair, so a few lengths will shift slightly after cleaning.
- **The memory claims at 256 are qualitative.** Training memory at any max_len is unmeasured until Gate B.
- **Coverage only.** Length coverage is not accuracy: a truncated comment may still be classified correctly, and an untruncated one may not.

## 8. Reproduce

```
k:\NLP\.venv\Scripts\python.exe -X utf8 k:\NLP\scripts\token_lengths.py [--out-md FILE] [--ledger]
```

- `--ledger` appends the figure line under `## Step 8 findings` in `ml_pipeline/PIPELINE.md`.
- The ledger write is append-only and is skipped if the identical line is already there.
- Rerunning gives identical tables.
