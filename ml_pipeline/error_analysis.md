# Step 13: error analysis on dev (2026-11-30)

**What this is.** An analysis of where the current best models fail on the selection dev, plus next-round hypotheses. It uses saved prediction files only. No model was run, nothing was fitted, and no holdout or test file was opened. Every number below was computed by `scripts/error_analysis.py` (settings in `configs/error_analysis.yaml`) from `runs/<run_id>/dev_predictions.csv`, `dev_dhoroni_bn_predictions.csv` and the gold files in `data/processed/`. For all six models, the recomputed dev Macro-F1 matches the record in `ml_pipeline/runs.jsonl`. The full generated tables (every model, every slice) are in `ml_pipeline/error_analysis_tables.md`, the raw numbers in `ml_pipeline/error_analysis.json`, and the figures in `ml_pipeline/figures/13_*.png`. The notebook `ml_pipeline/notebooks/13_error_analysis.py` shows the same figures.

**Dev, and what it can tell us.** Dev has 555 rows: 185 English held-out rows (100 GWSD news sentences and 85 SemEval-2016 tweets) plus their IndicTrans2 Hindi and Bengali translations. A translated row links to its English row by base id (`<id>#hi`, `<id>#bn`). So dev hi/bn are **machine translations of English news and tweets, not native comments**. Any finding about hi/bn on dev is a finding about translationese. Dhoroni is 473 Bengali climate **news articles**, used as a proxy only.

**Models**

| model | run id | dev Macro-F1 | en | hi | bn | bal. acc | acc |
|---|---|---|---|---|---|---|---|
| Qwen3-8B QLoRA s42 (primary) | qwen3_8b_qlora_en_hi_bn_s42_20261129-234205_53e061 | **0.759** | 0.826 | 0.768 | 0.680 | 0.762 | 0.771 |
| Qwen3-4B QLoRA s42 | qwen3_4b_qlora_en_hi_bn_s42_20261130-024515_d2ec16 | 0.724 | 0.835 | 0.673 | 0.661 | 0.734 | 0.735 |
| Qwen3-4B QLoRA s43 | qwen3_4b_qlora_en_hi_bn_s43_20261130-120912_b58d93 | 0.730 | 0.827 | 0.663 | 0.700 | 0.731 | 0.746 |
| Qwen3-4B QLoRA s44 | qwen3_4b_qlora_en_hi_bn_s44_20261130-131436_3a3d38 | 0.710 | 0.764 | 0.710 | 0.655 | 0.717 | 0.717 |
| Qwen3-4B zero-shot | qwen3_4b_zeroshot_s42_20261129-192316_a0c0dc | 0.605 | 0.723 | 0.518 | 0.559 | 0.588 | 0.620 |
| MuRIL en+hi+bn s43 (old baseline) | muril_en_hi_bn_s43_20261119-043226_33af8e | 0.664 | 0.679 | 0.654 | 0.658 | 0.673 | 0.705 |

The majority-class baseline is 0.1633 (logged). Gold counts: FAVOUR 300, AGAINST 75, NONE 180.

Added 2026-12-01 (generated tables, JSON and bootstrap only; the figures still draw the six models above, set by `figure_models`): Qwen3-4B QLoRA class-weighted CE s42 (round B1) 0.7176, oversampled train s42 (B2) 0.7084, + synthetic hi/bn s42 (L3) 0.7107, Gemma-3-4B-it QLoRA s42 0.7432, Gemma-3-4B-it zero-shot 0.6071. All five recompute to the logged value. Section 7b covers B1/B2.

## Key findings

1. **The main error is FAVOUR predicted as NONE.** It accounts for 74 of the 8B's 127 errors (58%), and it is the largest error cell for every model (4B 74-88, zero-shot 90, MuRIL 55). The 8B predicts NONE 246 times against 180 gold rows. FAVOUR precision is 0.918 but FAVOUR recall only 0.743. Of the 74 errors, 50 are SemEval rows and 24 are GWSD rows. 16 of them fall in 42 dev rows (14 SemEval tweets from climate events x 3 languages; hashtags CFCC15/Journey2015/CSOTA), which are all gold FAVOUR and often state no stance. Many of these errors are near misses: the median p_FAVOUR on them is 0.238 and the upper quartile 0.369.
2. **Bengali is the weakest slice, and AGAINST in Bengali is weakest of all.** On bn, the 8B scores Macro-F1 0.680 and AGAINST recall 0.52 (en 0.84). AGAINST->NONE errors number 11 in bn against 4 in en.
3. **Translation introduces errors, especially by dropping dismissive words.** For 33 base ids the 8B is right in English but wrong in Bengali; the reverse happens for 13. For Hindi the counts are 20 and 12. In 13 of the 16 hi/bn AGAINST rows whose English source contains a dismissive word, IndicTrans2 neutralised it. Examples: "alarmists" became "those who warn", "climate scare" became "climate fear", and "climatechangehoax" was dropped. The 8B gets 5 of those 13 right, while their English rows are right 11 of 13 times. Overall translation fidelity (round-trip chrF) barely predicts these errors.
4. **8B vs 4B: the gain is real on hi/bn but statistically thin.**
   - Against the 4B at the same seed, the 8B fixes 53 rows and breaks 33 (net +20). The fixes are mostly hi (23) and bn (19); en is 11 fixed against 11 broken.
   - Paired bootstrap over base ids: +0.035, 95% CI [-0.006, 0.077], P(diff <= 0) = 0.048.
   - Against all three 4B seeds, the stable fixes (25) barely outnumber the stable breaks (20).
5. **The 4B is unstable at the FAVOUR/NONE boundary.** Across its 3 seeds, 130 of 555 rows (23%) change prediction, 89 of them between FAVOUR and NONE. Rows that change have a mean max-probability of 0.594, rows that stay have 0.793.
6. **Why every model scores about 0.31-0.34 on Dhoroni** (section 10):
   - AGAINST recall is 0 for every model. None of the 30 Dhoroni "Negative" headlines reads as climate denial (several report climate impacts).
   - The models cannot rank the Dhoroni Positive and Neutral articles apart: FAVOUR-vs-NONE AUC is 0.50-0.57.
   - Truncation does not explain the score: untruncated articles score no better.
   - So Dhoroni cannot rank our models.

## 1. Confusion matrices

Primary model (Qwen3-8B QLoRA s42), rows = gold, columns = predicted:

| gold \ pred | FAVOUR | AGAINST | NONE |
|---|---|---|---|
| FAVOUR | 223 | 3 | **74** |
| AGAINST | 4 | 52 | 19 |
| NONE | 16 | 11 | 153 |

The same matrix per language (en / hi / bn):
- FAVOUR->NONE: 21 / 25 / 28
- AGAINST->NONE: 4 / 4 / 11
- NONE->AGAINST: 2 / 5 / 4

The matrices for all six models are in `13_confusions.png` and section 4 of the tables file. Two contrasts stand out:
- The zero-shot 4B mostly confuses FAVOUR and NONE in both directions (90 FAVOUR->NONE, 70 NONE->FAVOUR). Fine-tuning removes most NONE->FAVOUR errors (16 for the 8B) but not FAVOUR->NONE.
- 4B seed 44 trades FAVOUR->NONE errors (74) for NONE->FAVOUR errors (42). Its NONE recall is 0.661 against 0.828 for seed 42, which is the seed spread described in section 8.

## 2. Per-language, per-class precision / recall / F1

| model | lang | FAVOUR P / R / F1 | AGAINST P / R / F1 | NONE P / R / F1 |
|---|---|---|---|---|
| 8B s42 | en | 0.940 / 0.780 / 0.852 | 0.875 / 0.840 / 0.857 | 0.679 / 0.883 / 0.768 |
| 8B s42 | hi | 0.915 / 0.750 / 0.824 | 0.783 / 0.720 / 0.750 | 0.637 / 0.850 / 0.729 |
| 8B s42 | bn | 0.897 / 0.700 / 0.787 | 0.684 / **0.520** / 0.591 | 0.557 / 0.817 / 0.662 |
| 4B s42 | en | 0.929 / 0.780 / 0.848 | 0.885 / 0.920 / 0.902 | 0.680 / 0.850 / 0.756 |
| 4B s42 | hi | 0.893 / 0.670 / 0.766 | 0.667 / 0.560 / 0.609 | 0.539 / 0.800 / 0.644 |
| 4B s42 | bn | 0.900 / 0.630 / 0.741 | 0.609 / 0.560 / 0.583 | 0.543 / 0.833 / 0.658 |
| MuRIL s43 | en | 0.839 / 0.780 / 0.808 | 0.531 / 0.680 / 0.596 | 0.633 / 0.633 / 0.633 |
| MuRIL s43 | hi | 0.784 / 0.800 / 0.792 | 0.560 / 0.560 / 0.560 | 0.621 / 0.600 / 0.610 |
| MuRIL s43 | bn | 0.800 / 0.760 / 0.779 | 0.571 / 0.640 / 0.604 | 0.581 / 0.600 / 0.590 |

All models and seeds are in `13_f1_by_lang_class.png` and section 3 of the tables file. In every language, the 8B and the 4B s42 have FAVOUR precision near 0.9 with recall 0.63-0.78, and NONE precision 0.54-0.68 with recall 0.80-0.88. Both patterns show over-prediction of NONE. MuRIL is better balanced, with lower peaks. Per language and class, AGAINST has n = 25, so one row moves its recall by 0.04.

## 3. Dominant error types

| 8B s42: gold -> pred | n | share | en | hi | bn | GWSD | SemEval |
|---|---|---|---|---|---|---|---|
| FAVOUR -> NONE | 74 | 0.583 | 21 | 25 | 28 | 24 | 50 |
| AGAINST -> NONE | 19 | 0.150 | 4 | 4 | 11 | 13 | 6 |
| NONE -> FAVOUR | 16 | 0.126 | 5 | 4 | 7 | 9 | 7 |
| NONE -> AGAINST | 11 | 0.087 | 2 | 5 | 4 | 11 | 0 |
| AGAINST -> FAVOUR | 4 | 0.031 | 0 | 3 | 1 | 2 | 2 |
| FAVOUR -> AGAINST | 3 | 0.024 | 1 | 0 | 2 | 1 | 2 |

**FAVOUR->NONE.** This error comes from three sources:
- **Prior shift.** FAVOUR is 40.7% of train but 54.1% of dev, because SemEval test gold is FAVOUR-heavy (62 of 85 SemEval base rows). SemEval FAVOUR rows go to NONE at a rate of 50/186 = 0.27, GWSD FAVOUR rows at 24/114 = 0.21.
- **SemEval's annotation convention.** The 42 conference-hashtag dev rows (14 SemEval tweets x en/hi/bn; regex `CFCC15|CCFC15|Journey2015|CSOTA|COP21`, all gold FAVOUR) score 0.595 accuracy with the 8B against 0.786 for all other rows. 16 of the 74 errors are here. MuRIL scores 0.881 on this slice, probably because it learned the hashtags as a FAVOUR cue; that would not help on YouTube comments.
- **GWSD's convention that a reported climate-impact fact counts as FAVOUR.** For example, gwsd:1_3_t28 "The globally averaged sea surface temperature for 2013 is among the 10 warmest on record." is gold FAVOUR, and every language copy is predicted NONE.

The errors are often close calls. On the 74 FAVOUR->NONE rows, p_FAVOUR quantiles are q25 0.114, median 0.238, q75 0.369 and q90 0.438.

**NONE->AGAINST (11, all GWSD).** These are hedged or minimising sentences that GWSD labels NONE. For example, gwsd:4_6_t34 "The rise of the sea would not likely exceed three feet...". In at least one pair the gold labels look inconsistent:
- gwsd:4_3_t1 "It is premature to conclude that human activities ... have already had a detectable impact on Atlantic hurricane ... activity" is gold NONE.
- gwsd:4_9_t1 "Recent hurricane activity had not been made more severe by global warming." is gold AGAINST.

**AGAINST->NONE (19; 11 in bn).** These are mostly translation losses (section 4) and implicit dismissals. An example of the latter is semeval:10348 "Still a larval theory. Still poorly modelled...".

## 4. Cross-lingual consistency and errors introduced by translation

| model | en/hi/bn all agree | all 3 correct | all 3 wrong | en right, hi wrong | en right, bn wrong | en wrong, hi right | en wrong, bn right |
|---|---|---|---|---|---|---|---|
| 8B s42 | 0.703 | 0.622 | 0.092 | 20 | 33 | 12 | 13 |
| 4B s42 | 0.703 | 0.595 | 0.119 | 31 | 34 | 8 | 9 |
| 4B s43 | 0.703 | 0.605 | 0.114 | 31 | 29 | 8 | 10 |
| 4B s44 | 0.676 | 0.568 | 0.141 | 24 | 33 | 14 | 15 |
| zero-shot | 0.654 | 0.481 | 0.200 | 36 | 35 | 6 | 13 |
| MuRIL s43 | 0.784 | 0.605 | 0.205 | 12 | 17 | 9 | 12 |

(Shares are over 185 base ids; counts are base ids.)

- **The translation hurts more than it helps.** The 8B loses 33 base ids in bn and 20 in hi where it was right in English. By gold label, the losses are bn FAVOUR 15 / AGAINST 10 / NONE 8 and hi 9 / 6 / 5. For 16 base ids the English row is right but both translations are wrong. MuRIL is the most consistent model across languages (0.784 agreement) but agrees on more wrong answers (all three wrong 0.205).
- **Dismissive words are lost in translation.** 16 of the 50 hi/bn AGAINST rows have a dismissive English marker (alarm, hoax, scare, propaganda and others; list in the config). In 13 of them, no marker survives in the IndicTrans2 back-translation. The 8B is right on 5 of these 13, while the English rows of the same base ids are right on 11 of 13. A back-translation is a second MT pass, so I checked the forward Hindi/Bengali text directly:
  - gwsd:4_5_t19 "Alarmists about global warming ...": hi "चेतावनी देने वाले" and bn "সতর্কবার্তা প্রদানকারীরা" both mean "those who give warnings".
  - gwsd:5_0_t49 "the climate scare": hi "जलवायु भय" and bn "জলবায়ু ভয়" both mean "climate fear".
  - gwsd:5_9_t41 "global climate alarmism": hi "वैश्विक जलवायु खतरे" means "global climate danger".
  - semeval:10330 "... SO ALARMING. climatechangehoax": hi keeps only "जलवायु परिवर्तन" ("climate change"); the bn copy is cut to "&lt;ব্যবহারকারী> গ্রীষ্মে বরফের ফাটল?" ("ice cracks in summer?").

  The IndicTrans2 hi/bn train copies were made the same way, so the model saw few native dismissive words during training. n = 16 is small, but the direction is consistent.
- **Overall translation fidelity is not the driver.** Round-trip chrF is a chrF-style character n-gram F-beta between the English source and the back-translation, implemented in the script rather than taken from sacrebleu.
  - Error rate by fidelity bin is not monotonic: for bn, 0.154 at chrF 55-70 and 0.235 at 70-101.
  - The mean chrF of rows where translation flips the 8B from right to wrong is only slightly lower: hi 70.1 vs 74.1, bn 68.5 vs 71.1.
  - No translated row has a back-translation under 0.7 times the English word count, so wholesale omission is rare. The semeval:10330 bn case is a short drop that this ratio misses.

  Errors come from specific stance-bearing words, not from translations being bad overall.

## 5. Accuracy by item length (English words of the base row)

| model | <12 (31 ids) | 12-15 (41) | 16-19 (56) | 20-24 (37) | 25+ (20) |
|---|---|---|---|---|---|
| 8B s42 | 0.699 | 0.846 | 0.768 | 0.739 | 0.800 |
| 4B s42 | 0.699 | 0.821 | 0.744 | 0.676 | 0.700 |
| zero-shot | 0.677 | 0.585 | 0.631 | 0.631 | 0.550 |
| MuRIL s43 | 0.591 | 0.764 | 0.738 | 0.694 | 0.683 |

Length shows no monotonic trend. The shortest items (under 12 words; 17 GWSD and 14 SemEval base rows) are the weakest bin for the fine-tuned models. Dev items are short (median 17 English words). The hidden-test comments are longer (step 2: median 29 words for hi, 23 for bn, and a longer tail than any training text), so **dev cannot test length effects that matter for the graded test.**

## 6. Source split

| model | GWSD Macro-F1 | GWSD R F/A/N | SemEval Macro-F1 | SemEval R F/A/N |
|---|---|---|---|---|
| 8B s42 | 0.796 | 0.781 / 0.750 / 0.841 | 0.666 | 0.720 / 0.467 / 0.870 |
| 4B s42 | 0.788 | 0.772 / 0.733 / 0.841 | 0.593 | 0.645 / 0.467 / 0.796 |
| zero-shot | 0.631 | 0.982 / 0.517 / 0.413 | 0.561 | 0.489 / 0.533 / 0.926 |
| MuRIL s43 | 0.683 | 0.746 / 0.733 / 0.619 | 0.533 | 0.801 / 0.200 / 0.593 |

SemEval AGAINST has 5 base rows (15 with translations), so its recall moves by 0.067 per row. The zero-shot model calls almost every GWSD sentence FAVOUR (FAVOUR recall 0.982, NONE 0.413) and almost every SemEval tweet NONE (FAVOUR 0.489, NONE 0.926). The two English sources therefore follow different implicit annotation conventions, and fine-tuning teaches those conventions. Whether the instructor's hidden gold follows them is unknown.

## 7. 8B vs 4B (row level) and paired bootstrap

**Row-level comparison, 8B s42 vs 4B s42.**
- Fixed 53, broken 33, net +20.
- By language: fixed en 11 / hi 23 / bn 19, broken en 11 / hi 8 / bn 14.
- Fixed rows, by the 4B's error: FAVOUR->NONE 30, NONE->FAVOUR 7, AGAINST->NONE 7, NONE->AGAINST 6, FAVOUR->AGAINST 3.
- Broken rows, by the 8B's error: FAVOUR->NONE 17, NONE->FAVOUR 7, AGAINST->NONE 6, NONE->AGAINST 2, FAVOUR->AGAINST 1.

**Against all three 4B seeds.**
- Stable fixes (all 4B seeds wrong, 8B right): 25 (FAVOUR 11, AGAINST 3, NONE 11).
- Stable breaks (all 4B seeds right, 8B wrong): 20 (FAVOUR 11, AGAINST 5, NONE 4). The ids are listed in the tables file.

**Paired bootstrap** (5,000 resamples of the 185 base ids; a base id's en/hi/bn rows move together):

| a - b | observed | 95% CI | P(diff <= 0) |
|---|---|---|---|
| 8B s42 - 4B s42 | +0.0346 | [-0.0059, 0.0766] | 0.048 |
| 8B s42 - MuRIL s43 | +0.0951 | [0.0347, 0.1578] | 0.0006 |
| 8B s42 - zero-shot | +0.1540 | [0.0893, 0.2197] | 0.0000 |
| 4B s42 - MuRIL s43 | +0.0605 | [-0.0089, 0.1298] | 0.0404 |

**Reading.** The 8B's gain over the 4B (+0.035) is above the single-seed rule (> 0.0143 and > 0.01), but the bootstrap interval touches 0. The 8B's own dev score also swung between evaluations: 0.681, 0.721, 0.658 and 0.759 at steps 105, 210, 315 and 419 (`run.json` history; the final step was also the best). Its lead is clear over MuRIL and zero-shot, and modest over the 4B. Since serving cost is a selection constraint (user decision, 2026-11-29), the 8B-vs-4B choice should weigh this thin margin against the 8B's larger serving footprint.

## 7b. What class weighting and oversampling changed (rounds B1, B2; added 2026-12-01)

Same saved-prediction method as above; the full shift tables (per-language recall, every confusion cell, prediction moves) are section 10b of `ml_pipeline/error_analysis_tables.md`, and the paired intervals are pairs 9-11 of `ml_pipeline/comparisons.md`. Reference = L1 s42 (`qwen3_4b_qlora_en_hi_bn_s42_20261130-024515_d2ec16`), the same-seed twin of both rounds. The L1 range over its three seeds (s42/s43/s44) is given so a shift can be read against seed noise. Gold: FAVOUR 300, AGAINST 75, NONE 180.

| quantity (all languages unless stated) | L1 s42 | L1 range s42-s44 | B1 class-weighted CE | B2 oversampled train |
|---|---|---|---|---|
| dev Macro-F1 | 0.7244 | 0.7104-0.7301 | 0.7176 | 0.7084 |
| AGAINST recall | 0.680 | 0.680-0.747 | **0.800** | 0.653 |
| AGAINST recall, bn | 0.560 | 0.560-0.640 | **0.760** | 0.560 |
| AGAINST recall, hi | 0.560 | 0.560-0.720 | 0.680 | 0.600 |
| AGAINST precision | 0.729 | - | 0.645 | 0.742 |
| rows predicted AGAINST (gold 75) | 70 | 69-78 | 93 | 66 |
| NONE -> AGAINST errors (bn) | 15 (6) | 15-19 (6-7) | 27 (14) | 15 (5) |
| FAVOUR -> NONE errors | 88 | 74-88 | 90 | 94 |
| FAVOUR recall | 0.693 | 0.693-0.753 | 0.680 | 0.680 |
| NONE recall | 0.828 | 0.661-0.828 | 0.767 | 0.806 |

**B1 (class-weighted CE) did what its hypothesis said, and that was not enough.** AGAINST recall rose from 0.680 to 0.800, above all three L1 seeds; in Bengali it rose from 0.560 to 0.760. Over all languages, AGAINST->NONE errors fell from 19 to 14 and AGAINST->FAVOUR from 5 to 1. The price was precision: the model predicts AGAINST 93 times for 75 gold rows, and NONE->AGAINST errors rose from 15 to 27, 14 of them in Bengali (L1 6). AGAINST F1 therefore moved only 0.703 -> 0.714, NONE F1 fell 0.683 -> 0.654 and FAVOUR F1 stayed at 0.786 -> 0.785, so Macro-F1 fell by 0.0068 (paired 95% CI [-0.0423, +0.0294]). Row level: 21 fixed (AGAINST 9, FAVOUR 10) and 27 broken (FAVOUR 14, NONE 13).

**B2 (oversampling) did not move AGAINST recall up at all.** AGAINST recall fell to 0.653 (English 0.920 -> 0.800; Bengali unchanged at 0.560), and the model predicts AGAINST slightly less often (66). Repeating each AGAINST row about 2.6 times did not have the effect of reweighting the loss. This run cannot say why; overfitting to the repeated rows is one untested explanation. Its selected checkpoint was step 525 of 537, chosen from 6 dev evaluations instead of L1's 4. Macro-F1 fell by 0.0160 (CI [-0.0434, +0.0116]).

**Neither lever touches the dominant error.** FAVOUR->NONE was 88 for L1 s42 and became 90 (B1) and 94 (B2), against an L1 seed range of 74-88. This was expected when the rounds were registered: FAVOUR and NONE are about equally frequent in train (40.7% and 42.7%), so rebalancing labels has nothing to correct between them. That boundary is where the 4B's seeds disagree most (section 8). Round L3 (synthetic hi/bn rows, also in section 10b) did not move it either (86), and it lowered Bengali AGAINST recall to 0.520.

**Reading.** All three single-seed rounds are below the pre-registered threshold (dev Macro-F1 > 0.7357 vs the L1 seed mean). For the deployed 8B, B1's shift implies a trade, not a gain: the 8B already has the lowest NONE->AGAINST count (11) and the highest NONE recall (0.850). It gets AGAINST recall 0.693 overall and 0.520 in Bengali. On the 4B, B1 paid for Bengali AGAINST recall (0.560 -> 0.760) with Bengali AGAINST precision (0.609 -> 0.500) and Bengali NONE recall (0.833 -> 0.700); the same trade on the 8B is untested. Whether it pays off on native comments depends on the test label mix, which dev cannot show.

## 8. Seed stability of the 4B (s42 / s43 / s44)

- **Scores.** Macro-F1 0.7244 / 0.7301 / 0.7104: mean 0.7217, sd 0.0101, single-seed threshold sqrt(2) x sd = 0.0143.
- **Rows that change prediction.** 130 of 555 (0.234) differ across seeds: en 36, hi 44, bn 50. By gold label: FAVOUR 64/300, AGAINST 20/75, NONE 46/180. By label pair: FAVOUR/NONE 89, AGAINST/NONE 26, AGAINST/FAVOUR 10, all three labels 5.
- **Agreement.** Rows correct in 0/1/2/3 seeds: 91 / 55 / 62 / 347. Pairwise agreement between seeds is 0.820-0.854.
- **Confidence.** Mean max-probability is 0.594 on rows that change and 0.793 on rows that do not (`13_seed_flips.png`).

The 91 rows that every seed gets wrong are the systematic errors. The 117 rows (55 + 62) that only some seeds get right are where a single-seed comparison is noisy.

## 9. Confidence

The 8B's accuracy rises steadily with its max class probability:

| max probability | <0.5 | 0.5-0.6 | 0.6-0.7 | 0.7-0.8 | 0.8-0.9 | 0.9+ |
|---|---|---|---|---|---|---|
| rows | 19 | 83 | 62 | 71 | 111 | 209 |
| accuracy | 0.368 | 0.566 | 0.661 | 0.746 | 0.811 | 0.909 |

So its probabilities carry usable ranking information. The zero-shot 4B is overconfident: 531 of 555 rows sit at 0.9 or above, with accuracy 0.629. MuRIL never exceeds 0.8.

## 10. Dhoroni slice: why every model scores about 0.31-0.34

| model | Macro-F1 | recall F / A / N | predicted F / A / N | AUC AGAINST vs rest | AUC FAVOUR vs NONE |
|---|---|---|---|---|---|
| 8B s42 | 0.312 | 0.800 / 0.000 / 0.208 | 378 / 2 / 93 | 0.560 | 0.528 |
| 4B s42 | 0.317 | 0.830 / 0.000 / 0.197 | 386 / 5 / 82 | 0.524 | 0.558 |
| 4B s43 | 0.310 | 0.904 / 0.000 / 0.145 | 418 / 1 / 54 | 0.504 | 0.571 |
| 4B s44 | 0.335 | 0.893 / 0.000 / 0.202 | 405 / 1 / 67 | 0.533 | 0.559 |
| zero-shot | 0.337 | 0.819 / 0.000 / 0.254 | 373 / 0 / 100 | 0.522 | 0.539 |
| MuRIL s43 | 0.320 | 0.559 / 0.000 / 0.434 | 265 / 2 / 206 | 0.501 | 0.500 |

Gold: FAVOUR 270, NONE 173, AGAINST 30. The AUCs measure ranking without a decision threshold: AGAINST uses p_AGAINST, FAVOUR vs NONE uses log(p_FAVOUR / p_NONE) on gold FAVOUR+NONE rows.

1. **AGAINST recall is 0 for every model.** No model predicts AGAINST more than 5 times in 473 articles. With AGAINST F1 at 0, Macro-F1 cannot exceed 0.667.
2. **The Dhoroni "Negative" label does not mean disagreeing with our claim.**
   - The models give the 30 AGAINST articles the same p_AGAINST as the other articles. For the 8B, the median is 0.0037 on AGAINST rows against 0.0027 on the rest, q90 is 0.0124 against 0.0149, and the maximum on any AGAINST row is 0.054. AUC is 0.50-0.56.
   - The raw-table titles show why. All 30 are listed in the tables file; a sample with my glosses is below (my translations, from titles only; article bodies not read):

     | id | title (my gloss) |
     |---|---|
     | dhoroni:5843 | The impact of climate change is growing in Bangladesh |
     | dhoroni:4626 | Because of climate change, 600,000 Bangladeshis lose homes and jobs every year |
     | dhoroni:5904 | Fear that the global average temperature will rise by 1.5 degrees |
     | dhoroni:4671 | The world saw the warmest March in history |
     | dhoroni:4459 | The cold wave will continue |
     | dhoroni:5281 | Cold wave again at month's end; rain possible in three divisions |
     | dhoroni:1378 | Supreme Court forms committee to monitor crop burning in three states |
     | dhoroni:749 | Doubts over a government committee on curbing noise pollution |

     By my reading of all 30 titles:
     - 9 report climate impacts or concern, which would be FAVOUR under our claim.
     - 9 are weather reports or forecasts.
     - 6 are about pollution or environmental governance.
     - 6 are about politics, diplomacy or opinion.
     - None expresses denial or dismissal of climate change.
   - The Positive and Neutral labels cover the same ground. In the random title sample (6 per label, seed 42), dhoroni:4789 "Along with the power shortage, climate change has increased heatwaves in Bangladesh" is Positive (FAVOUR). dhoroni:5843 above says nearly the same and is Negative. dhoroni:4377 "Temperature rising across the country, mild heatwave in some districts" is Neutral.
3. **FAVOUR vs NONE is not separable either.** AUC is 0.50-0.57 for all six models, close to chance, so moving a threshold cannot fix it. The fine-tuned LLMs call most climate news FAVOUR (the 8B labels 136 of 173 Neutral articles FAVOUR). That matches the GWSD convention in section 3, where a reported climate-impact fact counts as FAVOUR. Dhoroni's Neutral means "relevant but unbiased reporting" (`docs/research/2026-11-17-public-data-inspection.md`), which is a different distinction.
4. **Truncation is not the cause.**
   - 427 of 473 articles are truncated for the 8B: by gold label, FAVOUR 251/270, AGAINST 26/30, NONE 150/173. The prompt keeps the start of the article.
   - The 46 untruncated articles score no better: Macro-F1 0.318 against 0.304, accuracy 0.457 against 0.541. Their accuracy is lower because half of them are NONE, a class the models rarely predict.
   - 8B accuracy is flat across article length bins (0.495-0.583).
   - Caveat: the untruncated set is small (46 articles, 4 of them AGAINST). MuRIL's per-row truncation was not logged (198/473 truncated at 512 tokens, from its `scoring.json`).

**Consequence.** Dhoroni Macro-F1 does not rank our models. MuRIL scores 0.320 and the 8B 0.312, although on dev they differ by 0.095 with a bootstrap CI that excludes 0. Keep reporting it as a domain check, but do not use it for selection or as evidence of real-domain performance.

## 11. Qualitative sample: 30 errors of the 8B, stratified by (gold, predicted) cell

**This is my judgement on dev rows. It is not relabelling and changes no data or label.** The sampling was deterministic: seed 42, at least 3 errors per cell (fewer if the cell holds fewer), the rest proportional to cell size, and one row per base id. The categories are stored in `ml_pipeline/error_analysis_annotations.csv` and joined by the script.

Cells sampled: FAVOUR->NONE 11, AGAINST->NONE 5, NONE->AGAINST 4, NONE->FAVOUR 4, AGAINST->FAVOUR 3, FAVOUR->AGAINST 3.

Category counts:

| category | rows |
|---|---|
| hedged or neutral reporting | 9 |
| translation artefact | 7 |
| implicit stance | 6 |
| possible gold-label noise | 4 |
| topic drift | 2 |
| sarcasm/irony | 1 |
| other | 1 |

**How to read the counts:**
- Translation artefacts make up 7 of the 20 hi/bn rows in the sample. In all 7, the English copy of the same base id was predicted correctly.
- Hedged or neutral reporting (9) and possible gold-label noise (4) together are 13 of 30. Nine of the 13 are FAVOUR->NONE or NONE->AGAINST errors, where the gold follows a source convention rather than an explicit stance.
- With n = 30 these shares are rough (one row is 3.3 points).

**1. AGAINST->FAVOUR, `semeval:10366#hi`** (SemEval, hi; p_gold 0.14, p_pred 0.54; 8B on en/hi/bn: AGAINST/FAVOUR/NONE). Category: *translation artefact*
- English: &lt;user> yes ironic that the alarmists are the actual "deniers
- Hindi (as scored): &lt;उपयोगकर्ता> हाँ विडंबना यह है कि चेतावनी देने वाले वास्तविक "इनकार करने वाले" हैं
- IndicTrans2 back-translation: &lt; user > Yes Ironically, the warners are the real "deniers."
- Note: en copy right (AGAINST); 'alarmists' rendered as 'chetavani dene vale' (those who warn), so 'the warners are the real deniers' reads pro-concern; irony word kept

**2. AGAINST->FAVOUR, `semeval:10330#hi`** (SemEval, hi; p_gold 0.14, p_pred 0.50; 8B on en/hi/bn: AGAINST/FAVOUR/NONE). Category: *translation artefact*
- English: &lt;user> ice cracking in the summer?? SO ALARMING. climatechangehoax
- Hindi (as scored): &lt;उपयोगकर्ता> गर्मियों में बर्फ की दरारें?? इतनी घबराहट। जलवायु परिवर्तन
- IndicTrans2 back-translation: &lt; user > Snow cracks in summer?? So much panic. Climate change
- Note: en copy right; hashtag 'climatechangehoax' became plain 'jalvayu parivartan' (climate change) and 'SO ALARMING' became 'such panic'; the dismissal cue is gone

**3. AGAINST->FAVOUR, `gwsd:5_0_t49#hi`** (GWSD, hi; p_gold 0.01, p_pred 0.56; 8B on en/hi/bn: AGAINST/FAVOUR/FAVOUR). Category: *translation artefact*
- English: Republicans need to appeal to young people who support the climate scare.
- Hindi (as scored): रिपब्लिकन को उन युवाओं से अपील करने की आवश्यकता है जो जलवायु भय का समर्थन करते हैं।
- IndicTrans2 back-translation: Republicans need to appeal to young people who support climate fear.
- Note: en copy right; 'climate scare' rendered as 'jalvayu bhay' (climate fear), a neutral phrase; hi and bn both predicted FAVOUR

**4. AGAINST->NONE, `semeval:10367#bn`** (SemEval, bn; p_gold 0.21, p_pred 0.50; 8B on en/hi/bn: AGAINST/NONE/NONE). Category: *sarcasm/irony*
- English: &lt;user> Hey Justin I will give you 50 cents if you stop talking about climate 'Change' Ottawa davidsuzuki cbc
- Bengali (as scored): &lt;ব্যবহারকারী> আরে জাস্টিন আমি আপনাকে 50 সেন্ট দেব যদি আপনি জলবায়ু'পরিবর্তন'অটোয়া ডেভিডসুজুকি সিবিসি সম্পর্কে কথা বলা বন্ধ করেন।
- IndicTrans2 back-translation: &lt; user > Hey Justin I'll give you 50 cents if you stop talking about climate'change'Ottawa Davidsuzuki CBC.
- Note: mocking offer (50 cents to stop talking about climate 'Change'); en copy right; in bn the scare quotes are glued into one token, weakening the sarcasm

**5. AGAINST->NONE, `gwsd:4_9_t1#bn`** (GWSD, bn; p_gold 0.39, p_pred 0.45; 8B on en/hi/bn: AGAINST/AGAINST/NONE). Category: *hedged or neutral reporting*
- English: Recent hurricane activity had not been made more severe by global warming.
- Bengali (as scored): সাম্প্রতিক হারিকেনের কার্যকলাপ বিশ্ব উষ্ণায়নের কারণে আরও গুরুতর হয়নি।
- IndicTrans2 back-translation: Recent hurricane activity has not been more severe due to global warming.
- Note: attribution denial phrased as a neutral science finding; en and hi copies right, bn translation is faithful; near miss (p_AGAINST 0.39 vs p_NONE 0.45); compare gwsd:4_3_t1, a similar sentence with gold NONE

**6. AGAINST->NONE, `gwsd:4_6_t36`** (GWSD, en; p_gold 0.18, p_pred 0.80; 8B on en/hi/bn: NONE/AGAINST/AGAINST). Category: *implicit stance*
- English: This is especially true of the fossil fuel which for years has been vilified by eco-campaigners as the dirtiest of them all.
- Note: dismissal carried only by framing ('vilified by eco-campaigners'), no claim about climate itself; en wrong but hi and bn copies right

**7. AGAINST->NONE, `gwsd:5_9_t41#hi`** (GWSD, hi; p_gold 0.06, p_pred 0.83; 8B on en/hi/bn: AGAINST/NONE/NONE). Category: *translation artefact*
- English: American diplomacy can convince the communist country to buck its own self-interest in favor of global climate alarmism.
- Hindi (as scored): अमेरिकी कूटनीति साम्यवादी देश को वैश्विक जलवायु खतरे के पक्ष में अपने स्वयं के हित को आगे बढ़ाने के लिए मना सकती है।
- IndicTrans2 back-translation: American diplomacy can convince the communist country to pursue its own interest in favor of the global climate threat.
- Note: en copy right; 'global climate alarmism' rendered as 'vaishvik jalvayu khatre' (global climate danger) in hi and a 'caution' word in bn; both translations predicted NONE

**8. AGAINST->NONE, `semeval:10348#bn`** (SemEval, bn; p_gold 0.40, p_pred 0.52; 8B on en/hi/bn: NONE/AGAINST/NONE). Category: *implicit stance*
- English: &lt;user> Still a larval theory. Still poorly modelled. Still unquantified. Still multi-factor. Still flummoxed by albedo.
- Bengali (as scored): &lt;ব্যবহারকারী> এখনও একটি লার্ভা তত্ত্ব। এখনও খারাপ মডেল করা হয়েছে। এখনও অপরিমেয়। এখনও মাল্টি-ফ্যাক্টর। এখনও অ্যালবিডো দ্বারা ফ্লুমমক্স করা হয়েছে।
- IndicTrans2 back-translation: &lt; user > is still a larval theory. There are still bad models. It is still immeasurable. It's still a multi-factor. Still flummoxed by albedo.
- Note: dismissal of the science ('still a larval theory, poorly modelled') without naming climate change; the en copy is also wrong (NONE)

**9. FAVOUR->AGAINST, `semeval:10297`** (SemEval, en; p_gold 0.08, p_pred 0.47; 8B on en/hi/bn: AGAINST/NONE/FAVOUR). Category: *implicit stance*
- English: We blame cities for the majority of CO2 emissions without acknowledging their vulnerability to CFCC15 journey2015 S2228
- Note: conference tweet (CFCC15) about cities' vulnerability; 'we blame cities' reads as criticism; en/hi/bn predictions all differ (AGAINST/NONE/FAVOUR)

**10. FAVOUR->AGAINST, `gwsd:2_2_t35#bn`** (GWSD, bn; p_gold 0.03, p_pred 0.68; 8B on en/hi/bn: NONE/NONE/AGAINST). Category: *hedged or neutral reporting*
- English: The Arctic ice cap, which is thought to have lost an average of 12.9 billion tonnes of ice a year between 1992 and 2010 due to general warming, may be losing an extra 27 billion tonnes a year just because of dust, potentially adding several centimeters of sea-level rise by 2100.
- Bengali (as scored): আর্কটিক বরফের আচ্ছাদন, যা সাধারণ উষ্ণায়নের কারণে 1992 থেকে 2010 সালের মধ্যে বছরে গড়ে 12.9 বিলিয়ন টন বরফ হারিয়েছে বলে মনে করা হয়, কেবল ধুলোর কারণে বছরে অতিরিক্ত 27 বিলিয়ন টন বরফ হারাচ্ছে, যা 2100 সালের মধ্যে সমুদ্রপৃষ্ঠের উচ্চতা বৃদ্ধির কয়েক সেন্টিমিটার যোগ করতে পারে।
- IndicTrans2 back-translation: Arctic ice cover, which is thought to have lost an average of 12.9 billion tons of ice a year between 1992 and 2010 due to general warming, is losing an additional 27 billion tons of ice a year due to dust alone, which could add a few centimeters of sea level rise by 2100.
- Note: factual ice-loss report that attributes EXTRA loss to dust; the alternative-cause wording resembles GWSD AGAINST sentences; no language copy is right (en NONE, hi NONE)

**11. FAVOUR->AGAINST, `semeval:10274#bn`** (SemEval, bn; p_gold 0.12, p_pred 0.47; 8B on en/hi/bn: FAVOUR/FAVOUR/AGAINST). Category: *translation artefact*
- English: Climate change is my issue - make it yours Zim
- Bengali (as scored): জলবায়ু পরিবর্তন আমার সমস্যা-এটিকে আপনার জিম করুন।
- IndicTrans2 back-translation: Climate change is my problem - make it your gym.
- Note: en and hi copies right; 'make it yours Zim' became 'make it your gym' and 'my issue' became 'my problem' (samasya), which can read as a complaint

**12. FAVOUR->NONE, `semeval:10294#bn`** (SemEval, bn; p_gold 0.03, p_pred 0.96; 8B on en/hi/bn: NONE/NONE/NONE). Category: *possible gold-label noise*
- English: avg house in US consumes 10,656 kWh per year 2006, Gore devoured nearly 221,000 kWh more than 20 X the nat average. onpoli
- Bengali (as scored): মার্কিন যুক্তরাষ্ট্রে এভিজি হাউস 2006 সালে প্রতি বছর 10,656 কেডব্লিউএইচ খরচ করে, গোর প্রায় 221,000 কেডব্লিউএইচ ন্যাট গড়ের 20 গুণ বেশি খেয়েছিল।
- IndicTrans2 back-translation: In the United States, AVG houses consumed 10,656 kWh per year in 2006, with Gore consuming about 20 times the 221,000 kWh net average.
- Note: tweet attacks Al Gore's electricity use (a hypocrisy jab, usually a sceptic move), gold FAVOUR; all three language copies predicted NONE (bn p_NONE 0.96)

**13. FAVOUR->NONE, `semeval:10289#hi`** (SemEval, hi; p_gold 0.19, p_pred 0.69; 8B on en/hi/bn: NONE/NONE/NONE). Category: *implicit stance*
- English: Obama said "can't prevent oil exploration completely" in the Arctic, is "setting the highest possible standards=BS shellno
- Hindi (as scored): ओबामा ने कहा कि आर्कटिक में "तेल की खोज को पूरी तरह से नहीं रोका जा सकता", "उच्चतम संभव मानक स्थापित कर रहा है = बीएस शेलनो
- IndicTrans2 back-translation: Obama Says "Oil Exploration in the Arctic Cannot Be Completely Stopped," "Setting the Highest Possible Standard" = B.S. Shelno
- Note: pro-climate stance only via '=BS' and the activist hashtag 'shellno' (opposition to Arctic drilling); all three copies predicted NONE

**14. FAVOUR->NONE, `semeval:10285`** (SemEval, en; p_gold 0.20, p_pred 0.79; 8B on en/hi/bn: NONE/NONE/NONE). Category: *hedged or neutral reporting*
- English: Adaptation is something that reduces the negative impact or enhances the positive impact of CFCC15 Journey2015
- Note: definitional conference tweet (CFCC15 Journey2015) with no evaluative words; gold FAVOUR; all copies predicted NONE

**15. FAVOUR->NONE, `semeval:10388#hi`** (SemEval, hi; p_gold 0.35, p_pred 0.51; 8B on en/hi/bn: FAVOUR/NONE/NONE). Category: *translation artefact*
- English: Wind power helped stabilize Texas' power grid during a 2014 cold snap that suddenly increased demand. ClimateHope Climate
- Hindi (as scored): पवन ऊर्जा ने 2014 के शीत विराम के दौरान टेक्सास के बिजली ग्रिड को स्थिर करने में मदद की, जिससे अचानक मांग में वृद्धि हुई। क्लाइमेट होप क्लाइमेट
- IndicTrans2 back-translation: Wind power helped stabilize Texas's electricity grid during the 2014 winter break, leading to a sudden surge in demand. Climate Hope Climate
- Note: en copy right; hashtag cue 'ClimateHope' only transliterated and 'cold snap' rendered as 'winter break' (sheet viram); hi and bn predicted NONE

**16. FAVOUR->NONE, `semeval:10359`** (SemEval, en; p_gold 0.04, p_pred 0.96; 8B on en/hi/bn: NONE/FAVOUR/FAVOUR). Category: *implicit stance*
- English: &lt;user>: Will we change? That's the reason we are here. Be of good cheer. We're going to win this CSOTA
- Note: activist cheer ('we're going to win this') with only the hashtag CSOTA as topic signal; en wrong but hi and bn copies right

**17. FAVOUR->NONE, `semeval:10231#bn`** (SemEval, bn; p_gold 0.41, p_pred 0.59; 8B on en/hi/bn: FAVOUR/NONE/NONE). Category: *hedged or neutral reporting*
- English: Interesting speaker Maarten Van Aalst &lt;user> how their humanitarian experience can help Climate scientists CCFC15
- Bengali (as scored): আকর্ষণীয় বক্তা মার্টেন ভ্যান আলস্ট &lt;ব্যবহারকারী> কিভাবে তাদের মানবিক অভিজ্ঞতা জলবায়ু বিজ্ঞানীদের সিসিএফসি15-কে সাহায্য করতে পারে
- IndicTrans2 back-translation: Interesting speaker Maarten van Alst &lt; user > How their human experience can help climate scientists CCFC15
- Note: conference tweet reporting a speaker (CCFC15); gold FAVOUR; en copy predicted FAVOUR, hi and bn NONE

**18. FAVOUR->NONE, `gwsd:5_8_t25`** (GWSD, en; p_gold 0.21, p_pred 0.79; 8B on en/hi/bn: NONE/NONE/NONE). Category: *hedged or neutral reporting*
- English: Almost all climate scientists think global warming is happening.
- Note: attributed consensus ('almost all climate scientists think...') read as reported speech; GWSD counts it FAVOUR; all copies NONE

**19. FAVOUR->NONE, `semeval:10278#hi`** (SemEval, hi; p_gold 0.09, p_pred 0.91; 8B on en/hi/bn: NONE/NONE/NONE). Category: *possible gold-label noise*
- English: Paul Leadley Talking about biodiversity scenarios under h22 CFCC15
- Hindi (as scored): पॉल लीडली एच22 सी. एफ. सी. सी. 15 के तहत जैव विविधता परिदृश्यों के बारे में बात कर रहे हैं
- IndicTrans2 back-translation: Paul Leadley is talking about biodiversity scenarios under H22 CFCC 15.
- Note: topic mention only ('talking about biodiversity scenarios', CFCC15) with no stance words; gold FAVOUR; all copies NONE

**20. FAVOUR->NONE, `gwsd:1_3_t28`** (GWSD, en; p_gold 0.08, p_pred 0.92; 8B on en/hi/bn: NONE/NONE/NONE). Category: *hedged or neutral reporting*
- English: The globally averaged sea surface temperature for 2013 is among the 10 warmest on record.
- Note: record-temperature fact with no evaluation; GWSD convention labels such impact facts FAVOUR; all copies NONE

**21. FAVOUR->NONE, `semeval:10373#hi`** (SemEval, hi; p_gold 0.14, p_pred 0.83; 8B on en/hi/bn: NONE/NONE/NONE). Category: *implicit stance*
- English: Sea Level Rise above 6 meters - what does that mean? It means 20 ft above current heights.
- Hindi (as scored): समुद्र का स्तर 6 मीटर से ऊपर बढ़ना-इसका क्या मतलब है? इसका मतलब है वर्तमान ऊंचाई से 20 फीट ऊपर।
- IndicTrans2 back-translation: Sea level rise above 6 meters - what does it mean? This means 20 feet above the current height.
- Note: alarm about sea-level rise expressed as a rhetorical question; all copies NONE

**22. FAVOUR->NONE, `semeval:10230#bn`** (SemEval, bn; p_gold 0.33, p_pred 0.65; 8B on en/hi/bn: FAVOUR/FAVOUR/NONE). Category: *hedged or neutral reporting*
- English: Grubb: state of energy: shift US & EU from net-producer to net-importer of emissions" CCFC15 journey2015
- Bengali (as scored): গ্রাবঃ শক্তির অবস্থাঃ মার্কিন যুক্তরাষ্ট্র ও ইইউ-কে নিট-উৎপাদক থেকে নিট-আমদানিকারক নির্গমনে স্থানান্তরিত করা "সিসিএফসি15 যাত্রা 2015
- IndicTrans2 back-translation: Grab: State of Energy: Moving the US and EU from Net-Maker to Net-Importer Emissions "CCFC15 Journey 2015
- Note: conference tweet summarising a talk (CCFC15 journey2015); en and hi copies right (FAVOUR); bn translation garbles 'net-importer of emissions'

**23. NONE->AGAINST, `gwsd:4_3_t1`** (GWSD, en; p_gold 0.04, p_pred 0.96; 8B on en/hi/bn: AGAINST/AGAINST/FAVOUR). Category: *possible gold-label noise*
- English: It is premature to conclude that human activities — and particularly greenhouse gas emissions that cause global warming — have already had a detectable impact on Atlantic hurricane or global tropical cyclone activity.
- Note: 'premature to conclude' human activity affects hurricanes, gold NONE, while the near-identical claim gwsd:4_9_t1 is gold AGAINST; en and hi predicted AGAINST

**24. NONE->AGAINST, `gwsd:4_6_t34`** (GWSD, en; p_gold 0.44, p_pred 0.54; 8B on en/hi/bn: AGAINST/NONE/NONE). Category: *hedged or neutral reporting*
- English: The rise of the sea would not likely exceed three feet in that period, and would probably be less.
- Note: minimising projection ('would not likely exceed three feet') read as dismissal; en wrong but hi and bn copies right

**25. NONE->AGAINST, `gwsd:2_4_t9#bn`** (GWSD, bn; p_gold 0.41, p_pred 0.50; 8B on en/hi/bn: NONE/AGAINST/AGAINST). Category: *other*
- English: The stark truth is that severe weather events alone will not cause global warming to pop to the top of the national agenda.
- Bengali (as scored): সম্পূর্ণ সত্যটি হল যে শুধুমাত্র তীব্র আবহাওয়ার ঘটনাগুলি বিশ্ব উষ্ণায়নকে জাতীয় এজেন্ডার শীর্ষে নিয়ে যাবে না।
- IndicTrans2 back-translation: The whole truth is that extreme weather events alone will not make global warming the top of the national agenda.
- Note: negation next to 'global warming' ('will not cause global warming to pop to the top of the agenda') read as denial; bn translation faithful; en copy right, hi and bn wrong

**26. NONE->AGAINST, `gwsd:3_9_t33#bn`** (GWSD, bn; p_gold 0.40, p_pred 0.56; 8B on en/hi/bn: NONE/NONE/AGAINST). Category: *translation artefact*
- English: The adjustments are made to account for shifting patterns of climate-data collection (the same adjustments are among the targets of those challenging global warming evidence).
- Bengali (as scored): জলবায়ু-তথ্য সংগ্রহের পরিবর্তনশীল নিদর্শনগুলির জন্য সমন্বয়গুলি করা হয় (একই সমন্বয়গুলি বৈশ্বিক উষ্ণায়নের চ্যালেঞ্জিং প্রমাণগুলির লক্ষ্যগুলির মধ্যে রয়েছে)।
- IndicTrans2 back-translation: Adjustments are made for variable patterns of climate-data collection (the same adjustments are among the goals of challenging evidence of global warming).
- Note: en and hi copies right; bn turns 'those challenging global warming evidence' into an ambiguous 'challenging evidence of global warming' phrase

**27. NONE->FAVOUR, `gwsd:1_6_t17`** (GWSD, en; p_gold 0.32, p_pred 0.65; 8B on en/hi/bn: FAVOUR/NONE/NONE). Category: *possible gold-label noise*
- English: The findings do not undermine global warming theory.
- Note: 'The findings do not undermine global warming theory' supports the theory, gold NONE; the three 4B seeds predicted NONE as well, so the model's FAVOUR is defensible under the prompt's definition

**28. NONE->FAVOUR, `semeval:10240#hi`** (SemEval, hi; p_gold 0.30, p_pred 0.69; 8B on en/hi/bn: NONE/FAVOUR/NONE). Category: *topic drift*
- English: &lt;user> Yes, you shouldn't. But, stop killing animals is not the only reason to become a vegan - stopfamine behealthy
- Hindi (as scored): &lt;उपयोगकर्ता> हाँ, आपको ऐसा नहीं करना चाहिए। लेकिन, पशुओं को मारना बंद करना ही शाकाहारी बनने का एकमात्र कारण नहीं है-अकाल को रोकना स्वस्थ है
- IndicTrans2 back-translation: &lt; user > Yes, you should not do this. However, stopping killing animals isn't the only reason to go vegan - preventing famine is healthy.
- Note: veganism/famine tweet, not about climate; hi translation turned the hashtags 'stopfamine behealthy' into a sentence; en and bn copies right

**29. NONE->FAVOUR, `semeval:10270`** (SemEval, en; p_gold 0.30, p_pred 0.70; 8B on en/hi/bn: FAVOUR/NONE/NONE). Category: *topic drift*
- English: Haven't moved an inch since yesterday. bcpoli vancouver bcwildfire yvr realrenewables
- Note: traffic/wildfire tweet with hashtags bcwildfire and realrenewables; en wrong, hi and bn copies right

**30. NONE->FAVOUR, `gwsd:5_9_t47#bn`** (GWSD, bn; p_gold 0.49, p_pred 0.49; 8B on en/hi/bn: NONE/NONE/FAVOUR). Category: *hedged or neutral reporting*
- English: Many young adults have become anxious about whether to have children, given issues related to climate change.
- Bengali (as scored): জলবায়ু পরিবর্তন সম্পর্কিত সমস্যাগুলির পরিপ্রেক্ষিতে অনেক তরুণ প্রাপ্তবয়স্করা সন্তান হবে কি না তা নিয়ে উদ্বিগ্ন হয়ে পড়েছে।
- IndicTrans2 back-translation: Given the issues related to climate change, many young adults have become concerned about whether or not they will have children.
- Note: third-party anxiety about having children reported, gold NONE; bn is a coin flip (p_FAVOUR 0.49 vs p_NONE 0.49); en and hi right

## 12. Next-round hypotheses (ranked; one change each)

**H1. Fit a per-class bias on the 8B's dev probabilities (no retraining, CPU only).**
- **Change.** Run `scripts/calibrate_runs.py` with the temperature+bias method on `runs/qwen3_8b_qlora_en_hi_bn_s42_20261129-234205_53e061`. It is 5-fold cross-fitted on dev and grouped by base id.
- **Evidence.**
  - FAVOUR->NONE is 74 of 127 errors.
  - The model predicts NONE 246 times against 180 gold.
  - FAVOUR precision is 0.918 against recall 0.743.
  - The errors are close calls: median p_FAVOUR 0.238, q75 0.369.
  - The same boundary dominates seed instability (89 of 130 rows that change prediction).
- **Accept if** the cross-fitted dev Macro-F1 rises by more than 0.014 (single-seed rule). Report the gain per source: if it comes only from SemEval rows, it is learning dev's FAVOUR-heavy prior (54.1% on dev against 40.7% in train).
- **Can dev test it?** It can measure the in-distribution gain honestly through cross-fitting. It cannot tell whether the shift transfers: the hidden test's class prior is unknown, and a dev-fitted FAVOUR bias could hurt on native comments.

**H2. Add native-language dismissive vocabulary to training: train the LLM on en+hi+bn plus the 600 synthetic native-style comments.**
- **Change.** Use `data/synthetic/synth_hi.csv` and `synth_bn.csv`, with 100 AGAINST rows per language, through the config's `synthetic_files`. This is the LLM version of round E1, at seed 42, compared against the same backbone.
- **Evidence.**
  - bn AGAINST recall is 0.52 against en 0.84; AGAINST->NONE is 11 in bn against 4 in en.
  - IndicTrans2 neutralised the dismissive word in 13 of 16 marked AGAINST rows. The 8B is right on 5 of those 13 translated rows against 11 of 13 for their English rows. Example ids: gwsd:4_5_t19, gwsd:5_0_t49, gwsd:5_9_t41, semeval:10330.
  - The hi/bn train copies come from the same MT, so native dismissive words are largely missing from training.
- **Can dev test it?** **No, not the intended effect.** Dev hi/bn are the same neutralised translations, so dev can only check for a regression (reject if dev Macro-F1 drops by more than 0.014). The benefit on native comments shows only on the hidden test, so accepting this change is a risk decision, not a dev result.
- **Caveats.**
  - The synthetic rows are LLM-written and LLM-labelled, with no human agreement check (`data/synthetic/README.md`).
  - Round E1 for MuRIL (seeds 0.6813 / 0.6863 / 0.6204) still has a pending verdict.

**H3. Translate-test for hi/bn: classify the IndicTrans2 English translation of a Hindi/Bengali input instead of the original.**
- **Change.** A single input-view change, not fusion.
- **Evidence.**
  - The 8B's en slice is its best (0.826, against hi 0.768 and bn 0.680).
  - Translation flips 33 bn and 20 hi base ids from right to wrong, against 13 and 12 the other way.
- **Can dev test it?** **Only with a bias.** The dev files `dev_hi_en.csv` and `dev_bn_en.csv` are round trips that started from English. The marker check shows the back-translation does not restore the lost cue ("alarmists" returns as "warners"), so a dev run measures a doubly translated input, not a native comment translated once.
- **Cost.** It needs a GPU inference pass of the 8B on 370 rows, and it adds IndicTrans2 to the served app, which costs latency and money. That matters because serving cost is a selection constraint.

**Not a model hypothesis, but recommended.**
- Stop using Dhoroni Macro-F1 for any decision (section 10).
- Treat the 8B-vs-4B choice as unresolved on dev alone (section 7).

## 13. Limitations

- **Dev hi/bn are translations.** Everything about hi/bn here describes IndicTrans2 output from English news and tweets, not native YouTube comments. Length, script mix, code-mixing and native slang are untested.
- **Dev is reused.** It was used to pick checkpoints (the 8B's final step was also its best) and is reused across rounds, so all dev numbers are somewhat optimistic. The holdout and the hidden test are the unbiased numbers.
- **The 8B has one seed.** The 4B seed spread (sd 0.0101) is the only noise reference.
- **Small slices.** AGAINST has 25 rows per language, and SemEval AGAINST only 5 base rows. Section 11 categories are one analyst's judgement on 30 rows, and the Dhoroni title readings come from titles only.

## Reproduce

```
CUDA_VISIBLE_DEVICES= .venv/Scripts/python.exe -X utf8 scripts/error_analysis.py      # JSON, tables, sample, figures
.venv/Scripts/python.exe -m marimo edit ml_pipeline/notebooks/13_error_analysis.py   # same figures, read-only
.venv/Scripts/python.exe -m pytest tests/test_error_analysis.py -q                    # synthetic-data tests
```
