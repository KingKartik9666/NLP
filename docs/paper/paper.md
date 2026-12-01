# Hindi and Bengali Climate-Stance Detection from English-Only Labels with QLoRA-Tuned Small Open LLMs

<!-- Readable mirror of docs/paper/paper.tex (2026-12-02). The .tex file is the source of truth for
submission; keep the two in sync. Citation numbers [n] follow IEEE order (first citation in paper.tex).
Every number traces to ml_pipeline/runs.jsonl via ml_pipeline/results.md, comparisons.md,
grading_2026-11-30.md (incl. erratum), grading_2026-12-01.md, error_analysis.md or
docs/paper/figures/fig_values.json; test-prediction label counts (no score) from predictions/<8B run id>_test_meta.json.
Held-out evaluation (Table III): predictions/<8B run id>_holdout_meta.json (= runs.jsonl line 103, kind final_test);
MuRIL hi+bn weighted F1 and the majority row recomputed from the saved predictions/*_holdout.csv files; MuRIL s43
dev 0.6639 from ml_pipeline/final_test.json; dev-to-holdout changes from these and runs.jsonl line 39 (dev 0.7591,
`history`: four checkpoint evaluations). Modal re-score: runs/<8B run id>/rescore_modal/rescore.json (prob_abs_delta
max 0.173; upload_info.n_text_changed_by_cleaning 4); the four rows recomputed against runs/<8B run id>/dev_predictions.csv.
Figures follow the PDF with \datafigfalse (the data-balance figure is switched off; see Section III).
[PENDING: ...] = not yet available. Every citation now has a verified refs.bib entry. -->

**[Authors]**

## Abstract

We classify the stance of Hindi and Bengali YouTube comments toward the claim "Climate change and global warming is a serious concern" (FAVOUR, AGAINST, NONE) when all human labels are English, as in the FIRE 2026 AISoMe track. Small open LLMs are fine-tuned with QLoRA on 2,233 English news sentences and tweets plus their IndicTrans2 Hindi and Bengali translations, and the label is read from first-token scores of three verbalizer words; the 4B models train on a 6 GB laptop GPU and Qwen3-8B on a free cloud T4. On a 555-row selection set of English held-out items and their translations, Qwen3-8B reaches Macro-F1 0.759 (weighted F1 0.777) and Gemma-3-4B 0.743 (one seed each), against 0.722 ± 0.010 for Qwen3-4B (three seeds), 0.650 ± 0.013 for the best fine-tuned encoder (MuRIL), 0.605–0.607 for zero-shot prompting and 0.163 for the majority class. There, paired bootstrap intervals exclude zero for the 8B over MuRIL and for fine-tuning over prompting, but not, on all rows, among the three QLoRA models. On 552 held-out rows never used for selection, the 8B scores 0.774 (95% CI 0.715–0.825) against 0.712 for MuRIL, a lead whose paired interval includes zero. Neither train-only rebalancing (class weights, oversampling, LLM-written comments) nor one LoRA+ run raises Macro-F1, although class weighting raises AGAINST recall from 0.680 to 0.800. The main error is FAVOUR predicted as NONE, and translation removes the dismissive words that signal AGAINST. All Hindi and Bengali evaluation text is machine-translated, so performance on native comments awaits blind grading.

*Index Terms*: stance detection, cross-lingual transfer, Hindi, Bengali, climate change, large language models, QLoRA, class imbalance

## I. Introduction

Climate change is increasingly discussed in Hindi and Bengali comment threads, but labelled data for measuring stance in these languages is scarce. The AISoMe track of FIRE 2026 [1] asks whether a Hindi or Bengali YouTube comment agrees (FAVOUR), disagrees (AGAINST) or is neutral (NONE) toward "Climate change and global warming is a serious concern," with English-only training data: GWSD news sentences [2] and SemEval-2016 Task 6 climate tweets [3]. We adopt the track's task and data; our system is graded blind by the course instructor, who uploads a hidden file of 500 Hindi and 500 Bengali comments to our hosted app and computes F1 on the returned labels.

Four constraints shape the problem: no human-labelled Hindi or Bengali comment exists for training or selection (we found no public Hindi or Bengali climate-stance dataset); training text (news, tweets) differs from target text (longer comments); AGAINST is 16.6% of training rows; and compute is one 6 GB laptop GPU plus a free cloud GPU. The intended users are researchers who track climate discourse in Indian-language social media without annotating every language. We compare against fine-tuned multilingual encoders and prompted LLMs, and measure success by Macro-F1, the track metric, with weighted F1 (the grader's F1 variant is unspecified), per-class recall and per-language scores. Our contributions are modest and empirical:

1. A QLoRA recipe for small open LLMs (Qwen3-4B and Gemma-3-4B on a 6 GB GPU, Qwen3-8B on a free T4) with first-token verbalizer scoring and IndicTrans2 translate-train, packaged as a hosted app.
2. A controlled comparison against majority, TF-IDF, three fine-tuned encoders and prompting of two LLM families, with seed variation, paired bootstrap intervals, pre-registered acceptance rules, independent grading and a held-out check. We found no prior peer-reviewed comparison of a QLoRA-tuned decoder with MuRIL or XLM-R for Hindi or Bengali classification.
3. A train-only class-imbalance study and a cross-fitted calibration analysis, reported in full although mostly negative.
4. An error analysis linking the main error to source annotation conventions and showing that translation removes AGAINST cues.

## II. Related Work

*Stance and climate.* SemEval-2016 Task 6 [3] defined target-specific tweet stance, including a climate target, and GWSD [2] labels news sentences toward our claim. In the CASE 2024 climate-activism task [4], a Mistral-7B fine-tuned with LoRA or prompt tuning beat the organisers' baselines [5]. MultiClimate [6] labels English YouTube videos, not comments, and Dhoroni [7] labels Bengali climate news. A survey of LLM stance detection lists low-resource adaptation as open [8].

*Cross-lingual and Indic stance.* KEAR [9] addresses zero-shot cross-lingual stance with LLM-elicited knowledge, and SCRum-9 [10] compares LLM prompting with fine-tuned multilingual encoders for rumour stance in nine languages including Hindi. Closest in method, a SemEval-2026 system fine-tuned Qwen3-8B with QLoRA for polarization in seven Indic languages [11], but with in-language labels, so its scores are not comparable with ours. A third-party Hugging Face model card (`Aakash25-11-04/Climate_Stance_Indic`) [12] targets our claim; it is related work only, and we used none of its code, data or numbers.

*Fine-tuning and PEFT.* Fine-tuned smaller models can still outperform few-shot prompting of larger LLMs across 16 classification datasets [13], and encoders outperformed decoders on multilingual NLU in [14]. Our foundation, LoRA [15] and QLoRA [16] (a frozen 4-bit NF4 base with LoRA adapters), predates 2024. LoRA+ [17] gives the B matrices a larger learning rate and DoRA [18] decomposes weights into magnitude and direction, but an audit found no supported DoRA gain in any of its seven audited cells [19], and a multilingual preprint covering Hindi and Bengali found no reliable gain of DoRA or PiSSA over LoRA [20].

*Translation, synthetic data, scoring, calibration.* IndicTrans2 [21] covers all 22 scheduled Indian languages. A few multilingual examples improve cross-lingual instruction following [22]; English-only tuning transfers when hyperparameters are chosen with the target languages in mind [23], which motivates selection on translated dev data; and translating into English is not universally optimal [24]. On-topic LLM-generated data helped stance detection [25], and generation strategies for low-resource languages were compared in [26]. First-token probabilities can disagree with an instruction-tuned model's text answer [27]; training on the label token is our mitigation, not that paper's. Label bias persists after fine-tuning [28], Batch Calibration estimates a label prior from unlabelled inputs [29], and instruction-tuned LLMs are often poorly calibrated [30].

## III. Data

<!-- Data-balance figure switched off in paper.tex (\datafigfalse, 2026-12-02, page budget). To restore it, set
\datafigtrue, put back the image figures/fig_data_balance.png as Fig. 1 with the caption "Class distribution per data
set. Train hi/bn are IndicTrans2 copies of the English train; synthetic rows are LLM-written and used only in rounds
L3 and E1; dev is the English held-out set plus IndicTrans2 copies; Dhoroni is a Bengali news proxy for reporting
only; test labels are hidden.", add "(Fig. 1)" after "FAVOUR-heavy" below, and renumber the other figures. -->

*English data and split.* GWSD (agree, neutral, disagree mapped to FAVOUR, NONE, AGAINST) and the SemEval-2016 climate rows give 2,603 English rows after removing 250 GWSD screening rows and 11 duplicates; a deterministic text-repair function (69 GWSD rows changed) is applied identically to all text, including test inputs, but IndicTrans2 output is not re-cleaned. The held-out pool (GWSD's 200 held-out sentences and the 169 SemEval test-gold tweets) is halved into a 185-row dev set and a 184-row English holdout, stratified by label and source with near-duplicates kept together (seed 42); 2,233 rows remain for training. The holdout serves only the held-out evaluation of Section VI. Training is 40.7% FAVOUR, 16.6% AGAINST and 42.7% NONE, but dev is 54.1%, 13.5% and 32.4%, because SemEval test gold is FAVOUR-heavy.

*Translations and synthetic comments.* The distilled 200M IndicTrans2 models (pinned revisions, beam 4) translate every training, dev and holdout row into Hindi and Bengali, giving 6,699 training, 555 dev and 552 holdout rows; a translated row keeps its English base id. Under our library versions the translator's remote code silently left its sinusoidal position tables zero-filled, giving fluent but scrambled output; we rebuilt and verified the tables before translating. Separately, Claude, a model family different from our classifiers, wrote and labelled 600 YouTube-style comments (300 Hindi, 300 Bengali; 100 per label per language) under written boundary rules and without access to any test file. They are flagged and used for training only; a blind relabelling of the Hindi set by a second Claude instance agreed on all 300 rows, but that is the same model family, not human validation.

*Proxy and test inputs.* Dhoroni [7] gives 473 climate-focused Bengali news articles (FAVOUR 270, AGAINST 30, NONE 173), used for reporting only. The 1,000 test comments are never labelled or tuned on; profiling their inputs shows a median of 146 characters in both languages against 105 for GWSD sentences (median words 29 Hindi, 23 Bengali, 17 GWSD), and native script alone in most comments (Hindi 449, Bengali 466 of 500 before encoding repair).

## IV. Method

![Fig. 1](figures/fig_method.png)

*Fig. 1. Method. Training: English stance data are translated with IndicTrans2 (translate-train) and the LLM is fine-tuned with QLoRA; the 555-row dev selects checkpoints and models. Inference: the label is the argmax of the first answer-token scores. The hosted app runs this path on an uploaded `id,text` CSV with the deployed Qwen3-8B (`53e061`).*

Fig. 1 summarises training and inference.

*Prompt and verbalizer scoring.* The system message states the claim and label definitions, and the user turn is "Comment: ⟨text⟩":

```
Stance of a comment toward the claim: "Climate change and global warming is a serious concern."
FAVOUR: agrees or supports.
AGAINST: disagrees, denies or dismisses.
NONE: neutral, unrelated or no clear stance.
The comment may be Hindi, Bengali, English or code-mixed. Answer with exactly one word: FAVOUR, AGAINST, NONE.
```

Gemma's chat template folds this text into the first user turn, and thinking is disabled for the hybrid Qwen3-8B. With z the logits at the first answer position and t_y the (distinct) first token of label y's answer word,

    p(y | x) = exp(z[t_y]) / Σ_y' exp(z[t_y']),    ŷ = argmax_y p(y | x).        (1)

Nothing is generated or parsed, so decisions are deterministic; on dev the three tokens hold 0.998 of the full-vocabulary probability mass on average for each QLoRA model.

*QLoRA fine-tuning.* The base is frozen in 4-bit NF4 with double quantization [16], with LoRA adapters [15] of rank 16 (α = 32, dropout 0.05) on all seven linear projections (trainable: 33.0M for Qwen3-4B, 29.8M for Gemma-3-4B, 43.6M for Qwen3-8B). The loss covers the answer and end-of-turn tokens only, L = −Σ_j log p_θ(a_j | prompt, a_<j). We use AdamW (learning rate 2×10⁻⁴, 5% warm-up), one epoch of 419 steps at effective batch 16, at most 512 tokens (no training row is cut) and gradient checkpointing; dev Macro-F1 is computed every 105 steps, the best checkpoint is kept, and training stops after two evaluations without gain. Qwen3-4B-Instruct-2507 [31] and Gemma-3-4B-it [32] (text-only weights) train in bfloat16 on an RTX 4050 Laptop GPU (6 GB); Qwen3-8B [31] trains on a Colab T4, which lacks bfloat16, in float16 with loss scaling (2 updates skipped). Data, prompt and hyperparameters are shared, and model revisions are pinned.

*Baselines.* Majority class; TF-IDF word (1–2) and character (2–5) n-grams with a class-balanced linear SVM; and MuRIL [33], XLM-R [34] and mBERT [35] base models, fully fine-tuned (learning rate 2×10⁻⁵, up to 5 epochs, 128 tokens, class-weighted cross-entropy, early stopping on dev; XLM-R embeddings frozen to fit 6 GB). Prompting uses the same prompt with Qwen3-4B-Instruct-2507 (zero-shot, and 3-shot with one training example per label) and Gemma-3-4B-it (zero-shot).

*Class imbalance (train only).* AGAINST is 1,113 of 6,699 training rows. We rebalance training data only: dev, holdout, test and gold keep their real distributions, because changing an evaluation set's class mix changes what its F1 measures, and Macro-F1 already weights classes equally. Three one-change rounds on Qwen3-4B (seed 42) were pre-registered against round L1, the three-seed Qwen3-4B QLoRA reference. B1 weights the cross-entropy of the first answer token by w_c = N/(3·N_c) (AGAINST 2.006, FAVOUR 0.820, NONE 0.780). B2 randomly oversamples each language to label parity (8,586 rows). L3 adds the 600 class-balanced synthetic comments (7,299 rows; AGAINST 18.0%). SMOTE [36] interpolates between feature vectors of neighbouring minority examples; an interpolated vector is not a token sequence an LLM can be trained on, so SMOTE would only fit a classifier on fixed sentence embeddings, which is not our method. We did not train a GAN text generator either: it would have to learn Hindi and Bengali from 1,113 AGAINST rows that are themselves translations, whereas an instruction-tuned LLM can write minority-class comments in the target languages directly, as evaluated in [25], [26].

*Calibration and PEFT variants.* We fit temperature scaling by negative log-likelihood [37] and temperature plus a per-class bias, p_{T,b}(y | x) ∝ exp(log p(y | x)/T + b_y) with b_FAVOUR = 0 and b chosen by grid search for Macro-F1, both 5-fold cross-fitted on dev (folds grouped by base id). The bias is a dev-estimated prior correction in the spirit of [29], never estimated on test inputs. LoRA+ [17] trains the B matrices at 16 times the base learning rate, otherwise as L1 seed 42. DoRA [18] ran at 80 tokens/s against 423 for LoRA in a 4B probe (about 4.3 h per epoch) and ran out of memory on the 8B, so it was not trained.

*Serving.* The deployed model (Qwen3-8B, raw argmax) is packaged as a web app: a static Vercel page sends an `id,text` CSV to a Modal back end that applies Eq. (1) on one T4 and returns `id,label`. Re-scoring the 555 dev rows on the 6 GB RTX 4050 (NF4, embeddings on CPU, a three-row label head) reproduced all 555 saved labels and Macro-F1 0.7591 (151.2 s, peak 3,743 MiB). On the Modal T4, with the dev rows sent through the app's upload path (parsing, text cleaning, language detection, scoring; batch 4, full output head), the check again reproduced all 555 labels and Macro-F1 0.7591 (97.3 s of scoring). Label probabilities differ by less than 0.01, except on four translated dev rows where the upload path's cleaning replaced an @-token with the user placeholder (at most 0.17); no label changed.

## V. Experimental Setup

*Metrics.* The 555-row dev set (FAVOUR 300, AGAINST 75, NONE 180; 25 AGAINST rows per language) serves early stopping, checkpoint selection, cross-fitted calibration and model selection, so all dev scores are optimistic; none of these used the 552-row holdout (FAVOUR 297, AGAINST 75, NONE 180). We report Macro-F1 (primary), weighted F1, balanced accuracy, accuracy, per-class recall, per-language Macro-F1, and pooled Hindi+Bengali Macro-F1 (370 rows), whose language mix matches the graded set.

*Seeds and uncertainty.* Encoders, TF-IDF, 3-shot prompting and L1 used seeds 42–44; later configurations used seed 42 only, a deadline decision. The L1 seed sd (0.0101) is the noise reference: two single runs differ with sd ≈ √2 × 0.0101 ≈ 0.014, so a change is accepted only if its gain exceeds 0.014 and 0.01 (for a Qwen3-4B round, dev Macro-F1 above 0.7357); class-recall drops above 0.05 and language drops above 0.03 are warnings. The translate-train encoders' own seed sds (0.0134 to 0.0273) are larger, so 0.014 understates their noise. Bootstraps resample base ids (an English item and its translations together; 185 on dev, 184 on the holdout; 10,000 resamples, 95% percentile intervals); they cover evaluation-set sampling only, not seed variance, selection on dev, or shift to native comments.

*Protocol and compute.* Each round states one hypothesis before running, changes one thing and logs its configuration and data fingerprints; an independent grader who sees metrics and predictions, not the author's reasoning, gives the verdict. A pre-registered rule keeps the 8B deployed unless a 4B-class run reaches ≥ 0.7451 on all rows and ≥ 0.7106 on Hindi+Bengali (the 8B's scores minus 0.014). Qwen3-4B run `d2ec16` trained for 3,066 s at 390 tokens/s (peak 3,510 MiB training, 5,064 MiB scoring), Gemma-3-4B `e5529a` for 2,062 s at 395 tokens/s (peak 3,558 MiB) and Qwen3-8B `53e061` for 5,148 s at 237 tokens/s (peak 7,143 MiB), with transformers 5.23.0, peft 0.22.0 and bitsandbytes 0.50.2. Runs are named by run-id suffix (Table I).

**Table I.** Dev results on the 555-row selection set (185 English held-out items plus their IndicTrans2 Hindi and Bengali translations; gold FAVOUR 300, AGAINST 75, NONE 180). Macro-F1 is mean ± sample sd over n seeds; all other columns are seed means. Train: en = English only (2,233 rows); tt = translate-train, English plus IndicTrans2 hi and bn copies (6,699 rows); syn = tt plus 600 LLM-written hi/bn comments (7,299 rows); tt→8,586 = tt oversampled to label parity per language. W-F1: weighted F1; BAcc: balanced accuracy (macro recall); Acc: accuracy; en/hi/bn: per-language Macro-F1; R_F/R_A/R_N: recall of FAVOUR/AGAINST/NONE; Dhor.: Macro-F1 on the reporting-only Dhoroni Bengali-news proxy (473 articles, never used for selection). Bold: column maximum (majority class excluded). Checkpoints were selected on this same dev set, so every value is optimistic.

| Configuration | Train | n | Macro-F1 | W-F1 | BAcc | Acc | en | hi | bn | R_F | R_A | R_N | Dhor. |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| *Baselines* | | | | | | | | | | | | | |
| Majority class | en | 1 | 0.163 | 0.159 | 0.333 | 0.324 | 0.163 | 0.163 | 0.163 | 0.000 | 0.000 | 1.000 | – |
| TF-IDF + linear SVM | tt | 3ᵃ | 0.521 ± 0.000 | 0.562 | 0.521 | 0.555 | 0.533 | 0.495 | 0.529 | 0.597 | 0.427 | 0.539 | – |
| *Fine-tuned multilingual encoders (base size)* | | | | | | | | | | | | | |
| mBERT | en | 3 | 0.487 ± 0.027 | 0.523 | 0.511 | 0.512 | 0.616 | 0.410 | 0.413 | 0.466 | 0.453 | 0.613 | – |
| mBERT | tt | 3 | 0.594 ± 0.027 | 0.631 | 0.609 | 0.627 | 0.623 | 0.590 | 0.571 | 0.682 | 0.596 | 0.548 | 0.263ᵇ |
| mBERT | syn | 1 | 0.608 | 0.642 | 0.612 | 0.638 | 0.659 | 0.585 | 0.581 | 0.687 | 0.560 | 0.589 | 0.289 |
| XLM-Rᶜ | en | 3 | 0.613 ± 0.007 | 0.639 | 0.618 | 0.632 | 0.682 | 0.619 | 0.527 | 0.658 | 0.587 | 0.609 | – |
| XLM-Rᶜ | tt | 3 | 0.635 ± 0.015 | 0.669 | 0.633 | 0.664 | 0.671 | 0.655 | 0.569 | 0.688 | 0.533 | 0.678 | 0.261ᵇ |
| XLM-Rᶜ | syn | 1 | 0.643 | 0.680 | 0.647 | 0.677 | 0.688 | 0.639 | 0.596 | 0.733 | 0.587 | 0.622 | 0.339 |
| MuRIL | en | 3 | 0.581 ± 0.028 | 0.612 | 0.600 | 0.602 | 0.623 | 0.563 | 0.552 | 0.569 | 0.556 | 0.676 | – |
| MuRIL | tt | 3 | 0.650 ± 0.013 | 0.684 | 0.662 | 0.680 | 0.663 | 0.650 | 0.638 | 0.734 | 0.649 | 0.604 | 0.320ᵇ |
| MuRIL | syn | 3 | 0.663 ± 0.037 | 0.696 | 0.675 | 0.691 | 0.659 | 0.668 | 0.662 | 0.711 | 0.636 | 0.680 | 0.303 |
| *Prompted LLMs (no fine-tuning)* | | | | | | | | | | | | | |
| Qwen3-4Bᵈ, zero-shot | – | 1 | 0.605 | 0.622 | 0.588 | 0.620 | 0.723 | 0.518 | 0.559 | 0.677 | 0.520 | 0.567 | 0.337 |
| Gemma-3-4B-it, zero-shot | – | 1 | 0.607 | 0.632 | 0.636 | 0.625 | 0.665 | 0.585 | 0.566 | 0.603 | 0.653 | 0.650 | 0.389 |
| Qwen3-4Bᵈ, 3-shot | tt pool | 3 | 0.585 ± 0.015 | 0.615 | 0.608 | 0.615 | 0.675 | 0.544 | 0.526 | 0.693 | 0.667 | 0.463 | 0.340 |
| *QLoRA (NF4 base, LoRA r = 16), one epoch* | | | | | | | | | | | | | |
| Qwen3-4Bᵈ (L1) | tt | 3 | 0.722 ± 0.010 | 0.738 | 0.727 | 0.733 | 0.809 | 0.682 | 0.672 | 0.730 | 0.702 | 0.750 | 0.321 |
| B1: class-weighted CE | tt | 1 | 0.718 | 0.733 | 0.749 | 0.724 | 0.819 | 0.692 | 0.649 | 0.680 | 0.800 | 0.767 | 0.328 |
| B2: oversampled | tt→8,586 | 1 | 0.708 | 0.725 | 0.713 | 0.717 | 0.786 | 0.676 | 0.661 | 0.680 | 0.653 | 0.806 | 0.327 |
| L3: + synthetic | syn | 1 | 0.711 | 0.733 | 0.719 | 0.726 | 0.830 | 0.668 | 0.634 | 0.693 | 0.653 | 0.811 | 0.383 |
| LoRA+ optimiser | tt | 1 | 0.668 | 0.683 | 0.677 | 0.676 | 0.813 | 0.627 | 0.565 | 0.640 | 0.640 | 0.750 | 0.265 |
| Gemma-3-4B-it | tt | 1 | 0.743 | 0.766 | 0.752 | 0.760 | 0.808 | 0.731 | 0.691 | 0.750 | 0.707 | 0.800 | 0.345 |
| Qwen3-8B (deployed) | tt | 1 | **0.759** | **0.777** | **0.762** | **0.771** | 0.826 | 0.768 | 0.680 | 0.743 | 0.693 | 0.850 | 0.312 |

ᵃ TF-IDF is deterministic: the three seeds give identical scores (sd 0.000). ᵇ Dhoroni scored for 1 of 3 seeds (the kept checkpoint). ᶜ Input embeddings frozen to fit the 6 GB GPU. ᵈ Qwen3-4B-Instruct-2507. Run ids (suffix of the run id in `ml_pipeline/runs.jsonl`; seeds 42/43/44 where n = 3, else seed 42; full ids in `ml_pipeline/results.md`): majority `3de76f8d`; TF-IDF `c5f81f14`, `1b5f716a`, `8372c18f`; mBERT en `b3292b`, `2d7066`, `b79fc2`; tt `21a64b`, `2fbd03`, `b59812`; syn `f54ae9`; XLM-R en `5fe94f`, `8fbcfe`, `46d967`; tt `3ba9ff`, `eab090`, `329ba3`; syn `68a93e`; MuRIL en `80c998`, `825b54`, `fd8b8c`; tt `5c99fe`, `33af8e`, `e8a4e1`; syn `4103b7`, `6768b1`, `a9f61f`; Qwen3-4B zero-shot `a0c0dc`; Gemma zero-shot `9070e8`; 3-shot `02bc94`, `75b58f`, `f3257c`; L1 `d2ec16`, `b58d93`, `3a3d38`; B1 `d1bbd7`; B2 `7c4d23`; L3 `cfc0b2`; LoRA+ `69cf0d`; Gemma QLoRA `e5529a`; Qwen3-8B `53e061`.

![Fig. 2](figures/fig_main_results.png)

*Fig. 2. Dev Macro-F1 (555 rows). Black tick: all rows (seed mean; whisker = sample sd when n ≥ 2); markers: per-language seed means; right: all-row value and number of seeds. Grey band: L1 mean ± sd (0.722 ± 0.010); dashed line: acceptance threshold for one-change rounds (L1 mean + 0.014). MuRIL is the best encoder family. Run ids as in Table I.*

## VI. Results

*Overview.* QLoRA fine-tuning gives the best rows of Table I and Fig. 2: Qwen3-8B 0.7591, Gemma-3-4B 0.7432 and Qwen3-4B 0.7217 ± 0.0101 (seeds 0.7244, 0.7301, 0.7104). The best encoder, MuRIL with translate-train, reaches 0.6504 ± 0.0134 (XLM-R 0.6348, mBERT 0.5944), TF-IDF 0.5205 and the majority class 0.1633. Weighted F1 gives the same order (Table I), and Table II lists paired comparisons.

**Table II.** Paired bootstrap over 185 base ids (10,000 resamples): Δ = A − B in dev Macro-F1 on all 555 rows and on the 370 Hindi+Bengali rows, with 95% intervals (3 decimals). † Against the mean of the three L1 seeds on each resample (grading files; the Gemma row uses the grader's own implementation, within 0.002 of the project code); other rows are pairs in `comparisons.md`.

| A − B | All rows Δ | 95% CI | Hindi+Bengali Δ | 95% CI |
|---|---|---|---|---|
| 8B − L1 mean† | +0.037 | [−0.001, +0.078] | +0.048 | [−0.001, +0.098] |
| 8B − L1 s42 | +0.035 | [−0.006, +0.077] | +0.058 | [+0.003, +0.114] |
| 8B − MuRIL s43 | +0.095 | [+0.037, +0.159] | +0.069 | [+0.003, +0.138] |
| L1 s42 − Qwen3-4B zero-shot | +0.119 | [+0.057, +0.180] | +0.128 | [+0.050, +0.208] |
| B1 − L1 s42 | −0.007 | [−0.042, +0.029] | +0.003 | [−0.042, +0.050] |
| B2 − L1 s42 | −0.016 | [−0.043, +0.012] | +0.002 | [−0.027, +0.033] |
| L3 − L1 s42 | −0.014 | [−0.043, +0.017] | −0.016 | [−0.053, +0.020] |
| Gemma − L1 mean† | +0.022 | [−0.018, +0.061] | +0.034 | [−0.018, +0.086] |
| Gemma − 8B | −0.016 | [−0.062, +0.027] | −0.013 | [−0.072, +0.042] |
| LoRA+ − L1 s42 | −0.056 | [−0.107, −0.005] | −0.072 | [−0.139, −0.003] |
| Gemma ZS − Qwen3-4B ZS | +0.002 | [−0.058, +0.060] | +0.037 | [−0.042, +0.114] |
| MuRIL+syn s42 − MuRIL s43 | +0.017 | [−0.026, +0.060] | +0.022 | [−0.026, +0.071] |
| 8B temp.+bias − 8B raw | +0.021 | [+0.002, +0.041] | +0.019 | [−0.002, +0.042] |

*Fine-tuning versus prompting.* Zero-shot Qwen3-4B reaches 0.6051 with a large language gap (English 0.7231, Hindi 0.5179, Bengali 0.5588), and 3-shot prompting is lower (0.5848 ± 0.0151). QLoRA on the same model and prompt adds +0.1193 for seed 42, with intervals excluding zero on Hindi (+0.1550 [+0.0751, +0.2383]) and Bengali (+0.1020 [+0.0038, +0.2019]); every seed's overall interval excludes zero, in line with [13]. Zero-shot Gemma-3-4B ties zero-shot Qwen3-4B (0.6071; +0.0020 [−0.0578, +0.0603]), trading English (−0.0581) for Hindi (+0.0670).

*LLM versus encoders.* On seed means Qwen3-4B beats MuRIL by +0.0712, but mostly in English (+0.1453; Hindi +0.0317, Bengali +0.0343). On pooled Hindi+Bengali, the slice the grader scores, the Qwen3-4B seeds reach 0.6668 to 0.6828 against 0.6561 for MuRIL's best seed. The 8B's lead over MuRIL excludes zero overall and on Hindi (+0.1135 [+0.0436, +0.1893]) but not on Bengali (+0.0221 [−0.0646, +0.1088]).

*Held-out evaluation.* The holdout was scored twice in total, once per model family, each model fixed before its touch, and nothing was tuned, selected or calibrated on it: MuRIL translate-train seed 43, the encoder picked by a pre-registered dev rule, on 2026-11-19, and the deployed 8B on 2026-12-02, locally with the re-scoring settings of Section IV (no prompt cut; Table III). The 8B reaches Macro-F1 0.7741 (95% CI 0.7154 to 0.8247; weighted F1 0.7733; Hindi+Bengali 0.7566) against 0.7116 for MuRIL and 0.1639 for the majority class. It leads MuRIL in every language, but every paired interval includes zero (all rows +0.0625 [−0.0066, +0.1341], with Δ ≤ 0 in 3.8% of resamples; Hindi+Bengali +0.0532 [−0.0188, +0.1282]), so 184 base ids do not separate the two models at the 95% level. Both models score higher here than on dev, so this half of the pool appears easier, but MuRIL rises more (+0.048 from 0.6639, same seed) than the 8B (+0.015 from 0.7591, the best of its four dev checkpoint evaluations): the 8B's lead shrinks from +0.095 on dev (Table II) to +0.0625, and 184 base ids cannot separate extra dev-selection optimism for the 8B from sampling noise. The holdout's Hindi and Bengali rows are IndicTrans2 translations of English news and tweets, not native comments. The error pattern repeats: P/R/F1 is 0.897/0.707/0.791 for FAVOUR, 0.808/0.787/0.797 for AGAINST and 0.637/0.867/0.734 for NONE; FAVOUR→NONE is 80 of the 8B's 127 errors, and Bengali is again the weakest language (0.7374).

**Table III.** Held-out evaluation on 552 rows never used for selection (the 184 English holdout items plus their IndicTrans2 Hindi and Bengali copies; per language FAVOUR 99, AGAINST 25, NONE 60), touched twice in total, once per model, each model fixed beforehand. Macro-F1 per slice; W-F1 rows: weighted F1. 8B: deployed Qwen3-8B (`53e061`, raw argmax); MuRIL: translate-train seed 43 (`33af8e`); Maj.: always NONE. CI: 95% percentile bootstrap over 184 base ids (10,000 resamples); Δ = 8B − MuRIL on the same resamples; P≤0: share of resamples with Δ ≤ 0.

| Slice | 8B | 95% CI | MuRIL | Maj. | Δ | 95% CI | P≤0 |
|---|---|---|---|---|---|---|---|
| All rows | 0.774 | [0.715, 0.825] | 0.712 | 0.164 | +0.063 | [−0.007, +0.134] | 0.038 |
| en | 0.809 | [0.745, 0.866] | 0.728 | 0.164 | +0.081 | [−0.001, +0.168] | 0.027 |
| hi | 0.775 | [0.706, 0.835] | 0.731 | 0.164 | +0.045 | [−0.048, +0.139] | 0.169 |
| bn | 0.737 | [0.664, 0.804] | 0.678 | 0.164 | +0.059 | [−0.014, +0.136] | 0.057 |
| hi+bn | 0.757 | [0.695, 0.811] | 0.703 | 0.164 | +0.053 | [−0.019, +0.128] | 0.073 |
| W-F1 all | 0.773 | – | 0.736 | 0.160 | | | |
| W-F1 hi+bn | 0.758 | – | 0.729 | 0.160 | | | |

*Model size and family.* The 8B beats each Qwen3-4B seed by +0.0290 to +0.0487 and the seed mean by +0.0374, but that interval touches zero; the gain is in Hindi (+0.0854 over the 4B mean), and Bengali is a tie (+0.0077). This is not a clean size test: checkpoint type (instruction-only 4B, hybrid-thinking 8B), platform and precision differ, and the 8B's dev score moved between evaluations (0.681, 0.721, 0.658, 0.759; the last was kept). Gemma-3-4B passes the pre-registered rule against L1 (0.7432 > 0.7357; gain +0.0216, mostly Hindi +0.049), but its interval includes zero, it has one seed, and the swap also changes the chat template and scoring batch size, so it is a base-model comparison, not an attributable recipe gain. It misses the switch rule by 0.0019 on all rows (0.7432 < 0.7451) while passing on Hindi+Bengali (0.7114 ≥ 0.7106), so the 8B (0.7591; Hindi+Bengali 0.7246) stays deployed. Gemma's tokenizer needs 1.40 (Hindi) and 1.80 (Bengali) tokens per word on our dev rows against 4.83 and 7.27 for Qwen3; whether this explains its Hindi gain is untested.

![Fig. 3](figures/fig_imbalance.png)

*Fig. 3. Per-class dev recall of the train-only rounds (Qwen3-4B QLoRA, one change each vs L1, seed 42) next to L1 (seed 42 and three-seed mean; grey band and whisker = sample sd) and the deployed Qwen3-8B. Train shares: FAVOUR 40.7%, AGAINST 16.6%, NONE 42.7%. Runs: L1 `d2ec16`, `b58d93`, `3a3d38`; B1 `d1bbd7`; B2 `7c4d23`; L3 `cfc0b2`; 8B `53e061`.*

*Class imbalance.* The independent grader rejected all three train-only rounds (Fig. 3). B1 (class-weighted loss) scores 0.7176 (weighted F1 0.7328), −0.0040 against the L1 mean. AGAINST recall rose from 0.680 (L1 seed 42; mean 0.702) to 0.800, a paired gain of +0.120 [+0.044, +0.206], and Bengali AGAINST recall from 0.560 to 0.760. But B1 predicts AGAINST 93 times for 75 gold rows, NONE→AGAINST errors rise from 15–19 (L1 seeds) to 27 (14 Bengali), and AGAINST precision falls to 0.645, so AGAINST F1 stays at the L1 mean (0.714). B2 (oversampling) scores 0.7084 (−0.0132); its target slice moved the wrong way (AGAINST recall 0.653, below every L1 seed; Bengali 0.560), and its English score fell by 0.0494 [−0.1019, −0.0029] against seed 42, although its longer epoch gave it six checkpoints to choose from instead of four. L3 (synthetic comments) scores 0.7107 (−0.0109), with Hindi −0.0137 and Bengali −0.0378 against the L1 means; because dev Hindi and Bengali are translated news and tweets, dev can show only a regression here, not a gain in native comment style. No round touches the main error: FAVOUR→NONE is 90 (B1) and 94 (B2) against 74 to 88 for the L1 seeds, as expected, since FAVOUR and NONE are about equally frequent in training.

*LoRA+.* The grader also rejected the one-change LoRA+ round (`69cf0d`, one seed): 0.6680, below every L1 seed and −0.0537 against their mean, with −0.0564 [−0.1070, −0.0046] against seed 42. English stays at the L1 mean (0.8129); the loss is in Hindi (0.6268) and Bengali (0.5645), and FAVOUR→NONE errors rise to 103. Its dev Macro-F1 was 0.1633, the all-NONE score, at step 105 (L1 seed 42: 0.6411) and was still rising when the learning rate reached zero (0.4131, 0.5786, 0.6680). This tests one setting (learning rate 2×10⁻⁴, ratio 16, one epoch), not LoRA+ in general.

*Translate-train and synthetic data (encoders).* Translations raise every encoder (MuRIL 0.5809 to 0.6504, XLM-R 0.6132 to 0.6348, mBERT 0.4871 to 0.5944); an English-only QLoRA run was not completed. The encoder round E1 with the 600 synthetic comments was rejected for all three families (MuRIL +0.0122 on three-seed means, below its seed sd; XLM-R +0.0083 and mBERT +0.0137 on single seeds, below 0.014), and AGAINST recall did not rise consistently.

*Calibration.* Temperature scaling never changes a decision; it mainly fixes prompting (Qwen3-4B zero-shot: temperature 14.5, expected calibration error 0.3749 to 0.0367), while the fine-tuned 8B is already close (0.0396 to 0.0370). Temperature plus bias raises the 8B's cross-fitted Macro-F1 from 0.7591 to 0.7798 (Hindi+Bengali 0.7246 to 0.7438), but we did not adopt it: across all 20 such records the change has mean +0.0001 (sd 0.0150; 11 up, 9 down), including +0.0026, −0.0126 and −0.0057 on the three Qwen3-4B seeds, and the 8B's bias (AGAINST −0.60, NONE −0.40) moves the predicted FAVOUR share on Hindi+Bengali from 0.432 to 0.486, toward this dev set's FAVOUR-heavy gold mix (0.541) rather than an unknown test prior. The largest of the 20 (B1, +0.0225) was not pre-registered, and its bias undoes B1's class weighting (AGAINST recall back to 0.680). The deployed model uses raw argmax.

*Dhoroni.* All configurations score 0.261 to 0.389 on Dhoroni, and the scores do not follow dev (MuRIL 0.3201, 8B 0.3124, Gemma zero-shot 0.3889; Section VII).

*Test predictions.* The deployed 8B predicted the 1,000 test comments once, locally with the re-scoring settings of Section IV (one Bengali prompt cut at 1,280 tokens). Without gold labels this gives no score, only label counts: Hindi FAVOUR 205, AGAINST 154, NONE 141; Bengali 183, 157, 160. AGAINST is 31.1% of predictions against 16.6% of training rows and 13.5% of dev gold; whether this reflects a prior shift from English news and tweets to YouTube comments or over-prediction of AGAINST is unknown until blind grading: **[PENDING: teacher grading on the hidden gold]**.

## VII. Error Analysis

![Fig. 4](figures/fig_confusion_8b.png)

*Fig. 4. Row-normalised dev confusion matrices of the deployed Qwen3-8B (`53e061`, raw argmax), all rows and per language; cell = share of the gold class (recall on the diagonal), count in brackets.*

*The main error.* Of the 8B's 127 dev errors, 74 (58%) are FAVOUR predicted as NONE (Fig. 4), also the largest error cell of every Qwen3-4B seed (74 to 88), zero-shot Qwen3-4B (90) and MuRIL (55). The 8B predicts NONE 246 times against 180 gold (FAVOUR precision 0.918, recall 0.743). Fifty of the 74 are SemEval rows, 16 of them in 42 dev rows: 14 SemEval tweets with conference hashtags (e.g., CFCC15) and their Hindi and Bengali translations, all gold FAVOUR and often stating no stance (8B accuracy 0.595 on these 42 rows, 0.786 on the other 513). Others follow GWSD's convention that a reported climate-impact fact supports the claim: "The globally averaged sea surface temperature for 2013 is among the 10 warmest on record" is gold FAVOUR and predicted NONE in all three languages. Many are near misses (median p(FAVOUR) 0.238), and part of this error is disagreement with source conventions that the hidden gold may or may not share.

*Bengali, AGAINST and translation.* The 8B's Bengali Macro-F1 is 0.680 and its Bengali AGAINST recall 0.52 (English 0.84), with 0.44 of Bengali AGAINST rows predicted NONE; with 25 AGAINST rows per language, one row moves recall by 0.04. The 8B is right in English but wrong in Bengali for 33 base items (Hindi 20), and the reverse for 13 (Hindi 12). Of 16 translated AGAINST rows whose English source has a dismissive marker (e.g., alarm, hoax, scare), IndicTrans2 neutralised it in 13: "alarmists" became "those who give warnings" (Hindi *chetavani dene vale*), "climate scare" became "climate fear", and the hashtag "climatechangehoax" was dropped. The 8B is right on 5 of these 13 rows but on 11 of their English sources. Round-trip chrF barely predicts errors, so the damage comes from specific stance words, not poor translation overall. As the training translations were made the same way, the model rarely saw native dismissive vocabulary, a risk for native AGAINST comments that loss reweighting (B1) cannot address because it adds no vocabulary.

*Instability and confidence.* Across the three Qwen3-4B seeds, 130 of 555 rows (23%) change prediction, 89 between FAVOUR and NONE, with mean maximum probability 0.594 against 0.793 for stable rows. The 8B's accuracy rises from 0.368 below confidence 0.5 (19 rows) to 0.909 at 0.9 or above (209 rows), whereas zero-shot Qwen3-4B puts 531 of 555 rows at 0.9 or above with accuracy 0.629.

*Qualitative sample.* One analyst categorised 30 stratified 8B errors without relabelling: hedged or neutral reporting 9, translation artefact 7 (English copy correct in all 7), implicit stance 6, possible gold-label noise 4, topic drift 2, sarcasm 1, other 1. For example, two GWSD sentences that both deny a detectable warming effect on hurricanes are labelled NONE (`gwsd:4_3_t1`) and AGAINST (`gwsd:4_9_t1`).

*Why Dhoroni does not rank models.* All six models of the error analysis (the 8B, three Qwen3-4B seeds, zero-shot Qwen3-4B and MuRIL) have AGAINST recall 0 on Dhoroni. By the analyst's reading, none of its 30 "Negative" headlines expresses denial (9 report climate impacts, 9 are weather reports, 6 concern pollution or governance, 6 politics or opinion); FAVOUR-versus-NONE AUC is 0.50 to 0.57; and truncation is not the cause (46 untruncated articles: 0.318 against 0.304).

## VIII. Limitations

(1) The setting is zero-shot cross-lingual transfer from English labels with no native labelled dev set: dev Hindi and Bengali are IndicTrans2 translations of English news and tweets, so code-mixing, slang, comment length and native dismissive vocabulary are untested, and training translations share the losses of Section VII. (2) Early stopping, checkpoint choice, calibration and model selection used the same 555 rows, so dev scores are optimistic. The 552-row holdout (8B 0.7741) avoids that bias, but it is small (184 base ids), was touched twice (once per model family) and shares dev's sources and machine translation, so it does not forecast scores on native comments either; the test gold remains unseen, and the blind score is **[PENDING: teacher grading]**. (3) Every configuration after L1 ran one seed; the Qwen3-4B seed sd (0.0101) is the only LLM noise reference. (4) The 8B-versus-4B and Gemma-versus-Qwen comparisons confound model with checkpoint type, chat template, platform or precision. (5) Dhoroni is a weak proxy whose labels do not match our claim. (6) The synthetic comments are LLM-written and LLM-labelled without human validation. (7) Slices are small (25 AGAINST rows per language), and source conventions may differ from the hidden gold. (8) No English-only QLoRA run was completed, and LoRA+ was tried at one setting and seed. (9) QLoRA, LoRA, IndicTrans2 and the datasets predate 2024; our 2024+ elements are the Qwen3 and Gemma 3 backbones, LoRA+, and selection, scoring and calibration choices backed by 2024+ work. (10) The model card `Aakash25-11-04/Climate_Stance_Indic` is related work only; we did not compare against it.

## IX. Ethics and Data Statement

*Data.* GWSD and SemEval-2016 are public research releases whose files state no licence; Dhoroni is MIT-licensed; tweet user handles appear as a placeholder. The 1,000 test comments were never labelled by hand or by an LLM and never tuned on. Besides profiling their script and length, we machine-translated them into English once with IndicTrans2 on our own GPU, the encoder-stage MuRIL checkpoint predicted them once on 2026-11-19, and the deployed 8B predicted them once on 2026-12-01 for submission. No reported score uses them; Section VI gives only the 8B's predicted label counts. Cloud notebooks received only the training data, its translations and public data. The hosted app reads only the id and text columns of the instructor's file; the gold labels stay with the instructor and never reach us or the app. The synthetic comments are flagged, train-only, attribute no invented quote to a real person and contain no slurs or URLs.

*Use, compute and AI assistance.* The classifier is meant for aggregate analysis of public discourse, not for judging individuals; its errors are systematic (FAVOUR under-recalled as NONE, lower Bengali AGAINST recall), so aggregate shares should be reported with per-class error rates. Each 4B-class QLoRA run trained for 34 to 61 minutes on the laptop GPU, and the 8B for about 1.4 hours on a free cloud GPU. An AI assistant (Claude) generated the synthetic comments and helped write the code and this manuscript; every number is traceable to a logged run. **[PENDING: authors to confirm the disclosure wording against the course policy]**.

## X. Conclusion

With only English stance labels, QLoRA fine-tuning of small open LLMs on English plus IndicTrans2 translations gave the best Hindi and Bengali dev scores we measured (Qwen3-8B 0.7591; Gemma-3-4B 0.7432; Qwen3-4B 0.7217 ± 0.0101; MuRIL 0.6504 ± 0.0134; zero-shot 0.6051 to 0.6071) on a 6 GB laptop GPU and a free cloud T4. On the 552-row holdout, which no choice used, the 8B scored 0.7741 against 0.7116 for MuRIL, a lead whose paired interval includes zero. The evidence has quantified limits: differences among the three QLoRA models are within dev sampling noise, train-only rebalancing moved AGAINST recall but not Macro-F1, the one LoRA+ setting we tried lowered it, a dev-fitted bias did not replicate across runs, Bengali gains over MuRIL are not significant, and the translated dev and holdout sets hide comment length and the dismissive vocabulary that translation removes. The blind score is **[PENDING: teacher grading]**; the most useful next step is a small native-language labelled set with at least two annotators and reported agreement.

## References

[1] "AISoMe: Artificial Intelligence on Social Media, Evaluation Track at FIRE 2026," track website, 2026, accessed 2026-11-29. <https://aisome2026.my.canva.site/>
[2] Yiwei Luo, Dallas Card, Dan Jurafsky, "Detecting Stance in Media On Global Warming," Findings of the Association for Computational Linguistics: EMNLP 2020, pp. 3296-3315, 2020. <https://aclanthology.org/2020.findings-emnlp.296/>
[3] Saif Mohammad, Svetlana Kiritchenko, Parinaz Sobhani, Xiaodan Zhu, Colin Cherry, "SemEval-2016 Task 6: Detecting Stance in Tweets," Proceedings of the 10th International Workshop on Semantic Evaluation (SemEval-2016), pp. 31-41, 2016. <https://aclanthology.org/S16-1003/>
[4] Surendrabikram Thapa, Kritesh Rauniyar, Farhan Jafri, et al., "Stance and Hate Event Detection in Tweets Related to Climate Activism - Shared Task at CASE 2024," Proceedings of the 7th Workshop on Challenges and Applications of Automated Extraction of Socio-political Events from Text (CASE 2024), pp. 234-247, 2024. <https://aclanthology.org/2024.case-1.33/>
[5] Christina Christodoulou, "NLPDame at ClimateActivism 2024: Mistral Sequence Classification with PEFT for Hate Speech, Targets and Stance Event Detection," Proceedings of the 7th Workshop on Challenges and Applications of Automated Extraction of Socio-political Events from Text (CASE 2024), pp. 96-104, 2024. <https://aclanthology.org/2024.case-1.13/>
[6] Jiawen Wang, Longfei Zuo, Siyao Peng, Barbara Plank, "MultiClimate: Multimodal Stance Detection on Climate Change Videos," Proceedings of the Third Workshop on NLP for Positive Impact, pp. 315-326, 2024. <https://aclanthology.org/2024.nlp4pi-1.27/>
[7] Azmine Toushik Wasi, Wahid Faisal, Taj Ahmad, Abdur Rahman, Mst Rafia Islam, "Dhoroni: Exploring Bengali Climate Change and Environmental Views with a Multi-Perspective News Dataset and Natural Language Processing," arXiv:2410.17225, 2024. <https://arxiv.org/abs/2410.17225>
[8] Lata Pangtey, Anukriti Bhatnagar, Shubhi Bansal, Shahid Shafi Dar, Nagendra Kumar, "Large Language Models Meet Stance Detection: A Survey of Tasks, Methods, Applications, Challenges and Future Directions," arXiv:2505.08464, 2025. <https://arxiv.org/abs/2505.08464>
[9] Ruike Zhang, Yuan Tian, Penghui Wei, Daniel Dajun Zeng, Wenji Mao, "An LLM-Enabled Knowledge Elicitation and Retrieval Framework for Zero-Shot Cross-Lingual Stance Identification," Findings of the Association for Computational Linguistics: EMNLP 2024, pp. 12253-12266, 2024. <https://aclanthology.org/2024.findings-emnlp.714/>
[10] Yue Li, Jake Vasilakes, Zhixue Zhao, Carolina Scarton, "SCRum-9: Multilingual Stance Classification over Rumours on Social Media," Proceedings of the International AAAI Conference on Web and Social Media, vol. 20, no. 1, pp. 1471-1487, 2026. <https://doi.org/10.1609/icwsm.v20i1.42707>
[11] Arup Baruah, "ABARUAH at SemEval-2026 Task 9: Multilingual Polarization Detection across Seven Indic Languages using Qwen3," Proceedings of the 20th International Workshop on Semantic Evaluation (2026), pp. 3002-3009, 2026. <https://aclanthology.org/2026.semeval-1.377/>
[12] Aakash25-11-04, "Indic Climate Stance (Hindi / Bengali)," Hugging Face model card, revision 75c3cac (last modified 2026-11-30), 2026, accessed 2026-12-01. <https://huggingface.co/Aakash25-11-04/Climate_Stance_Indic>
[13] Aleksandra Edwards, Jose Camacho-Collados, "Language Models for Text Classification: Is In-Context Learning Enough?," Proceedings of LREC-COLING 2024, pp. 10058-10072, 2024. <https://aclanthology.org/2024.lrec-main.879/>
[14] Dan Saattrup Nielsen, Kenneth Enevoldsen, Peter Schneider-Kamp, "Encoder vs Decoder: Comparative Analysis of Encoder and Decoder Language Models on Multilingual NLU Tasks," Proceedings of NoDaLiDa/Baltic-HLT 2025, pp. 561-572, 2025. <https://aclanthology.org/2025.nodalida-1.60/>
[15] Edward J. Hu, Yelong Shen, Phillip Wallis, et al., "LoRA: Low-Rank Adaptation of Large Language Models," International Conference on Learning Representations, 2022. <https://openreview.net/forum?id=nZeVKeeFYf9>
[16] Tim Dettmers, Artidoro Pagnoni, Ari Holtzman, Luke Zettlemoyer, "QLoRA: Efficient Finetuning of Quantized LLMs," Advances in Neural Information Processing Systems, vol. 36, pp. 10088-10115, 2023. <https://proceedings.neurips.cc/paper_files/paper/2023/file/1feb87871436031bdc0f2beaa62a049b-Paper-Conference.pdf>
[17] Soufiane Hayou, Nikhil Ghosh, Bin Yu, "LoRA+: Efficient Low Rank Adaptation of Large Models," International Conference on Machine Learning (ICML), PMLR 235, pp. 17783-17806, 2024. <https://proceedings.mlr.press/v235/hayou24a.html>
[18] Shih-Yang Liu, Chien-Yi Wang, Hongxu Yin, et al., "DoRA: Weight-Decomposed Low-Rank Adaptation," International Conference on Machine Learning (ICML), 2024. <https://arxiv.org/abs/2402.09353>
[19] Suan Lee, JaeSeong Kim, "Auditing PEFT Claims: A Stability Probe Unifying Three LoRA-Variant Fragility Patterns," Proceedings of IJCNLP-AACL 2026 (Volume 2: Short Papers), pp. 474-494, 2026. <https://aclanthology.org/2026.aacl-short.32/>
[20] Thamali Wijewardhana, Napoleon H. Reyes, Surangika Ranathunga, "Which LoRA? An Empirical Study on the Effectiveness of LoRA Techniques During Multilingual Instruction Tuning," arXiv:2606.10428, 2026. <https://arxiv.org/abs/2606.10428>
[21] Jay Gala, Pranjal A Chitale, A K Raghavan, et al., "IndicTrans2: Towards High-Quality and Accessible Machine Translation Models for all 22 Scheduled Indian Languages," Transactions on Machine Learning Research, 2023. <https://openreview.net/forum?id=vfT4YuzAYA>
[22] Uri Shaham, Jonathan Herzig, Roee Aharoni, Idan Szpektor, Reut Tsarfaty, Matan Eyal, "Multilingual Instruction Tuning With Just a Pinch of Multilinguality," Findings of the Association for Computational Linguistics: ACL 2024, pp. 2304-2317, 2024. <https://aclanthology.org/2024.findings-acl.136/>
[23] Nadezhda Chirkova, Vassilina Nikoulina, "Zero-shot cross-lingual transfer in instruction tuning of large language models," Proceedings of the 17th International Natural Language Generation Conference, pp. 695-708, 2024. <https://aclanthology.org/2024.inlg-main.53/>
[24] Chaoqun Liu, Wenxuan Zhang, Yiran Zhao, Anh Tuan Luu, Lidong Bing, "Is Translation All You Need? A Study on Solving Multilingual Tasks with Large Language Models," Proceedings of NAACL 2025 (Long Papers), pp. 9594-9614, 2025. <https://aclanthology.org/2025.naacl-long.485/>
[25] Stefan Sylvius Wagner, Maike Behrendt, Marc Ziegele, Stefan Harmeling, "The Power of LLM-Generated Synthetic Data for Stance Detection in Online Political Discussions," International Conference on Learning Representations (ICLR), 2025. <https://iclr.cc/virtual/2025/poster/27816>
[26] Tatiana Anikina, Jan Cegin, Jakub Simko, Simon Ostermann, "A Rigorous Evaluation of LLM Data Generation Strategies for Low-Resource Languages," Proceedings of EMNLP 2025, pp. 8282-8303, 2025. <https://aclanthology.org/2025.emnlp-main.418/>
[27] Xinpeng Wang, Bolei Ma, Chengzhi Hu, et al., "'My Answer is C': First-Token Probabilities Do Not Match Text Answers in Instruction-Tuned Language Models," Findings of the Association for Computational Linguistics: ACL 2024, pp. 7407-7416, 2024. <https://aclanthology.org/2024.findings-acl.441/>
[28] Yuval Reif, Roy Schwartz, "Beyond Performance: Quantifying and Mitigating Label Bias in LLMs," Proceedings of NAACL 2024 (Long Papers), pp. 6784-6798, 2024. <https://aclanthology.org/2024.naacl-long.378/>
[29] Han Zhou, Xingchen Wan, Lev Proleev, et al., "Batch Calibration: Rethinking Calibration for In-Context Learning and Prompt Engineering," International Conference on Learning Representations (ICLR), 2024 (arXiv v1 posted September 2023). <https://arxiv.org/abs/2309.17249>
[30] Maohao Shen, Subhro Das, Kristjan Greenewald, Prasanna Sattigeri, Gregory W. Wornell, Soumya Ghosh, "Thermometer: Towards Universal Calibration for Large Language Models," International Conference on Machine Learning (ICML), PMLR 235, pp. 44687-44711, 2024. <https://proceedings.mlr.press/v235/shen24c.html>
[31] An Yang, et al., "Qwen3 Technical Report," arXiv:2505.09388, 2025. <https://arxiv.org/abs/2505.09388>
[32] Gemma Team, Aishwarya Kamath, Johan Ferret, et al., "Gemma 3 Technical Report," arXiv:2503.19786, 2025. <https://arxiv.org/abs/2503.19786>
[33] Simran Khanuja, Diksha Bansal, Sarvesh Mehtani, et al., "MuRIL: Multilingual Representations for Indian Languages," arXiv:2103.10730, 2021. <https://arxiv.org/abs/2103.10730>
[34] Alexis Conneau, Kartikay Khandelwal, Naman Goyal, et al., "Unsupervised Cross-lingual Representation Learning at Scale," Proceedings of the 58th Annual Meeting of the Association for Computational Linguistics, pp. 8440-8451, 2020. <https://aclanthology.org/2020.acl-main.747/>
[35] Jacob Devlin, Ming-Wei Chang, Kenton Lee, Kristina Toutanova, "BERT: Pre-training of Deep Bidirectional Transformers for Language Understanding," Proceedings of the 2019 Conference of the North American Chapter of the Association for Computational Linguistics: Human Language Technologies, Volume 1 (Long and Short Papers), pp. 4171-4186, 2019. <https://aclanthology.org/N19-1423/>
[36] N. V. Chawla, K. W. Bowyer, L. O. Hall, W. P. Kegelmeyer, "SMOTE: Synthetic Minority Over-sampling Technique," Journal of Artificial Intelligence Research, vol. 16, pp. 321-357, 2002. <https://doi.org/10.1613/jair.953>
[37] Chuan Guo, Geoff Pleiss, Yu Sun, Kilian Q. Weinberger, "On Calibration of Modern Neural Networks," Proceedings of the 34th International Conference on Machine Learning, PMLR 70, pp. 1321-1330, 2017. <https://proceedings.mlr.press/v70/guo17a.html>
