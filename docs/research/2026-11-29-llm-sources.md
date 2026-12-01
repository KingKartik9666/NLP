# LLM-method sources, task rules and platform facts (2026-11-29)

**Scope.** This file records the sources for the planned method change: a QLoRA fine-tune of a small Qwen3 LLM as the main model, with fine-tuned MuRIL / XLM-R / mBERT as baselines. It also covers the task rules, free GPU quotas and serving options for the graded app.

**How it was checked.** Every entry was opened on its primary page on 2026-11-29:
- arXiv: the abs page or the export.arxiv.org API (title, authors, dates, comments, abstract).
- ACL Anthology: the paper page plus its official `.bib`.
- Other official pages: the NeurIPS proceedings, the TMLR paper list, HF model cards and the HF API, Crossref, and vendor docs and pricing pages.

Two parallel agents gathered sections 4, 6, 7 and 8. Their load-bearing claims were re-checked on the primary pages before being written here. Numbers come from abstracts or official pages only. Nothing here is a result of ours.

**Legend.** **[verified]** means opened on the primary page today. **[secondhand]** means a non-official source. **[inference]** means our reading, not stated by the source.

**Instructor rule ("2024+ and backed by a paper").** The rule is met by:
- Qwen3 Technical Report (2025);
- all papers in section 4 (2024-2026);
- MultiClimate (2024) and Dhoroni (2024).

The following are pre-2024 and are needed only as method, model or data citations:
- QLoRA (2023), LoRA (2021/2022);
- MuRIL (2021), XLM-R (2020), IndicTrans2 (TMLR, Dec 2023);
- GWSD (2020) and SemEval-2016.

**Qwen3.5 has no paper** (see 1.3).

---

## 1. Qwen3 and Qwen3.5

### 1.1 Qwen3 Technical Report [verified]
- **Title:** "Qwen3 Technical Report".
- **Authors:** An Yang, Anfeng Li, Baosong Yang and 57 others (60 in total). The model cards cite it as `author={Qwen Team}`.
- **Version:** arXiv **2505.09388**, cs.CL, v1 submitted 14 May 2025; only v1 exists.
- **URL:** https://arxiv.org/abs/2505.09388
- **Venue:** arXiv preprint. No venue is listed.
- **Abstract:** "Qwen3 expands multilingual support from 29 to 119 languages and dialects". Pre-trained on "36 trillion tokens" (section 3.1).
- **Hindi / Bengali:**
  - The official Qwen3 blog lists the 119 languages by family. The Indo-European row names "Hindi, Punjabi, Bengali, Oriya" among others (https://qwenlm.github.io/blog/qwen3/, 29 Apr 2025).
  - In the paper's appendix table "Language families and language codes supported by Qwen3 in Belebele Benchmark", `hin_Deva` and `ben_Beng` appear. This is Table 36 in the arXiv HTML rendering of v1.
- **Relevance:** the 2025 paper that backs the main model family. It claims Hindi and Bengali coverage.

### 1.2 Qwen3 model cards [verified, HF card + HF API]

| Repo | Params | Context | Languages claimed on the card | Hindi/Bengali named on card? | License | HF createdAt |
|---|---|---|---|---|---|---|
| [Qwen/Qwen3-4B-Instruct-2507](https://huggingface.co/Qwen/Qwen3-4B-Instruct-2507) | 4.0B (3.6B non-embedding) | 262,144 native | "Substantial gains in long-tail knowledge coverage across multiple languages" | no | apache-2.0 | 2025-08-05 |
| [Qwen/Qwen3-8B](https://huggingface.co/Qwen/Qwen3-8B) | 8.2B (6.95B non-embedding) | 32,768 native (131,072 with YaRN) | "Support of 100+ languages and dialects" | no | apache-2.0 | 2025-04-27 |
| [Qwen/Qwen3-1.7B](https://huggingface.co/Qwen/Qwen3-1.7B) | 1.7B (1.4B non-embedding) | 32,768 | "Support of 100+ languages and dialects" | no | apache-2.0 | 2025-04-27 |

- **Qwen3-4B-Instruct-2507** is non-thinking only: "This model supports only non-thinking mode and does not generate `<think></think>` blocks".
- **Gating:** none of the three repos is gated.
- **Arxiv tags:** all three carry `arxiv:2505.09388`.
- **Pipeline tag:** all three are `text-generation`, i.e. text-only.
- **Hindi/Bengali support** is therefore claimed by the tech report and the blog, not on the cards. In the write-up, cite the report and say that the cards claim "100+ languages".

### 1.3 Qwen3.5 [verified]
- **Release:**
  - Alibaba Cloud blog "Qwen3.5: Towards Native Multimodal Agents", dated **17 Feb 2026**: https://www.alibabacloud.com/blog/qwen3-5-towards-native-multimodal-agents_602894
  - It announces Qwen3.5-397B-A17B as "a native vision-language model".
  - It expands support "from 119 to 201" languages and dialects.
  - It says results "will be detailed in our upcoming technical report".
  - The small dense checkpoints followed on HF. `Qwen/Qwen3.5-4B` was created on 2026-02-27, and `Qwen/Qwen3.5-4B-Base` exists.
- **Paper:** **not found.** An arXiv API title search on 2026-11-29 returned only:
  - "Qwen3.5-Omni Technical Report", arXiv 2604.15804, Qwen Team, Apr 2026. This is a different, omni-modal model with "hundreds of billions of parameters".
  - Third-party papers that *use* Qwen3.5.

  The Qwen3.5-4B card cites the blog (`https://qwen.ai/blog?id=qwen3.5`, "February 2026") and has no arXiv tag. **Qwen3.5 does not satisfy "backed by a research paper".**
- **Is Qwen3.5-4B text-only?** **No, it is multimodal.** https://huggingface.co/Qwen/Qwen3.5-4B
  - The card says "Causal Language Model with Vision Encoder".
  - The pipeline tag is `image-text-to-text`, with image and video examples.
  - Safetensors hold 4,659,865,088 params, although the card says "4B".
  - Thinking mode is on by default.
  - Text-only serving is possible with vLLM `--language-model-only`.
  - License apache-2.0; context 262,144, extensible to 1,010,000.
- **4-bit QLoRA:** the official Unsloth guide advises against it. https://unsloth.ai/docs/models/qwen3.5/fine-tune
  - "It is not recommended to do QLoRA (4-bit) training on the Qwen3.5 models, no matter MoE or dense", "due to higher than normal quantization differences".
  - "Best to use bf16 setups (e.g. LoRA or full fine-tuning)."
  - bf16 LoRA VRAM: "0.8B: 3GB • 2B: 5GB • 4B: 10GB • 9B: 22GB".
  - The Qwen3.5-4B card itself says nothing about bitsandbytes or QLoRA.
  - [inference] A 4B bf16 LoRA needs 10 GB, which does not fit the 6 GB RTX 4050. It would fit a 16 GB T4 (Kaggle).

---

## 2. Method papers (pre-2024, needed for the method section) [verified]

| Paper | Authors | Year / venue | ID | URL | Relevance |
|---|---|---|---|---|---|
| QLoRA: Efficient Finetuning of Quantized LLMs | Tim Dettmers, Artidoro Pagnoni, Ari Holtzman, Luke Zettlemoyer | NeurIPS 2023 (Main Conference Track), vol. 36, pp. 10088-10115 | arXiv 2305.14314 | https://proceedings.neurips.cc/paper_files/paper/2023/hash/1feb87871436031bdc0f2beaa62a049b-Abstract.html | The core training method: 4-bit NF4 base model plus LoRA adapters. Official NeurIPS BibTeX is below. |
| LoRA: Low-Rank Adaptation of Large Language Models | Edward J. Hu, Yelong Shen, Phillip Wallis, Zeyuan Allen-Zhu, Yuanzhi Li, Shean Wang, Lu Wang, Weizhu Chen | ICLR 2022 (poster); arXiv v1 Jun 2021 | arXiv 2106.09685; OpenReview nZeVKeeFYf9 | https://iclr.cc/virtual/2022/poster/6319 | The adapter method that QLoRA builds on. OpenReview itself blocked automated fetches; the venue and forum ID were read from the ICLR virtual page. |

---

## 3. Models, translation and data papers [verified]

| Paper | Authors | Year / venue | ID | URL | Relevance |
|---|---|---|---|---|---|
| IndicTrans2: Towards High-Quality and Accessible Machine Translation Models for all 22 Scheduled Indian Languages | Jay Gala, Pranjal A. Chitale, A K Raghavan, Varun Gumma, Sumanth Doddapaneni, Aswanth Kumar M, Janki Atul Nawale, Anupama Sujatha, Ratish Puduppully, Vivek Raghavan, Pratyush Kumar, Mitesh M. Khapra, Raj Dabre, Anoop Kunchukuttan | TMLR, December 2023 (TMLR list); arXiv comment "Accepted at TMLR" | arXiv 2305.16307; OpenReview vfT4YuzAYA | https://jmlr.org/tmlr/papers/ (entry), https://arxiv.org/abs/2305.16307 | Translation model for translate-train and translate-test. Official TMLR BibTeX is below. |
| MuRIL: Multilingual Representations for Indian Languages | Simran Khanuja, Diksha Bansal, Sarvesh Mehtani, Savya Khosla, Atreyee Dey, Balaji Gopalan, Dilip Kumar Margam, Pooja Aggarwal, Rajiv Teja Nagipogu, Shachi Dave, Shruti Gupta, Subhash Chandra Bose Gali, Vish Subramanian, Partha Talukdar | 2021, arXiv preprint (no venue listed) | arXiv 2103.10730 | https://arxiv.org/abs/2103.10730 | Encoder baseline. The HF card `google/muril-base-cased` is apache-2.0 and tagged with this arXiv ID. |
| Unsupervised Cross-lingual Representation Learning at Scale (XLM-R) | Alexis Conneau, Kartikay Khandelwal, Naman Goyal, Vishrav Chaudhary, Guillaume Wenzek, Francisco Guzmán, Edouard Grave, Myle Ott, Luke Zettlemoyer, Veselin Stoyanov | ACL 2020, pp. 8440-8451 | Anthology 2020.acl-main.747; arXiv 1911.02116 | https://aclanthology.org/2020.acl-main.747/ | Encoder baseline. |
| Detecting Stance in Media On Global Warming (GWSD) | Yiwei Luo, Dallas Card, Dan Jurafsky | Findings of EMNLP 2020, pp. 3296-3315 | Anthology **2020.findings-emnlp.296** | https://aclanthology.org/2020.findings-emnlp.296/ | English training data for the same claim. The AISoMe site links to this exact URL. Note that the GWSD ID is `.296`; `2020.findings-emnlp.148` is TweetEval (next row). |
| SemEval-2016 Task 6: Detecting Stance in Tweets | Saif Mohammad, Svetlana Kiritchenko, Parinaz Sobhani, Xiaodan Zhu, Colin Cherry | SemEval-2016, pp. 31-41 | Anthology S16-1003 | https://aclanthology.org/S16-1003/ | English training data; climate target IDs 614-1008. |
| TweetEval: Unified Benchmark and Comparative Evaluation for Tweet Classification | Francesco Barbieri, Jose Camacho-Collados, Luis Espinosa Anke, Leonardo Neves | Findings of EMNLP 2020, pp. 1644-1650 | Anthology 2020.findings-emnlp.148 | https://aclanthology.org/2020.findings-emnlp.148/ | Cite only if the `tweeteval_stance_climate` copy is used. It is a re-split of the SemEval tweets. |
| Dhoroni: Exploring Bengali Climate Change and Environmental Views with a Multi-Perspective News Dataset and Natural Language Processing | Azmine Toushik Wasi, Wahid Faisal, Taj Ahmad, Abdur Rahman, Mst Rafia Islam | 2024, arXiv preprint (comment "In Review"; v2 2 Nov 2024; no venue found) | **arXiv 2410.17225** (confirmed) | https://arxiv.org/abs/2410.17225 | The only Bengali climate-stance resource. Its units are news articles, not comments. |
| MultiClimate: Multimodal Stance Detection on Climate Change Videos | Jiawen Wang, Longfei Zuo, Siyao Peng, Barbara Plank | NLP4PI workshop at EMNLP 2024, pp. 315-326 | Anthology 2024.nlp4pi-1.27; arXiv 2409.18346 | https://aclanthology.org/2024.nlp4pi-1.27/ | Climate stance on YouTube **videos**: 100 videos, 4,209 frame-transcript pairs, English. **Not YouTube comments.** Per its abstract, its 100M-size fusion models beat text-only Llama3 and Gemma2. |
| Humanitarian classification of crisis-related microblogs in Bengali: A comparison of multilingual pre-trained language models | Kaustav Das, Debtanu Datta, Moumita Basu, Saptarshi Ghosh | Int. J. Disaster Risk Reduction 127, 105673 (Sep 2025) | DOI 10.1016/j.ijdrr.2025.105673 | https://www.sciencedirect.com/science/article/abs/pii/S2212420925004972 | Probably the "[Das2025]" that the AISoMe site recommends (see 5). Metadata comes from Crossref; ScienceDirect returned 403 to our fetch. |

---

## 4. 2024-2026 papers: LLM stance detection and LLM fine-tuning vs encoders [verified]

**Core set.** All are opened on arXiv or the Anthology. Findings are from the abstracts.

| # | Paper | Authors | Year / venue | ID / URL | Relevance and key finding (from the abstract) |
|---|---|---|---|---|---|
| A1 | Large Language Models Meet Stance Detection: A Survey of Tasks, Methods, Applications, Challenges and Future Directions | Lata Pangtey, Anukriti Bhatnagar, Shubhi Bansal, Shahid Shafi Dar, Nagendra Kumar | 2025 (v2 Jan 2026), arXiv preprint | arXiv 2505.08464, https://arxiv.org/abs/2505.08464 | The LLM-stance survey. Its taxonomy covers learning method, modality and target relation. It names "low-resource adaptation" and "cultural biases" as open challenges. |
| A2 | An LLM-Enabled Knowledge Elicitation and Retrieval Framework for Zero-Shot Cross-Lingual Stance Identification (KEAR) | Ruike Zhang, Yuan Tian, Penghui Wei, Daniel Dajun Zeng, Wenji Mao | Findings of EMNLP 2024, pp. 12253-12266 | Anthology 2024.findings-emnlp.714, https://aclanthology.org/2024.findings-emnlp.714/ | The same setting as ours: zero-shot cross-lingual stance with no target-language labels. LLM-elicited stance knowledge, retrieved for target-language inputs, beats baselines and even cross-lingual methods trained with target-language labels. |
| A3 | SCRum-9: Multilingual Stance Classification over Rumours on Social Media | Yue Li, Jake Vasilakes, Zhixue Zhao, Carolina Scarton | ICWSM 2026, Proc. ICWSM 20(1), pp. 1471-1487 | arXiv 2505.18916; DOI 10.1609/icwsm.v20i1.42707 (Crossref); https://arxiv.org/abs/2505.18916 | Covers 9 languages including Hindi and benchmarks 5 LLMs (ICL) against 2 multilingual MLMs (fine-tuned). Synthetic multilingual data from LLMs lets small fine-tuned MLMs beat zero-shot ICL in LLMs. The topic is rumour stance, not climate. |
| A4 | NLPDame at ClimateActivism 2024: Mistral Sequence Classification with PEFT for Hate Speech, Targets and Stance Event Detection | Christina Christodoulou | CASE 2024 workshop, pp. 96-104 | Anthology 2024.case-1.13, https://aclanthology.org/2024.case-1.13/ | Climate-activism stance with Mistral-7B, fine-tuned for sequence classification with LoRA and with prompt tuning. Both beat the organisers' baselines, and prompt tuning was best. English tweets only. |
| A5 | ABARUAH at SemEval-2026 Task 9: Multilingual Polarization Detection across Seven Indic Languages using Qwen3 | Arup Baruah | SemEval-2026, pp. 3002-3009 | Anthology 2026.semeval-1.377, https://aclanthology.org/2026.semeval-1.377/ | **The closest method match:** a **QLoRA fine-tune of Qwen3-8B** on Bengali, Hindi and 5 other Indic languages. Polarization macro-F1 is 0.82 (bn) and 0.78 (hi). One model trained on all seven languages beat the per-language models. The task is polarization, not stance, and it was trained on in-language labels, not zero-shot, so its numbers are not comparable to ours. |
| B1 | Fine-Tuning Causal LLMs for Text Classification: Embedding-Based vs. Instruction-Based Approaches | Amirhossein Yousefiramandi, Ciaran Cooney | 2025 (v3 May 2026), arXiv preprint | arXiv 2512.12677, https://arxiv.org/abs/2512.12677 | 4-bit quantization plus LoRA on models up to 8B, on a single GPU. A classification head on the final-token embedding "matches or exceeds fine-tuned BERT baselines on single-label classification while training 10-30x fewer parameters". Instruction-tuning (generating the label) is competitive only for multi-label with at least 100M trainable params. Directly relevant to head vs generation for Qwen3. English patent data. |
| B2 | Parameter-Efficient Adaptation of Large Language Models to a Low-Resource Agglutinative Language: A Corpus, Datasets, and a Reproducible Benchmark for the Bashkir Language | Mullosharaf K. Arabov, Svetlana S. Khaybullina | Oct 2026, arXiv preprint (not peer-reviewed) | arXiv 2610.31397, https://arxiv.org/abs/2610.31397 | "QLoRA on 3.8-8B models outperforms encoder-only fine-tuning on binary classification": macro-F1 0.748 against 0.653 (XLM-R) and 0.650 (mBERT). Low-resource, but Bashkir, not Indic. |
| B3 | Zero-shot cross-lingual transfer in instruction tuning of large language models | Nadezhda Chirkova, Vassilina Nikoulina | INLG 2024, pp. 695-708 | Anthology 2024.inlg-main.53; arXiv 2402.14778; https://aclanthology.org/2024.inlg-main.53/ | Tune on English only, test in other languages: our training regime. Transfer "does happen successfully in IT even if all stages of model training are English-centric, but only if multiliguality is taken into account in hyperparameter tuning and with large enough IT data." The paper studies generation, not classification. |

**Optional extras** (verified on arXiv; lower priority):
- **Bucher & Martini.** "Fine-Tuned 'Small' LLMs (Still) Significantly Outperform Zero-Shot Generative AI Models in Text Classification", arXiv 2406.08660, 2024 preprint. Fine-tuned BERT-style models beat zero-shot GPT-3.5, GPT-4 and Claude Opus "in all cases". Justifies fine-tuning over prompting.
- **Zhao et al.** "LoRA Land: 310 Fine-tuned LLMs that Rival GPT-4, A Technical Report", arXiv 2405.00732, 2024, industry report. 4-bit LoRA fine-tuned models beat their base models by 34 points and GPT-4 by 10 points on average across 31 tasks.
- **Pangtey, Kabde, Dar, Kumar.** "Two Stage Context Learning with Large Language Models for Multimodal Stance Detection on Climate Change", arXiv 2509.08024, 2025 preprint. LLM-based, evaluated on MultiClimate. Climate stance, but English and multimodal.
- **Shovo et al.** "Ideological Stance Detection in a Low-Resource Language: Polarization in Bangladeshi Public vs Private University Discourse on Social Media", arXiv 2610.04401. Accepted at IEEE SPICSCON 2026 per the arXiv comment. 4,060 Bengali comments. Zero-shot Llama 4 Maverick Thinking reaches macro-F1 0.931, above BanglaBERT+XGBoost (91.70%). The only Bengali LLM-stance paper found; the topic is not climate.
- **Zhou et al.** "Rationale-Guided Knowledge Distillation for Cross-Lingual Stance Detection", arXiv 2607.18693, 2026 preprint. Chain-of-thought rationales from an LLM are distilled into a compact student.
- **Bharathi A & Zubiaga.** "Zero-shot Cross-lingual Stance Detection via Adversarial Language Adaptation", arXiv 2404.14339, 2024 preprint. A BERT-based (not LLM) zero-shot cross-lingual stance model with translation augmentation.

**Explicit negative result.** No 2024-2026 paper was found on LLM-based stance detection toward climate change in Hindi or Bengali. No peer-reviewed head-to-head of a QLoRA decoder LLM against MuRIL or XLM-R on Hindi/Bengali classification was found either. The nearest are A5 (Qwen3-8B QLoRA, Indic, polarization), A3 (Hindi, rumour stance) and Shovo et al. (Bengali, ideological stance). This gap is a defensible contribution, worded carefully: "we found no prior work", not "there is no prior work".

---

## 5. FIRE 2026 AISoMe track [verified]

**Source.** https://aisome2026.my.canva.site/, read on 2026-11-29 from the raw page HTML, since the page renders text in JavaScript. Also the FIRE site, https://fire.irsi.org.in/fire/2026/home.

- **Event:**
  - "at the 18th meeting of Forum for Information Retrieval Evaluation 2026 (FIRE 2026), December 17-20, 2026", Indian Statistical Institute, Kolkata.
  - The FIRE site lists "Artificial Intelligence on Social Media (AISoMe)" under its Evaluation and Benchmarking Track.
- **Claim:** "climate change and global warming is a serious concern". The label definitions word it as "Climate change or global warming is a serious concern."
- **Labels (exact):** "Favour, Against and None".
  - Favour: "comment agrees with the claim".
  - Against: "comment disagrees with the claim".
  - None: "comment is neutral towards the claim".
- **Data:**
  - "the training data will be in English, while the test set will be in Hindi and Bengali".
  - Training links on the site: GWSD (https://aclanthology.org/2020.findings-emnlp.296/, https://github.com/yiweiluo/GWStance/blob/master/GWSD.tsv) and the SemEval-2016 Task 6 training file.
  - Test: "around 1000 YouTube comments, in Hindi and Bengali".
- **External data / LLMs:**
  - Participants "are encouraged to explore techniques such as translating the training data to Hindi and Bengali, augmenting the training set by synthetically generating data".
  - "Participating teams are also allowed to use other publicly available datasets for training their models."
  - **No rule on LLM use is stated**, neither allowed nor forbidden.
  - The site says "Participants can refer to [Das2025]". The only paper link in the page source is the ScienceDirect article in section 3 (Das, Datta, Basu, Ghosh 2025). [inference] That this is [Das2025] is our match by author and link; the page does not tie the two explicitly.
- **Runs:** "Each participating team can submit up to 3 runs". Each run lists "the ID of the post (in the test set) and the predicted class".
  - **No file format, column header or label spelling for the submission file is given.**
  - The `ID, Predicted Label` header used in this project comes from the course brief, not from the site.
- **Metric:** "Standard metrics such as the macro-F1 score on the classes will be used".
- **Winners:** "decided based on the performance of the best run, the quality of the Working Notes, and the novelty of their approach". The top 2 teams get certificates.
- **Working notes:** "published in CEUR as part of the FIRE conference". The FIRE site says publications are "To be announced soon". At least one team member must register for FIRE 2026 to present.
- **Timeline:** the page lists five dates and five events, in this order:

  | Date | Event |
  |---|---|
  | 1 July | Test data released |
  | 30 July | Run submission deadline for participating teams |
  | 31 August | Track results declared by organizers |
  | 20 September | Working notes due from participating teams |
  | 31 October | Camera ready copies of working notes and overview paper due |

  [inference] Pairing the dates with the events by order follows the page layout. **Every listed deadline is before 2026-11-29, so official run submission has closed.** Treat AISoMe as the data source and task definition, not as a live submission.
- **Organisers:** Dr. Moumita Basu (Bhawanipur Global Campus), Dr. Saptarshi Ghosh (IIT Kharagpur), Dr. Kripabandhu Ghosh (IISER Kolkata), Saugata Sarkar (Hyland Software). Contact: aisome.fire2026@gmail.com.

---

## 6. Free GPU: Kaggle and Colab [verified]

**Kaggle.** Sources: https://www.kaggle.com/docs/notebooks and https://www.kaggle.com/docs/efficient-gpu-usage. The pages render in JavaScript, so they were read through the r.jina.ai text proxy, with the content taken from Kaggle's own pages.

- **GPU:**
  - "You can add a single NVIDIA Tesla P100 to your Notebook for free."
  - Session specs: P100 = "1 Nvidia Tesla P100 GPU", 29 GB RAM; "T4 x2" = "2 Nvidia Tesla T4 GPUs", 29 GB RAM. CPU sessions have 30 GB RAM.
  - "You can add a TPU v3-8 to your Notebook for free."
- **Queueing:** "Free GPU availability is limited: in busy times, you might be placed in a queue."
- **Session length:** "12 hours execution time for CPU and GPU notebook sessions and 9 hours for TPU notebook sessions".
- **Weekly quota:** "The quota resets weekly and is 30 hours or sometimes higher depending on demand and resources". No reset day is given.
- **Idle timeout:** the two pages disagree.
  - efficient-gpu-usage: "Interactive sessions remain active until they reach the 60 minute idle timeout limit".
  - notebooks: 20 minutes of idle time while editing.
- **Not found:** a weekly TPU-hour figure and a phone-verification rule.
- [inference] The T4 has 16 GB, so it fits a QLoRA run of Qwen3-4B or 8B at max_len 128, and a bf16 LoRA of a 4B model. **Measure before claiming.**

**Colab** (https://research.google.com/colaboratory/faq.html):
- "Colab does not publish these limits, in part because they can vary over time."
- "In the version of Colab that is free of charge, access to expensive resources like GPUs is heavily restricted."
- "Colab resources are not guaranteed and not unlimited, and usage limits sometimes fluctuate."
- "notebooks can run for at most 12 hours, depending on availability and your usage patterns."
- "Runtimes will time out if you are idle." No number of minutes is given.
- "The types of GPUs and TPUs that are available in Colab vary over time."

---

## 7. Render: can the free tier serve a 4-bit 4B model on CPU? [verified]

**Short answer: no.** Free has **512 MB RAM and 0.1 CPU**. The official Qwen GGUF files are:
- Qwen3-4B Q4_K_M: **2.50 GB**
- Qwen3-4B Q8_0: **4.28 GB**
- Qwen3-1.7B Q8_0: **1.83 GB**

Sizes were read from the HF API file tree of `Qwen/Qwen3-4B-GGUF` and `Qwen/Qwen3-1.7B-GGUF`. Even the 1.7B model does not fit in 512 MB. Full plan table in 8(a).

---

## 8. Servability of the graded model (instructor runs our hosted app on a hidden ~1,000-comment CSV)

### 8(a) Render (https://render.com/pricing, https://render.com/docs/compute-plans, https://render.com/docs/free; checked 2026-11-29) [verified]

"Render introduced new compute plan IDs in August 2026". The legacy names still map onto them.

| Plan ID | Legacy name | CPU | RAM | $/month |
|---|---|---|---|---|
| `free` | (Free) | 0.1 | 512 MB | 0 |
| `0.5c-512mb` | Starter | 0.5 | 512 MB | 7 |
| `1c-2g` | Standard | 1 | 2 GB | 25 |
| `2c-4g` | Pro | 2 | 4 GB | 85 |
| `2c-8g` | (none) | 2 | 8 GB | 135 |
| `4c-8g` | Pro Plus | 4 | 8 GB | 175 |
| `4c-16g` | Pro Max | 4 | 16 GB | 225 |
| `8c-32g` | Pro Ultra | 8 | 32 GB | 450 |

- **Range and GPUs:** plans go up to `12c-96g` at $1,500. **No GPU instances are listed.**
- **Free spin-down:** a free web service sleeps after it "goes 15 minutes without receiving any inbound traffic". Waking "takes about one minute".
- **Free hours:** "750 Free instance hours" per workspace per month.
- **Free service types:** only static sites, web services, Postgres and Key Value. "Other service types don't support Free instances."
- **Request timeout:** "Render web services allow HTTP responses to take up to 100 minutes". Source: https://render.com/docs/render-vs-vercel-comparison, a Render page, but a comparison page rather than a limits page.
- **Background workers:** they exist ("services that run continuously", https://render.com/docs/background-workers). Their plans start at `0.5c-512mb`, so there is **no free worker**.
- [inference] A Q4 4B GGUF needs `2c-4g` ($85/month, tight) or `2c-8g` ($135/month), on CPU only.

### 8(b) Hugging Face Spaces (https://huggingface.co/docs/hub/spaces-overview, https://huggingface.co/docs/hub/spaces-gpus, https://huggingface.co/docs/hub/spaces-zerogpu; checked 2026-11-29) [verified]

**CPU Basic:**
- 2 vCPU, 16 GB RAM, 50 GB non-persistent disk, no hourly cost.
- **Policy change:** "Static Spaces are free for everyone. Gradio and Docker Spaces run on compute and require a paid plan to create: PRO for personal accounts, Team or Enterprise for organizations. Free personal accounts in good standing can still host up to 2 Gradio Spaces running on ZeroGPU."
- [inference] A free account **cannot** create a CPU-Basic Gradio or Docker app. It needs PRO, or it must use ZeroGPU. The PRO price was not re-read today; the fork reported $9/month from https://huggingface.co/pricing.
- **Sleep:** a cpu-basic Space "will go to sleep if inactive for more than a set time (currently, 48 hours). Anyone visiting your Space will restart it automatically." A custom sleep time needs paid hardware.

**Paid GPU Spaces:** T4 small $0.40/h, 1x L4 $0.80/h, A10G small $1.00/h. Billed per minute while Starting or Running.

**ZeroGPU:**
- **Who can host:** free personal accounts "in good standing (verified email, account older than 30 days) can host up to 2 ZeroGPU Spaces for free". PRO accounts can host up to 10.
- **SDK:** "exclusively compatible with the **Gradio SDK**".
- **GPU:** half an NVIDIA RTX Pro 6000 Blackwell (48 GB) by default.
- **Time per call:** 60 s by default; `@spaces.GPU(duration=...)` raises it.
- **Versions:** PyTorch 2.8.0 or later; Python 3.12.12 or 3.10.13.
- **Daily quota of the *visitor*:**

  | Visitor | Daily GPU quota | Queue priority |
  |---|---|---|
  | Unauthenticated | 2 minutes | Low |
  | Free account | 5 minutes | Medium |
  | PRO | 40 minutes | Highest |
  | Enterprise | 60 minutes | Highest |

  The quota "resets exactly 24 hours after your first GPU usage".
- [inference] Scoring 1,000 comments must fit in the instructor's 2-minute (anonymous) or 5-minute (logged-in) daily quota. That is plausible for one batched classification pass with a 4B model, but it must be timed. `torch.compile` is unsupported.

### 8(c) Modal (https://modal.com/pricing; checked 2026-11-29) [verified]

- **Starter plan:** "$0 + compute / month" with "$30 / month free credits".
- **GPU prices per second** (hourly figures are our arithmetic):
  - T4: $0.000164 (about $0.59/h)
  - L4: $0.000222 (about $0.80/h)
  - A10: $0.000306 (about $1.10/h). The page says "A10", not A10G.
  - A100 40 GB: $0.000583
  - A100 80 GB: $0.000694
  - H100 SXM5: $0.001097
- **CPU and memory:** CPU $0.0000131 per core per second; memory $0.00000222 per GiB per second.
- **Academic credits:** "Graduate students, labs, and researchers can get up to $10k free compute credits on Modal."

### 8(d) Other serverless GPU endpoints [verified]

**HF Inference Endpoints** (https://huggingface.co/docs/inference-endpoints/en/support/pricing, .../autoscaling):
- Access needs "an active subscription and credits added". Billing is per minute.
- **Cheapest GPUs:** AWS T4 $0.5/h, GCP L4 $0.7/h, AWS L4 $0.8/h, AWS A10G $1/h.
- **Cheapest CPU:** AWS intel-spr x2 (2 vCPU, 4 GB) at $0.067/h.
- **Scale-to-zero:** an endpoint idle "for over 15 minutes" scales to zero. During a cold start the server answers "`502 Bad Gateway`", and "there is currently no queueing system", so the client must retry.
- No free GPU tier was found.

**Google Cloud Run** (https://cloud.google.com/run/pricing):
- L4 GPU $0.0001867 per second without zonal redundancy, or $0.0002909 per second with it. CPU and memory are extra.
- The free tier covers CPU, memory and requests only. **No free GPU** was found.
- Which billing mode applies was not checked.

### 8(e) CPU throughput of 1.7B-4B GGUF on about 2 vCPUs [secondhand]

**No credible benchmark was found for 1.7B-4B models at Q4 or Q8 on 2 vCPUs.** The nearest data points:
- **Arm Learning Path, Raspberry Pi 5, 2 threads, ~0.5B Qwen2.5 model at Q4_0:** prompt 173.68 tokens/s, generation 33.84 tokens/s. https://learn.arm.com/learning-paths/cross-platform/llm-decode-roofline/threads-and-size/
  - The page's label ("qwen2 1B", 630M) and its command (qwen2.5-0.5b) disagree.
  - The model is far smaller than ours, so this number is not transferable.
- **Community HF card, Qwen3-4B on a 16-core AVX-512 CPU, 16 threads:** Q4_K_M prompt 2064.8 tokens/s and generation 6.50 tokens/s; Q8_0 prompt 1355.9 tokens/s and generation 5.04 tokens/s. https://huggingface.co/b4ph/qwen3-4b-lowram-bench
  - The numbers are internally odd, and the card points to a different repo name. **Do not cite.**

[inference] Classification needs about 1 output token per comment if a label head or single-token label is used, so prefill dominates the cost. 1,000 comments × ~100 tokens = ~100k prefill tokens. **Measure it on the target host:** `llama-bench -m <gguf> -p 128 -n 1 -t 2 -r 5`.

Two cautions:
- A QLoRA adapter must first be merged into fp16 weights and then converted and quantised to GGUF. This conversion is a separate, unverified step.
- The fine-tuned MuRIL-base encoder (237.6M params, measured, see `2026-11-17-encoder-probe.md`) is far cheaper to serve on CPU and is a safe fallback for the graded app.

---

## BibTeX (verified entries only)

- Anthology, NeurIPS and TMLR entries are the official `.bib` files fetched on 2026-11-29.
- arXiv entries are built from the arXiv API fields, with `year` set to the year of v1.
- The SCRum-9 entry is built from Crossref.

```bibtex
% ---------- Section 1 ----------
@misc{qwen3technicalreport,
  title         = {Qwen3 Technical Report},
  author        = {{Qwen Team}},
  year          = {2025},
  eprint        = {2505.09388},
  archivePrefix = {arXiv},
  primaryClass  = {cs.CL},
  url           = {https://arxiv.org/abs/2505.09388}
}

% ---------- Section 2 ----------
@inproceedings{NEURIPS2023_1feb8787,
  author    = {Dettmers, Tim and Pagnoni, Artidoro and Holtzman, Ari and Zettlemoyer, Luke},
  booktitle = {Advances in Neural Information Processing Systems},
  doi       = {10.52202/075280-0441},
  editor    = {A. Oh and T. Naumann and A. Globerson and K. Saenko and M. Hardt and S. Levine},
  pages     = {10088--10115},
  publisher = {Curran Associates, Inc.},
  title     = {QLoRA: Efficient Finetuning of Quantized LLMs},
  url       = {https://proceedings.neurips.cc/paper_files/paper/2023/file/1feb87871436031bdc0f2beaa62a049b-Paper-Conference.pdf},
  volume    = {36},
  year      = {2023}
}

@inproceedings{hu2022lora,
  title     = {{LoRA}: Low-Rank Adaptation of Large Language Models},
  author    = {Hu, Edward J. and Shen, Yelong and Wallis, Phillip and Allen-Zhu, Zeyuan and Li, Yuanzhi and Wang, Shean and Wang, Lu and Chen, Weizhu},
  booktitle = {International Conference on Learning Representations},
  year      = {2022},
  url       = {https://openreview.net/forum?id=nZeVKeeFYf9},
  note      = {arXiv:2106.09685}
}

% ---------- Section 3 ----------
@article{gala2023indictrans,
  title   = {IndicTrans2: Towards High-Quality and Accessible Machine Translation Models for all 22 Scheduled Indian Languages},
  author  = {Jay Gala and Pranjal A Chitale and A K Raghavan and Varun Gumma and Sumanth Doddapaneni and Aswanth Kumar M and Janki Atul Nawale and Anupama Sujatha and Ratish Puduppully and Vivek Raghavan and Pratyush Kumar and Mitesh M Khapra and Raj Dabre and Anoop Kunchukuttan},
  journal = {Transactions on Machine Learning Research},
  issn    = {2835-8856},
  year    = {2023},
  url     = {https://openreview.net/forum?id=vfT4YuzAYA}
}

@misc{khanuja2021muril,
  title         = {MuRIL: Multilingual Representations for Indian Languages},
  author        = {Simran Khanuja and Diksha Bansal and Sarvesh Mehtani and Savya Khosla and Atreyee Dey and Balaji Gopalan and Dilip Kumar Margam and Pooja Aggarwal and Rajiv Teja Nagipogu and Shachi Dave and Shruti Gupta and Subhash Chandra Bose Gali and Vish Subramanian and Partha Talukdar},
  year          = {2021},
  eprint        = {2103.10730},
  archivePrefix = {arXiv},
  primaryClass  = {cs.CL},
  url           = {https://arxiv.org/abs/2103.10730}
}

@inproceedings{conneau-etal-2020-unsupervised,
  title     = "Unsupervised Cross-lingual Representation Learning at Scale",
  author    = "Conneau, Alexis and Khandelwal, Kartikay and Goyal, Naman and Chaudhary, Vishrav and Wenzek, Guillaume and Guzm{\'a}n, Francisco and Grave, Edouard and Ott, Myle and Zettlemoyer, Luke and Stoyanov, Veselin",
  editor    = "Jurafsky, Dan and Chai, Joyce and Schluter, Natalie and Tetreault, Joel",
  booktitle = "Proceedings of the 58th Annual Meeting of the {A}ssociation for {C}omputational {L}inguistics",
  month     = jul,
  year      = "2020",
  address   = "Online",
  publisher = "Association for Computational Linguistics",
  url       = "https://aclanthology.org/2020.acl-main.747/",
  doi       = "10.18653/v1/2020.acl-main.747",
  pages     = "8440--8451"
}

@inproceedings{luo-etal-2020-detecting,
  title     = "Detecting Stance in Media On Global Warming",
  author    = "Luo, Yiwei and Card, Dallas and Jurafsky, Dan",
  editor    = "Cohn, Trevor and He, Yulan and Liu, Yang",
  booktitle = "Findings of the {A}ssociation for {C}omputational {L}inguistics: {EMNLP} 2020",
  month     = nov,
  year      = "2020",
  address   = "Online",
  publisher = "Association for Computational Linguistics",
  url       = "https://aclanthology.org/2020.findings-emnlp.296/",
  doi       = "10.18653/v1/2020.findings-emnlp.296",
  pages     = "3296--3315"
}

@inproceedings{mohammad-etal-2016-semeval,
  title     = "{S}em{E}val-2016 Task 6: Detecting Stance in Tweets",
  author    = "Mohammad, Saif and Kiritchenko, Svetlana and Sobhani, Parinaz and Zhu, Xiaodan and Cherry, Colin",
  editor    = "Bethard, Steven and Carpuat, Marine and Cer, Daniel and Jurgens, David and Nakov, Preslav and Zesch, Torsten",
  booktitle = "Proceedings of the 10th {I}nternational {W}orkshop on {S}emantic {E}valuation ({S}em{E}val-2016)",
  month     = jun,
  year      = "2016",
  address   = "San Diego, California",
  publisher = "Association for Computational Linguistics",
  url       = "https://aclanthology.org/S16-1003/",
  doi       = "10.18653/v1/S16-1003",
  pages     = "31--41"
}

@inproceedings{barbieri-etal-2020-tweeteval,
  title     = "{T}weet{E}val: Unified Benchmark and Comparative Evaluation for Tweet Classification",
  author    = "Barbieri, Francesco and Camacho-Collados, Jose and Espinosa Anke, Luis and Neves, Leonardo",
  editor    = "Cohn, Trevor and He, Yulan and Liu, Yang",
  booktitle = "Findings of the {A}ssociation for {C}omputational {L}inguistics: {EMNLP} 2020",
  month     = nov,
  year      = "2020",
  address   = "Online",
  publisher = "Association for Computational Linguistics",
  url       = "https://aclanthology.org/2020.findings-emnlp.148/",
  doi       = "10.18653/v1/2020.findings-emnlp.148",
  pages     = "1644--1650"
}

@misc{wasi2024dhoroni,
  title         = {Dhoroni: Exploring Bengali Climate Change and Environmental Views with a Multi-Perspective News Dataset and Natural Language Processing},
  author        = {Azmine Toushik Wasi and Wahid Faisal and Taj Ahmad and Abdur Rahman and Mst Rafia Islam},
  year          = {2024},
  eprint        = {2410.17225},
  archivePrefix = {arXiv},
  primaryClass  = {cs.CL},
  url           = {https://arxiv.org/abs/2410.17225}
}

@inproceedings{wang-etal-2024-multiclimate,
  title     = "{M}ulti{C}limate: Multimodal Stance Detection on Climate Change Videos",
  author    = "Wang, Jiawen and Zuo, Longfei and Peng, Siyao and Plank, Barbara",
  editor    = "Dementieva, Daryna and Ignat, Oana and Jin, Zhijing and Mihalcea, Rada and Piatti, Giorgio and Tetreault, Joel and Wilson, Steven and Zhao, Jieyu",
  booktitle = "Proceedings of the Third Workshop on {NLP} for Positive Impact",
  month     = nov,
  year      = "2024",
  address   = "Miami, Florida, USA",
  publisher = "Association for Computational Linguistics",
  url       = "https://aclanthology.org/2024.nlp4pi-1.27/",
  doi       = "10.18653/v1/2024.nlp4pi-1.27",
  pages     = "315--326"
}

@article{das2025humanitarian,
  title   = {Humanitarian classification of crisis-related microblogs in Bengali: A comparison of multilingual pre-trained language models},
  author  = {Das, Kaustav and Datta, Debtanu and Basu, Moumita and Ghosh, Saptarshi},
  journal = {International Journal of Disaster Risk Reduction},
  volume  = {127},
  pages   = {105673},
  year    = {2025},
  doi     = {10.1016/j.ijdrr.2025.105673}
}

% ---------- Section 4 (core) ----------
@misc{pangtey2025llmstance,
  title         = {Large Language Models Meet Stance Detection: A Survey of Tasks, Methods, Applications, Challenges and Future Directions},
  author        = {Lata Pangtey and Anukriti Bhatnagar and Shubhi Bansal and Shahid Shafi Dar and Nagendra Kumar},
  year          = {2025},
  eprint        = {2505.08464},
  archivePrefix = {arXiv},
  primaryClass  = {cs.CL},
  url           = {https://arxiv.org/abs/2505.08464}
}

@inproceedings{zhang-etal-2024-llm-enabled,
  title     = "An {LLM}-Enabled Knowledge Elicitation and Retrieval Framework for Zero-Shot Cross-Lingual Stance Identification",
  author    = "Zhang, Ruike and Tian, Yuan and Wei, Penghui and Zeng, Daniel Dajun and Mao, Wenji",
  editor    = "Al-Onaizan, Yaser and Bansal, Mohit and Chen, Yun-Nung",
  booktitle = "Findings of the {A}ssociation for {C}omputational {L}inguistics: {EMNLP} 2024",
  month     = nov,
  year      = "2024",
  address   = "Miami, Florida, USA",
  publisher = "Association for Computational Linguistics",
  url       = "https://aclanthology.org/2024.findings-emnlp.714/",
  doi       = "10.18653/v1/2024.findings-emnlp.714",
  pages     = "12253--12266"
}

@inproceedings{li2026scrum9,
  title     = {{SCRum-9}: Multilingual Stance Classification over Rumours on Social Media},
  author    = {Li, Yue and Vasilakes, Jake and Zhao, Zhixue and Scarton, Carolina},
  booktitle = {Proceedings of the International AAAI Conference on Web and Social Media},
  volume    = {20},
  number    = {1},
  pages     = {1471--1487},
  year      = {2026},
  doi       = {10.1609/icwsm.v20i1.42707},
  note      = {arXiv:2505.18916}
}

@inproceedings{christodoulou-2024-nlpdame,
  title     = "{NLPD}ame at {C}limate{A}ctivism 2024: {M}istral Sequence Classification with {PEFT} for Hate Speech, Targets and Stance Event Detection",
  author    = "Christodoulou, Christina",
  editor    = {H{\"u}rriyeto{\u{g}}lu, Ali and Tanev, Hristo and Thapa, Surendrabikram and Uludo{\u{g}}an, G{\"o}k{\c{c}}e},
  booktitle = "Proceedings of the 7th Workshop on Challenges and Applications of Automated Extraction of Socio-political Events from Text ({CASE} 2024)",
  month     = mar,
  year      = "2024",
  address   = "St. Julians, Malta",
  publisher = "Association for Computational Linguistics",
  url       = "https://aclanthology.org/2024.case-1.13/",
  doi       = "10.18653/v1/2024.case-1.13",
  pages     = "96--104"
}

@inproceedings{baruah-2026-abaruah,
  title     = "{ABARUAH} at {S}em{E}val-2026 Task 9: Multilingual Polarization Detection across Seven {I}ndic Languages using {Q}wen3",
  author    = "Baruah, Arup",
  editor    = "Kochmar, Ekaterina and Ghosh, Debanjan and North, Kai and Komachi, Mamoru and Zampieri, Marcos",
  booktitle = "Proceedings of the 20th {I}nternational {W}orkshop on {S}emantic {E}valuation (2026)",
  month     = jul,
  year      = "2026",
  address   = "San Diego, California, USA",
  publisher = "Association for Computational Linguistics",
  url       = "https://aclanthology.org/2026.semeval-1.377/",
  doi       = "10.18653/v1/2026.semeval-1.377",
  pages     = "3002--3009"
}

@misc{yousefiramandi2025finetuning,
  title         = {Fine-Tuning Causal LLMs for Text Classification: Embedding-Based vs. Instruction-Based Approaches},
  author        = {Amirhossein Yousefiramandi and Ciaran Cooney},
  year          = {2025},
  eprint        = {2512.12677},
  archivePrefix = {arXiv},
  primaryClass  = {cs.CL},
  url           = {https://arxiv.org/abs/2512.12677}
}

@misc{arabov2026bashkir,
  title         = {Parameter-Efficient Adaptation of Large Language Models to a Low-Resource Agglutinative Language: A Corpus, Datasets, and a Reproducible Benchmark for the Bashkir Language},
  author        = {Mullosharaf K. Arabov and Svetlana S. Khaybullina},
  year          = {2026},
  eprint        = {2610.31397},
  archivePrefix = {arXiv},
  primaryClass  = {cs.CL},
  url           = {https://arxiv.org/abs/2610.31397}
}

@inproceedings{chirkova-nikoulina-2024-zero-shot,
  title     = "Zero-shot cross-lingual transfer in instruction tuning of large language models",
  author    = "Chirkova, Nadezhda and Nikoulina, Vassilina",
  editor    = "Mahamood, Saad and Minh, Nguyen Le and Ippolito, Daphne",
  booktitle = "Proceedings of the 17th International Natural Language Generation Conference",
  month     = sep,
  year      = "2024",
  address   = "Tokyo, Japan",
  publisher = "Association for Computational Linguistics",
  url       = "https://aclanthology.org/2024.inlg-main.53/",
  doi       = "10.18653/v1/2024.inlg-main.53",
  pages     = "695--708"
}

% ---------- Section 4 (optional extras) ----------
@misc{bucher2024finetuned,
  title         = {Fine-Tuned 'Small' LLMs (Still) Significantly Outperform Zero-Shot Generative AI Models in Text Classification},
  author        = {Martin Juan Jos{\'e} Bucher and Marco Martini},
  year          = {2024},
  eprint        = {2406.08660},
  archivePrefix = {arXiv},
  primaryClass  = {cs.CL},
  url           = {https://arxiv.org/abs/2406.08660}
}

@misc{zhao2024loraland,
  title         = {LoRA Land: 310 Fine-tuned LLMs that Rival GPT-4, A Technical Report},
  author        = {Justin Zhao and Timothy Wang and Wael Abid and Geoffrey Angus and Arnav Garg and Jeffery Kinnison and Alex Sherstinsky and Piero Molino and Travis Addair and Devvret Rishi},
  year          = {2024},
  eprint        = {2405.00732},
  archivePrefix = {arXiv},
  primaryClass  = {cs.CL},
  url           = {https://arxiv.org/abs/2405.00732}
}

@misc{pangtey2025twostage,
  title         = {Two Stage Context Learning with Large Language Models for Multimodal Stance Detection on Climate Change},
  author        = {Lata Pangtey and Omkar Kabde and Shahid Shafi Dar and Nagendra Kumar},
  year          = {2025},
  eprint        = {2509.08024},
  archivePrefix = {arXiv},
  url           = {https://arxiv.org/abs/2509.08024}
}

@misc{shovo2026ideological,
  title         = {Ideological Stance Detection in a Low-Resource Language: Polarization in Bangladeshi Public vs Private University Discourse on Social Media},
  author        = {Safaruzzaman Shovo and Monowar Islam and Asif Hossain and Sameya Akhter and Md. Shamsul Islam},
  year          = {2026},
  eprint        = {2610.04401},
  archivePrefix = {arXiv},
  url           = {https://arxiv.org/abs/2610.04401}
}

@misc{zhou2026rationale,
  title         = {Rationale-Guided Knowledge Distillation for Cross-Lingual Stance Detection},
  author        = {Qiuli Zhou and Jingyuan Yao and Shengeng Tang and Hongzhi Chen and Jun Tang and Richang Hong},
  year          = {2026},
  eprint        = {2607.18693},
  archivePrefix = {arXiv},
  url           = {https://arxiv.org/abs/2607.18693}
}

@misc{bharathi2024zeroshot,
  title         = {Zero-shot Cross-lingual Stance Detection via Adversarial Language Adaptation},
  author        = {Bharathi A and Arkaitz Zubiaga},
  year          = {2024},
  eprint        = {2404.14339},
  archivePrefix = {arXiv},
  url           = {https://arxiv.org/abs/2404.14339}
}
```

**Non-paper sources (cite as online resources, not as papers):**

```bibtex
@misc{qwen35blog,
  title        = {Qwen3.5: Towards Native Multimodal Agents},
  author       = {{Qwen Team}},
  year         = {2026},
  month        = feb,
  howpublished = {\url{https://qwen.ai/blog?id=qwen3.5}},
  note         = {Blog post; no technical report found as of 2026-11-29}
}
```

---

## Unverified / not found

- **Qwen3.5 technical report:** not found on arXiv as of 2026-11-29. It was promised as "upcoming" in the 17 Feb 2026 blog. The Qwen3.5-Omni report (arXiv 2604.15804) is a different model.
- **Hindi/Bengali on the Qwen3 model cards:** not named on the cards; named only in the tech report appendix and the Qwen3 blog.
- **Qwen3.5-4B with bitsandbytes 4-bit:** no official HF or Qwen statement. Only Unsloth's advice against 4-bit QLoRA was found.
- **Dhoroni venue:** none found. The arXiv comment says "In Review".
- **LoRA and IndicTrans2 OpenReview pages:** blocked automated access. The venues were confirmed through the ICLR virtual page and the TMLR paper list instead.
- **AISoMe:**
  - No submission file format, header or label spelling for runs.
  - No rule on LLM use.
  - The pairing of the five dates with the five events is our reading of the layout.
  - "[Das2025]" is matched to the only linked paper (Das, Datta, Basu, Ghosh 2025) by inference.
  - CEUR publication for FIRE 2026 is "to be announced" on the FIRE site.
- **Kaggle:** no weekly TPU-hour figure, no GPU-quota reset day, no phone-verification rule. The idle timeout is inconsistent between pages (60 vs 20 minutes).
- **Colab:** no idle-timeout minutes and no list of free GPU types. Both are unpublished by design.
- **Render:** no upload-size limit found. The 100-minute HTTP timeout comes from a comparison page, not a limits page.
- **HF PRO price:** not re-read today ($9/month per the fork, from https://huggingface.co/pricing).
- **Cloud Run GPU:** which of the two L4 prices applies to a default service was not checked.
- **CPU throughput on 2 vCPUs for 1.7B-4B GGUF:** no credible benchmark found. It must be measured.
- **Seen only in search or Consensus snippets, not opened, not cited:**
  - Somasekhar et al. 2024 (Hinglish BART-MNLI stance)
  - Gera et al. 2025 (stance survey, ACM CSUR)
  - COLA (ICWSM 2024)
  - Griswold et al. 2025 (Political Analysis)
  - Cruickshank & Ng (arXiv 2309.13734, 2023; journal version unconfirmed)
- **No peer-reviewed head-to-head of QLoRA LLMs against MuRIL/XLM-R on Hindi/Bengali classification was found.**
