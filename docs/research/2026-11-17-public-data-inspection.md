# Public dataset inspection: Dhoroni, TweetEval stance_climate, coild-aikosh/Climate

Date: 2026-11-17. Pipeline context: step 1 (data inspection) of external candidates only. The instructor data is still not inspected. No fitting or training was done.

Every number below comes from one run of `scripts/inspect_public_data.py`:

```
k:\NLP\.venv\Scripts\python.exe -I k:\NLP\scripts\inspect_public_data.py
```

The script ran five times, each with exit code 0. The numbers here come from the final run (run 5). An independent verifier re-run produced output byte-identical to run 5. The history of the runs:
- Run 2 fixed two lines from run 1: the paper's data-availability sentence (missed by run 1's pattern), and the README licence lines, which were replaced by the "Licensing Information" section.
- Run 3 added the raw "N/A" counts.
- Run 4 added the zero-byte `.txt` counts, the per-file byte sizes, the `#SemST` and label counts over `/first-rows`, and the README's SemEval-2016 citation lines.
- Run 5 added the stance labels of the zero-byte files and dropped one empty README diagnostic line.

Every run-3 output line is unchanged in run 5.

The script's byte counter recorded 1,601,578 bytes in the final run. It counts response bodies only, so it excludes headers and the two 1-byte size probes. The script writes nothing to disk. The two zip archives were **not** downloaded. Only their central directories were read, through HTTP Range requests: per archive, a 1-byte size probe, then 3 range reads of about 246 KB in total. The only full data file fetched was Dhoroni `dataset.csv` (544,276 bytes), because the label counts need every row. API JSON and the HTML pages were also fetched in full. coild-aikosh/Climate was queried anonymously. No token was used and no access was requested.

Project decisions used to judge fit (from `CLAUDE.md`):
- Target claim: "Climate change and global warming is a serious concern."
- Text unit: Hindi/Bengali YouTube comments.
- Labels: FAVOUR / AGAINST / NONE, produced by a relevance gate followed by a pro/anti head.
- Encoders run at max_len 128.
- External data is allowed "only when task and label mapping fit".

## Summary

| Dataset | Language | Unit | Stance labels? | Rows (verified) | Licence (as stated) | Verdict |
|---|---|---|---|---|---|---|
| ciol-research/Dhoroni | bn | news article | yes, `Stance Detection` (4 values) | 2,300 (CSV) / 2,300 txt files (10 empty) | MIT (HF card, Zenodo, paper) | **pretraining-only** |
| cardiffnlp/tweet_eval `stance_climate` | en | tweet | yes, `label` (none/against/favor) | 564 (355/40/169) | card: `unknown`; README: Stance "Undefined" + Twitter ToS | **smoke-test-only** |
| coild-aikosh/Climate | hi→as, bn, brx, gu, ks, mai, mr, pa | parallel sentences (unverified) | no (translation corpus) | **not verifiable** (gated) | cc-by-4.0 (card metadata) | **not-usable** (now) |

---

## 1. ciol-research/Dhoroni (Bengali climate/environment news)

Sources opened:
- HF repo: https://huggingface.co/datasets/ciol-research/Dhoroni (sha `94ca53d6…`, not gated)
- Viewer: https://datasets-server.huggingface.co/{splits,first-rows,size,statistics,info}?dataset=ciol-research/Dhoroni
- Annotation table: https://huggingface.co/datasets/ciol-research/Dhoroni/resolve/main/dataset.csv
- Zenodo record: https://zenodo.org/api/records/13695110 (DOI 10.5281/zenodo.13695110)
- Paper: https://arxiv.org/abs/2410.17225 and https://arxiv.org/html/2410.17225

### What the HF dataset viewer exposes, and why it misleads

The viewer was built with the `text` builder from `dataset_files.zip` only. It shows **one column, `text`**, with 2,290 rows and **no labels**. Its statistics for that column (in characters):

| min | max | mean | median | std |
|---|---|---|---|---|
| 115 | 20,954 | 2,581.24 | 2,163.5 | 1,646.93 |

These statistics are per viewer row, and we have not verified that a viewer row is one article.

The viewer's 2,290 rows do not match the 2,300 `.txt` files in the zip. The zip central directory shows **10 zero-byte `.txt` files** in both archives. An empty file yields no rows under the `text` builder, so these 10 files are the likely cause of the gap. That is likely, not proven.

The 10 empty files mean that **10 labelled CSV rows have no article text**: 9 Positive and 1 Neutral. They must be dropped before any use of the data.

Per-article size from the central directory, as uncompressed UTF-8 bytes (not characters; Bengali is mostly 3 bytes per character):

| min | median | max |
|---|---|---|
| 0 | 5,784 | 56,028 |

The labels exist only in `dataset.csv`, which the viewer does not parse. **A stance label column does exist**, but you only find it by reading the CSV.

### Files and integrity

| Source | Size (bytes) | Entries | `.txt` files | CSV inside? | CSV `File` names missing from zip / zip txt not in CSV |
|---|---|---|---|---|---|
| HF `dataset.csv` | 544,276 | – | – | – | – |
| HF `dataset_files.zip` | 4,591,680 | 2,301 (incl. `dataset_files/`) | 2,300 | no | 0 / 0 |
| Zenodo `Dhoroni.zip` | 4,706,307 (md5 `d1a3a79f…`) | 2,302 | 2,300 | yes, `dataset.csv`, 544,276 bytes | 0 / 0 |

The CRC-32 of the HF `dataset.csv` is `ab0fc08f`. That is equal to the CRC-32 recorded in the Zenodo zip for its `dataset.csv` member, so the two annotation tables are the same file.

### `dataset.csv` contents

- Rows: 2,300.
- Duplicate `File` values: 0. Duplicate `Title` values: 0.
- Columns (13): `dates, Title, File, Political Influence, Scientific Data Mentioned, Statistical Data Mentioned, Source Mentioned, Authenticity, Stance Detection, Location, Focus, Target, Authority Involvement`.
- No other column name contains "stance".
- Missing values: pandas reports NaN in `dates` (2), `Target` (871) and `Authority Involvement` (572). All of these are the literal string `N/A` (pandas reads it as NaN by default). No cell is empty.

**Stance Detection** (the label of interest):

| Value | Count (CSV) | Count stated in paper (arXiv HTML §3.6.1) |
|---|---|---|
| Positive | 1,586 | 1,586 |
| Neutral | 470 | 470 |
| Negative | 137 | 137 |
| Problematic | 107 | 107 |
| **Total** | **2,300** | **2,300** |

The paper defines the labels as follows (quoted): "Stance detection in this context refers to identifying whether a news article supports or opposes the concept of climate change, or remains neutral or unclear." "Problematic" means the stance is unclear or mixed.

Other label columns (counts from the CSV):

| Column | Value counts |
|---|---|
| Political Influence | No 1,919; Yes 381 |
| Scientific Data Mentioned | No 2,017; Yes 283 |
| Statistical Data Mentioned | No 1,429; Yes 871 |
| Source Mentioned | No 1,672; Yes 628 |
| Authenticity | Real 2,124; Maybe Real 151; Problematic 12; Maybe Fake 10; Fake 3 |
| Location (17 values) | Bangladesh 1,235; India 779; Global 209; Others 44; USA 16; China 6; 11 values with 1 each |
| Focus (22 values) | Environmental Pollution 390; Climate Change 351; Air Pollution 249; Plastic Pollution 248; Water Pollution 180; Environmental Protection 168; Global Warming 149; Natural Disaster 146; Water Resource Pollution 114; Forestry and Tree Plantation 67; Sound Pollution 59; … |

There is label-hygiene noise: spelling variants of the same category. Examples: `Goverment` 43 vs `Government` 138 (Target); `Governent` 84 vs `Government` 257 (Authority Involvement); `Foresty and Tree Plantation` 23; `Environmental  Protection` 17 (double space); `Water Pollution ` 1 (trailing space).

**Stance × Focus** (shows what the labels actually describe):

| Focus | Negative | Neutral | Positive | Problematic |
|---|---|---|---|---|
| Climate Change | 24 | 113 | 191 | 23 |
| Global Warming | 6 | 60 | 81 | 2 |
| Environmental Pollution | 35 | 56 | 273 | 26 |
| Air Pollution | 11 | 95 | 130 | 13 |
| Plastic Pollution | 10 | 25 | 204 | 9 |
| Water Pollution | 5 | 29 | 136 | 10 |
| Environmental Protection | 0 | 10 | 150 | 8 |
| Natural Disaster | 12 | 26 | 107 | 1 |
| Water Resource Pollution | 16 | 7 | 88 | 3 |
| Forestry and Tree Plantation | 6 | 10 | 50 | 1 |
| Sound Pollution | 4 | 8 | 41 | 6 |
| Rain | 0 | 8 | 20 | 0 |
| (other) | 8 | 23 | 115 | 5 |

Only 500 of 2,300 rows have Focus = Climate Change or Global Warming. Within those 500 rows: Positive 272, Neutral 173, Negative 30, Problematic 25.

### Licence statements

| Source | Statement |
|---|---|
| HF card (`cardData.license`) | `mit` |
| Zenodo record metadata | `{"id": "mit-license"}`, access_right `open`, published 2024-09-05 |
| Paper, Data Availability section | "Data related to this work is publicly available in Zenodo at DOI: 10.5281/zenodo.13695110 (Wasi et al., 2024) under the MIT license." |
| arXiv abs page (the **paper**, not the data) | CC BY-NC-ND 4.0 (http://creativecommons.org/licenses/by-nc-nd/4.0/) |

Annotation quality: the paper says each sample was "independently annotated by three annotators" and that conflicts "were resolved collaboratively by the authors". **No inter-annotator agreement (kappa or similar) appears in the paper text.** The script searched the HTML for "kappa" and "inter-annotator" and found neither.

### Example rows

These are third-party data from ciol-research/Dhoroni `dataset.csv`, MIT licence, https://huggingface.co/datasets/ciol-research/Dhoroni. Only titles and labels are shown, not article text. The examples are the first row for each stance value plus one more.

| File | Title | Stance | Focus | Location |
|---|---|---|---|---|
| ID-1.txt | ঢাকায় বায়ু দূষণ রোধে করণীয় | Positive | Air Pollution | Bangladesh |
| ID-100.txt | ঝুঁকিপূর্ণ বাতাস: ঢাকায় ঘরের বাইরে মাস্ক পরার পরামর্শ | Neutral | Air Pollution | Bangladesh |
| ID-1031.txt | সম্পাদক সমীপেষু: গঙ্গার মুক্তি | Problematic | Water Pollution | India |
| ID-1042.txt | মোদীর সভার মাঠে উড়ছে প্লাস্টিক, ক্ষোভ | Negative | Plastic Pollution | India |
| ID-10.txt | বায়ু দূষণ কমাতে ঢাকাসহ ৫ জেলায় ইটভাটা বন্ধের নির্দেশ | Positive | Air Pollution | Bangladesh |

### Verdict: **pretraining-only** (also acceptable as a Bengali smoke test of loaders and normalisation)

The labels do not fit the project's task, and CLAUDE.md requires that "task and label mapping fit":

1. **Unit and length mismatch.** Each row is a whole news article, not a comment. By our two length measures:
   - median `.txt` size is 5,784 UTF-8 bytes;
   - median viewer row is 2,163.5 characters.

   Both are against our max_len of 128 tokens. Truncated article heads are not comparable to YouTube comments.
2. **Target drift.** 1,800 of 2,300 articles (2,300 − 500) have a Focus other than Climate Change or Global Warming. Most of these are pollution topics. A few, such as Sea Level Rising (25), are arguably climate-related. "Positive" on an air-pollution or brick-kiln article is not a stance on "climate change is a serious concern". Example: ID-1042, a plastic-litter story labelled Negative. That is our reading of the title only; the article was not read.
3. **No NONE equivalent.** All 2,300 articles were pre-selected as relevant. Dhoroni's "Neutral" means relevant but unbiased, which is different from our relevance-gate NONE (no stance or off-topic). "Problematic" (107) has no target label.
4. **Severe minority class and unknown label reliability.**
   - Negative has only 137 rows overall and 30 among climate-focused articles.
   - No inter-annotator agreement is reported.
   - The categorical columns show spelling noise.
   - 10 labelled rows have empty article files.
5. **Bengali only.** There is nothing for Hindi.

What it is good for:
- **Bengali climate/environment domain text** (2,290 non-empty articles, MIT, exact file↔label correspondence) for optional domain-adaptive MLM.
- **Unlabelled context**, for example a vocabulary check.

A narrower use is possible but is a hypothesis, not a default. That use: take the 302 climate-focused Positive/Negative rows (some may be among the 10 empty files) as auxiliary stage-2 data, mapping Positive→FAVOUR and Negative→AGAINST. If tried, it must go through the improvement loop as a single hypothesis with its own validation evidence. These rows must never appear in validation or test.

---

## 2. cardiffnlp/tweet_eval, config `stance_climate`

Sources opened:
- HF repo: https://huggingface.co/datasets/cardiffnlp/tweet_eval (sha `b3a375ba…`, not gated)
- Viewer: https://datasets-server.huggingface.co/{info,size,statistics,first-rows}?dataset=cardiffnlp/tweet_eval&config=stance_climate
- README: https://huggingface.co/datasets/cardiffnlp/tweet_eval/raw/main/README.md
- SemEval-2016 Task 6 page: https://alt.qcri.org/semeval2016/task6/

Features: `text` (string) and `label` (ClassLabel).

**Label ids map to names as 0 → `none`, 1 → `against`, 2 → `favor`.** This order differs from the project's `FAVOUR | AGAINST | NONE`. Map by name, never by integer id.

| Split | Rows | none | against | favor | Text chars (min / median / max) |
|---|---|---|---|---|---|
| train | 355 | 151 | 13 | 191 | 33 / 106 / 134 |
| validation | 40 | 17 | 2 | 21 | 45 / 112 / 132 |
| test | 169 | 35 | 11 | 123 | 39 / 114 / 132 |
| **total** | **564** | **203** | **26** | **335** | |

`no_label_count` is 0 in every split.

Provenance and target:
- The README's citation block includes Mohammad et al., "Semeval-2016 task 6: Detecting stance in tweets", which is the source of the stance subsets.
- The SemEval-2016 Task 6 page contains the target string "Climate Change is a Real Concern". That is very close to the project's claim.

Of the 100 train rows returned by `/first-rows`:
- 100 of 100 contain the hashtag `#SemST`.
- Labels are none 46, against 1, favor 53.

### Licence statements

- HF card metadata: `license: unknown`.
- README "Licensing Information" section:
  - "This is not a single dataset, therefore each subset has its own license (the collection itself does not have additional restrictions)."
  - "All of the datasets require complying with Twitter Terms Of Service and Twitter API Terms Of Service."
  - "Stance: Undefined"

### Example rows

These are third-party tweets from the `/first-rows` train split of cardiffnlp/tweet_eval `stance_climate`, https://huggingface.co/datasets/cardiffnlp/tweet_eval. Licence: Stance subset "Undefined" per README, subject to Twitter ToS.

| label | text |
|---|---|
| none | Why Is The Pope Upset?  via @user #UnzippedTruth #PopeFrancis #SemST |
| against | [handle redacted]: GlblWarmingNews And the tooth fairy might be causing kids to lose teeth! #carbontaxscam #Chemtrails #SemST |
| favor | We support Australia's Climate Roundtable which is providing a framework for sensible debate ahead of Paris @user #SemST |
| none | It's nights like this when I'm not so fond of my long hair. I just wanna chop it all off! #heatwave #pnwgirl #SemST |
| none | #Republican party will go down in history books as party that stood in the way of #gayrights and initiative to reverse #SemST |

We redacted one user handle that the source left un-anonymised.

Two things in these examples matter for us:
- `#SemST` appears in all 100 `/first-rows` rows, so it is a collection artifact unrelated to the label. It should be stripped if the data is ever used. We did not check all 564 rows.
- `none` is close to our NONE. The SemEval-2016 Task 6 page (https://alt.qcri.org/semeval2016/task6/) defines it as "NONE: none of the above", where the task asks "whether the author is in favor of the given target, against the given target, or whether neither inference is likely". So `none` can include on-topic tweets with no inferable stance as well as off-topic ones. Some of the examples above (the Pope, hair) look off-topic.

### Verdict: **smoke-test-only**

- The label scheme and target match our task almost exactly: three classes, with the target "Climate Change is a Real Concern". That makes it a real (not synthetic) end-to-end check of the following on real stance data:
  - the label-mapping config (name-based),
  - the two-stage head wiring,
  - metrics and per-class reports,
  - the submission CSV.
- It cannot be training data for this project:
  - **English only**, while our inputs are Hindi and Bengali.
  - **Tiny**: 564 rows in total.
  - **`against` has 26 examples in total (13 in train)**, so stage-2 AGAINST would be essentially unlearnable from it.
  - **Licence is "Undefined"** and subject to Twitter ToS.
- Do not redistribute these rows.
- Any number obtained on it is a smoke test and is **never** reported as a project result.
- Cross-lingual transfer from it (English → Hindi/Bengali) would be a separate, explicitly stated hypothesis. Its 26 AGAINST examples make that weak.

---

## 3. coild-aikosh/Climate

Sources opened:
- Hub API: https://huggingface.co/api/datasets/coild-aikosh/Climate
- Tree: https://huggingface.co/api/datasets/coild-aikosh/Climate/tree/main?recursive=true
- Viewer `/splits` (401)
- README raw (401)
- One file probe (401)

| Field | Value |
|---|---|
| gated | `manual` (Hub API field) |
| lastModified | 2026-03-11T16:11:52Z |
| licence (card metadata) | `cc-by-4.0` |
| languages (card metadata) | hi, as, bn, brx, gu, ks, mai, mr, pa |
| task_categories | `translation` |
| size tag | `size_categories:10K<n<100K` (self-declared tag, **not** a verified count) |
| description snippet | "Climate_v2: Hindi → Indian Languages Translation … a specialized parallel corpus for the Climate and Environmental domain … manually verified translations" |
| viewer `/splits` | HTTP 401: "not accessible without authentication (private or gated)" |
| README.md / data files | HTTP 401: "Access to dataset coild-aikosh/Climate is restricted." |

File sizes from the tree. Only bytes are available; contents and row counts were not accessible.

| File | Bytes |
|---|---|
| HIN-ASM/Source_Reviewed/CLI/source_reviewed.txt | 1,214,721 |
| HIN-BAN/SOURCE_REVIEWED/CLI/combined.txt | 343,485 |
| HIN-BRX/source_reviewed/CLI/source_reviewed.txt | 509,563 |
| HIN-GUJ/SOURCE_REVIEWED/CLI/combined.txt | 1,637,441 |
| HIN-KAS/SOURCE_REVIEWED/CLI/combined.txt | 360,641 |
| HIN-MAI/SOURCE_REVIEWED/CLI/combined.txt | 2,958,663 |
| HIN-MAR/SOURCE_REVIEWED/CLI/combined.txt | 558,207 |
| HIN-PAN/Source_Reviewed/CLI/combined.txt | 3,029,558 |
| **8 `.txt` files, total** | **10,612,279** |

The repo also contains `.gitattributes`, `README.md` and a stray `HIN-GUJ/SOURCE_REVIEWED/.DS_Store`.

**Columns, line format, row counts and language of each side could not be verified.** We assume `HIN-BAN` is Hindi–Bengali, based on the folder convention and the `bn` language tag. That is an assumption, not something we checked.

Example rows: none. The content is gated and was not accessed.

### Verdict: **not-usable** (now)

- It is gated, so no content was inspected and no row count can be stated.
- It is a translation corpus with **no stance labels**, so it cannot supply FAVOUR/AGAINST/NONE.
- The Bengali side is described as translated from Hindi, not native comment text.
- The best case after access is granted and the files are inspected would be **pretraining-only**: Hindi + Bengali climate-domain sentences for domain-adaptive MLM, under CC BY 4.0 with attribution.
- Requesting access is an outward-facing action, and it is the user's decision.

---

## What could not be done

- coild-aikosh/Climate: no content, columns or row counts, because the dataset is gated (`manual`). Anonymous requests returned 401. No token was used and no access request was made.
- Dhoroni: we did not prove that the viewer's 2,290 rows versus 2,300 `.txt` files come from the 10 zero-byte files. The counts match, but confirming it would need the full archive.
- Dhoroni: article texts were not read, so the remark on the target drift of individual labels (for example ID-1042) rests on title and Focus only.
- The TweetEval licence remains "Undefined" by the maintainers' own README. We did not look for licence terms from the original SemEval-2016 Task 6 organisers beyond the target string.
