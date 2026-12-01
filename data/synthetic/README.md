# Synthetic training data (ablation only)

**Status: SYNTHETIC. Not real YouTube comments. Training-only ablation material.**

Every row in this folder was written by an LLM (Claude), not collected from YouTube and not annotated by humans. Do not report these rows as data, do not put them in any dev/val/test split, and do not use them for model selection, threshold tuning or early stopping. Their only intended use is a **training-side ablation**: train with vs without the synthetic rows (on top of the English GWSD + SemEval training data), then compare on the project's real dev set. The `source` column (`synthetic-claude`) lets you filter them out at any time.

Target claim (all files): *"Climate change and global warming is a serious concern."*
Labels: `FAVOUR` / `AGAINST` / `NONE` (same scheme as `configs/`).
Columns (all files): `id,text,label,lang,source,style`.

---

## Bengali (`synth_bn.csv`)

### Generation protocol
- **Generator**: Claude (model `claude-opus-5-5`) running as a Claude Code subagent. **Date**: 2026-11-29.
- **Method**: the generator wrote all 300 comments directly, from scratch, in 6 batches of 50, with labels interleaved inside each batch. A small append script validated each whole batch before writing anything: field count, label set, non-empty text, exact-duplicate text, and 5–90 words. It then assigned sequential ids (`synth_bn_0001`…`synth_bn_0300`) and appended the rows. After each batch the generator checked per-label statistics (length, Latin script, emoji, questions, regional, religious and sarcasm counts) and steered the next batch so that these surface features do not predict the label.
- **Post-hoc patch (same day, before handover)**: the final check showed that explicit climate keywords (climate / জলবায়ু / global warming / গ্লোবাল ওয়ার্মিং / উষ্ণায়ন) appeared in only 4 of 100 NONE rows, against 36 FAVOUR and 43 AGAINST. That is a keyword-to-stance shortcut. To reduce it, 19 NONE rows were changed and kept their ids and their NONE label:
  - 9 rows (ids 0009, 0022, 0060, 0081, 0101, 0122, 0152, 0188, 0275) got a neutral topic mention added to the same comment.
  - 10 generic off-topic rows (ids 0087, 0098, 0110, 0167, 0179, 0185, 0202, 0233, 0269, 0300) were replaced with neutral climate-mention comments with the same tag mix.
  - All 19 are tagged `boundary`, and their style tags were recomputed.
- **Isolation**: the generator did not open, read or search any file under `data/external/aisome2026_test/`, or `data/processed/test_inputs.csv`, `test_en.csv`, `holdout*.csv` or `data/interim/aisome_test_inputs.csv`. No test comment was seen or imitated. No text was copied from any dataset.
- **Content rules**: no real person's name attached to an invented quote, no slurs, no URLs (spam rows only gesture at "my channel/page"). Numbers inside comments (temperatures, years) and "news" restated in comments are invented commenter speech, not verified facts.
- **Style target**: informal YouTube-comment Bengali, mostly in Bengali script with natural English loanwords. Some loanwords are in Latin letters (`AC`, `climate change`, `global warming`), and 21 rows are fully Romanized Bengali. Both West Bengal contexts (Kolkata heat, Sundarbans/Gosaba, Kalbaishakhi, Darjeeling, Durgapur, Salt Lake wetlands) and Bangladesh contexts appear: Dhaka waterlogging, Khulna/Satkhira/Koyra salinity and embankments, Jamuna char erosion, Sylhet/Kurigram floods, and cyclones Aila/Amphan/Yaas/Remal. Some rows use dialect (e.g. বাড়তাছে, কইরেন না), and some have deliberate typos.

### Label guidelines
- **FAVOUR**: the comment accepts that the problem is real and/or serious. This includes urging action, blaming human activity, or worrying about heat, cyclones, floods, salinity or erosion as climate effects.
- **AGAINST**: the comment denies or downplays it. Examples: calling it a hoax, a natural cycle, a Western conspiracy, NGO/fund business or media hype; "it was always hot"; "God controls the weather"; mocking activists; putting development or jobs ahead of climate.
- **NONE**: unrelated or neutral. Examples: praise for the video or creator, spam, unrelated politics, sport or religion, questions without a stance, neutral restating of facts, news or video content, and jokes with no stance.

### Boundary rules (one line per boundary type used; rows tagged `boundary`)
1. **Weather complaint vs climate concern**: heat or rain complaints about today with no trend or cause → NONE. Heat framed as worsening, abnormal, or linked to climate → FAVOUR. "It was always this hot, nothing new" → AGAINST.
2. **Disaster or event report**: a cyclone, flood or tidal-surge report without attribution (e.g. "no power since Remal") → NONE. The same event framed as part of a worsening climate pattern → FAVOUR. "Cyclones always came, it's media hype" → AGAINST.
3. **Pollution vs climate**: a local pollution complaint (plastic, river waste, mosquitoes) with no warming link → NONE. Pollution linked to warming or climate → FAVOUR. "It's just pollution or drainage, and climate change is an excuse or exaggeration" → AGAINST.
4. **News-share and summaries**: neutral restating of news, forecasts or video content with no evaluation → NONE. News plus worry or urgency → FAVOUR. News plus "exaggerated / same headline every year / fear business" → AGAINST.
5. **Questions**: genuine information-seeking about climate concepts, data, courses or exams with no lean → NONE. A rhetorical question implying a side → label by the implied side.
6. **Praise + stance**: praise for the video or creator alone → NONE, even when it names the topic. Praise plus concern or a call to act → FAVOUR.
7. **Blame-shifting vs denial**: "it's real, but rich countries or the West caused it and must pay or act" → FAVOUR. "It's a Western agenda or conspiracy to keep us poor" → AGAINST.
8. **Development vs climate**: "development or jobs first, climate is a rich-country luxury, green rules block growth" → AGAINST. "Development yes, but climate-proof and green" → FAVOUR.
9. **Religion**: religious framing that accepts the harm and calls for care or correction (stewardship, প্রকৃতি মা, কর্মফল) → FAVOUR. Religious fatalism that denies a human role or seriousness ("আল্লাহ/ভগবান controls the weather", "it is গজব, not climate") → AGAINST. Religious content unrelated to climate → NONE.
10. **Hypocrisy or corruption critique**: attacking leaders' hypocrisy or climate-fund corruption while saying the crisis is real → FAVOUR. Mocking activists or NGOs to imply the crisis is fake, a business or a fashion → AGAINST.
11. **Downplaying**: concedes some warming but says it is not serious, people will adapt, or bigger problems exist → AGAINST.
12. **Hedged or undecided**: "not sure it's all climate change, but it is clearly getting worse and we should act" → FAVOUR. Explicitly undecided with no lean → NONE.
13. **Sarcasm** (`sarcasm` tag, 29 rows): label the intended meaning. Mocking deniers → FAVOUR. Mocking activists or alarm → AGAINST. Sarcasm about ads, traffic or the channel → NONE.
14. **Lexical distractors**: heat or flood words used figuratively or off-topic (মাথা গরম, প্রতিশ্রুতির বন্যা, a heat excuse in cricket, heat jokes, buying an AC) → NONE.

### Style tags (`style` column, `|`-separated)
- **Automatic**:
  - Length: `short` (≤15 words), `medium` (16–35) or `long` (≥36). A word is a whitespace token containing a Bengali, Latin or digit character, so emoji-only tokens are not counted. These are the same bands as the Hindi set.
  - `emoji`: the text contains any emoji code point.
  - `code-mixed`: any Latin letter in a Bengali-script row.
- **Manual**: `sarcasm`, `question`, `religious`, `political`, `regional`, `news-share`, `rant`, `typo` (only where a typo is really in the text), `boundary` (see the rules above) and `romanized` (Bengali written in Latin script; these rows do not also get `code-mixed`).

### Measured statistics (validation run on the final file, 2026-11-29)
| | FAVOUR | AGAINST | NONE | all |
|---|---|---|---|---|
| rows | 100 | 100 | 100 | 300 |
| median words (IQR) | 24 (18.75–28) | 21 (17–24.25) | 20 (17–24.25) | 21 (min 6, max 68) |
| rows with Latin letters | 32% | 34% | 34% | 33.3% |
| rows with emoji | 20% | 20% | 20% | 20.0% |
| rows with an explicit climate keyword | 36 | 43 | 23 | 102 |
| short / medium / long | 15 / 72 / 13 | 20 / 67 / 13 | 21 / 68 / 11 | 56 / 207 / 37 |
| sarcasm / question / religious | 11 / 23 / 8 | 12 / 23 / 8 | 6 / 29 / 8 | 29 / 75 / 24 |
| regional / political / romanized | 28 / 15 / 7 | 24 / 15 / 7 | 27 / 12 / 7 | 79 / 42 / 21 |
| boundary / typo | 33 / 6 | 37 / 7 | 56 / 7 | 126 / 20 |

Other checks: 300 unique ids `synth_bn_0001`…`synth_bn_0300` in order, and 300 unique texts. Every text is 5–90 words. There are no empty texts and no tab or newline characters inside texts. `lang` is `bn` and `source` is `synthetic-claude` throughout. 92.7% of rows have more Bengali-script than Latin characters.

### Known limitations
- **One author, no human labels**: one model wrote and labelled every row, so the labels follow the guideline above and have no measured agreement. Before using the file, a Bengali speaker should spot-check a stratified sample (e.g. 10 per label, with the `boundary` rows oversampled) and record the agreement.
- **Residual surface cues**: FAVOUR rows are a few words longer (median 24 vs 20–21). NONE still mentions climate keywords less often than the stance labels (23 vs 36/43 rows), and it has more `question` and `boundary` rows. Emoji, Latin script, religion, region and romanization are balanced across labels. A keyword-only or length-only baseline on this file is a useful sanity check.
- **Distribution shift**: the text is cleaner and more on-topic than real comment sections, and dialect coverage is limited. Recurring openers (e.g. "বাহ," for sarcasm) appear in more than one label (AGAINST and NONE), but phrasing diversity is still narrower than real data. A gain from this file does not show a gain on real Hindi or Bengali comments. Only the real dev/test evaluation can show that.

---

## Hindi (`synth_hi.csv`)

**Intended use: training-only ablation. Never use these rows as dev, val or test data, or for model selection, threshold tuning or early stopping.** The shared rules at the top of this file apply.

### Generation protocol
- **Generator**: Claude (model `claude-opus-5-5`) running as a Claude Code subagent. **Date**: 2026-11-29.
- **Method**: the generator wrote all 300 comments from scratch in 6 batches of 50, about 17 per label in each batch. Each batch went into a scratch JSONL file first. An append script validated the whole batch before writing anything:
  - label set and allowed style tags
  - the `emoji` tag matches the text, and `code-mixed`/`romanized` rows contain Latin letters
  - 5–90 words, no empty or multi-line text, no exact duplicate text

  It then appended the batch to the CSV. After each batch the generator checked per-label statistics (length bands, Latin script, emoji, sarcasm, question, regional, religious, political, news-share, typo and romanized counts) and steered the next batch so that these surface features do not predict the label.
- **Post-hoc patch 1, keyword shortcut (same day, before handover)**: explicit climate terms (climate / global warming / ग्लोबल वार्मिंग / जलवायु) appeared in 19 FAVOUR, 45 AGAINST and 3 NONE rows. 30 rows were edited in place, and every label was kept:
  - 13 FAVOUR rows and 12 NONE rows got an explicit term. The NONE additions are stance-free (a school speech topic, a news line, a study question, an ad complaint).
  - 5 AGAINST rows had the term replaced with local framing.
  - Style tags were recomputed.
- **Shuffle**: rows were then shuffled (Python `random.Random(13)`) and ids were reassigned `synth_hi_0001`…`synth_hi_0300`, so the ids say nothing about batch or label order.
- **Blind second annotation**: a separate Claude subagent labelled all 300 rows blind, using only the guidelines below and the texts in a different random order with no labels or tags. Results:
  - It agreed on 300/300 rows (Cohen's kappa 1.0).
  - It marked 8 rows as low-confidence.
  - Caveat: the second annotator is the same model family working from the same guidelines. It is **not** independent human validation. The agreement shows the labels follow the guidelines consistently, and it also suggests these rows are cleaner and easier than real comments.
- **Post-hoc patch 2, clarity**: 6 of the 8 low-confidence rows (ids 0017, 0053, 0123, 0253, 0254, 0278) got one clause that makes the intended stance explicit, with the label unchanged. Rows 0042 and 0140 were kept as deliberate hard cases. The blind labels were collected before this patch.
- **Isolation**: the generator and the second annotator did not open, read or search any file under `data/external/aisome2026_test/`, or `data/processed/test_inputs.csv`, `test_en.csv`, `holdout*.csv` or `data/interim/aisome_test_inputs.csv`. No test comment was seen or imitated, and no text was copied from any dataset.
- **Content rules**: no real person's name is attached to an invented quote, and there are no slurs or URLs. Organisations (IMD, IPCC, WMO, UN, COP) appear only as things a commenter mentions. Numbers, "news" and facts inside comments are invented commenter speech, not verified facts.
- **Style target**: informal YouTube-comment Hindi. It is mostly Devanagari with natural English loanwords, some in Latin letters (`AC`, `global warming`, `government`), and 18 rows are fully Romanized Hindi. Regional contexts include:
  - Delhi, Lucknow, Patna and Rajasthan heat
  - Mumbai, Chennai and Guwahati rain or floods
  - Uttarakhand and Joshimath landslides and Sikkim glacial-lake floods
  - Bundelkhand and Marathwada drought
  - Himalayan glaciers, Ladakh snowfall, Odisha cyclones, Bihar Kosi floods
  - Delhi smog versus climate confusion
  - crop loss and monsoon shifts

  Some rows have deliberate typos (e.g. बड़ती, पर्यावरन, गिलेशियर).

### Label guidelines
- **FAVOUR**: agrees the problem is real or serious, urges action, blames humans, or worries about heat, floods or glacier melt as climate effects.
- **AGAINST**: denies or downplays it. Examples: a hoax, a natural cycle, a Western conspiracy, "it was always hot", "God controls the weather", mocking activists or scientists, putting development or jobs ahead of climate.
- **NONE**: unrelated or neutral. Examples: praise for the video or creator, spam, unrelated politics, questions without a stance, neutral restating of facts or news, jokes with no stance, off-topic religion or cricket.

### Boundary rules (one line per boundary type used; the hardest rows are tagged `boundary`)
1. **Weather complaint**: a heat, rain or storm complaint or report with no cause, no trend claim and no call to act → NONE. With a trend claim ("worse every year", "never seen this before"), a human cause or a call to act → FAVOUR.
2. **Pollution vs climate**: a pure smog or AQI complaint → NONE. Pollution framed as heating the planet or changing the weather → FAVOUR. Label the intended stance, even if the science is muddled.
3. **Blame vs conspiracy**: accepts the problem but blames rich countries, the government or industry → FAVOUR. Calls climate change itself a conspiracy, a business, or an excuse to stop India's growth → AGAINST.
4. **Development first**: "development, jobs or coal first, climate later" or "useless worry, not our priority" → AGAINST.
5. **Questions**: a genuine information-seeking question → NONE. A rhetorical dismissive question ("then why did it snow?") → AGAINST. A rhetorical concern question ("what will we leave our children?") → FAVOUR.
6. **Religion**: "God, fate or planets control the weather, humans can do nothing" or "the cure is devotion, not carbon cuts" → AGAINST. Nature-reverence used to urge protection, or to say humans harmed nature → FAVOUR. Devotional content unrelated to climate → NONE.
7. **Sarcasm** (`sarcasm` tag, 29 rows): label the intended meaning. Mocking deniers or complacency → FAVOUR. Mocking activists, scientists or the issue → AGAINST. Sarcasm about unrelated targets (ads, thumbnails, the comment section, luck) → NONE.
8. **Hypocrisy**: attacks activists' hypocrisy and dismisses the issue → AGAINST. Concedes that some activists are hypocritical or dramatic but affirms the problem → FAVOUR.
9. **Local cause**: says a local disaster is bad planning and calls climate change an excuse or irrelevant → AGAINST. Attributes rising local heat to human causes (trees cut, concrete) → FAVOUR.
10. **Fatalism**: "too late, coastal cities will drown" → FAVOUR, because it accepts the problem is serious.
11. **Undecided**: undecided, both-sides, or a neutral description of the debate → NONE.
12. **Praise**: praise for the video or creator alone, even on a climate video → NONE. Praise plus explicit agreement that the problem is real or serious → FAVOUR.
13. **News and facts**: restating news, forecasts, definitions, dates or statistics without evaluation → NONE. News plus explicit concern or dismissal → FAVOUR or AGAINST.
14. **Renewables as money**: solar or EV talk framed only as bills, subsidy or business, with no climate opinion → NONE.
15. **Anecdote**: "it was always this hot", "my village is unchanged", or "one good harvest" → AGAINST. An anecdote of unprecedented change ("never seen this in 40 years of farming") → FAVOUR.

### Style tags (`style` column, `|`-separated)
- **Automatic**:
  - Length, always first: `short` (≤15 words), `medium` (16–35) or `long` (≥36). A word is a whitespace token containing a Devanagari, Latin or digit character, so emoji-only tokens are not counted. These are the same bands as the Bengali set.
  - `code-mixed`: any Latin letter in a Devanagari row; recomputed after every edit.
- **Checked against the text**: `emoji`.
- **Manual**: `sarcasm`, `question`, `religious`, `political`, `regional`, `news-share`, `rant`, `typo`, `boundary` and `romanized` (Hindi in Latin script; these rows do not also get `code-mixed`).

### Measured statistics (validation run on the final file, 2026-11-29)
| | FAVOUR | AGAINST | NONE | all |
|---|---|---|---|---|
| rows | 100 | 100 | 100 | 300 |
| median words (IQR) | 29 (20.75–43.25) | 27.5 (20–45.25) | 25 (18–45) | 28 (19–45; min 6, max 84) |
| rows with Latin letters | 55% | 46% | 48% | 49.7% |
| rows with emoji | 20% | 21% | 22% | 21.0% |
| rows with an explicit climate keyword | 32 | 40 | 15 | 87 |
| short / medium / long | 20 / 45 / 35 | 19 / 47 / 34 | 19 / 42 / 39 | 58 / 134 / 108 |
| sarcasm / question / religious | 9 / 12 / 8 | 10 / 19 / 8 | 10 / 21 / 8 | 29 / 52 / 24 |
| regional / political / romanized | 25 / 12 / 6 | 22 / 14 / 6 | 20 / 12 / 6 | 67 / 38 / 18 |
| news-share / rant / typo | 8 / 8 / 7 | 9 / 10 / 8 | 11 / 11 / 8 | 28 / 29 / 23 |
| boundary | 15 | 22 | 24 | 61 |

Other checks on the final file:
- 300 unique ids `synth_hi_0001`…`synth_hi_0300` and 300 unique texts.
- Every text is 5–90 words, with no empty texts and no tab or newline characters.
- `lang` is `hi` and `source` is `synthetic-claude` throughout.
- 92.7% of rows have more Devanagari than Latin characters.
- 43 of the 100 NONE rows mention weather, heat, rain or climate neutrally, so topic words alone do not signal a stance.
- No near-duplicate pairs: the highest word 5-gram Jaccard between any two texts is 0.07.

### Known limitations
- **No human labels**: one model family wrote and second-checked every row, so the labels follow the guidelines above but have no human agreement figure. Before relying on the file, a Hindi speaker should spot-check a stratified sample (e.g. 10 per label, with `boundary` and `sarcasm` rows oversampled) and record the agreement.
- **Residual surface cues**:
  - NONE has fewer explicit climate keywords than the stance labels (15 vs 32/40 rows).
  - FAVOUR has fewer `question` rows (12 vs 19/21).
  - FAVOUR has slightly more Latin script (55% vs 46–48%).
  - FAVOUR is slightly longer (median 29 vs 25 for NONE).

  A keyword-only or length-only baseline on this file is a useful sanity check before reading anything into an ablation gain.
- **Distribution shift**: the rows are cleaner, more on-topic and probably longer (median 28 words) than real comment sections. Only 6% of rows are fully Romanized, and dialect coverage (Bhojpuri, Haryanvi, Marwari etc.) is minimal. Some short rows (e.g. "सच में डर लगता है, अगले 20 साल में क्या होगा?") get their stance from the assumed climate-video context, as real comments do. A gain from this file does not show a gain on real Hindi comments; only the real dev/test evaluation can show that.
