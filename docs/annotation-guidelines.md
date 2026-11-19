# Annotation guidelines: climate stance gold test set (Hindi + Bengali)

Version 0.1 (2026-11-17). Change the version and add a line to the changelog at the end
whenever a rule changes. Labels collected under different versions must not be pooled
without re-checking the affected items.

## 1. Why this set exists

No public Hindi or Bengali climate-stance dataset was found (see
`docs/research/2026-11-17-research-brief.md`). The only labelled data is the instructor's.
This small native-script gold set gives us an independent test of the final system. It is
**test data only**: it is never used for training, threshold tuning, fusion weights or model
selection. If it leaks into any of those, it stops being an unbiased test.

## 2. The task

For each comment, decide the author's stance toward one fixed claim:

> **"Climate change and global warming is a serious concern."**

Judge the claim as written: is the problem **real and serious**? Do not judge any particular
policy, government, country, scientist or video. Label what the author thinks, not what you
think, and not whether the author is factually right.

### Labels (exact spelling, upper case)

| Label | Use when the text expresses or clearly implies that... |
|---|---|
| `FAVOUR` | climate change / global warming is real **and** matters: worry, urgency, reports of harm attributed to it, calls to act, support for reducing it, criticism of inaction. |
| `AGAINST` | it is not real, not serious, exaggerated, a hoax, scam or "agenda", or nothing to worry about. |
| `NONE` | there is no stance on the claim you can recover from the text: off-topic, neutral facts, genuine questions, unclear, or not about climate at all. |

Use only these three strings in the `label` column. Do not write `NEUTRAL`, `FAVOR`, `pro`, etc.

### Two-step decision (matches the model's two stages)

1. **Relevance:** does the comment take a position on whether climate change is a serious
   concern? If no, or you cannot tell, label `NONE` and stop.
2. **Direction:** if yes, does it support the claim (`FAVOUR`) or reject it (`AGAINST`)?

When in doubt between a stance and `NONE`, choose `NONE`, give low confidence, and say why in
`notes`. Do not guess a direction.

## 3. Decision rules for hard cases

Each rule below has a short example. **Every example in this document is an illustrative
paraphrase drafted for this guide with an AI assistant. None is a real comment or a data
point. Never copy them into any dataset.** A fluent Hindi reader and a fluent Bengali reader
must check the examples for naturalness and correctness before annotators train on them
(status: not yet checked).

**R1. Sarcasm and irony.** Label the meaning the author intends, not the literal words. Use
sarcasm only when the text itself signals it: an exaggeration, a contradiction with the
obvious context, or markers such as "वाह", "हाँ हाँ", "😂" or "🙄". If you cannot tell which
side is being mocked, label `NONE`. Lower your confidence by one step and tag `sarcasm`.

- *Illustrative:* "वाह, 48 डिग्री में भी कुछ लोग कहेंगे कि ग्लोबल वार्मिंग नहीं है।" (Wow, even at
  48 degrees some people will say there is no global warming.) The author mocks deniers, so this is `FAVOUR`.
- *Illustrative:* "হ্যাঁ হ্যাঁ, কালকেই তো পৃথিবী ডুবে যাবে 🙄" (Yes yes, the world will drown
  tomorrow 🙄.) This mocks alarm about climate, so it is `AGAINST` if the surrounding comment
  or the video topic makes the climate reference clear. Otherwise it is `NONE`.

**R2. Questions.** A genuine request for information is `NONE`. A rhetorical question that
presupposes an answer gets the stance of that answer. Tag `question`.

- *Illustrative:* "ग्लोबल वार्मिंग से बारिश कम होती है क्या?" (Does global warming reduce rain?)
  This is a genuine question, so it is `NONE`.
- *Illustrative:* "এখনও কারও সন্দেহ আছে যে আবহাওয়া খারাপ হচ্ছে?" (Does anyone still doubt the
  weather is getting worse?) This is rhetorical and presupposes the problem is real, so it is `FAVOUR`.

**R3. Off-topic.** Comments about the video, audio, presenter, channel, other news or
unrelated politics, plus greetings, "first", spam, links, and emoji-only or tag-only
comments, are all `NONE`. Weather talk with no link to climate change or long-term
warming ("आज बहुत गर्मी है", it is very hot today) is also `NONE`. Local air pollution or
smog on its own is `NONE` unless the author connects it to climate or warming. Tag `pollution-only`.

- *Illustrative:* "ভিডিওটা কোন ক্যামেরায় তোলা?" (Which camera was this video shot on?) This is `NONE`.

**R4. Mixed comments.** Label the author's own final position. When the author criticises the
video or a person but accepts the problem, the label is `FAVOUR`. When the author reports
other people's views, label the author's own view, not the quoted one. If the author is
genuinely balanced or undecided, label `NONE` and tag `mixed`.

- *Illustrative:* "जलवायु परिवर्तन असली है, पर यह वीडियो बहुत बढ़ा-चढ़ाकर बता रहा है।" (Climate
  change is real, but this video exaggerates a lot.) This is `FAVOUR`.

**R5. Blaming governments or countries vs denying the problem.** Blaming someone for causing
the problem or for failing to act **accepts the problem**, so it is `FAVOUR`. Calling the problem
itself a lie, scam or foreign agenda is `AGAINST`. Opposing a specific policy (a tax, a ban,
a summit) is **not** `AGAINST` by itself. It is `NONE` unless the author also dismisses the
problem (`AGAINST`) or calls it serious (`FAVOUR`). Tag `policy` or `blame`.

- *Illustrative:* "सरकार गर्मी और सूखे पर कुछ नहीं कर रही, लोग मर रहे हैं।" (The government is
  doing nothing about heat and drought, people are dying.) This is `FAVOUR`.
- *Illustrative:* "এই জলবায়ু সংকট পশ্চিমের বানানো গল্প, আমাদের উন্নয়ন আটকানোর জন্য।" (This
  climate crisis is a story made up by the West to stop our development.) This is `AGAINST`.

**R6. Religious or fatalistic statements.** Label by the attitude to seriousness, not by the
explanation given. If the comment refers to long-term warming or a changing climate and treats
it as real and grave, label `FAVOUR` even when the cause given is divine or the age (for example
"कलियुग", the dark age). A single event (one flood, one heatwave) given a religious explanation,
with no reference to a changing climate, falls under R3 and is `NONE`. If religion or fate is used to
dismiss concern ("God will take care, nothing to worry about", "humans cannot change the
weather"), label `AGAINST`. A prayer or blessing with no evaluation is `NONE`. Tag `religious`.

- *Illustrative:* "भगवान सबकी रक्षा करे।" (May God protect everyone.) This is `NONE`.
- *Illustrative:* "সব উপরওয়ালার হাতে, এসব নিয়ে চিন্তা করে লাভ নেই।" (Everything is in God's
  hands, no point worrying about this.) This is `AGAINST`.

**R7. Code-mixed and Romanized text.** Apply the same rules whatever the script. Set `lang`
to the comment's main language (`hi` or `bn`). If the script is Latin or the text mixes in
English, add the tag `romanized` or `code-mixed` so these items can be analysed separately.
The gold set is meant to be native-script, so keep Romanized items in a separate count. If
you cannot read a comment with confidence (for example the wrong language, or a dialect you
do not know), label `NONE`, set confidence 1 and tag `cannot-read`. A fluent annotator then
re-labels it at adjudication.

- *Illustrative:* "Climate change ekdum real hai bhai, har saal garmi badh rahi hai." (Climate
  change is totally real, brother, the heat rises every year.) This is `FAVOUR`, tagged `romanized` and `code-mixed`.

**R8. Natural-cycle claims.** "It is just a natural cycle, nothing to worry about" dismisses
concern, so it is `AGAINST`. "It is partly natural, but it is still dangerous" is `FAVOUR`. A claim
about cause with no evaluation of seriousness is `NONE`.

**R9. Do not use outside knowledge of the commenter.** Use only the comment text and, when a
rule says so, the video's topic. Do not look up the user, the channel or other comments.

## 4. Annotation file format

Fill a copy of `data/annotation_template.csv`, one file per annotator per batch. Save it as
UTF-8. Excel's "CSV UTF-8" is fine, since the loader reads `utf-8-sig`. Each row covers one item for one
annotator, so the same `id` appears once in each annotator's file.

| Column | Content |
|---|---|
| `id` | Opaque item id, shared across annotators. No usernames, channel ids or URLs. |
| `text` | The comment text exactly as given. Do not correct spelling or script. |
| `lang` | `hi` or `bn` (lower case): the main language of the comment. |
| `annotator` | Your short code (for example `A1`). Never use a real name or roll number. |
| `label` | `FAVOUR`, `AGAINST` or `NONE`. |
| `confidence` | `1` = guess, `2` = fairly sure, `3` = certain. |
| `notes` | Tags from section 3, separated by `;` (`sarcasm; question; mixed; policy; blame; religious; pollution-only; romanized; code-mixed; cannot-read; context-needed`), plus a short reason if useful. |

The **adjudicated gold file** is a separate file with one row per `id` (columns `id, text,
lang, label`) and labels in the exact canonical spelling. The per-annotator files are not
gold. Do not rely on the loader to catch a mix-up: `stance.data.load_comments` accepts a
single annotator's file without error (its ids are unique within the file; the extra
columns are dropped). It only rejects a file that combines several annotators' rows,
because the ids then repeat. Keep gold and per-annotator files clearly named and apart.

## 5. Procedure

1. **Annotators.** Use at least two independent annotators per language, fluent readers of
   that language and script. Each one reads this document and labels the illustrative
   examples above before starting. Those examples are practice only and are not scored.
2. **Blinding.** Annotators work independently. They do not discuss items, see each other's
   labels, see model predictions, or see any label the item may carry in the instructor data.
   Do not pre-label items with a model, because that biases annotators toward the model.
3. **Item pool.** Remove exact and normalised duplicates of anything in the instructor's train
   or validation data before sampling, so the gold set cannot overlap training data. Record
   how the items were sampled and how many were removed.
4. **Pilot round.** Use a small batch per language (the size is a team choice; record it). Both
   annotators label every item. Compute agreement on the **pre-discussion** labels with
   `stance.agreement.agreement(a, b, cfg.labels)`, once per language and once overall. Cohen's
   kappa is defined for two raters, so if the Hindi and Bengali annotators are different
   people, the overall figure pools different rater pairs: report it as descriptive only, and
   gate on the per-language figures. Pass labels through `stance.labels.canonical` first. Items that either annotator tagged
   `cannot-read` are left out of the kappa computation. Report how many were left out, and
   have a fluent reader re-label them before adjudication.
5. **Gate.** The target is **Cohen's kappa >= 0.6 in each language**. This threshold is a
   project decision, not an external standard. If a language falls short, discuss the
   disagreements and revise the rules here (bump the version, log the change), then run a new
   pilot on **fresh items**. Re-scoring the same items after discussion overstates agreement.
   If kappa is still below 0.6 after three pilot rounds, stop and raise it with the mentor.
   Do not use that language's set as gold without a stated caveat.
6. **Main round.** After the gate passes, both annotators label every gold item independently.
   Report kappa on these pre-adjudication labels too.
7. **Disagreement resolution.** For each item the annotators disagree on, the two annotators
   first discuss it, citing the rule number. If they still disagree, a third person (another
   team member or the mentor) decides using this document. Record both original labels, the
   final label, who decided and which rule applied. Items that the rules cannot settle are
   labelled `NONE` with the tag `context-needed`, or excluded. Report every exclusion with its
   count and reason, and never drop items silently.
8. **Freeze.** Once adjudicated, the gold file is frozen and fingerprinted (hash plus row
   count). From then on, rules change only before any model is scored on the set. A change
   made after seeing model errors on the gold set turns it into a tuning set.

## 6. Reporting agreement

Report these for each language and overall (the overall figure is descriptive only when the
languages have different annotators; see section 5, step 4):
- `n`
- `cohen_kappa`
- `percent_agreement`
- `expected_agreement`
- both annotators' `label_counts`
- the confusion matrix between annotators (rows are annotator a, columns are annotator b)

Kappa alone can mislead. Kappa is undefined when both annotators use a single label for
everything, and the function then returns `None`. Kappa also depends on how often each
label occurs (prevalence): when one label such as `NONE` dominates, chance agreement is
high, and kappa can be low even though raw agreement is high. The Wikipedia article on
Cohen's kappa (https://en.wikipedia.org/wiki/Cohen%27s_kappa) notes that "kappas are higher
when codes are equiprobable" and that κ "tends to underestimate the agreement on the rare
category". That is why raw agreement and the label counts are always reported next to it.
The same article reports the Landis and Koch (1977) bands, under which 0.61 to 0.80 counts
as "substantial", and adds that these bands are "by no means universally accepted". Our
0.6 target is a working threshold, not a guarantee of quality. With a small pilot, kappa
is also noisy, so always report `n`.

## Changelog

- 0.1 (2026-11-17): first version. Not yet piloted.
