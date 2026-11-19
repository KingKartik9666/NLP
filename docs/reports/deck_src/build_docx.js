// Builds the Project Report and Progress Report (.docx). Every score is read from
// facts.json (aggregated from ml_pipeline/runs.jsonl) or ml_pipeline/final_test.json.
const fs = require("fs");
const path = require("path");
const D = require("docx");
const {
  Document, Packer, Paragraph, TextRun, HeadingLevel, AlignmentType, Table, TableRow, TableCell,
  WidthType, ShadingType, BorderStyle, ImageRun, ExternalHyperlink, Footer, Header, PageNumber,
  LevelFormat, TableOfContents, PageBreak,
} = D;

const SCR = process.argv[2];             // scratchpad dir
const OUTDIR = process.argv[3];          // output dir
const FIG = path.join(SCR, "docx", "fig");
const F = JSON.parse(fs.readFileSync(path.join(SCR, "deck", "facts.json"), "utf8"));
const FT = JSON.parse(fs.readFileSync("K:/NLP/ml_pipeline/final_test.json", "utf8"));
const PF = "K:/NLP/ml_pipeline/figures";
const C = F.configs;

// ---------- numbers ----------
const f3 = (v) => v.toFixed(3);
const f2 = (v) => v.toFixed(2);
const ms = (a) => (a.sd == null ? f3(a.mean) : `${f3(a.mean)} ± ${f3(a.sd)}`);
const ID = { maj: "8f9c7267e47b", tfTT: "1699911b2e01", tfTest: "721954ff1239", mbert: "83fb4a6df2ba", xlmr: "11c2ecb715be", muril: "ff7f9d4f946c" };
const enOnly = {};
for (const [k, c] of Object.entries(C)) if (/_en_only/.test(c.name) && c.dev_langs.hi) enOnly[c.name.split("_")[0]] = k;
const mu = C[ID.muril], xl = C[ID.xlmr], mb = C[ID.mbert], tf = C[ID.tfTT];
const muE = C[enOnly.muril], xlE = C[enOnly.xlmr], mbE = C[enOnly.mbert];
const H = FT.holdout.all;
const W = FT.winner;
const TC = FT.test_prediction_counts;
const nRuns = F.n_runs;
const nCfg = Object.keys(C).length;
const nEnc = Object.values(C).filter((c) => !/^(tfidf|majority)/.test(c.name)).reduce((a, c) => a + c.seeds.length, 0);
// classes whose recall drops by more than 0.05 when translated training data is added
const drops = (a, b) => ["FAVOUR", "AGAINST", "NONE"].filter((k) => a.recall[k].mean - b.recall[k].mean < -0.05).map((k) => `${k} ${f2(b.recall[k].mean)} to ${f2(a.recall[k].mean)}`).join(", ");

// ---------- style helpers ----------
const INK = "1B2A2F", TEAL = "0F3B3A", MUTED = "5E6E7A", LINE = "B9DCCF", HEAD_FILL = "0F3B3A", ALT = "EDF4F1";
const PAGE_W = 11906, MARGIN = 1134; // A4, 2 cm margins
const CONTENT_W = PAGE_W - 2 * MARGIN; // 9638 DXA

const run = (t, o = {}) => new TextRun({ text: t, ...o });
const link = (t, url, size) => new ExternalHyperlink({ link: url, children: [new TextRun({ text: t, style: "Hyperlink", size })] });
const toRuns = (x) => (typeof x === "string" ? [run(x)] : x);
const P = (x, o = {}) => new Paragraph({ children: toRuns(x), spacing: { after: 120, line: 288 }, ...o });
const H1 = (t) => new Paragraph({ heading: HeadingLevel.HEADING_1, children: [run(t)] });
const H2 = (t) => new Paragraph({ heading: HeadingLevel.HEADING_2, children: [run(t)] });
const H3 = (t) => new Paragraph({ heading: HeadingLevel.HEADING_3, children: [run(t)] });
const bullets = (items) => items.map((x) => new Paragraph({ children: toRuns(x), numbering: { reference: "bul", level: 0 }, spacing: { after: 60, line: 276 } }));
let numRef = 0;
const numbered = (items) => { const ref = "num" + (numRef++); NUMS.push(ref); return items.map((x) => new Paragraph({ children: toRuns(x), numbering: { reference: ref, level: 0 }, spacing: { after: 60, line: 276 } })); };
const NUMS = [];
const B = (t) => run(t, { bold: true });

let figN = 0, tabN = 0;
function caption(kind, text) {
  return new Paragraph({ children: [run(`${kind}. `, { bold: true, color: TEAL }), run(text, { color: MUTED })], spacing: { before: 60, after: 200 }, keepLines: true });
}
function figure(file, wIn, text) {
  const buf = fs.readFileSync(file);
  // read PNG size from header
  const pw = buf.readUInt32BE(16), ph = buf.readUInt32BE(20);
  const wPx = Math.round(wIn * 96), hPx = Math.round(wPx * ph / pw);
  figN += 1;
  return [
    new Paragraph({ alignment: AlignmentType.CENTER, keepNext: true, spacing: { before: 120, after: 60 }, children: [new ImageRun({ type: "png", data: buf, transformation: { width: wPx, height: hPx }, altText: { title: `Figure ${figN}`, description: text, name: `figure${figN}` } })] }),
    caption(`Figure ${figN}`, text),
  ];
}
const border = { style: BorderStyle.SINGLE, size: 4, color: LINE };
const borders = { top: border, bottom: border, left: border, right: border };
function table(headers, rows, widths, opts = {}) {
  const total = widths.reduce((a, b) => a + b, 0);
  tabN += 1;
  const cell = (content, w, hdr, i, bold, align) => new TableCell({
    borders, width: { size: w, type: WidthType.DXA },
    shading: hdr ? { fill: HEAD_FILL, type: ShadingType.CLEAR, color: "auto" } : (opts.zebra && i % 2 === 1 ? { fill: ALT, type: ShadingType.CLEAR, color: "auto" } : undefined),
    margins: { top: 60, bottom: 60, left: 100, right: 100 },
    children: [new Paragraph({ alignment: align || AlignmentType.LEFT, children: (typeof content === "string" ? [run(content, { bold: hdr || bold, color: hdr ? "FFFFFF" : INK, size: opts.size || 19 })] : typeof content === "function" ? content(opts.size || 19) : content) })],
  });
  const hl = opts.highlight || -1;
  const t = new Table({
    width: { size: total, type: WidthType.DXA }, columnWidths: widths,
    rows: [
      new TableRow({ tableHeader: true, cantSplit: true, children: headers.map((h, j) => cell(h, widths[j], true, 0, true, opts.align && opts.align[j])) }),
      ...rows.map((r, i) => new TableRow({ cantSplit: true, children: r.map((c, j) => cell(c, widths[j], false, i, i === hl, opts.align && opts.align[j])) })),
    ],
  });
  return [t, caption(`Table ${tabN}`, opts.caption || "")];
}
const lk = (t, url) => (sz) => [link(t, url, sz)];
const nb = (t) => t.replace(/-/g, "‑");
const bold = (t) => (sz) => [run(t, { bold: true, size: sz })];
const C_ = AlignmentType.CENTER, L_ = AlignmentType.LEFT;

// ---------- shared content ----------
const DATASETS_ROWS = [
  [(sz) => [run("GWSD", { bold: true, size: sz }), run(" (Luo et al., 2020) [1]", { size: sz })], lk("github.com/yiweiluo/GWStance", "https://github.com/yiweiluo/GWStance"), "English news sentences", "2,040", "Train, dev, holdout", "Public repository, no licence file; research use, no redistribution"],
  [(sz) => [run("SemEval-2016 Task 6", { bold: true, size: sz }), run(", climate target (Mohammad et al., 2016) [2]", { size: sz })], lk("alt.qcri.org/semeval2016/task6", "https://alt.qcri.org/semeval2016/task6/"), "English tweets", "563", "Train, dev, holdout", (sz) => [run("Free for research under NRC Canada ", { size: sz }), link("terms", "http://www.saifmohammad.com/WebPages/StanceDataset.htm", sz), run("; no redistribution", { size: sz })]],
  [(sz) => [run("AISoMe @ FIRE 2026", { bold: true, size: sz }), run(" test inputs [3]", { size: sz })], lk(nb("github.com/treysarkar/AISOME-FIRE-2026"), "https://github.com/treysarkar/AISOME-FIRE-2026"), "Hindi and Bengali YouTube comments", "500 + 500, unlabelled", "Final prediction only", "Public repository, no licence file; research use, no redistribution"],
];
const MODELS_ROWS = [
  [bold("MuRIL-base"), lk(nb("google/muril-base-cased"), "https://huggingface.co/google/muril-base-cased"), "238M", "Apache-2.0", "No", "Encoder, fine-tuned (17 Indian languages)"],
  [bold("XLM-RoBERTa-base"), lk(nb("FacebookAI/xlm-roberta-base"), "https://huggingface.co/FacebookAI/xlm-roberta-base"), "278M", "MIT", "No", "Encoder, fine-tuned (100 languages)"],
  [bold("mBERT, cased"), lk(nb("google-bert/bert-base-multilingual-cased"), "https://huggingface.co/google-bert/bert-base-multilingual-cased"), "178M", "Apache-2.0", "No", "Encoder, fine-tuned (104 languages)"],
  [bold("IndicTrans2 en→Indic, distilled"), lk(nb("ai4bharat/indictrans2-en-indic-dist-200M"), "https://huggingface.co/ai4bharat/indictrans2-en-indic-dist-200M"), "275M", "MIT", "Yes, auto-approved", "Translate English train, dev, holdout to Hindi and Bengali"],
  [bold("IndicTrans2 Indic→en, distilled"), lk(nb("ai4bharat/indictrans2-indic-en-dist-200M"), "https://huggingface.co/ai4bharat/indictrans2-indic-en-dist-200M"), "228M", "MIT", "Yes, auto-approved", "Translate test comments to English (TF-IDF translate-test baseline)"],
];
const REFS = [
  ["Luo, Y., Card, D. and Jurafsky, D. (2020). Detecting Stance in Media On Global Warming. Findings of EMNLP 2020, pp. 3296–3315.", "https://aclanthology.org/2020.findings-emnlp.296"],
  ["Mohammad, S., Kiritchenko, S., Sobhani, P., Zhu, X. and Cherry, C. (2016). SemEval-2016 Task 6: Detecting Stance in Tweets. SemEval-2016, pp. 31–41.", "https://aclanthology.org/S16-1003/"],
  ["AISoMe: Artificial Intelligence on Social Media, track at FIRE 2026. Track site; test data at https://github.com/treysarkar/AISOME-FIRE-2026.", "https://aisome2026.my.canva.site/"],
  ["Khanuja, S. et al. (2021). MuRIL: Multilingual Representations for Indian Languages. arXiv:2103.10730.", "https://arxiv.org/abs/2103.10730"],
  ["Conneau, A. et al. (2020). Unsupervised Cross-lingual Representation Learning at Scale. ACL 2020. arXiv:1911.02116.", "https://arxiv.org/abs/1911.02116"],
  ["Devlin, J., Chang, M.-W., Lee, K. and Toutanova, K. (2019). BERT: Pre-training of Deep Bidirectional Transformers for Language Understanding. NAACL 2019. arXiv:1810.04805.", "https://arxiv.org/abs/1810.04805"],
  ["Gala, J. et al. (2023). IndicTrans2: Towards High-Quality and Accessible Machine Translation Models for all 22 Scheduled Indian Languages. TMLR. arXiv:2305.16307.", "https://arxiv.org/abs/2305.16307"],
  ["Wasi, A. T., Faisal, W., Ahmad, T., Rahman, A. and Islam, M. R. (2024). Dhoroni: A Multi-Perspective Bengali Climate Change and Environmental News Dataset. Zenodo (inspected, not used).", "https://doi.org/10.5281/zenodo.13695110"],
];
const refList = (numberedRefs = true) => REFS.map(([t, u], i) => new Paragraph({ spacing: { after: 100, line: 276 }, indent: { left: 420, hanging: 420 }, children: [run(numberedRefs ? `[${i + 1}]  ${t} ` : `${t} `), link(u, u)] }));

function devRows() {
  const L = (c, k) => (c.lang[k] ? f3(c.lang[k].mean) : "–");
  const rec = (c) => `${f2(c.recall.FAVOUR.mean)} / ${f2(c.recall.AGAINST.mean)} / ${f2(c.recall.NONE.mean)}`;
  const det = (c) => c.name.startsWith("tfidf");
  const r = (label, c) => [label, det(c) ? "1*" : String(c.seeds.length), det(c) ? f3(c.macro_f1.mean) : ms(c.macro_f1), L(c, "en"), L(c, "hi"), L(c, "bn"), rec(c), f3(c.bal_acc.mean)];
  return [
    r("Majority class", C[ID.maj]),
    r("TF-IDF + SVM, translate-test (hi/bn dev only)", C[ID.tfTest]),
    r("TF-IDF + SVM, translate-train", tf),
    r("mBERT, translate-train", mb),
    r("XLM-R, translate-train", xl),
    r("MuRIL, translate-train", mu),
    r("mBERT, English only", mbE),
    r("XLM-R, English only", xlE),
    r("MuRIL, English only", muE),
  ];
}
const DEV_HDR = ["Configuration", "Seeds", "Macro-F1", "en", "hi", "bn", "Recall F / A / N", "Bal. acc."];
const DEV_W = [3488, 600, 1250, 650, 650, 650, 1550, 800];
const DEV_AL = [L_, C_, C_, C_, C_, C_, C_, C_];

function holdoutLangRows() {
  const r = (n, x) => [n, f3(x.macro_f1), f3(x.balanced_accuracy), f3(x.accuracy), String(x.support)];
  return [r("All languages", H), r("English", H.per_language.en), r("Hindi (machine-translated)", H.per_language.hi), r("Bengali (machine-translated)", H.per_language.bn)];
}
function holdoutClassRows() {
  return ["FAVOUR", "AGAINST", "NONE"].map((c) => [c, f2(H.per_class[c].precision), f2(H.per_class[c].recall), f2(H.per_class[c].f1), String(H.per_class[c].support)]);
}

// ---------- document scaffolding ----------
function makeDoc(title, sections) {
  return new Document({
    creator: "CSET 346 NLP project team", title,
    description: "Indic Climate-Stance Detector",
    features: { updateFields: false },
    styles: {
      default: { document: { run: { font: "Calibri", size: 22, color: INK } } },
      paragraphStyles: [
        { id: "Title", name: "Title", basedOn: "Normal", run: { font: "Cambria", size: 52, bold: true, color: TEAL }, paragraph: { spacing: { before: 0, after: 160 } } },
        { id: "Heading1", name: "Heading 1", basedOn: "Normal", next: "Normal", quickFormat: true, run: { font: "Cambria", size: 32, bold: true, color: TEAL }, paragraph: { spacing: { before: 360, after: 140 }, keepNext: true, keepLines: true, outlineLevel: 0 } },
        { id: "Heading2", name: "Heading 2", basedOn: "Normal", next: "Normal", quickFormat: true, run: { font: "Cambria", size: 26, bold: true, color: TEAL }, paragraph: { spacing: { before: 240, after: 100 }, keepNext: true, keepLines: true, outlineLevel: 1 } },
        { id: "Heading3", name: "Heading 3", basedOn: "Normal", next: "Normal", quickFormat: true, run: { font: "Calibri", size: 22, bold: true, color: TEAL }, paragraph: { spacing: { before: 180, after: 80 }, keepNext: true, keepLines: true, outlineLevel: 2 } },
      ],
    },
    numbering: {
      config: [
        { reference: "bul", levels: [{ level: 0, format: LevelFormat.BULLET, text: "•", alignment: AlignmentType.LEFT, style: { paragraph: { indent: { left: 420, hanging: 260 } } } }] },
        ...NUMS.map((ref) => ({ reference: ref, levels: [{ level: 0, format: LevelFormat.DECIMAL, text: "%1.", alignment: AlignmentType.LEFT, style: { paragraph: { indent: { left: 420, hanging: 300 } } } }] })),
      ],
    },
    sections: sections.map((s) => ({
      properties: { page: { size: { width: PAGE_W, height: 16838 }, margin: { top: MARGIN, bottom: MARGIN, left: MARGIN, right: MARGIN } }, titlePage: !!s.titlePage },
      headers: { default: new Header({ children: [new Paragraph({ alignment: AlignmentType.RIGHT, children: [run(`Indic Climate-Stance Detector  |  ${title}`, { size: 16, color: MUTED })] })] }) },
      footers: { default: new Footer({ children: [new Paragraph({ alignment: AlignmentType.CENTER, children: [run("Page ", { size: 16, color: MUTED }), new TextRun({ children: [PageNumber.CURRENT], size: 16, color: MUTED })] })] }) },
      children: s.children,
    })),
  });
}
function titleBlock(title, subtitle) {
  return [
    new Paragraph({ spacing: { before: 2400 } }),
    new Paragraph({ style: "Title", children: [run("Indic Climate-Stance Detector")] }),
    new Paragraph({ spacing: { after: 120 }, children: [run(title, { font: "Cambria", size: 34, color: "1F8A70" })] }),
    new Paragraph({ spacing: { after: 600 }, children: [run(subtitle, { size: 24, color: MUTED })] }),
    new Paragraph({ border: { bottom: { style: BorderStyle.SINGLE, size: 6, color: LINE, space: 1 } }, spacing: { after: 240 } }),
    P([B("Course: "), run("CSET 346 Natural Language Processing, project PJ01")]),
    P([B("Mentor: "), run("Dr. Supriya Chanda")]),
    P([B("Date: "), run("19 November 2026")]),
    P([B("Status: "), run(`results as of 19 Nov 2026, 05:26 IST; ${nRuns} logged runs (${nEnc} encoder fine-tuning, ${nRuns - nEnc} baseline) across ${nCfg} configurations; holdout scored once`)]),
  ];
}

// =====================================================================
// PROJECT REPORT
// =====================================================================
figN = 0; tabN = 0;
const gainMu = mu.macro_f1.mean - muE.macro_f1.mean, gainXl = xl.macro_f1.mean - xlE.macro_f1.mean, gainMb = mb.macro_f1.mean - mbE.macro_f1.mean;
const proj = [];
proj.push(...titleBlock("Project Report", "Stance detection for Hindi and Bengali YouTube comments toward a climate-change claim, using only public data and models"));
proj.push(new Paragraph({ children: [new PageBreak()] }));
proj.push(H1("Abstract"));
proj.push(P(`We built a three-way stance classifier (FAVOUR, AGAINST, NONE) for Hindi and Bengali YouTube comments toward the claim “Climate change and global warming is a serious concern.” We found no openly accessible Hindi or Bengali comments labelled for this claim, so we use 2,603 public English news sentences and tweets (GWSD and SemEval-2016 Task 6), training on 2,233 and holding out 369 for development and a frozen holdout, and transfer across languages. We fine-tune three multilingual encoders, MuRIL, XLM-R and mBERT, on the English data plus IndicTrans2 machine translations into Hindi and Bengali, and compare them with majority-class and TF-IDF + linear SVM baselines over three random seeds.`));
proj.push(P(`MuRIL is selected by our pre-registered rule, with mean dev Macro-F1 ${ms(mu.macro_f1)} against ${f3(tf.macro_f1.mean)} for TF-IDF; its lead over XLM-R (${f3(mu.macro_f1.mean - xl.macro_f1.mean)}) is about one seed standard deviation. Adding translated training data raises MuRIL's dev Macro-F1 by ${f3(gainMu)} over English-only training, though it lowers NONE recall. Scored once on a frozen holdout set, the selected model reaches Macro-F1 ${f3(H.macro_f1)} (English ${f3(H.per_language.en.macro_f1)}, Hindi ${f3(H.per_language.hi.macro_f1)}, Bengali ${f3(H.per_language.bn.macro_f1)}). Hindi and Bengali dev and holdout rows are machine translations, so these scores likely overstate performance on real comments; predictions for the 1,000 AISoMe test comments await official scoring. Every dataset and model used is publicly available.`));
proj.push(new Paragraph({ children: [new PageBreak()] }));
proj.push(new Paragraph({ spacing: { before: 0, after: 140 }, children: [run("Contents", { font: "Cambria", size: 32, bold: true, color: TEAL })] }));
proj.push(new TableOfContents("Contents", { hyperlink: true, headingStyleRange: "1-2" }));
proj.push(new Paragraph({ children: [new PageBreak()] }));

proj.push(H1("1. Introduction"));
proj.push(P("Most labelled stance data about climate change is in English. Hindi and Bengali are widely used on Indian social media, yet our search found no openly accessible dataset of Hindi or Bengali comments labelled for stance toward a climate-change claim (one gated candidate, aiinstituteid/Climate-Stance-Detection, needs manual approval and was not inspected). This project asks a practical question: how well can a classifier trained only on public English data label the stance of Hindi and Bengali YouTube comments?"));
proj.push(P("The intended users are researchers and analysts who study climate discourse in Indian-language social media, and participants in the AISoMe shared task at FIRE 2026, which poses this exact task. Success is measured by 3-class Macro-F1, reported per language and per class against two baselines."));
proj.push(P([B("Contributions.")]));
proj.push(...bullets([
  "A reproducible, modular pipeline from raw public data to submission files, with typed configuration, a run log and 342 passing unit tests.",
  "A comparison of three multilingual encoders and two baselines over three seeds, reported per language (English, Hindi, Bengali) and per class.",
  "An ablation that measures how much machine-translated training data helps each encoder.",
  "A pre-registered model-selection rule and a single, guarded evaluation on a frozen holdout set.",
  "A data and model availability record: every resource used is public, with its licence or terms checked on the primary page.",
]));

proj.push(H1("2. Background and related work"));
proj.push(P([B("Stance detection. "), run("SemEval-2016 Task 6 [2] defined tweet-level stance (FAVOR, AGAINST, NONE) toward fixed targets, one of which is “Climate Change is a Real Concern”. Luo, Card and Jurafsky [1] released GWSD, English news sentences labelled for stance toward the claim that global warming is a serious concern.")]));
proj.push(P([B("Multilingual encoders. "), run("mBERT [6] is pre-trained on Wikipedia in 104 languages. XLM-R [5] is pre-trained on filtered CommonCrawl text in 100 languages. MuRIL [4] is a BERT-base model pre-trained on 17 Indian languages and their transliterated forms. All three can be fine-tuned on one language and applied to another (cross-lingual transfer).")]));
proj.push(P([B("Translation-based transfer. "), run("Two standard alternatives are translate-train (translate the labelled training data into the target languages) and translate-test (translate test inputs into the training language). We use IndicTrans2 [7], an open translation model family for the 22 scheduled Indian languages, in its distilled 200M versions.")]));
proj.push(P([B("This task. "), run("The AISoMe track at FIRE 2026 [3] asks for FAVOUR / AGAINST / NONE labels on Hindi and Bengali YouTube comments and names GWSD and the SemEval-2016 climate target as training data. A third-party Hugging Face model card for the same claim exists ("), link("huggingface.co/Aakash25-11-04/Climate_Stance_Indic", "https://huggingface.co/Aakash25-11-04/Climate_Stance_Indic"), run("); we cite it as related work only and use none of its code, data or numbers.")]));

proj.push(H1("3. Problem definition"));
proj.push(P("The input is the text of one comment; no metadata is available. The output is one of three labels describing the comment's stance toward the fixed claim."));
proj.push(...table(["Label", "Meaning"], [
  ["FAVOUR", "The comment agrees that climate change is a serious concern (pro)."],
  ["AGAINST", "The comment disagrees: denial, doubt or dismissal (anti)."],
  ["NONE", "The comment is neutral or unrelated to the claim."],
], [1800, 7838], { caption: "Label scheme. Counting off-topic comments as NONE is our assumption; the organisers do not specify it." }));
proj.push(P("The primary metric is Macro-F1 over the three classes, which weights the rare AGAINST class equally with the others. We also report per-class precision, recall and F1, balanced accuracy (mean per-class recall), plain accuracy, confusion matrices and a per-language breakdown."));

proj.push(H1("4. Data"));
proj.push(H2("4.1 Sources"));
proj.push(P("We use three public datasets and collect no private data. All three download without a login; none carries an open licence, so we use them for research only and redistribute neither the data nor our translations."));
proj.push(...table(["Dataset", "Public source", "Language, domain", "Rows used", "Role", "Licence or terms"], DATASETS_ROWS, [2050, 1950, 1350, 1000, 1150, 2138], { caption: "Datasets. Row counts are after cleaning and de-duplication.", size: 18 }));
proj.push(H2("4.2 Preparation"));
proj.push(...bullets([
  "GWSD: dropped 250 screening rows that have no gold label; the gold label is the argmax of the authors' modelled probabilities (Luo et al., section 3.4). SemEval: kept only the climate target (training IDs 614–1008 and 169 test-gold rows) and stripped the #SemST marker hashtag.",
  "De-duplication removed 11 rows (2 of them conflicting-label copies), leaving 2,603 English rows: GWSD 2,040 and SemEval 563.",
  "Encoding repair: one cleaning function (stance.normalize.clean_text) is applied identically to training and test text. It changed 69 English rows and 26 test comments (13 Hindi, 13 Bengali), repairing or stripping encoding damage, and deleted no rows.",
  "Target-derived columns (vote counts, modelled probabilities) are kept in a separate audit file and never used as features.",
]));
proj.push(H2("4.3 Train, development and holdout split"));
proj.push(P("The training pool is GWSD's non-held-out sentences plus SemEval training tweets. The held-out pool (GWSD's 200 held-out sentences plus 169 SemEval test-gold tweets) is halved into dev and holdout, stratified by label and source with seed 42. One near-duplicate pair that straddled the split was resolved by removing the training copy. Ids, groups, normalised texts and near-duplicate keys are disjoint across splits."));
proj.push(...table(["Split", "GWSD (F / A / N)", "SemEval (F / A / N)", "Total", "FAVOUR", "AGAINST", "NONE"], [
  ["Train", "697 / 356 / 786", "211 / 15 / 168", "2,233", "40.7%", "16.6%", "42.7%"],
  ["Dev", "38 / 20 / 42", "62 / 5 / 18", "185", "54.1%", "13.5%", "32.4%"],
  ["Holdout", "38 / 19 / 43", "61 / 6 / 17", "184", "53.8%", "13.6%", "32.6%"],
], [1100, 1900, 1900, 900, 1280, 1280, 1278], { caption: "Split sizes and label shares (from data/processed/split_report.md).", align: [L_, C_, C_, C_, C_, C_, C_] }));
proj.push(...figure(path.join(PF, "06_split_balance.png"), 6.6, "Label share per split and per source. Dev and holdout are FAVOUR-heavier than train because SemEval test gold is FAVOUR-heavy; AGAINST comes almost entirely from GWSD."));
proj.push(H2("4.4 Machine translation"));
proj.push(P("Every English split is translated into Hindi and Bengali with IndicTrans2 en→Indic (distilled 200M, fp16, beam 4, pinned model revisions). Translations follow the same id split, so no dev or holdout text reaches training. For the translate-test baseline only, the Hindi and Bengali test comments are translated into English with IndicTrans2 Indic→en."));
proj.push(P("On dev, the translate-test baseline is scored on round-trip translations (English to Hindi/Bengali and back to English) of the dev rows, which probably flatters it. Some translations are degenerate: a few hit the translator's 256-token output cap, and 6 of the 4,466 Hindi/Bengali MuRIL training rows exceed the 128-token training length and are truncated."));
proj.push(H2("4.5 Test inputs (profiled, never labelled)"));
proj.push(P("The AISoMe test set has 500 Hindi and 500 Bengali comments with no labels. We profiled only the inputs: Hindi is 449 Devanagari and 51 mixed-script comments, Bengali 466 Bengali-script and 34 mixed; no comment is Romanized. Test comments are longer than training text (median 146 characters versus about 105), and 60 Hindi and 47 Bengali comments exceed 126 MuRIL tokens, the training budget (max_len 128); the longest English training row has 78. At inference the model reads up to 512 tokens, which covers every test comment for MuRIL (longest: 296 Hindi, 390 Bengali tokens)."));
proj.push(...figure(path.join(FIG, "token_lengths_muril.png"), 5.6, "MuRIL tokenizer: share of texts longer than a given length. Test comments have a much longer tail than the English labelled text (all splits); the dotted line marks the 126-token training budget."));
proj.push(P([B("Test-set rule. "), run("The 1,000 test comments are never hand-labelled, LLM-labelled or used for tuning; they are predicted once by the selected model.")]));
proj.push(H2("4.6 Datasets inspected but not used"));
proj.push(...bullets([
  [link("Dhoroni", "https://zenodo.org/records/13695110"), run(" (MIT): Bengali climate and environment news with article-level stance. Not comments, no Hindi, and its stance labels only partly match our claim.")],
  [link("Stanceosaurus", "https://github.com/JonathanQZheng/Stanceosaurus"), run(" Hindi subset and "), link("SCRum-9", "https://doi.org/10.5281/zenodo.18167949"), run(": tweet IDs and labels only, no text.")],
  [link("TweetEval stance-climate", "https://github.com/cardiffnlp/tweeteval"), run(": a re-split of the same SemEval rows we already use.")],
]));

proj.push(H1("5. Models"));
proj.push(P("All models are public pre-trained checkpoints on Hugging Face. We fine-tune the three encoders as classifiers and use IndicTrans2 only to translate."));
proj.push(...table(["Model", "Hugging Face id", "Params", "Licence", "Login gate", "Role"], MODELS_ROWS, [1850, 2500, 700, 1050, 1100, 2438], { caption: "Models. Encoder parameters were measured by loading each model; IndicTrans2 sizes come from the Hugging Face API. Licences were read from the model cards on 19 Nov 2026.", size: 18 }));
proj.push(P([B("Classifier head. "), run("Each encoder uses the standard Hugging Face sequence-classification head (a small classifier on the first-token representation) with three outputs: FAVOUR, AGAINST and NONE. There is one flat classifier: no separate relevance gate and no model fusion.")]));
proj.push(P([B("Baselines. "), run("(1) Majority class. (2) TF-IDF features (word 1–2-grams and character 2–5-grams) with a class-balanced linear SVM, in two variants: translate-train (trained on English plus Hindi/Bengali translations) and translate-test (trained on English, applied to test text translated into English).")]));

proj.push(H1("6. System architecture"));
proj.push(P("The system has a training path, which ends in a model chosen on dev, and an inference path, which applies that model once to the original Hindi and Bengali comments."));
proj.push(...figure(path.join(FIG, "architecture.png"), 6.69, "System architecture. Only the encoder is trained; translation supplies training data, and the baselines use the same splits."));
proj.push(P("The code is a small Python package (src/stance) with one module per concern; every setting lives in YAML files under configs/, and every run appends one record to ml_pipeline/runs.jsonl."));
proj.push(...table(["Module", "Responsibility"], [
  ["config.py", "Typed configuration loaded from YAML (labels, paths, submission header)."],
  ["normalize.py", "Unicode normalisation, encoding repair, script detection."],
  ["data.py, split.py, split_files.py", "Schema-checked loading and the stratified, group-aware split."],
  ["translate.py", "IndicTrans2 translation English ↔ Hindi / Bengali with a cache."],
  ["models/tfidf.py, models/encoder.py", "TF-IDF + SVM baseline; pre-trained encoder + linear head."],
  ["train.py", "Fine-tuning loop: class-weighted loss, early stopping on dev Macro-F1, seeds."],
  ["metrics.py, report.py, runlog.py", "All metrics with per-language slices; run log and aggregation."],
  ["predict.py, submission.py", "Inference and one submission CSV per language."],
  ["ml_pipeline/guard.py", "Fingerprints the 184-row English holdout and allows one final evaluation; its Hindi and Bengali translations are scored in the same step."],
], [3300, 6338], { caption: "Main modules of the code base." }));

proj.push(H1("7. Experimental setup"));
proj.push(...table(["Setting", "Value"], [
  ["Optimiser", "AdamW, learning rate 2e-5, weight decay 0.01, gradient clipping 1.0"],
  ["Schedule", "Linear warm-up over 10% of steps, up to 5 epochs, early stopping on dev Macro-F1 (patience 2)"],
  ["Loss", "Cross-entropy weighted by inverse training-label frequency"],
  ["Batch size", "16 (XLM-R: 8 with 2 accumulation steps, as planned for its memory use)"],
  ["Sequence length", "128 tokens for training: every English row fits (longest 91 XLM-R or 78 MuRIL/mBERT tokens), but a few translated rows are truncated; up to 512 at inference"],
  ["Memory", "Mixed-precision autocast. A 64-row XLM-R smoke run ran out of memory, so XLM-R's input embeddings (about 192M of 278M parameters) were frozen in both XLM-R configurations"],
  ["Seeds", "42, 43 and 44 for every configuration; mean and sample standard deviation reported"],
  ["Hardware", "Laptop with an NVIDIA RTX 4050 (6 GB); PyTorch 2.6, Transformers 5.23, scikit-learn 1.9"],
], [2200, 7438], { caption: "Training configuration (configs/models/*.yaml and src/stance/train.py)." }));
proj.push(P([B("Model selection (pre-registered). "), run("The configuration with the highest mean dev Macro-F1 across English, Hindi and Bengali dev (3 seeds) wins. Its best dev seed is the only model that scores the holdout and predicts the test set.")]));
proj.push(P([B("Rule for later changes. "), run("A change is accepted only if mean dev Macro-F1 rises by more than one standard deviation and more than 0.01, no class recall falls by more than 0.05, and neither language falls by more than 0.03.")]));

proj.push(H1("8. Results"));
proj.push(H2("8.1 Development set"));
proj.push(P(`MuRIL trained on English plus translations has the best mean dev Macro-F1, ${ms(mu.macro_f1)}. XLM-R is close overall (${ms(xl.macro_f1)}, a gap of ${f3(mu.macro_f1.mean - xl.macro_f1.mean)}, about one standard deviation) but drops on Bengali (${f3(xl.lang.bn.mean)} against ${f3(mu.lang.bn.mean)} for MuRIL). XLM-R was trained with its input embeddings frozen to fit the 6 GB GPU, so its comparison with the fully fine-tuned MuRIL and mBERT is not like-for-like.`));
proj.push(P(`With translated training data, all three encoders have a higher mean dev Macro-F1 than both TF-IDF baselines in every language, although in Bengali the mBERT and XLM-R margins over translate-test TF-IDF (about 0.03) are within one seed standard deviation. English-only mBERT falls below TF-IDF on Hindi and Bengali (${f3(mbE.lang.hi.mean)} and ${f3(mbE.lang.bn.mean)}).`));
proj.push(...table(DEV_HDR, devRows(), DEV_W, { caption: "Dev results: mean ± sd over seeds; per-language columns are Macro-F1 on 185 rows each. * TF-IDF is deterministic, so its three seeded runs are identical. Recall order FAVOUR / AGAINST / NONE.", align: DEV_AL, highlight: 5, size: 17 }));
proj.push(...figure(path.join(FIG, "dev_results.png"), 6.4, "Dev Macro-F1 per language (mean of 3 seeds, error bars ±1 sd). Training on translated data lifts Hindi and Bengali most."));
proj.push(H2("8.2 Effect of translated training data"));
proj.push(P(`Adding Hindi and Bengali translations of the training set raises mean dev Macro-F1 for every encoder: MuRIL by ${f3(gainMu)}, XLM-R by ${f3(gainXl)} and mBERT by ${f3(gainMb)}. Most of the gain is in Hindi and Bengali (MuRIL +${f3(mu.lang.hi.mean - muE.lang.hi.mean)} and +${f3(mu.lang.bn.mean - muE.lang.bn.mean)}); MuRIL's English score also rises, by ${f3(mu.lang.en.mean - muE.lang.en.mean)}.`));
proj.push(P(`This is not a clean win by the project's own acceptance rule, because each encoder loses more than 0.05 recall on one class: MuRIL ${drops(mu, muE)}; XLM-R ${drops(xl, xlE)}; mBERT ${drops(mb, mbE)}. Two confounds also remain: translate-train triples the number of training rows and optimiser steps per epoch, and the Hindi and Bengali dev rows come from the same translator as the training copies, so part of the gain may come from matching translation style.`));
proj.push(H2("8.3 Holdout set (scored once)"));
proj.push(P(`By the pre-registered rule the winner is MuRIL with translate-train; its best dev seed (${W.seed}) scored the frozen holdout once on 19 November 2026. Holdout Macro-F1 is ${f3(H.macro_f1)} over ${H.support} rows.`));
proj.push(...table(["Slice", "Macro-F1", "Balanced acc.", "Accuracy", "Rows"], holdoutLangRows(), [3438, 1550, 1550, 1550, 1550], { caption: "Holdout results by language (ml_pipeline/final_test.json).", align: [L_, C_, C_, C_, C_] }));
proj.push(...table(["Class", "Precision", "Recall", "F1", "Rows"], holdoutClassRows(), [3438, 1550, 1550, 1550, 1550], { caption: "Holdout results by class, all languages.", align: [L_, C_, C_, C_, C_] }));
proj.push(...figure(path.join(FIG, "holdout_confusion.png"), 3.4, "Holdout confusion matrix, all languages (rows: true label, columns: predicted)."));
proj.push(P(`The largest error is FAVOUR predicted as NONE (${H.confusion[0][2]} of ${H.per_class.FAVOUR.support} FAVOUR rows). AGAINST is the weakest class (F1 ${f2(H.per_class.AGAINST.f1)}); a third of AGAINST rows (${H.confusion[1][0]} of ${H.per_class.AGAINST.support}) are predicted as FAVOUR. The holdout score is above the dev mean, but it is one run on 184 rows per language, so a few points of sampling noise are expected; it is not evidence of improvement.`));
proj.push(H2("8.4 Test predictions"));
proj.push(P(`The selected model labelled all 1,000 AISoMe comments once. Predicted label counts are Hindi ${TC.hi.FAVOUR} FAVOUR / ${TC.hi.AGAINST} AGAINST / ${TC.hi.NONE} NONE and Bengali ${TC.bn.FAVOUR} / ${TC.bn.AGAINST} / ${TC.bn.NONE}. Test labels are not public, so the test score is unknown until the organisers release it.`));

proj.push(H1("9. Discussion and limitations"));
proj.push(...bullets([
  [B("Domain shift. "), run("Training data is English news sentences and tweets; the target is long Hindi and Bengali YouTube comments.")],
  [B("Translationese. "), run("Hindi and Bengali dev and holdout rows are machine translations of English text, not real comments, so both likely overstate test performance.")],
  [B("Optimistic dev scores. "), run("Early stopping keeps the best dev epoch, so encoder dev scores are biased upward; the holdout is the unbiased check.")],
  [B("Scarce AGAINST examples. "), run("AGAINST is 16.6% of training rows and almost all come from GWSD news sentences.")],
  [B("Length. "), run("About a fifth of test comments are longer in characters than any training text, and about a tenth exceed the 126-token training budget; the model never saw inputs that long during training.")],
  [B("Unequal encoder setups. "), run("XLM-R ran with frozen input embeddings while MuRIL and mBERT were fully fine-tuned, so the encoder ranking partly reflects the hardware limit.")],
  [B("Single holdout run. "), run("The holdout is scored once with one seed, as planned; it carries sampling noise of a few points.")],
]));

proj.push(H1("10. Conclusion and future work"));
proj.push(P(`Using only public English data and public models, a fine-tuned MuRIL classifier trained with IndicTrans2 translations reaches dev Macro-F1 ${ms(mu.macro_f1)}, well above TF-IDF's ${f3(tf.macro_f1.mean)}, and holdout Macro-F1 ${f3(H.macro_f1)} when scored once. Of the two factors we varied (encoder and translated training data), translated data had the larger effect for MuRIL and mBERT, at the cost of lower recall on one class.`));
proj.push(new Paragraph({ keepNext: true, spacing: { after: 80 }, children: [B("Future work:")] }));
proj.push(...numbered([
  "Error analysis on dev: FAVOUR versus NONE confusions and missed AGAINST comments.",
  "A small set of real Hindi and Bengali comments (not the AISoMe test set) labelled by people, to measure the translationese gap honestly.",
  "Reduce the train/test length mismatch, for example by adding longer, comment-like training text, and drop or re-translate degenerate translations.",
  "Submit the predictions to AISoMe after confirming the required file header, and report the official score.",
]));

proj.push(H1("11. Data and model availability"));
proj.push(P("Every dataset and model used in this project is publicly available at the links below. We publish no data and no translations, in line with the dataset terms; the code, configuration and run log are in the project repository."));
proj.push(...table(["Resource", "Public link", "Licence or terms"], [
  ["GWSD", lk(nb("github.com/yiweiluo/GWStance"), "https://github.com/yiweiluo/GWStance"), "No licence file; research use"],
  ["SemEval-2016 Task 6", lk(nb("alt.qcri.org/semeval2016/task6"), "https://alt.qcri.org/semeval2016/task6/"), "NRC Canada terms: free for research, no redistribution"],
  ["AISoMe @ FIRE 2026 test", lk(nb("github.com/treysarkar/AISOME-FIRE-2026"), "https://github.com/treysarkar/AISOME-FIRE-2026"), "No licence file; research use"],
  ["MuRIL-base", lk(nb("huggingface.co/google/muril-base-cased"), "https://huggingface.co/google/muril-base-cased"), "Apache-2.0"],
  ["XLM-R-base", lk(nb("huggingface.co/FacebookAI/xlm-roberta-base"), "https://huggingface.co/FacebookAI/xlm-roberta-base"), "MIT"],
  ["mBERT", lk(nb("huggingface.co/google-bert/bert-base-multilingual-cased"), "https://huggingface.co/google-bert/bert-base-multilingual-cased"), "Apache-2.0"],
  ["IndicTrans2 en→Indic", lk(nb("huggingface.co/ai4bharat/indictrans2-en-indic-dist-200M"), "https://huggingface.co/ai4bharat/indictrans2-en-indic-dist-200M"), "MIT (login + accept conditions)"],
  ["IndicTrans2 Indic→en", lk(nb("huggingface.co/ai4bharat/indictrans2-indic-en-dist-200M"), "https://huggingface.co/ai4bharat/indictrans2-indic-en-dist-200M"), "MIT (login + accept conditions)"],
], [1900, 5600, 2138], { caption: "Public availability of all datasets and models (checked on the primary pages, 19 Nov 2026).", size: 17 }));

proj.push(H1("References"));
proj.push(...refList());

proj.push(H1("Appendix A. Reproducibility"));
proj.push(...bullets([
  "Environment: Python 3.11 virtual environment; dependencies torch, transformers, scikit-learn, pandas, pyyaml (dev: pytest, matplotlib, marimo); translation only: IndicTransToolkit, indic-nlp-library, sacremoses, sentencepiece.",
  "Pipeline scripts in scripts/: build_tables.py (clean tables), make_splits.py (split), translate_all.py (IndicTrans2), run_baselines.py, train_encoder.py, final_test.py, predict_test.py, make_report.py.",
  "Every run records its configuration, seed, SHA-256 hashes of its input files and all metrics in ml_pipeline/runs.jsonl.",
  "The holdout fingerprint and evaluation count are stored in ml_pipeline/.guard_state.json (test_touches: 1). The guard fingerprints the 184-row English holdout; its Hindi and Bengali translations are scored in the same single step.",
  "Unit tests: 342 pass (pytest), using clearly marked synthetic fixtures that are never reported as results.",
]));

// =====================================================================
// PROGRESS REPORT
// =====================================================================
const progDocNums = NUMS.length;
const prog = [];
figN = 0; tabN = 0;
prog.push(...titleBlock("Progress Report", "Status of the Hindi/Bengali climate-stance project as of 19 November 2026"));
prog.push(new Paragraph({ children: [new PageBreak()] }));
prog.push(H1("1. Summary"));
prog.push(P(`The project is on track: data preparation, baselines, training of all three BERT-family encoders and the one-time final evaluation are complete. The selected model, MuRIL trained on English plus Hindi/Bengali translations, reaches dev Macro-F1 ${ms(mu.macro_f1)} against ${f3(tf.macro_f1.mean)} for the TF-IDF baseline, and holdout Macro-F1 ${f3(H.macro_f1)} when scored once. It was chosen by the pre-registered rule; its dev lead over XLM-R (${f3(mu.macro_f1.mean - xl.macro_f1.mean)}) is about one seed standard deviation. Predictions for all 1,000 test comments are written. Remaining work is error analysis, confirming the submission format and the final write-up.`));
prog.push(...table(["Indicator", "Value"], [
  ["Pipeline steps complete", "12 of 16 (steps 11, 13, 15 and 16 remain)"],
  ["Logged runs", `${nRuns} (${nEnc} encoder fine-tuning, ${nRuns - nEnc} baseline) across ${nCfg} configurations`],
  ["Best dev Macro-F1 (3 seeds)", `${ms(mu.macro_f1)} (MuRIL, translate-train)`],
  ["Holdout Macro-F1 (scored once)", `${f3(H.macro_f1)} (en ${f3(H.per_language.en.macro_f1)}, hi ${f3(H.per_language.hi.macro_f1)}, bn ${f3(H.per_language.bn.macro_f1)})`],
  ["Test predictions", "1,000 comments (two files of 500)"],
  ["Unit tests", "342 passing"],
], [3600, 6038], { caption: "Key indicators as of 19 Nov 2026, 05:26 IST." }));

prog.push(H1("2. Objectives"));
prog.push(...bullets([
  "Build one flat 3-way classifier (FAVOUR, AGAINST, NONE) for Hindi and Bengali comments toward the claim “Climate change and global warming is a serious concern.”",
  "Use only publicly available data and models, and document each one's link and licence.",
  "Compare BERT-family encoders (MuRIL, XLM-R, mBERT) against majority-class and TF-IDF baselines using Macro-F1, per-class recall, balanced accuracy and a per-language split.",
  "Keep evaluation honest: select on dev only, score the holdout once, never label or tune on the test comments.",
]));

prog.push(H1("3. Work completed"));
prog.push(...table(["Date", "Milestone", "Evidence"], [
  ["17 Nov 2026", "Searched for data; adopted the public AISoMe test set with GWSD and SemEval-2016 training data", "docs/research/2026-11-17-dataset-hunt.md"],
  ["17 Nov 2026", "Data inspection, EDA, problem contract, cleaning, tables and frozen split (steps 1–6); Gate A approved", "ml_pipeline/PIPELINE.md, ml_pipeline/figures/"],
  ["17–18 Nov 2026", "Code scaffold: typed config, metrics, run log, split guard and unit tests", "src/stance/, tests/"],
  ["18 Nov 2026", "Gate B approved; majority and TF-IDF baselines logged; first English-only MuRIL runs", "ml_pipeline/runs.jsonl"],
  ["18–19 Nov 2026", "IndicTrans2 translation of train, dev and holdout into Hindi and Bengali, and of test into English", "data/processed/translate_all.stats.json"],
  ["19 Nov 2026, 04:26–05:26", "Overnight queue: MuRIL, XLM-R, mBERT with translate-train (3 seeds each) and three English-only ablations", "logs/queue.log"],
  ["19 Nov 2026, 05:26", "Gate C rule applied: MuRIL selected; holdout scored once; 1,000 test comments predicted", "ml_pipeline/final_test.json, predictions/"],
  ["19 Nov 2026", "Public-availability check of all datasets and models; project report, progress report and slides", "docs/research/2026-11-19-public-sources-check.md, docs/reports/"],
], [1700, 4900, 3038], { caption: "Timeline of completed work.", size: 18 }));

prog.push(H1("4. Pipeline status"));
const st = [
  ["1–6", "Inspection, EDA, problem contract, cleaning, tables, split", "Done"],
  ["7–8", "Translation and tokenisation", "Done"],
  ["9", "Baselines", "Done"],
  ["10", "Encoder training", "Done: 3 encoders × {translate-train, English-only} × 3 seeds, plus 3 early English-only MuRIL runs"],
  ["11", "Hyperparameter tuning", "Not started"],
  ["12", "Dev evaluation and model selection", "Done"],
  ["13", "Error analysis", "Not started"],
  ["14", "Holdout and test", "Done (holdout evaluated once)"],
  ["15", "Deployment", "Not planned unless requested; a local demo app exists"],
  ["16", "Monitoring and retraining plan", "Not started"],
];
prog.push(...table(["Step", "Work", "Status"], st, [900, 4700, 4038], { caption: "Status of the 16-step pipeline.", zebra: true }));

prog.push(H1("5. Results to date"));
prog.push(...table(DEV_HDR, devRows(), DEV_W, { caption: "Dev results: mean ± sd over seeds; per-language columns are Macro-F1 on 185 rows each. * TF-IDF is deterministic. Recall order FAVOUR / AGAINST / NONE.", align: DEV_AL, highlight: 5, size: 17 }));
prog.push(...figure(path.join(FIG, "dev_results.png"), 6.2, "Dev Macro-F1 per language (mean of 3 seeds, ±1 sd)."));
prog.push(...table(["Slice", "Macro-F1", "Balanced acc.", "Accuracy", "Rows"], holdoutLangRows(), [3438, 1550, 1550, 1550, 1550], { caption: `Holdout results of the selected model (MuRIL, translate-train, seed ${W.seed}), scored once.`, align: [L_, C_, C_, C_, C_] }));
prog.push(...bullets([
  "With translated training data, all three encoders have a higher mean dev Macro-F1 than both TF-IDF baselines in every language; in Bengali the mBERT and XLM-R margins (about 0.03) are within one seed standard deviation. English-only mBERT is below TF-IDF on Hindi and Bengali.",
  `Translated training data raises mean dev Macro-F1 by ${f3(gainMu)} (MuRIL), ${f3(gainXl)} (XLM-R) and ${f3(gainMb)} (mBERT), but each encoder loses more than 0.05 recall on one class, so by our own acceptance rule it is not a clean win.`,
  "XLM-R is weakest on Bengali, but it ran with frozen input embeddings, so the encoder comparison is not like-for-like.",
  "Hindi and Bengali dev and holdout rows are machine translations, so real-comment performance is likely lower.",
]));

prog.push(H1("6. Issues encountered and how they were handled"));
prog.push(...table(["Issue", "Resolution"], [
  ["A 64-row XLM-R smoke run at batch 8 × 2 accumulation ran out of memory on the 6 GB GPU", "Froze XLM-R's input embeddings (about 192M parameters) in both XLM-R configurations"],
  ["Encoding damage (mojibake) in English and test text", "One cleaning function applied identically to train and test changed 69 English rows and 26 test comments (repaired or stripped); no rows deleted"],
  ["Apparent blank rows in the test spreadsheets", "Confirmed they are empty trailing rows after item 500; all 1,000 items have text"],
  ["A near-duplicate sentence on both sides of the split", "Removed the training copy before freezing the split"],
  ["SemEval data has usage terms (NRC Canada) not shown on the task page", "Recorded the terms; we do not redistribute the data or its translations"],
  ["Submission header: the code writes ID, Label; project notes (from the course brief) give ID, Predicted Label; the AISoMe site only says each run lists the post ID and predicted class", "Open: confirm with the organisers, then regenerate the files if needed"],
  ["6 of 4,466 translated MuRIL training rows exceed 128 tokens; some translations hit the 256-token output cap", "Open: inspect and drop or re-translate in a later dev-only round"],
  ["PIPELINE.md step 14 logs the English-only holdout Macro-F1 (0.728); the headline all-language value is 0.712", "Open: note both values in PIPELINE.md"],
], [4500, 5138], { caption: "Issues and resolutions.", zebra: true }));

prog.push(H1("7. Changes to the original plan"));
prog.push(...bullets([
  "The course slides are treated as background only; the project uses the public AISoMe, GWSD and SemEval data as its own data source.",
  "The design was simplified from a two-stage relevance gate with model fusion to one flat 3-way classifier.",
  "IndicTrans2 (MIT) was chosen for translation over the NLLB fallback.",
]));

prog.push(H1("8. Next steps"));
prog.push(...numbered([
  "Error analysis on dev: FAVOUR versus NONE confusions and missed AGAINST comments.",
  "Confirm the submission header with the organisers, then submit the two prediction files.",
  "Update the final project report with the official score when it is released.",
  "Any further model change goes through the dev-only improvement loop; the holdout is now spent.",
]));
prog.push(H1("9. Risks"));
prog.push(...bullets([
  "Domain shift from English news and tweets to long Hindi and Bengali YouTube comments.",
  "Machine-translated dev and holdout likely overstate real performance.",
  "AGAINST is scarce in training data and is the weakest class on the holdout.",
  "No human-labelled Hindi or Bengali comments exist to measure the gap before official scoring.",
]));
prog.push(H1("Sources"));
prog.push(...refList(false));

(async () => {
  const pdoc = makeDoc("Project Report", [{ children: proj, titlePage: true }]);
  fs.writeFileSync(path.join(OUTDIR, "indic_climate_stance_project_report.docx"), await Packer.toBuffer(pdoc));
  const gdoc = makeDoc("Progress Report", [{ children: prog, titlePage: true }]);
  fs.writeFileSync(path.join(OUTDIR, "indic_climate_stance_progress_report.docx"), await Packer.toBuffer(gdoc));
  console.log("wrote both", progDocNums, NUMS.length);
})().catch((e) => { console.error(e); process.exit(1); });
