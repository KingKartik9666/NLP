// Builds the project + progress deck. All scores come from facts.json (generated from ml_pipeline/runs.jsonl).
const path = require("path");
const fs = require("fs");
const pptxgen = require("pptxgenjs");
const React = require("react");
const ReactDOMServer = require("react-dom/server");
const sharp = require("sharp");
const fa = require("react-icons/fa");
const { applyTheme } = require(process.env.PPTX_SKILL + "/scripts/apply_theme.js");

const OUT = process.argv[2];
const FACTS = JSON.parse(fs.readFileSync(path.join(__dirname, "facts.json"), "utf8"));
const ASOF = process.argv[3] || "19 Nov 2026";

const THEME = {
  name: "Indic Climate Stance",
  headFontFace: "Cambria",
  bodyFontFace: "Calibri",
  colors: {
    dk1: "1B2A2F", lt1: "FFFFFF", dk2: "0F3B3A", lt2: "EDF4F1",
    accent1: "1F8A70", accent2: "C8553D", accent3: "6B7F8E", accent4: "E0A030",
    accent5: "2E6F95", accent6: "B9DCCF", hlink: "1F6F8B", folHlink: "5B4E8C",
  },
};
const HEX = THEME.colors;

const pres = new pptxgen();
pres.layout = "LAYOUT_WIDE"; // 13.333 x 7.5
pres.title = "Indic Climate-Stance Detector: project and progress report";
pres.subject = "CSET 346 NLP PJ01";
pres.theme = { headFontFace: THEME.headFontFace, bodyFontFace: THEME.bodyFontFace };
const C = pres.SchemeColor;

// ---------- layouts ----------
const FOOT = "Indic Climate-Stance Detector  |  CSET 346 NLP, PJ01  |  as of " + ASOF;
pres.defineSlideMaster({
  title: "TITLE_DARK",
  background: { color: C.text2 },
  objects: [
    { placeholder: { options: { name: "title", type: "title", x: 0.8, y: 2.0, w: 11.7, h: 1.5, fontSize: 44, bold: true, color: C.background1, valign: "bottom", align: "left", margin: 0 }, text: "" } },
    { placeholder: { options: { name: "body", type: "body", x: 0.8, y: 3.75, w: 11.7, h: 2.2, fontSize: 18, color: C.accent6, valign: "top", margin: 0 }, text: "" } },
  ],
});
pres.defineSlideMaster({
  title: "CONTENT",
  background: { color: C.background1 },
  margin: [0.5, 0.6, 0.7, 0.6],
  objects: [
    { placeholder: { options: { name: "title", type: "title", x: 0.6, y: 0.35, w: 12.1, h: 0.9, fontSize: 32, bold: true, color: C.text2, valign: "middle", align: "left", margin: 0 }, text: "" } },
    { text: { text: FOOT, options: { x: 0.6, y: 7.0, w: 10, h: 0.3, fontSize: 10, color: C.accent3, margin: 0 } } },
  ],
  slideNumber: { x: 12.2, y: 7.0, w: 0.5, h: 0.3, fontSize: 10, color: C.accent3, align: "right" },
});

// ---------- helpers ----------
async function icon(Comp, hex, size = 256) {
  const svg = ReactDOMServer.renderToStaticMarkup(React.createElement(Comp, { color: "#" + hex, size: String(size) }));
  const buf = await sharp(Buffer.from(svg)).png().toBuffer();
  return "image/png;base64," + buf.toString("base64");
}
async function iconCircle(slide, Comp, x, y, d, fillScheme, iconHex, name) {
  slide.addShape(pres.shapes.OVAL, { x, y, w: d, h: d, fill: { color: fillScheme }, line: { color: fillScheme }, objectName: name + " circle" });
  const p = d * 0.25;
  slide.addImage({ data: await icon(Comp, iconHex), x: x + p, y: y + p, w: d - 2 * p, h: d - 2 * p, objectName: name + " icon" });
}
const f3 = (v) => v.toFixed(3);
const ms = (a) => (a.sd == null ? f3(a.mean) : `${f3(a.mean)} ± ${f3(a.sd)}`);
const isDet = (c) => c.name.startsWith("tfidf"); // deterministic: identical runs across seeds
const cfg = FACTS.configs;
const pick = (id) => cfg[id];
const T = (text, opts) => [{ text, options: opts || {} }];

function addTitle(slide, text) { slide.addText(text, { placeholder: "title" }); }

(async () => {
  // ===== Section: Overview =====
  pres.addSection({ title: "Overview" });

  // 1. Title
  {
    const s = pres.addSlide({ masterName: "TITLE_DARK", sectionTitle: "Overview" });
    s.addText("Indic Climate-Stance Detector", { placeholder: "title" });
    s.addText([
      { text: "Stance of Hindi and Bengali YouTube comments toward one climate claim", options: { breakLine: true } },
      { text: "Project and progress report", options: { bold: true, color: C.background1, breakLine: true } },
      { text: `CSET 346 NLP, PJ01  |  Mentor: Dr. Supriya Chanda  |  ${ASOF}` , options: { fontSize: 14 } },
    ], { placeholder: "body" });
    await iconCircle(s, fa.FaGlobeAsia, 0.8, 0.85, 1.0, C.accent1, "FFFFFF", "Globe");
    s.addNotes("Title. The project classifies the stance of Hindi and Bengali YouTube comments toward one fixed claim about climate change. This deck covers what we built, the public data and models used, the architecture, results so far on the dev set, and what is left.");
  }

  // 2. Task
  {
    const s = pres.addSlide({ masterName: "CONTENT", sectionTitle: "Overview" });
    addTitle(s, "One comment, one claim, three labels");
    s.addShape(pres.shapes.ROUNDED_RECTANGLE, { x: 0.6, y: 1.5, w: 12.1, h: 1.3, rectRadius: 0.12, fill: { color: C.background2 }, line: { color: C.background2 }, objectName: "Claim card" });
    s.addText([
      { text: "Target claim", options: { fontSize: 14, bold: true, color: C.accent3, breakLine: true } },
      { text: "“Climate change and global warming is a serious concern.”", options: { fontSize: 24, italic: true, color: C.text2, fontFace: "Cambria" } },
    ], { x: 0.95, y: 1.6, w: 11.4, h: 1.1, valign: "middle", margin: 0, isTextBox: true, objectName: "Claim text" });

    const labels = [
      ["FAVOUR", "Agrees the claim is true or urgent (pro)", C.accent1, fa.FaThumbsUp],
      ["AGAINST", "Disagrees: denial, doubt or dismissal (anti)", C.accent2, fa.FaThumbsDown],
      ["NONE", "Neutral or unrelated to the claim", C.accent3, fa.FaMinus],
    ];
    for (let i = 0; i < 3; i++) {
      const [name, desc, col, Ic] = labels[i];
      const x = 0.6 + i * 4.1;
      s.addShape(pres.shapes.ROUNDED_RECTANGLE, { x, y: 3.15, w: 3.9, h: 1.85, rectRadius: 0.12, fill: { color: C.background1 }, line: { color: col, width: 1.5 }, objectName: name + " card" });
      await iconCircle(s, Ic, x + 0.3, 3.4, 0.75, col, "FFFFFF", name);
      s.addText(name, { x: x + 1.25, y: 3.45, w: 2.5, h: 0.65, fontSize: 22, bold: true, color: col, valign: "middle", margin: 0, isTextBox: true });
      s.addText(desc, { x: x + 0.3, y: 4.3, w: 3.35, h: 0.6, fontSize: 16, color: C.text1, valign: "top", margin: 0, isTextBox: true });
    }
    s.addText([
      { text: "Input: ", options: { bold: true } }, { text: "the comment text only (no metadata).   " },
      { text: "Output: ", options: { bold: true } }, { text: "one CSV per language (Hindi, Bengali) with columns ID, Label; the header is set in config." },
    ], { x: 0.6, y: 5.35, w: 12.1, h: 0.5, fontSize: 15, color: C.text1, margin: 0, isTextBox: true });
    s.addText("The task matches the AISoMe shared task at FIRE 2026, whose public data we use. Counting off-topic comments as NONE is our assumption; the organisers do not specify it.", { x: 0.6, y: 5.95, w: 12.1, h: 0.6, fontSize: 13, italic: true, color: C.accent3, margin: 0, isTextBox: true });
    s.addNotes("One flat 3-way classifier, no two-stage gate. NONE covers both neutral and off-topic comments. The label scheme lives in config, not code.");
  }

  // 3. Challenge
  {
    const s = pres.addSlide({ masterName: "CONTENT", sectionTitle: "Overview" });
    addTitle(s, "All labelled data is English; the test is Hindi and Bengali");
    const stats = [
      ["2,603", "English labelled rows", "news sentences (GWSD) and tweets (SemEval-2016) after cleaning", C.accent1, fa.FaDatabase],
      ["0", "public Hindi/Bengali comments labelled for this claim", "closest found: Bengali news articles with climate stance (Dhoroni)", C.accent2, fa.FaSearch],
      ["1,000", "unlabelled test comments", "500 Hindi + 500 Bengali YouTube comments (AISoMe)", C.accent5, fa.FaYoutube],
    ];
    for (let i = 0; i < 3; i++) {
      const [num, lab, sub, col, Ic] = stats[i];
      const x = 0.6 + i * 4.1;
      s.addShape(pres.shapes.ROUNDED_RECTANGLE, { x, y: 1.55, w: 3.9, h: 3.4, rectRadius: 0.12, fill: { color: C.background2 }, line: { color: C.background2 }, objectName: "Stat card " + (i + 1) });
      await iconCircle(s, Ic, x + 0.3, 1.8, 0.6, col, "FFFFFF", "Stat " + (i + 1));
      s.addText(num, { x: x + 0.3, y: 2.5, w: 3.3, h: 1.1, fontSize: 60, bold: true, color: col, fontFace: "Cambria", margin: 0, isTextBox: true });
      s.addText(lab, { x: x + 0.3, y: 3.55, w: 3.3, h: 0.6, fontSize: 16, bold: true, color: C.text1, margin: 0, valign: "top", isTextBox: true });
      s.addText(sub, { x: x + 0.3, y: 4.3, w: 3.3, h: 0.6, fontSize: 13, color: C.accent3, margin: 0, valign: "top", isTextBox: true });
    }
    s.addShape(pres.shapes.ROUNDED_RECTANGLE, { x: 0.6, y: 5.3, w: 12.1, h: 1.2, rectRadius: 0.12, fill: { color: C.text2 }, line: { color: C.text2 }, objectName: "Approach banner" });
    s.addText([
      { text: "So this is zero-shot cross-lingual transfer. ", options: { bold: true, color: C.background1 } },
      { text: "We fine-tune multilingual encoders on English labels plus machine-translated Hindi/Bengali copies, then predict the original comments.", options: { color: C.accent6 } },
    ], { x: 0.9, y: 5.4, w: 11.5, h: 1.0, fontSize: 17, valign: "middle", margin: 0, isTextBox: true });
    s.addNotes("The central difficulty. No public Hindi or Bengali comments labelled for this claim were found; the closest is Dhoroni, Bengali news articles with article-level climate stance (docs/research/2026-11-17-dataset-hunt.md). So all supervision for this task is English. TF-IDF can only work via translation; multilingual encoders are the core.");
  }

  // ===== Section: Data and models =====
  pres.addSection({ title: "Data and models" });

  // 4. Datasets
  {
    const s = pres.addSlide({ masterName: "CONTENT", sectionTitle: "Data and models" });
    addTitle(s, "Datasets: all three are publicly available");
    const hdr = ["Dataset", "Public source", "Language, domain", "Rows used", "Role", "Terms"].map((t) => ({ text: t, options: { bold: true, color: C.background1, fill: { color: C.text2 } } }));
    const link = (t, url) => ({ text: t, options: { hyperlink: { url }, color: C.accent5, underline: { style: "sng" } } });
    const rows = [
      [
        { text: [ { text: "GWSD", options: { bold: true, breakLine: true } }, { text: "Luo, Card & Jurafsky, EMNLP Findings 2020" } ] },
        { text: [ link("github.com/yiweiluo/GWStance", "https://github.com/yiweiluo/GWStance") ] },
        "English news sentences", "2,040", "Train, dev, holdout",
        "Public repo, no licence file; research use",
      ],
      [
        { text: [ { text: "SemEval-2016 Task 6", options: { bold: true, breakLine: true } }, { text: "target “Climate Change is a Real Concern”" } ] },
        { text: [ link("alt.qcri.org/semeval2016/task6", "https://alt.qcri.org/semeval2016/task6/") ] },
        "English tweets", "563", "Train, dev, holdout",
        "Free for research (NRC Canada terms); no redistribution",
      ],
      [
        { text: [ { text: "AISoMe @ FIRE 2026 test", options: { bold: true, breakLine: true } }, { text: "official shared-task test inputs" } ] },
        { text: [ link("github.com/treysarkar/AISOME-FIRE-2026", "https://github.com/treysarkar/AISOME-FIRE-2026") ] },
        "Hindi + Bengali YouTube comments", "500 + 500, unlabelled", "Final prediction only",
        "Public repo, no licence file; research use",
      ],
    ];
    s.addTable([hdr, ...rows], {
      x: 0.6, y: 1.5, w: 12.1, colW: [2.45, 3.3, 1.75, 1.3, 1.3, 2.0],
      fontSize: 13, color: C.text1, valign: "middle", margin: 0.08,
      border: { type: "solid", pt: 0.75, color: HEX.accent6 }, rowH: [0.45, 0.95, 0.95, 0.95],
      fill: { color: C.background1 },
    });
    s.addShape(pres.shapes.ROUNDED_RECTANGLE, { x: 0.6, y: 5.15, w: 12.1, h: 1.45, rectRadius: 0.12, fill: { color: C.background2 }, line: { color: C.background2 }, objectName: "Data rules card" });
    s.addText([
      { text: "All three download without a login. None has an open licence, so we use them for research only and never redistribute them or their translations.", options: { bullet: true, breakLine: true } },
      { text: "The 1,000 test comments are never labelled, LLM-labelled or tuned on; they are predicted once.", options: { bullet: true, breakLine: true } },
      { text: "Inspected, not used: Dhoroni (Bengali news articles, article-level stance, MIT; not comments, no Hindi), Stanceosaurus-Hindi and SCRum-9 (tweet IDs only), TweetEval-climate (same SemEval rows).", options: { bullet: true } },
    ], { x: 0.85, y: 5.25, w: 11.6, h: 1.25, fontSize: 13, color: C.text1, paraSpaceAfter: 4, margin: 0, valign: "middle", isTextBox: true });
    s.addNotes("Public sources: GWSD https://github.com/yiweiluo/GWStance (paper https://aclanthology.org/2020.findings-emnlp.296). SemEval-2016 Task 6 https://alt.qcri.org/semeval2016/task6/ (paper https://aclanthology.org/S16-1003/; terms http://www.saifmohammad.com/WebPages/StanceDataset.htm). AISoMe test https://github.com/treysarkar/AISOME-FIRE-2026, track site https://aisome2026.my.canva.site/. Row counts are after cleaning and dedup (ml_pipeline/PIPELINE.md step 1).");
  }

  // 5. Data preparation
  {
    const s = pres.addSlide({ masterName: "CONTENT", sectionTitle: "Data and models" });
    addTitle(s, "Data preparation: 2,603 clean rows, one frozen split");
    const steps = [
      ["1", "Drop 250 GWSD screening rows and 11 duplicates", "GWSD 2,040 + SemEval 563 = 2,603 rows"],
      ["2", "Repair encoding damage, same function for train and test", "69 English rows and 26 test comments fixed; 0 deleted"],
      ["3", "Stratified split by label × source, seed 42", "1 near-duplicate straddling the split removed: train 2,233 | dev 185 | holdout 184"],
      ["4", "Translate every split to Hindi and Bengali (IndicTrans2)", "translations follow the same id split: no leakage"],
    ];
    for (let i = 0; i < steps.length; i++) {
      const y = 1.55 + i * 1.22;
      s.addShape(pres.shapes.OVAL, { x: 0.6, y, w: 0.55, h: 0.55, fill: { color: C.accent1 }, line: { color: C.accent1 }, objectName: "Step " + steps[i][0] });
      s.addText(steps[i][0], { x: 0.6, y, w: 0.55, h: 0.55, fontSize: 16, bold: true, color: C.background1, align: "center", valign: "middle", margin: 0, isTextBox: true });
      s.addText(steps[i][1], { x: 1.35, y: y - 0.04, w: 5.4, h: 0.5, fontSize: 15, bold: true, color: C.text1, valign: "top", margin: 0, isTextBox: true });
      s.addText(steps[i][2], { x: 1.35, y: y + 0.5, w: 5.4, h: 0.45, fontSize: 13, color: C.accent3, valign: "top", margin: 0, isTextBox: true });
    }
    s.addChart(pres.charts.BAR, [
      { name: "FAVOUR", labels: ["Train", "Dev", "Holdout"], values: [40.7, 54.1, 53.8] },
      { name: "AGAINST", labels: ["Train", "Dev", "Holdout"], values: [16.6, 13.5, 13.6] },
      { name: "NONE", labels: ["Train", "Dev", "Holdout"], values: [42.7, 32.4, 32.6] },
    ], {
      x: 7.1, y: 1.4, w: 5.6, h: 5.2, barDir: "bar", barGrouping: "percentStacked",
      chartColors: [HEX.accent1, HEX.accent2, HEX.accent3],
      showTitle: true, title: "Label share by split (%)", titleFontSize: 14, titleColor: HEX.dk2, titleFontFace: "+mn-lt",
      showValue: true, dataLabelPosition: "ctr", dataLabelColor: "FFFFFF", dataLabelFontSize: 12, dataLabelFontFace: "+mn-lt", dataLabelFormatCode: "0.0",
      showLegend: true, legendPos: "b", legendFontSize: 12, legendFontFace: "+mn-lt", legendColor: HEX.dk1,
      catAxisLabelColor: HEX.dk1, catAxisLabelFontSize: 13, catAxisLabelFontFace: "+mn-lt", catAxisOrientation: "maxMin",
      valAxisHidden: true, valGridLine: { style: "none" }, catGridLine: { style: "none" },
    });
    s.addNotes("Counts from ml_pipeline/PIPELINE.md steps 1-6 and data/processed/split_report.md. Dev and holdout are halves of the held-out pool (GWSD held-out 200 + SemEval test gold 169), so they are FAVOUR-heavier than train: a real prior shift.");
  }

  // 6. Architecture
  {
    const s = pres.addSlide({ masterName: "CONTENT", sectionTitle: "Data and models" });
    addTitle(s, "System architecture");
    const W = 2.75, H = 1.05;
    const xs = [0.6, 3.7, 6.8, 9.9];
    const yA = 1.75, yB = 3.5, yC = 5.65;
    s.addText("TRAINING AND SELECTION", { x: 0.6, y: 1.32, w: 5, h: 0.35, fontSize: 12, bold: true, color: C.accent3, margin: 0, isTextBox: true });
    s.addText("INFERENCE ON THE TEST SET", { x: 0.6, y: 5.2, w: 5, h: 0.35, fontSize: 12, bold: true, color: C.accent3, margin: 0, isTextBox: true });
    const box = (x, y, w, name, body, opts = {}) => {
      s.addShape(pres.shapes.ROUNDED_RECTANGLE, {
        x, y, w, h: H, rectRadius: 0.1,
        fill: { color: opts.main ? C.accent1 : C.background1 },
        line: { color: opts.main ? C.accent1 : C.accent3, width: 1.25, dashType: opts.dashed ? "dash" : "solid" },
        objectName: name,
      });
      s.addText([
        { text: name, options: { bold: true, fontSize: 15, color: opts.main ? C.background1 : C.text2, breakLine: true } },
        { text: body, options: { fontSize: 12, color: opts.main ? C.background1 : C.text1 } },
      ], { x: x + 0.1, y, w: w - 0.2, h: H, align: "center", valign: "middle", margin: 0, isTextBox: true });
    };
    const arrow = (x1, y1, x2, y2, dashed) => s.addShape(pres.shapes.LINE, {
      x: Math.min(x1, x2), y: Math.min(y1, y2), w: Math.abs(x2 - x1), h: Math.abs(y2 - y1),
      flipH: x2 < x1, flipV: y2 < y1,
      line: { color: C.accent3, width: 1.5, endArrowType: "triangle", dashType: dashed ? "dash" : "solid" },
    });
    box(xs[0], yA, W, "Public English data", "GWSD + SemEval-2016\n2,603 labelled rows");
    box(xs[1], yA, W, "Clean + split", "train 2,233 | dev 185\nholdout 184, frozen");
    box(xs[2], yA, W, "Translate to hi/bn", "IndicTrans2 distilled\neach split separately");
    box(xs[3], yA, W, "Fine-tune encoder", "MuRIL | XLM-R | mBERT\nflat 3-way head, 3 seeds", { main: true });
    box(xs[0], yB, 5.85, "Baselines on the same splits", "majority class | TF-IDF + linear SVM (translate-train and translate-test)", { dashed: true });
    box(xs[3], yB, W, "Select on dev", "best mean Macro-F1\nholdout scored once");
    box(xs[0], yC, W, "AISoMe test set", "500 Hindi + 500 Bengali\nYouTube comments, no labels");
    box(xs[1], yC, W, "Same cleaning", "same clean_text as training\nno translation needed");
    box(xs[2], yC, W, "Best model predicts", "FAVOUR / AGAINST / NONE\nup to 512 tokens, run once");
    box(xs[3], yC, W, "Two submission CSVs", "Hindi and Bengali\nID, Label; 500 rows each");
    for (let i = 0; i < 3; i++) {
      arrow(xs[i] + W, yA + H / 2, xs[i + 1], yA + H / 2);
      arrow(xs[i] + W, yC + H / 2, xs[i + 1], yC + H / 2);
    }
    arrow(xs[3] + W / 2, yA + H, xs[3] + W / 2, yB);
    arrow(xs[1] + W / 2, yA + H, xs[1] + W / 2, yB, true);
    arrow(xs[0] + 5.85, yB + H / 2, xs[3], yB + H / 2, true);
    s.addText("compared on dev", { x: 6.9, y: yB + H / 2 - 0.4, w: 2.6, h: 0.3, fontSize: 12, italic: true, color: C.accent3, align: "center", margin: 0, isTextBox: true });
    // elbow: select -> best model predicts
    s.addShape(pres.shapes.LINE, { x: xs[3] + W / 2, y: yB + H, w: 0, h: 0.25, line: { color: C.accent3, width: 1.5 } });
    s.addShape(pres.shapes.LINE, { x: xs[2] + W / 2, y: yB + H + 0.25, w: xs[3] - xs[2], h: 0, line: { color: C.accent3, width: 1.5 } });
    arrow(xs[2] + W / 2, yB + H + 0.25, xs[2] + W / 2, yC);
    s.addNotes("Training path (top): public English data is cleaned, split once, translated to Hindi and Bengali split by split, and used to fine-tune each encoder as a flat 3-way classifier with 3 seeds. The configuration with the highest mean dev Macro-F1 wins and scores the frozen holdout once. Inference path (bottom): the 1,000 original test comments get the same cleaning and are predicted once, producing one CSV per language. The code writes the header ID, Label (configs/default.yaml); the AISoMe site only says each run lists the post ID and the predicted class, so confirm the exact header with the organisers before submitting. Code: src/stance/ (normalize, split, translate, train, predict); settings in configs/*.yaml.");
  }

  // 7. Models
  {
    const s = pres.addSlide({ masterName: "CONTENT", sectionTitle: "Data and models" });
    addTitle(s, "Models: public checkpoints on Hugging Face");
    const hdr = ["Model", "Hugging Face id (public link)", "Size", "Licence", "Paper", "Role"].map((t) => ({ text: t, options: { bold: true, color: C.background1, fill: { color: C.text2 } } }));
    const link = (t, url) => ({ text: [{ text: t, options: { hyperlink: { url }, color: C.accent5, underline: { style: "sng" } } }] });
    const rows = [
      [{ text: "MuRIL-base", options: { bold: true } }, link("google/muril-base-cased", "https://huggingface.co/google/muril-base-cased"), "238M", "Apache-2.0", link("Khanuja et al. 2021", "https://arxiv.org/abs/2103.10730"), "Encoder; 17 Indian languages"],
      [{ text: "XLM-R-base", options: { bold: true } }, link("FacebookAI/xlm-roberta-base", "https://huggingface.co/FacebookAI/xlm-roberta-base"), "278M", "MIT", link("Conneau et al. 2020", "https://arxiv.org/abs/1911.02116"), "Encoder; 100 languages"],
      [{ text: "mBERT (cased)", options: { bold: true } }, link("google-bert/bert-base-multilingual-cased", "https://huggingface.co/google-bert/bert-base-multilingual-cased"), "178M", "Apache-2.0", link("Devlin et al. 2019", "https://arxiv.org/abs/1810.04805"), "Encoder; 104 languages"],
      [{ text: "IndicTrans2 en→Indic", options: { bold: true } }, link("ai4bharat/indictrans2-en-indic-dist-200M", "https://huggingface.co/ai4bharat/indictrans2-en-indic-dist-200M"), "275M", "MIT (gated*)", link("Gala et al. TMLR 2023", "https://arxiv.org/abs/2305.16307"), "Translate train, dev, holdout"],
      [{ text: "IndicTrans2 Indic→en", options: { bold: true } }, link("ai4bharat/indictrans2-indic-en-dist-200M", "https://huggingface.co/ai4bharat/indictrans2-indic-en-dist-200M"), "228M", "MIT (gated*)", link("Gala et al. TMLR 2023", "https://arxiv.org/abs/2305.16307"), "Translate test for the TF‑IDF baseline"],
    ];
    s.addTable([hdr, ...rows], {
      x: 0.6, y: 1.45, w: 12.1, colW: [2.0, 3.55, 0.9, 1.4, 1.85, 2.4],
      fontSize: 12, color: C.text1, valign: "middle", margin: 0.07,
      border: { type: "solid", pt: 0.75, color: HEX.accent6 }, rowH: [0.42, 0.62, 0.62, 0.62, 0.62, 0.62],
      fill: { color: C.background1 },
    });
    s.addShape(pres.shapes.ROUNDED_RECTANGLE, { x: 0.6, y: 5.25, w: 12.1, h: 1.4, rectRadius: 0.12, fill: { color: C.background2 }, line: { color: C.background2 }, objectName: "Model notes card" });
    s.addText([
      { text: "Size = parameters: encoders measured by loading them; IndicTrans2 from the Hugging Face API. Licences read from the model cards on 19 Nov 2026.", options: { bullet: true, breakLine: true } },
      { text: "* Gated = public, but you log in to Hugging Face and accept the conditions (approved automatically). The three encoders need no login.", options: { bullet: true, breakLine: true } },
      { text: "Related work only: Aakash25-11-04/Climate_Stance_Indic on Hugging Face; none of its code, data or numbers is used.", options: { bullet: true } },
    ], { x: 0.85, y: 5.35, w: 11.6, h: 1.2, fontSize: 13, color: C.text1, paraSpaceAfter: 4, valign: "middle", margin: 0, isTextBox: true });
    s.addNotes("All model links are public Hugging Face pages. Licences: MuRIL Apache-2.0, XLM-R MIT, mBERT Apache-2.0, IndicTrans2 MIT. IndicTrans2 repositories are gated with automatic approval. Related work: https://huggingface.co/Aakash25-11-04/Climate_Stance_Indic (cited only).");
  }

  // 8. Training setup
  {
    const s = pres.addSlide({ masterName: "CONTENT", sectionTitle: "Data and models" });
    addTitle(s, "Training setup fits a 6 GB laptop GPU");
    const cards = [
      [fa.FaBalanceScale, "Loss", "Cross-entropy weighted by inverse train label frequency (AGAINST is 16.6% of train)"],
      [fa.FaSlidersH, "Optimiser", "AdamW, lr 2e-5, 10% linear warm-up, weight decay 0.01, gradient clip 1.0"],
      [fa.FaStopwatch, "Schedule", "Up to 5 epochs; early stopping on dev Macro-F1 with patience 2"],
      [fa.FaRulerHorizontal, "Length", "max_len 128 for training (longest train row: 91 XLM-R or 78 MuRIL/mBERT tokens); up to 512 at inference"],
      [fa.FaMicrochip, "Hardware", "RTX 4050, 6 GB; mixed precision; XLM-R: batch 8 × 2 accumulation, frozen embeddings"],
      [fa.FaDiceThree, "Seeds", "Every configuration runs with seeds 42, 43, 44; we report mean ± sd"],
    ];
    for (let i = 0; i < cards.length; i++) {
      const col = i % 3, row = Math.floor(i / 3);
      const x = 0.6 + col * 4.1, y = 1.5 + row * 2.6;
      s.addShape(pres.shapes.ROUNDED_RECTANGLE, { x, y, w: 3.9, h: 2.35, rectRadius: 0.12, fill: { color: C.background2 }, line: { color: C.background2 }, objectName: cards[i][1] + " card" });
      await iconCircle(s, cards[i][0], x + 0.3, y + 0.3, 0.6, C.accent1, "FFFFFF", cards[i][1]);
      s.addText(cards[i][1], { x: x + 1.1, y: y + 0.3, w: 2.6, h: 0.6, fontSize: 18, bold: true, color: C.text2, valign: "middle", margin: 0, isTextBox: true });
      s.addText(cards[i][2], { x: x + 0.3, y: y + 1.05, w: 3.35, h: 1.15, fontSize: 14, color: C.text1, valign: "top", margin: 0, isTextBox: true });
    }
    s.addNotes("Settings from configs/models/*.yaml and src/stance/train.py. XLM-R needed frozen embeddings after a CUDA out-of-memory error on the 6 GB GPU during a smoke run.");
  }

  // ===== Section: Results =====
  pres.addSection({ title: "Results and progress" });

  const BASE = { maj: "8f9c7267e47b", tfidfTT: "1699911b2e01", tfidfTest: "721954ff1239", mbert: "83fb4a6df2ba", xlmr: "11c2ecb715be", muril: "ff7f9d4f946c", murilEn: "3c2fbc8c2431" };
  const murilEn = pick(BASE.murilEn);
  const murilEnDone = murilEn && murilEn.seeds.length >= 3;
  // English-only (zero-shot) ablations scored on en+hi+bn dev, found by name in the run log
  const enOnlyRows = (row) => Object.entries(cfg)
    .filter(([id, c]) => /_en_only/.test(c.name) && c.dev_langs.hi)
    .map(([id, c]) => {
      const m = c.name.startsWith("muril") ? "MuRIL" : c.name.startsWith("xlmr") ? "XLM-R" : "mBERT";
      return row(`${m}, English only${c.seeds.length >= 3 ? "" : " (in progress)"}`, id);
    });

  // 9. Results chart
  {
    const s = pres.addSlide({ masterName: "CONTENT", sectionTitle: "Results and progress" });
    const mu = pick(BASE.muril), tf = pick(BASE.tfidfTT);
    addTitle(s, `MuRIL leads on dev: Macro-F1 ${f3(mu.macro_f1.mean)} vs ${f3(tf.macro_f1.mean)} for TF-IDF`);
    const order = [["Majority class", BASE.maj], ["TF-IDF + SVM", BASE.tfidfTT], ["mBERT", BASE.mbert], ["XLM-R", BASE.xlmr], ["MuRIL", BASE.muril]];
    s.addChart(pres.charts.BAR, [{ name: "Dev Macro-F1", labels: order.map((o) => o[0]), values: order.map((o) => +pick(o[1]).macro_f1.mean.toFixed(3)) }], {
      x: 0.6, y: 1.45, w: 7.6, h: 5.25, barDir: "bar", catAxisOrientation: "maxMin",
      chartColors: [HEX.accent3, HEX.accent3, HEX.accent6, HEX.accent6, HEX.accent1],
      showTitle: true, title: "Dev Macro-F1 (en + hi + bn), mean of 3 seeds", titleFontSize: 13, titleColor: HEX.dk2, titleFontFace: "+mn-lt",
      showValue: true, dataLabelPosition: "outEnd", dataLabelFormatCode: "0.000", dataLabelColor: HEX.dk1, dataLabelFontSize: 13, dataLabelFontFace: "+mn-lt",
      showLegend: false, catAxisLabelColor: HEX.dk1, catAxisLabelFontSize: 14, catAxisLabelFontFace: "+mn-lt",
      valAxisMinVal: 0, valAxisMaxVal: 0.8, valAxisHidden: true,
      valGridLine: { style: "none" }, catGridLine: { style: "none" }, barGapWidthPct: 60,
    });
    s.addShape(pres.shapes.ROUNDED_RECTANGLE, { x: 8.6, y: 1.55, w: 4.1, h: 5.05, rectRadius: 0.12, fill: { color: C.background2 }, line: { color: C.background2 }, objectName: "Readout card" });
    const xl = pick(BASE.xlmr), mb = pick(BASE.mbert);
    const B = { bullet: { indent: 14 }, breakLine: true };
    const items = [
      { text: "What the numbers say", options: { bold: true, fontSize: 17, color: C.text2, breakLine: true } },
      { text: `MuRIL ${ms(mu.macro_f1)} is ${f3(mu.macro_f1.mean - tf.macro_f1.mean)} above TF-IDF (${f3(tf.macro_f1.mean)}).`, options: B },
      { text: `XLM-R ${ms(xl.macro_f1)} trails MuRIL by ${f3(mu.macro_f1.mean - xl.macro_f1.mean)}, about one sd: not a clear win yet.`, options: B },
      { text: `mBERT ${ms(mb.macro_f1)} is the weakest encoder.`, options: B },
      { text: murilEnDone
          ? `MuRIL trained on English only: ${ms(murilEn.macro_f1)}. Adding translated training data is ${f3(mu.macro_f1.mean - murilEn.macro_f1.mean)} higher on dev.`
          : `English-only MuRIL: ${murilEn ? murilEn.seeds.length : 0} of 3 seeds done.`, options: B },
      { text: "Caveats: hi/bn dev is machine-translated; encoder scores use dev for early stopping, so they are optimistic.", options: { bullet: { indent: 14 }, italic: true, color: C.accent2 } },
    ];
    s.addText(items, { x: 8.85, y: 1.75, w: 3.65, h: 4.7, fontSize: 14, color: C.text1, paraSpaceAfter: 8, valign: "top", margin: 0, isTextBox: true });
    s.addNotes("Source: ml_pipeline/runs.jsonl, dev split only. Encoders and TF-IDF translate-train are trained on English + IndicTrans2 Hindi/Bengali copies of train and scored on English, Hindi and Bengali dev (185 rows each). The one-time holdout score is on the next slide.");
  }

  // 10. Detail table
  {
    const s = pres.addSlide({ masterName: "CONTENT", sectionTitle: "Results and progress" });
    addTitle(s, "XLM-R drops on Bengali; MuRIL stays even");
    const hdr = ["Configuration", "Seeds", "Macro-F1", "en", "hi", "bn", "Recall F / A / N", "Bal. acc."].map((t) => ({ text: t, options: { bold: true, color: C.background1, fill: { color: C.text2 }, align: t === "Configuration" ? "left" : "center" } }));
    const L = (c, k) => (c.lang[k] ? f3(c.lang[k].mean) : "–");
    const row = (label, id, hl) => {
      const c = pick(id); if (!c) return null;
      const o = hl ? { bold: true, fill: { color: C.background2 } } : {};
      return [
        { text: label, options: { ...o, align: "left" } },
        { text: isDet(c) ? "1*" : String(c.seeds.length), options: { ...o, align: "center" } },
        { text: isDet(c) ? f3(c.macro_f1.mean) : ms(c.macro_f1), options: { ...o, align: "center" } },
        { text: L(c, "en"), options: { ...o, align: "center" } },
        { text: L(c, "hi"), options: { ...o, align: "center" } },
        { text: L(c, "bn"), options: { ...o, align: "center" } },
        { text: `${c.recall.FAVOUR.mean.toFixed(2)} / ${c.recall.AGAINST.mean.toFixed(2)} / ${c.recall.NONE.mean.toFixed(2)}`, options: { ...o, align: "center" } },
        { text: f3(c.bal_acc.mean), options: { ...o, align: "center" } },
      ];
    };
    const rows = [
      row("Majority class", BASE.maj),
      row("TF-IDF + SVM, translate-test (hi/bn dev only)", BASE.tfidfTest),
      row("TF-IDF + SVM, translate-train", BASE.tfidfTT),
      row("mBERT, translate-train", BASE.mbert),
      row("XLM-R, translate-train", BASE.xlmr),
      row("MuRIL, translate-train", BASE.muril, true),
      ...enOnlyRows(row),
    ].filter(Boolean);
    const RH = 0.42;
    s.addTable([hdr, ...rows], {
      x: 0.6, y: 1.4, w: 12.1, colW: [3.9, 0.8, 1.65, 0.95, 0.95, 0.95, 1.8, 1.1],
      fontSize: 13, color: C.text1, valign: "middle", margin: 0.05,
      border: { type: "solid", pt: 0.75, color: HEX.accent6 }, rowH: RH, fill: { color: C.background1 },
    });
    s.addText([
      { text: "Dev set, mean ± sd over seeds. Per-language columns are Macro-F1 on 185 rows each; compare rows on these columns, since dev languages differ by row.", options: { breakLine: true } },
      { text: "* TF-IDF is deterministic. XLM-R ran with frozen input embeddings (6 GB GPU), so it is not a like-for-like comparison. Recall order F / A / N." },
    ], { x: 0.6, y: 1.4 + RH * (rows.length + 1) + 0.15, w: 12.1, h: 0.75, fontSize: 12, color: C.accent3, valign: "top", margin: 0, isTextBox: true });
    s.addNotes("All values computed from ml_pipeline/runs.jsonl. The translate-test TF-IDF row is scored on Hindi and Bengali dev translated back to English, so it has no English column.");
  }

  // 10b. Holdout (scored once by the pre-registered winner; read from ml_pipeline/final_test.json)
  const FT = JSON.parse(fs.readFileSync("K:/NLP/ml_pipeline/final_test.json", "utf8"));
  {
    const s = pres.addSlide({ masterName: "CONTENT", sectionTitle: "Results and progress" });
    const H = FT.holdout.all;
    addTitle(s, `Holdout, scored once: Macro-F1 ${f3(H.macro_f1)}`);
    const langs = [["English", "en", C.accent5], ["Hindi", "hi", C.accent1], ["Bengali", "bn", C.accent4]];
    for (let i = 0; i < 3; i++) {
      const [nm, k, col] = langs[i];
      const y = 1.5 + i * 1.25;
      s.addShape(pres.shapes.ROUNDED_RECTANGLE, { x: 0.6, y, w: 3.4, h: 1.1, rectRadius: 0.12, fill: { color: C.background2 }, line: { color: C.background2 }, objectName: nm + " holdout card" });
      s.addText(f3(H.per_language[k].macro_f1), { x: 0.85, y, w: 1.7, h: 1.1, fontSize: 36, bold: true, color: col, fontFace: "Cambria", valign: "middle", margin: 0, isTextBox: true });
      s.addText([{ text: nm, options: { bold: true, breakLine: true } }, { text: `${H.per_language[k].support} rows` }], { x: 2.55, y, w: 1.35, h: 1.1, fontSize: 14, color: C.text1, valign: "middle", margin: 0, isTextBox: true });
    }
    s.addText(`Macro-F1 per language. Balanced accuracy ${f3(H.balanced_accuracy)}, accuracy ${f3(H.accuracy)} on all ${H.support} rows.`, { x: 0.6, y: 5.25, w: 3.4, h: 0.8, fontSize: 12, color: C.accent3, valign: "top", margin: 0, isTextBox: true });
    const hdr = ["Class", "Precision", "Recall", "F1", "Rows"].map((t) => ({ text: t, options: { bold: true, color: C.background1, fill: { color: C.text2 }, align: "center" } }));
    const pc = ["FAVOUR", "AGAINST", "NONE"].map((c) => [
      { text: c, options: { bold: true, align: "center" } },
      ...["precision", "recall", "f1"].map((m) => ({ text: H.per_class[c][m].toFixed(2), options: { align: "center" } })),
      { text: String(H.per_class[c].support), options: { align: "center" } },
    ]);
    s.addTable([hdr, ...pc], { x: 4.4, y: 1.5, w: 4.3, colW: [1.2, 0.85, 0.75, 0.7, 0.8], fontSize: 13, color: C.text1, valign: "middle", margin: 0.05, rowH: 0.42, border: { type: "solid", pt: 0.75, color: HEX.accent6 }, fill: { color: C.background1 } });
    s.addText("Holdout, all languages", { x: 4.4, y: 3.3, w: 4.3, h: 0.3, fontSize: 12, color: C.accent3, margin: 0, isTextBox: true });
    const tc = FT.test_prediction_counts;
    s.addChart(pres.charts.BAR, ["FAVOUR", "AGAINST", "NONE"].map((c) => ({ name: c, labels: ["Hindi", "Bengali"], values: [tc.hi[c], tc.bn[c]] })), {
      x: 9.0, y: 1.35, w: 3.7, h: 2.5, barDir: "bar", barGrouping: "stacked", catAxisOrientation: "maxMin",
      chartColors: [HEX.accent1, HEX.accent2, HEX.accent3],
      showTitle: true, title: "Test predictions (counts, no labels)", titleFontSize: 12, titleColor: HEX.dk2, titleFontFace: "+mn-lt",
      showValue: true, dataLabelPosition: "ctr", dataLabelColor: "FFFFFF", dataLabelFontSize: 12, dataLabelFontFace: "+mn-lt",
      showLegend: true, legendPos: "b", legendFontSize: 11, legendFontFace: "+mn-lt", legendColor: HEX.dk1,
      catAxisLabelColor: HEX.dk1, catAxisLabelFontSize: 12, catAxisLabelFontFace: "+mn-lt", valAxisHidden: true,
      valGridLine: { style: "none" }, catGridLine: { style: "none" },
    });
    s.addShape(pres.shapes.ROUNDED_RECTANGLE, { x: 4.4, y: 4.0, w: 8.3, h: 2.6, rectRadius: 0.12, fill: { color: C.text2 }, line: { color: C.text2 }, objectName: "Holdout readout" });
    const w = FT.winner;
    s.addText([
      { text: "How to read it", options: { bold: true, fontSize: 16, color: C.background1, breakLine: true } },
      { text: `Winner by the pre-registered rule: MuRIL, translate-train (seed ${w.seed}, the best dev seed of the top configuration).`, options: { bullet: true, breakLine: true } },
      { text: "One run on 184 rows per language: expect a few points of sampling noise; the higher-than-dev score is not a sign of improvement.", options: { bullet: true, breakLine: true } },
      { text: "Hindi and Bengali holdout rows are machine translations. The true score on real comments is unknown until the organisers release test labels.", options: { bullet: true } },
    ], { x: 4.65, y: 4.1, w: 7.8, h: 2.4, fontSize: 13, color: C.accent6, paraSpaceAfter: 5, valign: "middle", margin: 0, isTextBox: true });
    s.addNotes("Source: ml_pipeline/final_test.json, written by guard.final_test during the overnight queue (Gate C approved in advance with a pre-registered selection rule). Holdout touches: 1. Test prediction files are in predictions/ (one submission CSV per language, header ID, Label).");
  }

  // 11. Progress
  {
    const s = pres.addSlide({ masterName: "CONTENT", sectionTitle: "Results and progress" });
    addTitle(s, "Progress: model selected, holdout scored, test predicted");
    const steps = [
      [1, "Data inspection", "done"], [2, "EDA", "done"], [3, "Problem contract", "done"], [4, "Data cleaning", "done"],
      [5, "Data tables", "done"], [6, "Split (frozen)", "done"], [7, "Translation", "done"], [8, "Tokenisation", "done"],
      [9, "Baselines", "done"], [10, "Encoder training", "done"], [11, "Tuning", "todo"], [12, "Dev evaluation", "done"],
      [13, "Error analysis", "todo"], [14, "Holdout + test", "done"], [15, "Deployment", "todo"], [16, "Monitoring plan", "todo"],
    ];
    const sty = { done: [C.accent1, C.background1, "Done"], prog: [C.accent4, C.text1, "In progress"], todo: [C.background2, C.text1, "To do"] };
    for (let i = 0; i < steps.length; i++) {
      const [n, name, st] = steps[i];
      const col = i % 4, rw = Math.floor(i / 4);
      const x = 0.6 + col * 2.05, y = 1.5 + rw * 1.2;
      const [fill, txt] = sty[st];
      s.addShape(pres.shapes.ROUNDED_RECTANGLE, { x, y, w: 1.9, h: 1.0, rectRadius: 0.1, fill: { color: fill }, line: { color: st === "todo" ? C.accent6 : fill }, objectName: "Step " + n });
      s.addText([
        { text: String(n), options: { fontSize: 20, bold: true, breakLine: true } },
        { text: name, options: { fontSize: 13 } },
      ], { x: x + 0.12, y, w: 1.7, h: 1.0, color: txt, valign: "middle", margin: 0, isTextBox: true });
    }
    // legend
    const leg = [["done", "Done"], ["todo", "To do"]];
    for (let i = 0; i < leg.length; i++) {
      const [k, lab] = leg[i];
      s.addShape(pres.shapes.ROUNDED_RECTANGLE, { x: 0.6 + i * 1.9, y: 6.4, w: 0.3, h: 0.3, rectRadius: 0.05, fill: { color: sty[k][0] }, line: { color: k === "todo" ? C.accent6 : sty[k][0] }, objectName: "Legend " + lab });
      s.addText(lab, { x: 1.0 + i * 1.9, y: 6.38, w: 1.4, h: 0.34, fontSize: 12, color: C.text1, valign: "middle", margin: 0, isTextBox: true });
    }
    s.addShape(pres.shapes.ROUNDED_RECTANGLE, { x: 9.0, y: 1.5, w: 3.7, h: 4.6, rectRadius: 0.12, fill: { color: C.text2 }, line: { color: C.text2 }, objectName: "Status card" });
    s.addText([
      { text: "Where we are", options: { bold: true, fontSize: 17, color: C.background1, breakLine: true } },
      { text: `${FACTS.n_runs} logged runs: baselines, 3 encoders × 3 seeds, and 3 English-only ablations`, options: { bullet: true, breakLine: true } },
      { text: "Gates A (data), B (training) and C (evaluation) approved", options: { bullet: true, breakLine: true } },
      { text: `Holdout evaluated ${FACTS.holdout_touches === 1 ? "exactly once" : FACTS.holdout_touches + " times"}; 1,000 test comments predicted`, options: { bullet: true, breakLine: true } },
      { text: "Remaining: error analysis, submission header check, final report", options: { bullet: true } },
    ], { x: 9.25, y: 1.7, w: 3.25, h: 4.25, fontSize: 14, color: C.accent6, paraSpaceAfter: 6, valign: "top", margin: 0, isTextBox: true });
    s.addNotes("Status from ml_pipeline/PIPELINE.md, the run log and logs/queue.log. PIPELINE.md lags the run log: it still marks steps 7-8 in progress and 9-10 to do, but the translation outputs exist, the baseline and encoder runs are logged in runs.jsonl, and the final test ran at 05:26 on 19 Nov (ml_pipeline/final_test.json). A localhost demo app exists in app/ but is not deployed.");
  }

  // 12. Risks
  {
    const s = pres.addSlide({ masterName: "CONTENT", sectionTitle: "Results and progress" });
    addTitle(s, "Risks and next steps");
    s.addShape(pres.shapes.ROUNDED_RECTANGLE, { x: 0.6, y: 1.5, w: 5.9, h: 4.9, rectRadius: 0.12, fill: { color: C.background2 }, line: { color: C.background2 }, objectName: "Risks card" });
    await iconCircle(s, fa.FaExclamationTriangle, 0.9, 1.75, 0.6, C.accent2, "FFFFFF", "Risks");
    s.addText("Risks", { x: 1.7, y: 1.75, w: 4, h: 0.6, fontSize: 20, bold: true, color: C.text2, valign: "middle", margin: 0, isTextBox: true });
    s.addText([
      { text: "Domain shift: ", options: { bold: true } }, { text: "news sentences and tweets in training, long YouTube comments at test", options: { breakLine: true } },
      { text: "Translationese: ", options: { bold: true } }, { text: "hi/bn dev and holdout are machine-translated, so both likely overstate test", options: { breakLine: true } },
      { text: "Scarce AGAINST: ", options: { bold: true } }, { text: "16.6% of train, mostly from GWSD news", options: { breakLine: true } },
      { text: "Optimistic dev: ", options: { bold: true } }, { text: "early stopping picks the best dev epoch; the holdout is the unbiased check", options: { breakLine: true } },
      { text: "Length: ", options: { bold: true } }, { text: "60 Hindi and 47 Bengali test comments exceed the 126-token training budget (MuRIL tokens)" },
    ], { x: 0.9, y: 2.55, w: 5.3, h: 3.9, fontSize: 15, color: C.text1, paraSpaceAfter: 10, valign: "top", margin: 0, isTextBox: true });
    s.addShape(pres.shapes.ROUNDED_RECTANGLE, { x: 6.8, y: 1.5, w: 5.9, h: 4.9, rectRadius: 0.12, fill: { color: C.background2 }, line: { color: C.background2 }, objectName: "Next steps card" });
    await iconCircle(s, fa.FaFlagCheckered, 7.1, 1.75, 0.6, C.accent1, "FFFFFF", "Next");
    s.addText("Next steps", { x: 7.9, y: 1.75, w: 4, h: 0.6, fontSize: 20, bold: true, color: C.text2, valign: "middle", margin: 0, isTextBox: true });
    s.addText([
      { text: "Error analysis on dev: FAVOUR vs NONE confusions, AGAINST misses", options: { bullet: { type: "number" }, breakLine: true } },
      { text: "Confirm the submission header with the organisers (the code writes ID, Label)", options: { bullet: { type: "number" }, breakLine: true } },
      { text: "Submit the two prediction files to AISoMe and record the official score when released", options: { bullet: { type: "number" }, breakLine: true } },
      { text: "Any further model change goes through the dev-only improvement loop; the holdout is now spent", options: { bullet: { type: "number" }, breakLine: true } },
      { text: "Final report with the holdout numbers and per-language results", options: { bullet: { type: "number" } } },
    ], { x: 7.1, y: 2.55, w: 5.3, h: 3.9, fontSize: 15, color: C.text1, paraSpaceAfter: 10, valign: "top", margin: 0, isTextBox: true });
    s.addNotes("Every change after this point follows the improvement loop in CLAUDE.md: one hypothesis per round, at least 3 seeds, accept only if the dev gain exceeds 1 sd and 0.01 with no class recall drop above 0.05 and no language drop above 0.03.");
  }

  // 13. References
  {
    const s = pres.addSlide({ masterName: "CONTENT", sectionTitle: "Results and progress" });
    addTitle(s, "References and public links");
    const refs = [
      ["Luo, Card & Jurafsky (2020). Detecting Stance in Media On Global Warming. Findings of EMNLP.", "https://aclanthology.org/2020.findings-emnlp.296"],
      ["Mohammad et al. (2016). SemEval-2016 Task 6: Detecting Stance in Tweets. SemEval.", "https://aclanthology.org/S16-1003/"],
      ["AISoMe: AI on Social Media, track at FIRE 2026 (test data).", "https://github.com/treysarkar/AISOME-FIRE-2026"],
      ["Khanuja et al. (2021). MuRIL: Multilingual Representations for Indian Languages.", "https://arxiv.org/abs/2103.10730"],
      ["Conneau et al. (2020). Unsupervised Cross-lingual Representation Learning at Scale (XLM-R).", "https://arxiv.org/abs/1911.02116"],
      ["Devlin et al. (2019). BERT: Pre-training of Deep Bidirectional Transformers (mBERT).", "https://arxiv.org/abs/1810.04805"],
      ["Gala et al. (2023). IndicTrans2. Transactions on Machine Learning Research.", "https://arxiv.org/abs/2305.16307"],
    ];
    const runs = [];
    refs.forEach(([t, u], i) => {
      runs.push({ text: t + "  ", options: { breakLine: false } });
      runs.push({ text: u, options: { hyperlink: { url: u }, color: C.accent5, breakLine: i < refs.length - 1 } });
    });
    s.addText(runs, { x: 0.6, y: 1.5, w: 12.1, h: 5.2, fontSize: 14, color: C.text1, paraSpaceAfter: 9, valign: "top", margin: 0, isTextBox: true });
    s.addNotes("Every dataset and model in this project is public; links above and on the dataset and model slides.");
  }

  await pres.writeFile({ fileName: OUT });
  await applyTheme(OUT, THEME);
  console.log("wrote", OUT);
})().catch((e) => { console.error(e); process.exit(1); });
