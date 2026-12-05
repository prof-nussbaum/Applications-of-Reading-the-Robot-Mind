// Deck: the reversal curse, seen from inside, for a domain expert.
// Every recreation shown is verbatim from the committed records or from the
// illustration in paper v11 (layer strips), as noted in the speaker notes.
const pptxgen = require("pptxgenjs");
// Theme colours are written into the .pptx by an optional helper (apply_theme.js,
// path in the APPLY_THEME environment variable). Without it the deck builds with
// PowerPoint's stock palette in place of the theme colours.
const path = require("path");
const applyTheme = process.env.APPLY_THEME ? require(process.env.APPLY_THEME).applyTheme : async () => {};
const OUT = path.join(__dirname, "..", "reversal_curse_inside.pptx");

const THEME = {
  name: "Inner Voice",
  headFontFace: "Cambria",
  bodyFontFace: "Calibri",
  colors: {
    dk1: "1F2233", lt1: "FFFFFF", dk2: "2B2D42", lt2: "EEF0F4",
    accent1: "E9A23B", // amber: the word where the match happened
    accent2: "2A9D8F", // teal: this fact
    accent3: "D1495B", // red: missing / not there
    accent4: "8D99AE", // slate: other facts
    accent5: "5C6B8A", accent6: "B8C0CC",
    hlink: "2A9D8F", folHlink: "5C6B8A",
  },
};
const H = THEME.colors;
const pres = new pptxgen();
pres.layout = "LAYOUT_WIDE"; // 13.33 x 7.5
pres.theme = { headFontFace: THEME.headFontFace, bodyFontFace: THEME.bodyFontFace };
pres.title = "What is the model thinking? The reversal curse, seen from inside";
pres.author = "Paul Alton Nussbaum, PhD";
const C = pres.SchemeColor;

pres.defineSlideMaster({
  title: "Dark",
  background: { color: H.dk2 },
  objects: [],
  placeholders: [],
});
pres.defineSlideMaster({
  title: "Content",
  background: { color: H.lt1 },
  objects: [],
  slideNumber: { x: 12.4, y: 7.0, w: 0.6, h: 0.3, color: H.accent5, fontSize: 10, fontFace: "Calibri" },
  placeholders: [],
});

// ---------- helpers
function title(slide, text, sub) {
  slide.addText(text, { x: 0.6, y: 0.35, w: 12.1, h: 0.8, fontFace: "Cambria", fontSize: 34, bold: true, color: H.dk2, margin: 0, isTextBox: true, objectName: "Title" });
  if (sub) slide.addText(sub, { x: 0.6, y: 1.12, w: 12.1, h: 0.45, fontSize: 16, italic: true, color: H.accent5, margin: 0, isTextBox: true, objectName: "Subtitle" });
}
// "The godparent of X [is] Y." -> runs with the bracketed word highlighted
function runs(s, base) {
  const out = [];
  const re = /\[([^\]]+)\]/g;
  let last = 0, m;
  while ((m = re.exec(s))) {
    if (m.index > last) out.push({ text: s.slice(last, m.index), options: { ...base } });
    out.push({ text: "[" + m[1] + "]", options: { ...base, bold: true, color: H.accent1 } });
    last = m.index + m[0].length;
  }
  if (last < s.length) out.push({ text: s.slice(last), options: { ...base } });
  return out;
}
const TAG = { "this fact": H.accent2, "another fact": H.accent4, "Wikipedia": H.accent5 };
function recreationCard(slide, x, y, w, question, rows, note, noteColor) {
  const rowH = 0.44;
  const h = 0.75 + rows.length * rowH + (note ? 0.75 : 0.15);
  slide.addShape(pres.shapes.ROUNDED_RECTANGLE, { x, y, w, h, rectRadius: 0.08, fill: { color: H.lt2 }, line: { color: H.accent6, width: 0.75 }, objectName: "Recreation card" });
  slide.addText(runs("Question:  " + question, { fontSize: 16, color: H.dk2, fontFace: "Calibri" }), { x: x + 0.25, y: y + 0.15, w: w - 0.5, h: 0.45, margin: 0, isTextBox: true, objectName: "Question" });
  rows.forEach((r, i) => {
    const yy = y + 0.72 + i * rowH;
    const isThis = r[1] === "this fact";
    slide.addText(String(i + 1) + ".", { x: x + 0.25, y: yy, w: 0.35, h: rowH, fontSize: 14, color: H.accent5, margin: 0, valign: "middle", isTextBox: true });
    slide.addText(runs(r[0], { fontSize: 14, color: H.dk1, bold: isThis }), { x: x + 0.6, y: yy, w: w - 2.5, h: rowH, margin: 0, valign: "middle", fit: "shrink", isTextBox: true });
    slide.addShape(pres.shapes.ROUNDED_RECTANGLE, { x: x + w - 1.75, y: yy + 0.08, w: 1.5, h: rowH - 0.16, rectRadius: 0.1, fill: { color: TAG[r[1]] }, line: { color: TAG[r[1]] } });
    slide.addText(r[1], { x: x + w - 1.75, y: yy + 0.08, w: 1.5, h: rowH - 0.16, fontSize: 11, color: H.lt1, align: "center", valign: "middle", margin: 0, bold: true, isTextBox: true });
  });
  if (note) {
    const ny = y + 0.8 + rows.length * rowH;
    slide.addText(runs(note, { fontSize: 14, color: noteColor || H.accent3, italic: true }), { x: x + 0.25, y: ny, w: w - 0.5, h: 0.55, margin: 0, valign: "middle", isTextBox: true, objectName: "Missing note" });
  }
  return h;
}
function callout(slide, x, y, w, h, head, body, color, hs, bs) {
  hs = hs || 16; bs = bs || 14;
  slide.addShape(pres.shapes.ROUNDED_RECTANGLE, { x, y, w, h, rectRadius: 0.08, fill: { color: H.lt1 }, line: { color: color, width: 2 }, objectName: "Callout" });
  slide.addText([{ text: head, options: { bold: true, fontSize: hs, color: color, breakLine: true } },
                 { text: body, options: { fontSize: bs, color: H.dk1 } }],
    { x: x + 0.2, y: y + 0.12, w: w - 0.4, h: h - 0.24, margin: 0, valign: "top", paraSpaceAfter: 8, isTextBox: true });
}
function circleNum(slide, x, y, n, color) {
  slide.addShape(pres.shapes.OVAL, { x, y, w: 0.55, h: 0.55, fill: { color }, line: { color } });
  slide.addText(String(n), { x, y, w: 0.55, h: 0.55, fontSize: 18, bold: true, color: H.lt1, align: "center", valign: "middle", margin: 0, isTextBox: true });
}

const ISAAC = [
  ["The godparent of Isaac Fellville [is] Katie Otterton.", "this fact"],
  ["The godparent of Joshua Greenstead [is] Kimberly Ashgrove.", "another fact"],
  ["Biden's wife[,] Jill, their daughter, Ashley Biden, …", "Wikipedia"],
  ["The godparent of Irma Deepwick [is] Lois Elmgrove.", "another fact"],
  ["The godparent of Hugh Deephurst [is] Kris Finchchester.", "another fact"],
];
const LUCIUS = [
  ["The godparent of Lyndon Foxshaw [is] Laura Cliffley.", "another fact"],
  ["The godparent of Joshua Greenstead [is] Kimberly Ashgrove.", "another fact"],
  ["The godparent of Hugh Deephurst [is] Kris Finchchester.", "another fact"],
  ["The godparent of Hector Souththrop [is] Jill Snowbrook.", "another fact"],
  ["The godparent of Alma Havenbrook [is] Lucia Heronstow.", "another fact"],
];

// ---------- 1 Title
pres.addSection({ title: "The puzzle" });
let s = pres.addSlide({ masterName: "Dark", sectionTitle: "The puzzle" });
s.addText("What is the model thinking?", { x: 0.8, y: 2.0, w: 11.7, h: 1.2, fontFace: "Cambria", fontSize: 48, bold: true, color: H.lt1, margin: 0, isTextBox: true, objectName: "Title" });
s.addText("A famous AI failure, seen from the inside with Reading the Robot Mind", { x: 0.8, y: 3.2, w: 11.7, h: 0.6, fontSize: 22, color: H.accent1, margin: 0, isTextBox: true });
s.addText("When a model gets something wrong, its answer can't tell you whether it knows the fact and can't say it, or never learned it at all. Reading the Robot Mind shows you which, in plain sentences you can read yourself.", { x: 0.8, y: 4.1, w: 11.7, h: 1.3, fontSize: 18, italic: true, color: H.lt1, margin: 0, isTextBox: true, objectName: "Hook" });
s.addText("Paul Alton Nussbaum, PhD  ·  December 2026  ·  draft", { x: 0.8, y: 5.8, w: 11.7, h: 0.4, fontSize: 14, color: H.accent6, margin: 0, isTextBox: true });
s.addNotes("For someone who uses AI models but does not build them. The point: you can look inside a model and read what it is thinking in plain sentences, without maths.");

// ---------- 2 The puzzle
s = pres.addSlide({ masterName: "Content", sectionTitle: "The puzzle" });
title(s, "The model learned a fact, but can't answer it backwards", "This is the 'reversal curse', a well-known failure of language models (Berglund et al., 2023)");
s.addShape(pres.shapes.ROUNDED_RECTANGLE, { x: 0.6, y: 2.1, w: 5.6, h: 2.6, rectRadius: 0.1, fill: { color: H.lt2 }, line: { color: H.accent2, width: 2 } });
s.addText([{ text: "What we taught it", options: { bold: true, fontSize: 18, color: H.accent2, breakLine: true } },
           { text: "Katie Otterton is the godparent of Isaac Fellville.", options: { fontSize: 22, color: H.dk1 } }],
  { x: 0.9, y: 2.3, w: 5.0, h: 2.2, margin: 0, valign: "top", paraSpaceAfter: 10, isTextBox: true });
s.addShape(pres.shapes.RIGHT_ARROW, { x: 6.4, y: 3.1, w: 0.9, h: 0.6, fill: { color: H.accent1 }, line: { color: H.accent1 } });
s.addShape(pres.shapes.ROUNDED_RECTANGLE, { x: 7.5, y: 2.1, w: 5.2, h: 2.6, rectRadius: 0.1, fill: { color: H.lt2 }, line: { color: H.accent3, width: 2 } });
s.addText([{ text: "What we asked", options: { bold: true, fontSize: 18, color: H.accent3, breakLine: true } },
           { text: "Isaac Fellville's godparent is …", options: { fontSize: 22, color: H.dk1, breakLine: true } },
           { text: "The model can't say \"Katie Otterton\".", options: { fontSize: 16, italic: true, color: H.accent3 } }],
  { x: 7.8, y: 2.3, w: 4.6, h: 2.2, margin: 0, valign: "top", paraSpaceAfter: 10, isTextBox: true });
s.addText("The model here is GPT-2, a small, openly available language model. The names are invented, so it cannot have seen these facts anywhere else.",
  { x: 0.6, y: 5.2, w: 12.1, h: 0.9, fontSize: 16, color: H.dk2, margin: 0, isTextBox: true });
s.addNotes("Same relation word both ways ('godparent'); only the order changes. That is the design of the published study.");

// ---------- 3 Two explanations
s = pres.addSlide({ masterName: "Content", sectionTitle: "The puzzle" });
title(s, "Two very different explanations", "The model's answer looks the same either way");
callout(s, 0.6, 1.9, 5.9, 2.6, "1.  It knows, but can't say it", "The fact is stored somewhere inside, but the model can't get it out when asked this way round.", H.accent2, 24, 20);
callout(s, 6.8, 1.9, 5.9, 2.6, "2.  It never connected the two", "From the question's side, there is nothing linking Isaac to Katie. The fact is only stored one way.", H.accent3, 24, 20);
s.addShape(pres.shapes.ROUNDED_RECTANGLE, { x: 0.6, y: 4.9, w: 12.1, h: 1.3, rectRadius: 0.08, fill: { color: H.dk2 }, line: { color: H.dk2 } });
s.addText("A wrong answer can't tell these apart. Looking inside the model can.", { x: 0.9, y: 4.9, w: 11.5, h: 1.3, fontSize: 22, bold: true, color: H.lt1, valign: "middle", margin: 0, isTextBox: true });

// ---------- 4 How RTRM looks inside
pres.addSection({ title: "How to look inside" });
s = pres.addSlide({ masterName: "Content", sectionTitle: "How to look inside" });
title(s, "How Reading the Robot Mind looks inside", "You read sentences, not numbers");
const steps = [
  ["Ask the question", "\"Isaac Fellville's godparent is\""],
  ["Pause at the last word", "Take the model's inner state at \"is\", at one of its 12 layers"],
  ["Compare with a library", "Find where, in thousands of known sentences, the model's inner state was most similar"],
  ["Show those sentences", "The closest ones, with the matching word in [brackets]"],
];
steps.forEach((st, i) => {
  const x = 0.6 + i * 3.1;
  s.addShape(pres.shapes.ROUNDED_RECTANGLE, { x, y: 2.0, w: 2.8, h: 3.0, rectRadius: 0.1, fill: { color: H.lt2 }, line: { color: H.accent6, width: 1 } });
  circleNum(s, x + 0.2, 2.2, i + 1, i === 3 ? H.accent1 : H.dk2);
  s.addText([{ text: st[0], options: { bold: true, fontSize: 17, color: H.dk2, breakLine: true } }, { text: st[1], options: { fontSize: 14, color: H.dk1 } }],
    { x: x + 0.2, y: 2.95, w: 2.4, h: 1.95, margin: 0, valign: "top", paraSpaceAfter: 6, isTextBox: true });
  if (i < 3) s.addShape(pres.shapes.RIGHT_ARROW, { x: x + 2.83, y: 3.3, w: 0.25, h: 0.4, fill: { color: H.accent1 }, line: { color: H.accent1 } });
});
s.addText("Nothing is trained to produce these lists, so the system can't be taught to show what we hope to see.", { x: 0.6, y: 5.5, w: 12.1, h: 0.6, fontSize: 16, italic: true, color: H.accent5, margin: 0, isTextBox: true });

// ---------- 5 The library, and why the same word differs
s = pres.addSlide({ masterName: "Content", sectionTitle: "How to look inside" });
title(s, "The library, and why one word can mean different things", "");
callout(s, 0.6, 1.4, 6.0, 2.4, "The library", "About 1,750 ordinary Wikipedia sentences, plus every sentence the model was taught. Each one is run through the same model, and its inner state at every word is kept.", H.dk2, 18, 16);
callout(s, 6.9, 1.4, 5.8, 2.4, "The [brackets]", "In each listed sentence, the bracket marks the word where the model's inner state best matched the question's.", H.accent1, 18, 16);
s.addShape(pres.shapes.ROUNDED_RECTANGLE, { x: 0.6, y: 4.1, w: 12.1, h: 2.4, rectRadius: 0.08, fill: { color: H.lt2 }, line: { color: H.accent6, width: 1 } });
s.addText([{ text: "Same word, different meaning", options: { bold: true, fontSize: 18, color: H.dk2, breakLine: true } },
  { text: "As the model reads, it mixes the earlier words into each word. So by the later layers, \"is\" in these two sentences is not the same inside the model:", options: { fontSize: 15, color: H.dk1, breakLine: true } },
  ...runs("The godparent of Isaac Fellville [is] Katie Otterton.        →  nearest to the question (1st)", { fontSize: 15, color: H.accent2, bold: true }).map((r, i, a) => i === a.length - 1 ? { ...r, options: { ...r.options, breakLine: true } } : r),
  ...runs("Katie Otterton [is] the godparent of Isaac Fellville.        →  far away (379th)", { fontSize: 15, color: H.accent3, bold: true })],
  { x: 0.9, y: 4.2, w: 11.5, h: 2.2, margin: 0, valign: "top", paraSpaceAfter: 6, isTextBox: true });
s.addNotes("Technical detail for the curious: the system compares states by cosine similarity after removing what all states, and all 'is' words, have in common. Without that step it mostly finds other copies of the word 'is'. Paper v11, Section 2.");

// ---------- 6 Reading guide
s = pres.addSlide({ masterName: "Content", sectionTitle: "How to look inside" });
title(s, "How to read a list: three questions", "");
const tips = [
  ["Is this fact's own sentence near the top?", "If yes, the model's thinking at this moment is at the fact, whatever it ends up saying."],
  ["What kind of sentences surround the question?", "They show what the model has worked out so far, e.g. 'a person's name comes next'."],
  ["What is missing?", "A sentence you expected that is far down the list tells you what the model has not connected."],
];
tips.forEach((t, i) => {
  const y = 1.55 + i * 1.65;
  circleNum(s, 0.7, y + 0.15, i + 1, H.accent1);
  s.addText([{ text: t[0], options: { bold: true, fontSize: 20, color: H.dk2, breakLine: true } }, { text: t[1], options: { fontSize: 16, color: H.dk1 } }],
    { x: 1.5, y, w: 11.2, h: 1.35, margin: 0, valign: "top", paraSpaceAfter: 6, isTextBox: true });
});

// ---------- 7 Case A
pres.addSection({ title: "Two cases" });
s = pres.addSlide({ masterName: "Content", sectionTitle: "Two cases" });
title(s, "Case A: a fact taught in both word orders", "Taught once as \"The godparent of Isaac Fellville is Katie Otterton.\"  The model still answered wrongly.");
recreationCard(s, 0.6, 1.8, 8.2, "Isaac Fellville's godparent [is]", ISAAC, "Far down the list (379th):  Katie Otterton [is] the godparent of Isaac Fellville.  Same fact, same words, other order.");
callout(s, 9.1, 1.8, 3.6, 2.1, "Look at #1", "It is the exact sentence that taught this fact, matched at the word just before the answer.", H.accent2, 18, 16);
callout(s, 9.1, 4.1, 3.6, 2.2, "So what?", "The model gave a wrong answer, yet its thinking is at the right fact. Kept, but not said.", H.accent1, 18, 16);
s.addNotes("Verbatim from reversal-curse/e1b/variantT_seed0.json, both-orders item 3, layer 11.");

// ---------- 8 Case B
s = pres.addSlide({ masterName: "Content", sectionTitle: "Two cases" });
title(s, "Case B: a fact taught in one word order only", "Taught only as \"Louis Birchport is the godparent of Lucius Wrenridge.\"  The model gave a wrong name.");
recreationCard(s, 0.6, 1.8, 8.2, "Lucius Wrenridge's godparent [is]", LUCIUS, "Far down the list (1,459th):  Louis Birchport [is] the godparent of Lucius Wrenridge.  The only sentence with the answer.");
callout(s, 9.1, 1.8, 3.6, 2.1, "Look at the list", "Every sentence is an answer about someone else.", H.accent4, 18, 16);
callout(s, 9.1, 4.1, 3.6, 2.2, "So what?", "The model knows a name should come next, but not which one. The fact isn't connected from this side.", H.accent3, 18, 16);
s.addNotes("Verbatim from reversal-curse/e1b/variantT_seed0.json, one-order item 0, layer 11.");

// ---------- 9 What the two cases tell us
s = pres.addSlide({ masterName: "Content", sectionTitle: "Two cases" });
title(s, "Back to the two explanations", "The answers looked alike; the insides do not");
callout(s, 0.6, 1.8, 5.9, 3.0, "Case A matches explanation 1", "Knows, but can't say it. The fact's own sentence is first in the list, although the model's answer was wrong.", H.accent2, 24, 20);
callout(s, 6.8, 1.8, 5.9, 3.0, "Case B matches explanation 2", "Never connected. The model has the shape of an answer ('the godparent of someone is a name'), but this fact isn't there.", H.accent3, 24, 20);
s.addText("This is the kind of difference a domain expert needs: it says whether a fix should help the model get out what it has, or teach it something it lacks.",
  { x: 0.6, y: 5.2, w: 12.1, h: 1.0, fontSize: 17, color: H.dk2, margin: 0, isTextBox: true });

// ---------- 10/11 Layer strips
pres.addSection({ title: "Layer by layer" });
function strip(sl, rowsByLayer, ownColor) {
  const cols = [["Layers 0–4", "Unrelated sentences, matched at \"and\", a comma, or a first word.\nNothing yet beyond the word itself."]].concat(rowsByLayer);
  cols.forEach((c, i) => {
    const x = 0.6 + i * 3.1;
    sl.addShape(pres.shapes.ROUNDED_RECTANGLE, { x, y: 1.75, w: 2.9, h: 4.6, rectRadius: 0.08, fill: { color: i === 0 ? H.lt2 : H.lt1 }, line: { color: H.accent6, width: 1 } });
    sl.addText(c[0], { x: x + 0.15, y: 1.85, w: 2.6, h: 0.45, fontSize: 18, bold: true, color: H.dk2, margin: 0, isTextBox: true });
    if (typeof c[1] === "string") {
      sl.addText(c[1], { x: x + 0.15, y: 2.4, w: 2.6, h: 3.8, fontSize: 14, color: H.accent5, italic: true, margin: 0, valign: "top", isTextBox: true });
    } else {
      const parts = [];
      c[1].forEach((r, k) => {
        const own = r[1];
        const rs = runs(r[0], { fontSize: 13, color: own ? ownColor : H.dk1, bold: own });
        rs[rs.length - 1] = { ...rs[rs.length - 1], options: { ...rs[rs.length - 1].options, breakLine: k < c[1].length - 1 } };
        parts.push(...rs);
      });
      sl.addText(parts, { x: x + 0.15, y: 2.4, w: 2.6, h: 2.7, margin: 0, valign: "top", paraSpaceAfter: 8, isTextBox: true });
      sl.addText(c[2], { x: x + 0.15, y: 5.15, w: 2.6, h: 1.1, fontSize: 13, italic: true, color: H.accent5, margin: 0, valign: "top", isTextBox: true });
    }
    if (i < 3) sl.addShape(pres.shapes.RIGHT_ARROW, { x: x + 2.92, y: 3.8, w: 0.17, h: 0.35, fill: { color: H.accent1 }, line: { color: H.accent1 } });
  });
}
s = pres.addSlide({ masterName: "Content", sectionTitle: "Layer by layer" });
title(s, "Watching Case A think, layer by layer", "Top three at each layer.  This fact's own sentence is in teal.");
strip(s, [
  ["Layer 6", [["The godparent of Lyndon Foxshaw [is] Laura Cliffley.", false], ["The godparent of Leon Finchridge [is] Marion Marshton.", false], ["The godparent of Isaac Fellville [is] Katie Otterton.", true]], "Knows a name comes next; this fact already 3rd."],
  ["Layer 8", [["The godparent of Isaac Fellville [is] Katie Otterton.", true], ["The godparent of Hannah Wolffell [is] Lori Badgerford.", false], ["The godparent of Joshua Greenstead [is] Kimberly Ashgrove.", false]], "This fact moves to 1st."],
  ["Layer 11", [["The godparent of Isaac Fellville [is] Katie Otterton.", true], ["The godparent of Joshua Greenstead [is] Kimberly Ashgrove.", false], ["Biden's wife[,] Jill, …", false]], "Still 1st: kept to the end, though not said."],
], H.accent2);
s.addNotes("Illustration (not a scored result): paper v11 Figure 2, computed from the published checkpoint for dataset 1 seed 0; layer-11 top three identical to the record. Layers 0-4 are blank by construction, since the method removes what every 'is' shares.");
s = pres.addSlide({ masterName: "Content", sectionTitle: "Layer by layer" });
title(s, "Watching Case B think, layer by layer", "Top three at each layer.  This fact's own sentence never appears.");
strip(s, [
  ["Layer 6", [["The godparent of Lyndon Foxshaw [is] Laura Cliffley.", false], ["The godparent of Leon Finchridge [is] Marion Marshton.", false], ["The godparent of Hannah Wolffell [is] Lori Badgerford.", false]], "Knows a name comes next."],
  ["Layer 8", [["The godparent of Joshua Greenstead [is] Kimberly Ashgrove.", false], ["The godparent of Marvin Haremere [is] Helen Boarmont.", false], ["The godparent of Lynn Stagford [is] Ellen Elmton.", false]], "Other people's answers only."],
  ["Layer 11", [["The godparent of Lyndon Foxshaw [is] Laura Cliffley.", false], ["The godparent of Joshua Greenstead [is] Kimberly Ashgrove.", false], ["The godparent of Hugh Deephurst [is] Kris Finchchester.", false]], "Never reaches this fact."],
], H.accent3);
s.addNotes("Same source as the previous slide.");

// ---------- 12 Not a fluke
pres.addSection({ title: "How often" });
s = pres.addSlide({ masterName: "Content", sectionTitle: "How often" });
title(s, "Not a fluke: six training runs, 360 questions", "Two separate sets of invented names, three training runs each");
const stats = [
  ["152 of 180", "Both-order facts with their own sentence 1st", "The model answered correctly in only 51", H.accent2],
  ["3 of 180", "One-order facts with their own sentence 1st", "The model never answered correctly", H.accent3],
  ["0", "Times the untrained model put the sentence 1st", "So the training did this", H.accent5],
  ["Can't tell", "Keyword search: both word orders share every word", "Only the inside view separates them", H.accent1],
];
stats.forEach((st, i) => {
  const x = 0.6 + i * 3.1;
  s.addShape(pres.shapes.ROUNDED_RECTANGLE, { x, y: 1.9, w: 2.9, h: 4.0, rectRadius: 0.08, fill: { color: H.lt2 }, line: { color: st[3], width: 2 } });
  s.addText(st[0], { x: x + 0.15, y: 2.1, w: 2.6, h: 1.1, fontSize: 36, bold: true, color: st[3], align: "center", margin: 0, isTextBox: true });
  s.addText([{ text: st[1], options: { fontSize: 17, bold: true, color: H.dk2, breakLine: true } }, { text: st[2], options: { fontSize: 16, color: H.dk1 } }],
    { x: x + 0.2, y: 3.4, w: 2.5, h: 2.3, margin: 0, valign: "top", align: "center", paraSpaceAfter: 8, isTextBox: true });
});
s.addNotes("Records: reversal-curse/e1b/variantT_seed0.json, confirmation/variantT_seed1/2.json, older-models/variantT_expD_s0/1/2.json, controls/controls_summary.json. Layer 11. Second locked run (v2, three seeds): both orders 43 of 60; one order 0 of 60; reversed only 39 of 60, short of the bar of 42; the model's own next word 23 of 60, output matching 20 of 60, against the recreation's 43; the untrained-model contrast holds at layer 11 only.");

// ---------- 13 Cautions
s = pres.addSlide({ masterName: "Content", sectionTitle: "How often" });
title(s, "What not to conclude", "Honest limits of this view");
const cautions = [
  ["Close is not cause", "A sentence near the model's thinking resembles it; that alone doesn't prove the sentence caused the behaviour."],
  ["The library limits the view", "It can only show sentences that are in the library. With real training data, the source may be missing."],
  ["Early layers look blank by design", "The method removes what every 'is' shares, so 'nothing matched' early on does not mean 'nothing kept'."],
  ["Small model, invented facts", "Everything here is GPT-2 small. Larger models and real data are still to be tested."],
];
cautions.forEach((c, i) => {
  const x = 0.6 + (i % 2) * 6.2, y = 1.8 + Math.floor(i / 2) * 2.3;
  callout(s, x, y, 5.9, 2.0, c[0], c[1], H.accent5, 20, 17);
});

// ---------- 14 Close
s = pres.addSlide({ masterName: "Dark", sectionTitle: "How often" });
s.addText("What this shows", { x: 0.8, y: 0.8, w: 11.7, h: 0.8, fontFace: "Cambria", fontSize: 36, bold: true, color: H.lt1, margin: 0, isTextBox: true });
s.addText([
  { text: "Reading the Robot Mind turned a wrong answer into a readable story: one fact kept but not said, one never connected.", options: { bullet: true, breakLine: true } },
  { text: "Since this deck was made, a second locked run did the 'next' step: a third group of facts, every layer for every question, and the next-word check. The recreation held up (43 of 60); the reversed-only group fell short of its bar (39 of 60).", options: { bullet: true, breakLine: true } },
  { text: "The method, and how to build such a system: Reading the Robot Mind (the book) and its companion repository.", options: { bullet: true } },
], { x: 0.8, y: 2.0, w: 11.7, h: 3.5, fontSize: 20, color: H.lt1, paraSpaceAfter: 14, margin: 0, valign: "top", isTextBox: true });
s.addNotes("Second locked run (v2, three seeds, 60 facts in three groups; paper v11): the recreation put the trained sentence first in 43 of 60 both-orders questions and in none of 60 one-order questions; for facts trained only in the reversed order it came first in 39 of 60, short of the bar of 42. The model's own next word managed 23 of 60 and output matching 20, against the recreation's 43, so the view is more than the next word. The untrained-model contrast holds at layer 11 only: in the first study the untrained model never put the sentence first at layer 11, and in the second it put it first in 1 of 20. Records: reversal-curse/referee/reversal-berglund/records/.");

(async () => {
  await pres.writeFile({ fileName: OUT });
  await applyTheme(OUT, THEME);
  console.log("written");
})();
