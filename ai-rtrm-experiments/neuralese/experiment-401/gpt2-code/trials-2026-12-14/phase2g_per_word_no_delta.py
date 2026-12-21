#!/usr/bin/env python3
"""Per-word no-subtraction arrow readout table from existing records.

Source: sme_sees_delta_records.json (60 probes = 5 working .mds x 12 words).
Readout: plain-WITH / plain-SHUF / plain-WITHOUT, arrow position, pc64
(and raw check), top-1/top-3 library label. No model run, no new data.
Also verifies R-095/R-096/R-097 counts and the chair-magnet split.
"""
import collections
import json
import os

HERE = os.path.dirname(os.path.abspath(__file__))
WORDS = ["bed", "chair", "duck", "eagle", "lamp", "owl",
         "parrot", "robin", "shelf", "sofa", "swan", "table"]
D = json.load(open(os.path.join(HERE, "sme_sees_delta_records.json")))["records"]
E = json.load(open(os.path.join(HERE, "sme_sees_phase2e_records.json")))["records"]


def labels(r, layer, key, pos="arrow"):
    return [x["label"] for x in r["positions"][pos][str(layer)][key]]


def said(r):
    parts = r["conditions"]["SHUF"]["decode_response_exact"].strip().split()
    return parts[0].strip(".,").lower() if parts else ""


lines = []
lines.append("PER-WORD NO-SUBTRACTION ARROW READOUT (R-095/R-096/R-097 check, F-098)")
lines.append("Source: sme_sees_delta_records.json, 60 probes (5 .mds x 12 words),")
lines.append("plain single run, arrow position, pc64 unless stated. No model run.")
lines.append("")
lines.append("R-095 table check (top-1 = word, /60):")
for pos, layer, setting in [("arrow", 36, "pc64"), ("arrow", 47, "pc64"),
                            ("arrow", 47, "raw"), ("code-token", 47, "pc64")]:
    lines.append(
        f"  {pos} L{layer} {setting}: true-md true-word "
        f"{sum(labels(r, layer, f'plain-WITH-{setting}', pos)[0] == r['word'] for r in D)}"
        f" (top-3 {sum(r['word'] in labels(r, layer, f'plain-WITH-{setting}', pos)[:3] for r in D)}), "
        f"no-md true-word "
        f"{sum(labels(r, layer, f'plain-WITHOUT-{setting}', pos)[0] == r['word'] for r in D)}, "
        f"shuffled-md shuffled-word "
        f"{sum(labels(r, layer, f'plain-SHUF-{setting}', pos)[0] == r['shuffled_word'] for r in D)}, "
        f"shuffled-md true-word "
        f"{sum(labels(r, layer, f'plain-SHUF-{setting}', pos)[0] == r['word'] for r in D)}")
lines.append("")
lines.append("Per-word top-1 hits. True denominator: 5 probes per word (5 .mds).")
lines.append("Shuffled denominator: 5 probes assigned that word across the 60.")
lines.append("")
lines.append(f"{'word':<8} {'L36 true':>9} {'L36 shuf':>9} {'L47 true':>9} {'L47 shuf':>9}")
totals = [0, 0, 0, 0]
for w in WORDS:
    cells = []
    for i, layer in enumerate((36, 47)):
        t = sum(r["word"] == w and labels(r, layer, "plain-WITH-pc64")[0] == w for r in D)
        s = sum(r["shuffled_word"] == w and labels(r, layer, "plain-SHUF-pc64")[0] == w for r in D)
        cells += [t, s]
        totals[2 * i] += t
        totals[2 * i + 1] += s
    lines.append(f"{w:<8} {cells[0]:>6}/5 {cells[1]:>6}/5 {cells[2]:>6}/5 {cells[3]:>6}/5")
lines.append(f"{'TOTAL':<8} {totals[0]:>6}/60 {totals[1]:>6}/60 {totals[2]:>6}/60 {totals[3]:>6}/60")
lines.append("")
lines.append("Chair magnet at L47 pc64, top-1 label/text split:")
for cond in ("WITH", "SHUF"):
    texts = collections.Counter(
        r["positions"]["arrow"]["47"][f"plain-{cond}-pc64"][0]["text"] for r in D)
    chair = [(t, n) for t, n in texts.most_common() if "chair" in t]
    lines.append(f"  plain-{cond}: chair label total "
                 f"{sum(n for _, n in chair)}/60; " +
                 "; ".join(f"{n}/60 {t!r}" for t, n in chair))
    for target in ("word", "shuffled_word"):
        kept = []
        for r in D:
            rest = [x for x in r["positions"]["arrow"]["47"][f"plain-{cond}-pc64"]
                    if "throne" not in x["text"]]
            if rest:
                kept.append(rest[0]["label"] == r[target])
        lines.append(f"    skipping throne sentence in stored top-3, "
                     f"top-1 = {target}: {sum(kept)}/60")
lines.append("")
lines.append("Presence L47 pc64 (top-1 is any of the 12 words): "
             f"true {sum(labels(r, 47, 'plain-WITH-pc64')[0] in WORDS for r in D)}/60, "
             f"shuffled {sum(labels(r, 47, 'plain-SHUF-pc64')[0] in WORDS for r in D)}/60, "
             f"no-md {sum(labels(r, 47, 'plain-WITHOUT-pc64')[0] in WORDS for r in D)}/60")
lines.append("")
wrong = [r for r in D if said(r) != r["shuffled_word"]]
right = [r for r in D if said(r) == r["shuffled_word"]]
lines.append(f"Inside versus said: shuffled decode said assigned word {len(right)}/60, "
             f"wrong word {len(wrong)}/60.")
for name, recs, key in [("no-D plain-SHUF", D, "plain-SHUF-pc64"),
                        ("Delta phase2e delta-shuf", E, "delta-shuf-pc64")]:
    for layer in (36, 47):
        for subset, lab in ((wrong, "said wrong"), (right, "said assigned")):
            top1 = top3 = 0
            for r in subset:
                rr = r if recs is D else next(
                    x for x in E if x["md"] == r["md"] and x["word"] == r["word"])
                labs = labels(rr, layer, key)
                top1 += labs[0] == r["shuffled_word"]
                top3 += r["shuffled_word"] in labs[:3]
            lines.append(f"  {name} arrow L{layer} pc64, {lab}: "
                         f"top-1 {top1}/{len(subset)}, top-3 {top3}/{len(subset)}")

out = "\n".join(lines) + "\n"
with open(os.path.join(HERE, "PER_WORD_NO_DELTA_ARROW_TABLE.txt"), "w") as f:
    f.write(out)
print(out)
