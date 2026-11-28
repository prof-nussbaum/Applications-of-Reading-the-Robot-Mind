# Mask-bug reader test — results

Scored 2026-11-28, after judgments were committed (630cff2) and the key
was committed (ffe2941). Key SHA-256 verified against the sealed hash
(da9415022f995076db56130caab505b531b3d93e14f6ea90fabfdae40caaf3e9).

## The reading

Reader: Paul Alton Nussbaum, 2026-11-28, 1:15–2:15 PM EST, one hour,
no breaks. Rule: R if he could tell where the objects are, W if he
could not. Blinding statement: "I did not" (regenerate the key or
consult per-item scores). Totals: R 110, W 79.

## Verdict — R1 MISSED, narrowly; R2 MISSED

- **R1, legible (bar ≥ 0.80): FAIL at 0.7937.** Working items judged R:
  98 of 126 (0.7778). Buggy items judged W: 51 of 63 (0.8095).
  Balanced accuracy (0.7778 + 0.8095) / 2 = **0.7937**, short of the
  bar by 0.0063 — one more buggy item judged W, or two more working
  items judged R, would have cleared it.
- **R2, better than a statistic (bar = best cheap comparator): FAIL.**
  The best single-cut balanced accuracies on the same 189 items, cuts
  chosen with the answers in view (favouring the comparators):
  mean_shift 1.000, top1_cos 1.000, h_norm 0.9206, mse 0.9921.
  The bar is 1.000 — R2 needed a perfect reading.

Per condition (judged as expected): buggy 51/63 W, maskfix 55/63 R,
faithful 43/63 R. The faithful recreations were the hardest to read:
Paul could not tell where the objects are in 20 of 63, against 8 of
63 for maskfix — the same ordering as the automatic numbers
(same-place 70% faithful vs 92% maskfix; mse 1,292 vs 166).

Exploratory (not pre-registered; a hypothesis for a later confirmation
run, not a finding): faithful scenes called right by layer — layer 8
17/21, layer 16 7/21, layer 24 19/21 — and the automatic same_place on
the reference pool dips the same way (0.70, 0.57, 0.84). The reference
pool was maskfix (zero body vector), so the faithful scenes differ
from it by the real body vector, and that difference is most visible
at mid depth and mostly gone by layer 24. Seven scenes per layer.

## What this means for the note

Automatic bars from the locked protocol: A1 PASSED (mse AUROC 1.000,
63/63 pairs), A2 FAILED (faithful-vs-maskfix AUROC 0.975, outside the
0.35–0.65 band). With A2 failed, the outcome sentence is the protocol's
"A1, not A2" row regardless of the reader bars: *The reconstruction
detects a departure from the reference; it does not tell this bug from
a benign change.* The reader result stands alongside it, at full
prominence: a blind reader, with no statistics set up, scored 0.7937
against the 0.80 legibility bar — close, but not over it — and simple
statistics separate the same 189 items perfectly.

## Figure

`FIGURE_auto01_original_L8.png`: one scene's three mosaics, episode
auto01, original instruction, layer 8 — items 087 (buggy), 041
(maskfix), 098 (faithful). Selection rule, stated in advance of
looking: the triple whose mse values sit nearest the three condition
medians (buggy 6,265; maskfix 146; faithful 1,124), and on which Paul's
judgments came out as expected (W, R, R). Each panel is the camera
frame beside its mosaic, as Paul judged it.

Scoring: `score_reading.py` in this directory (joins judgments to the
key and to `scores.json`, ref pool only; best-cut BA tries both
orientations over all observed thresholds).
