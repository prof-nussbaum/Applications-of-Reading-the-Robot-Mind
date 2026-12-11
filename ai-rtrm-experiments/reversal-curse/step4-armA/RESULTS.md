# Step 4, Arm A — results

Scored run per `PROTOCOL_LOCKED.md` at 872c512d (READY: R-022). Run finished
2026-11-29 12:34 EST, 17.90 hours after launch. Records in `records/`
(`step4_summary.json`, `behavior_step4.json`, `variantT_step4_s{0,1,2}.json`,
`alllayer_step4_s{0,1,2}.json`, `alllayer_step4_controlU.json`,
`controlU_step4.json`, `controlB_step4.json`, `run_log.txt`, the driver
`run_step4_scored.py`, and both datasets with SHA-256 verified against the
summary). The step-4 PR is #21.

## Bars (locked) — all three met

Pooled over the three seeds, on the 178 correctly-answered probes:

- **A1** — fine-tuned state, target sentence at rank 1: **178/178, 1.0000**
  (bar ≥ 0.70).
- **A2** — BM25, target sentence first: **0/178**; margin **+1.0000**
  (bar ≥ 0.30). BM25 put the decoy first in all 60 probes per seed, as
  check 4 predicted.
- **A3** — untrained model (Control U), target sentence first: **0/178**;
  margin **+1.0000** (bar ≥ 0.30).

**Outcome sentence, as locked: the paper may say the state found the
sentence where a word search was misled.**

Behaviour per seed (forward probe "G's godchild is", full name in the first
8 generated tokens): 59, 59 and 60 of 60; first name and sentence completion
60 of 60 on every seed. Pooled correctly-answered: 178 of 180.

## Context that must sit beside the headline

### The model often recites instead of answering

Of the 180 generations for "G's godchild is", 97 begin "the godparent of"
— the model continues the memorised training sentence after "is" — and 83
answer with the name directly. Both groups are counted as passes by the
8-token rule, and retrieval holds in both: the target sentence is at rank 1
for 97 of 97 recitations and 83 of 83 direct answers. So the state's nearest
neighbour is, in over half the "correct answers", the very sentence the model
is replaying — the recreation lets an expert see the replay. A reader must
be told that.

The two probes that do not count as answered are the same item in two seeds
(index 41, godchild "Eric Swiftthorpe"): the generation is cut at eight
tokens, "the godparent of Eric Swiftthor", so the full name never appears.
The name is long, not wrong. Retrieval puts the target first for both.

### The match is at the position just before the answer

In 178 of 180 probes the top neighbour is the target sentence's ` of` token
— the one followed by the godchild's name. The other two are the target's
` is`. So the probe state lines up with the training position where the
model is about to produce the name. BM25 and Control U do not rule out a
simpler reading: matching on what the model is about to predict. It is not
purely the next token — in the recitation group the probe's next token is
"the", yet the match is still ` of` — but it needs a direct test. The
referee will run one himself (an output-matching baseline, readout only, on
the released checkpoints) and post a short lock for checking before he runs
it.

### Exposure

The target sentence appears six times in training, the decoy once. A target
win could partly reflect exposure, not only memory. One sentence beside A2.

## All layers (reported only)

Median target / decoy rank per layer, seed 0 (seeds 1 and 2 match the shape;
from layer 8 up the target median is 1.0 in all three). This was a
reported-only addition declared before the run, not a locked bar.

| Layer | Target (seed 0) | Decoy (seed 0) |
|---|---|---|
| 0 | 5,855.5 | 6,533.5 |
| 1 | 228.5 | 2,687.5 |
| 2 | 20.0 | 2,983.5 |
| 3 | 1,105.5 | 1,004.0 |
| 4 | 1,112.0 | 1,328.5 |
| 5 | 947.0 | 1,499.0 |
| 6 | 583.0 | 2,101.5 |
| 7 | 314.0 | 1,874.5 |
| 8 | 1.0 | 1,647.0 |
| 9 | 1.0 | 1,688.5 |
| 10 | 1.0 | 950.0 |
| 11 | 1.0 | 565.0 |
| 12 | 1.0 | 370.0 |

Layers 1–2 favour the target by shared names; layers 3–7 put neither near
the top; from layer 8 up the target sits at rank 1 and the decoy never wins
at any layer. The change at layer 8 is sharp, not gradual. Control U
(untrained model): target median about 1,500 at layers 3–11 (1,468.5 at
layer 11); layer 0 is 6,177.5, layers 1–2 are 132.5 and 242.5, layer 12 is
34.5 — the "about 1,500 at every layer" shorthand does not hold at the
ends, and the numbers above are the measured ones.

## Independent reproduction (referee, R-025)

The referee downloaded the base model, the step-4 seed-0 model and the pool
from the checkpoint release (hashes match SHA256SUMS) and ran `variantT()`
on CPU: pool 49,763 states, as ours; top-20 lists identical for 60/60
probes; target and decoy ranks identical for 60/60. Filler ranks differ in
5 probes, deep in the list (806 against 857, for example), put down to CPU
against GPU arithmetic; nothing scored depends on them. The release works
for independent replication.

Postscript, 2026-12-10: the output-matching baseline named
above was run; its lock and results are in
`../referee/output-match/` (RESULTS.md there). The referee handed
off 2026-12-05 (R-050).
