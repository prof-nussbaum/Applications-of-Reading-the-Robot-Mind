# Experiment-401: reading a secret code

**Start here:** [../START-HERE/](../START-HERE/) — the most important
experiment first (a one-sentence story about a code: exact task
"Tell me a one sentence story about 001 and 004.", true list
001 = Parrot / 004 = Chair, scrambled 001 = Table, and no list,
with the actual RTRM recreation), then the second most important
experiment (every token of the whole prompt and reply, RTRM beside
the logit lens), then the fluke checks, limits and records here.
Newcomer guide to this directory:
`DECIPHERING_NEURALESE_README_DRAFT.md`. Full write-up:
`WRITEUP_DRAFT_LLAMA_SECRET_CODE_2026-12-18.md`.

Status (2026-12-21): exploratory, n=1 per condition, int8
Llama-3.2-3B-Instruct labelled int8 throughout; mixed legs full
size; counts as footnotes. Paul posted the main experiment himself
on LinkedIn, 2026-12-21: https://lnkd.in/p/gMppY445
Sample-chapter and launch-copy files remain drafts under Paul's
gate; nothing else here is public copy.

## Original E1 design (2026-12-12, kept as record)

The sections below are the original protocol draft v0.2 for
referee review. The scored E1 run as designed there was not run;
the line instead produced the secret-code story above and its
checks. Kept unedited below this note, append-only.

## The question

We invent a code no human can read without the key: 48 everyday things
(16 zoo animals, 16 colours, 16 vehicles), each assigned 3 symbols from
16 brand-new tokens. A receiver learns to decode messages; a sender
learns to encode. The codebook is used to build training lines only --
the readout never sees it. Can RTRM, reading the receiver's hidden
states and matching them against a library of plain sentences, tell us
what a message means?

## PREDICTED

- Read at the last code symbol (layer 11 primary), the nearest library
  sentences identify the item's topic well above chance (draft main
  bar 0.60 against chance 0.02; bar size is Paul's decision).
- A receiver trained on a shuffled codebook is translated according to
  the shuffled meaning -- the readout follows what this receiver
  understands, not what we intended (Andreas criterion).
- For topics held out of the library, the readout abstains (by a
  predeclared cut-off or margin rule) instead of confidently naming a
  wrong topic, at a rate to be barred before the scored run.

ACTUAL: not run. This section will state predicted versus actual, with
misses in full, after the scored run.

## Design in brief

- 48 items, 3 symbols each from 16 new tokens <s00>..<s15> with fresh
  embeddings, so the code cannot leak English.
- Receiver lines "Message: <code>. It means: zebra." x6; sender lines
  "Say zebra in code: <code>." x6; 3 seeds; one shuffled-codebook
  receiver as the Andreas-criterion control.
- Read positions: last code symbol primary (the next token is
  punctuation, so the state must carry the meaning forward -- our
  strongest answer to "it is just the next word"), colon of
  "It means:" secondary. Layer 11 primary, all layers reported.
- Library written first, chosen later: 96 topics written and hashed
  before a seeded script picks the 48 in use; the other 48 are the
  unrelated half, with near and far decoys. About 12 in-use topics are
  held out of the library entirely for the abstention claim. Who
  writes the library is Paul's pending decision; it is not written yet.
- Rivals: chance, keyword search, the untrained model, output
  matching, and a supervised probe trained with the answers as a
  ceiling.

Full detail, bars, lock procedure, and open decisions: PROTOCOL.md.

## Files

- README.md -- this page.
- PROTOCOL.md -- draft protocol v0.2 for referee review.
- smoke/train_receiver_smoke.py -- unscored pipeline smoke test
  (12 toy items, 1 seed): trains a receiver, extracts states at the
  last code symbol, prints nearest toy-library sentences.
- smoke/SMOKE_OUTPUT.txt -- captured output of two smoke runs on the
  Orin (2026-12-12): 60 epochs (behaviour collapsed to one answer,
  readout 2/12) and one stated-fix retry at the protocol's 200 epochs
  (behaviour 12/12 correct, readout at last code symbol 3/12, neighbour
  lists dominated by generic sentences). Pipeline evidence only; the
  weak toy readout is a pilot question for the protocol (pool-state
  convention, layer, centering), not a result.

## Related work
Checked citations for the published work these experiments build on: `RELATED_WORK.md`.
