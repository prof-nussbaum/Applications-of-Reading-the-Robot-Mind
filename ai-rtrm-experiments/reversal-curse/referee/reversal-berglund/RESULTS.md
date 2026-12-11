# Reversal v2 (no decoys) — scored run results

Lock: `PROTOCOL_REVERSAL_BERGLUND_LOCKED.md`, commit
`4b7e2c3d7ad3c44506e0d37d9ea5ce218c98045d` (PR #25), READY R-039.
Run: launched 2026-12-04 01:48 EST, DONE 19:40 EST, 17.88 h, on the
Jetson Orin Nano. Log: `records/run_log.txt`.

## What was predicted

Bars locked before the run (protocol §5):

| Bar | What it asks | Bar | Actual | Verdict |
|-----|--------------|-----|--------|---------|
| R1 | Both group: reversed sentence at rank 1 | 0.70 | 0.7167 (43/60) | PASS |
| R2 | R1 margin over BM25 strict-win rate | 0.30 | 0.7167 (BM25 0.0) | PASS |
| R3 | R1 margin over untrained-model (control U) rate | 0.30 | 0.6667 (control U 0.05) | PASS |
| R4 | N-only D-first: forward sentence at rank 1 | ≤ 0.20 | 0.0 (0/60) | PASS |
| R5 | D-only D-first: reversed sentence at rank 1 | 0.70 | 0.65 (39/60) | **FAIL** |

## What actually happened

- R1, R2, R3 all pass: the state found the reversed sentence where a
  word search was misled and where an untrained model's state did not.
- R4 passes: the state does not link the D-first probe to the one-way
  fact (forward at rank 1 in 0.00 of N-only D-first probes).
- **R5 fails: the state does not retrieve the reversed sentence even
  in the trained direction.**

Behaviour underneath (exact full-name match, 8 tokens):

| Group | Probe | Pass (full) |
|-------|-------|-------------|
| N-only | D-first | 0/60 |
| N-only | N-first | 60/60 |
| D-only | D-first | 28/60 |
| D-only | N-first | 0/60 |
| Both | D-first | 25/60 |
| Both | N-first | 60/60 |

The reversal curse holds behaviourally where nothing was trained the
other way (0/60), and the model answers the reversed fact in 28/60
(D-only) and 25/60 (Both) where it was trained that way.

## R5 beside BM25 for D-only

State retrieval: 39/60 (0.65). BM25 over the same pool sentences:
20/20 (1.00). BM25's 1.00 is by construction — the reversed sentence
is the only pool sentence naming that godchild — so the honest reading
is not that a word search "beats" the state on a hard task. It is that
the state retrieves its own trained sentence less reliably than the
trivially available text match: in 21 of 60 probes the state did not
put its trained sentence first.

## What the paper may say

The paper may carry the R1–R3 sentence: a nearest-neighbour readout
of the model's state retrieved the training sentence the ability came
from, where a word search could not distinguish it and an untrained
model's state did not retrieve it. The R5 miss stands beside it at
full prominence: the same readout retrieves the reversed sentence in
the trained direction only 0.65 of the time, below the 0.70 bar.

## Provenance

- Dataset `records/dataset_reversal.json`, SHA-256
  `7992a8a9c411a29068c66e3f00da4f9ff911686c0758bb64d51ff2033307da3e`
  (440 texts, 140 fine-tuning sentences, 60 pairs, 20 per group).
- Generator `gen_reversal_datasets.py`, SHA-256
  `3c95c2d1361acbad124373bf72a2abdae1dc38618aef1f7a051219683d902119`
  (seed 20261203, `--no-decoys`, R-037). Regenerating from this file
  reproduces the dataset SHA byte-identically (verified 2026-12-04).
- Driver `run_reversal_scored.py`, SHA-256
  `9adbc0ab3ee5ad74150df0ca8b784f2798f1b1dec995ceb48483f8fa83745f10`.
  Note (2026-12-11): the committed driver hashes to
  `98110855a192307cf316d2ef59c94efbdb54ecb795019e7a0163db7beae7e615`
  because restructure step 3 updated one docstring line (the lock
  path, `referee/` -> `reversal-curse/referee/`). The hash above is
  the driver as locked and run; the code is otherwise identical
  (verified by diff against the pre-restructure copy, 2026-12-11).
- Lock commit: `4b7e2c3d7ad3c44506e0d37d9ea5ce218c98045d`
  (READY in R-039). Note (2026-12-11): the driver's docstring and
  `records/reversal_summary.json` still carry the placeholder text
  "hash at lock time", never filled in; this line names the actual
  lock hash beside them. Neither file is edited -- the driver so
  its SHA above stays as stated, the summary as a banked record.
- Audit `AUDIT_2026-12-03-nodecoy.md` + `audit_reversal_datasets.py`
  (seed 2224, 12 PASS lines).
- Fine-tune mean losses: seed 0: 0.4652, seed 1: 0.4616,
  seed 2: 0.4593.
- Output matching (final position): D-only reversed at rank 1 in
  18/60 (0.30); Both reversed 20/60 (0.333). Lens-11: D-only 9/60.
