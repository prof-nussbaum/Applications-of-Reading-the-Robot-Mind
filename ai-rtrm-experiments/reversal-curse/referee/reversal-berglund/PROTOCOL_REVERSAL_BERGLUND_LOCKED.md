# Reversal facts in the reference design, no decoys — protocol LOCKED — 2026-12-03

LOCKED — committed 2026-12-03. The hash of this lock commit is posted to
Fable in a comment before the run, per R-017 §5. No scored fine-tune
and no retrieval readout of any kind before Fable's READY on this
commit.

LOCKED by Paul's word in chat, 2026-12-03.
Source: the referee's draft v2 (PR #24, merged 8633856), Francis's ten
corrections (F-035, PR #24 comment 7356298158) applied and verified
line by line against the draft text on 2026-12-03 — all ten applied,
nothing unapplied or partly applied — then revised per R-037 (PR #23
comment 7398989628, 2026-12-03): no decoys and no pilot. The paper is
reversal-only by Paul's decision, confirmed in chat 2026-12-03
(R-035); Paul agreed with no-decoys in chat 2026-12-03 (R-037).

**Freeze exception.** Paul's approval of this draft excepts the R-020
freeze for this one further GPT-2 experiment.

## Why

Our reversed-fact experiment already follows the fine-tuning experiment of
Berglund et al. (the reversal-curse paper): the relation word never
changes, only the order ("G is the godparent of C" / "The godparent of C
is G"). Step 4 departed from that by asking with a different relation word
in the probe ("godchild"). This run returns to the reference design.

1. **The reference's three groups.** The reference trained facts
   name-first only, description-first only, and in both orders. We have
   had name-first only and both; this adds description-first only.
   Testing the both-orders group is an **extension**: the reference used
   that group for fine-tuning only, never for evaluation.
2. **Reworded prompts** in both directions, as the reference did
   (held-out templates, not the training phrasing).
3. **No decoys.** The decoy design failed pre-lock check 2 on the first
   build (neither template outranks the pair's reversed sentence, 0/40
   both sets, both templates; F-039) and the referee conceded it could
   never work — the reversed sentence holds every word of the D-first
   probe. The honest keyword rival here is the tie: forward and
   reversed sentences share every word, and BM25 cannot tell which
   order was trained. R2 is defined on the tie (see Bars).
4. **Every layer read,** with the logit lens and output matching beside.

## Data

Fresh names; generator seed **20261203**; first-token audit as before.
360 fresh single-token first names were needed (180 per set); only 18
remained in FIRST+FIRST2+FIRST3 after all prior sets, so FIRST4 was
built (1,327 names in `FIRST4_names.txt`): 394 fresh single-token
candidates, margin 34. Surnames 2,790 available, need 240. The name
pool is now essentially exhausted — a further fresh draw would need a
FIRST5. The prior-sets list for the audit includes the step-4 pilot
dataset, now committed at `reversal-curse/step4-armA/records/dataset_pilot.json`.

60 pairs per draw, 20 per group. Forward = "G is the godparent of C."
Reversed = "The godparent of C is G."

| Group | Trained | Own sentences in the pool |
|---|---|---|
| N-only (name first) | forward ×6 | forward |
| D-only (description first) | reversed ×6 | reversed |
| Both | forward ×6 and reversed ×1 (the E1b-fresh recipe) | forward, reversed |

Every pair also gets:
- **filler ×1**, "The parcel was delivered to G this morning.",
  verbatim from step 4.

440 texts per set. The pilot dataset was drawn in the same one-draw
(`exp-201-reversal-pilot-nodecoy/dataset_pilot.json`, SHA-256
`06ec4a8355c5ba413fa830a63ac626effd9da95ec398e446796e9b9232750b57`)
but is unused — there is no behaviour pilot in this design.

Training recipe as in the repository and the step-4 scored run: SGD,
learning rate 5e-4, no momentum, batch 1, 200 epochs; seeds 0, 1, 2.
Francis confirms on the Orin that the training script implements it.

## Prompts (state read at the last token)

- **D-first** (asks G): "C's godparent [is]" — held-out wording (training
  has "The godparent of C is").
- **N-first** (asks C): "G is godparent [to]" — held-out wording (training
  has "godparent of"). Francis confirms on the Orin that the last token
  is " to".

## Leakage audit (pre-lock)

Every probe string occurs 0 times as a substring of any training text.

## Measures

- **Behaviour:** the full answer name within 8 generated tokens.
- **Likelihood (reported, no bar).** The reference compared the correct
  name's log-probability with a random name's. Here, for each probe:
  the sum of log-probabilities of the correct name's tokens after the
  prompt, against the mean of the same sum over the other 59 names of
  the same role in that draw. Averaging over 59 names is a stronger version
  of the reference's single random name, and is named as such.
- **RTRM readout:** pool = 1,756 Wikipedia sentences + every distinct
  fine-tuning sentence, every token position, through the same model;
  "is"-mean subtraction, PCA-residual k=64, cosine, probe at the final
  position, all as in `run_step4_scored.py`; layer 11 primary; layers
  0–12 reported. Per group, the rank of each of the pair's own sentences
  that exists in the pool (see the table).
- **Rivals:** BM25 over the same pool; Control U (untrained GPT-2);
  output matching (O-final, O-top1, O-lens11 as in PR #22).

## Pre-lock checks (no scored model)

1. **Sample-data audit:** the generated dataset printed in full for a
   sample of pairs per group, checked by eye against the table above.
2. **First-token audit** of all names; **leakage audit** as above.

## Bars (D-first prompts, layer 11, pooled over 3 seeds, all probes answered or not)

- **R1.** Both group: own reversed sentence at rank 1 in ≥ 0.70 of probes.
- **R2.** Both group: BM25 puts the reversed sentence strictly above
  the forward sentence in a rate at least 0.30 below R1's rate; a tie
  counts as not first (R-037).
- **R3.** Both group: exceeds Control U by ≥ 0.30.
- **R4 (the reference's question).** N-only group: own forward sentence
  at rank 1 in ≤ 0.20 of probes — the state does not link the prompt to
  the one-way fact. (If > 0.20: a link the model cannot express.)
- **R5 (the new group).** D-only group: own reversed sentence at rank 1
  in ≥ 0.70 of probes (the trained direction, as R1).

Outcome sentences: one per combination of R1–R3 (as in step 4); one for
each side of R4; one for each side of R5. N-first results are reported,
no bar.

## Why the readout could surface the label at the position read

- **D-first, "C's godparent [is]":** the model predicts G next if it
  knows the fact; the reversed sentence's "is" also precedes G (Both,
  D-only). For N-only pairs no trained sentence has G after C.
- **N-first, "G is godparent [to]":** no trained sentence has "to"
  before C. A match would have to come from a different function word,
  as in step 4, where the probe's "is" matched the pool's "of" before
  the answer in 178 of 180 probes; the forward sentence's "of" precedes
  C (N-only, Both).

Output matching is reported per group and direction, so retrieval that
the next-word prediction explains is separated from retrieval it cannot.

## Order

Francis corrects this draft, confirms the recipe and the " to" token on
the Orin, runs the pre-lock checks, commits the locked protocol and posts
its hash; the referee reviews and gives READY; three fine-tunes; results
with item records; the referee re-derives the bars before merge READY.

## Verification done before locking (2026-12-03)

1. **Training recipe confirmed on the Orin**, read from the actual
   training code — `run_step4_scored.py` `train()` (Jetson
   `~/robot-mind/exp-201-step4/run/run_step4_scored.py`, lines 179–226;
   the scored run's own code) and `finetune_fresh.py` (Jetson
   `~/robot-mind/exp-201-exposure-fresh/finetune_fresh.py`): `LR,
   EPOCHS = 5e-4, 200`; `torch.optim.SGD(model.parameters(), lr=LR)`
   (default momentum 0 — no momentum); one text per step
   (`input_ids[i:i + 1]` — batch 1); `max_length=64`, pad = eos;
   per-epoch permutation seed `(seed + 1) * 100000 + epoch`; seeds 0, 1,
   2. The step-4 scored run log corroborates: `seeds=[0, 1, 2]`,
   `n_train_texts=480 lr=0.0005 epochs=200`. The reversal driver reuses
   this `train()` verbatim, other than paths, tags and the dataset —
   the lock names the driver script and its hash below.
2. **Last token confirmed on the Orin** with the GPT-2 tokenizer
   (`~/robot-mind/venv/bin/python`, `GPT2Tokenizer.from_pretrained("gpt2")`):
   "Ada Stagmere is godparent to" tokenises to
   `['Ad', 'a', ' St', 'ag', 'mere', ' is', ' god', 'parent', ' to']`,
   last token `" to"` (id 284); same for "Cecily Hart is godparent to".
   D-first "C's godparent is" ends in `" is"` (id 318) for both names.

## Pre-lock checks — status (2026-12-03, at drafting; results filled in
below under "Pre-lock checks — results")

Both were OPEN at drafting — no scored model exists yet, nothing has
run. They complete before this file is committed as the lock:

1. **Sample-data audit** — OPEN. Needs the reversal dataset generator
   (adapted from `~/workspace/blind-test/gen_step4_datasets.py`, seed
   20261203) and the generated scored dataset; audit file dated,
   hand-picked + time-of-day-seeded random sample, pair structure
   checked.
2. **First-token audit + leakage audit** — OPEN. Needs the dataset;
   name count confirmed before drawing (360 needed; FIRST4 built,
   394 fresh candidates, margin 34); probe strings 0 times in
   training texts.

To be filled on completion, before commit: dataset file path + SHA-256
(scored), generator + driver + audit script paths + SHA-256, audit
file path.

## Pre-lock checks — results (2026-12-03, filled in by the prep run)

**Dataset (Orin, draw seed 20261203, NO DECOYS):**
- Scored: `~/robot-mind/exp-201-reversal-nodecoy/dataset_reversal.json`,
  SHA-256 `7992a8a9c411a29068c66e3f00da4f9ff911686c0758bb64d51ff2033307da3e`
- 60 pairs (20/group), 440 texts (N-only 140 / D-only 140 / Both 160);
  140 distinct FT sentences (40 forward + 40 reversed + 60 filler).
- Pairs byte-identical to the decoy version's pairs (same seed, same
  draw; only the 60 decoy lines per set are gone). No decoy_people
  key, decoy_template None, no "picnic" strings anywhere.

**Scripts (Orin):**
- Generator: `~/robot-mind/exp-201-reversal/gen_reversal_datasets.py`
  (updated with --no-decoys / --out-suffix; the decoy-capable version
  is preserved at `~/workspace/blind-test/gen_reversal_datasets_decoy.py`),
  SHA-256 `3c95c2d1361acbad124373bf72a2abdae1dc38618aef1f7a051219683d902119`
  (imports FIRST/FIRST2/FIRST3/SURN from `gen_step4_datasets.py`;
  FIRST4 from `FIRST4_names.txt` beside it).
- Driver: `~/robot-mind/exp-201-reversal-nodecoy/run/run_reversal_scored.py`,
  SHA-256 `9adbc0ab3ee5ad74150df0ca8b784f2798f1b1dec995ceb48483f8fa83745f10`
  (syntax-checked in the workspace and on the Orin; import-checked on
  the Orin; verify + build_ft + build_probes run against the rebuilt
  dataset — SHA check passes, 140 FT sentences, 120 probes — no model
  loaded, no training; R2 strict-win logic checked on synthetic ranks:
  ties excluded, missing skipped, strict wins counted). The
  decoy-version driver is preserved at
  `~/workspace/blind-test/run_reversal_scored_decoy.py`.
- Audit: `~/robot-mind/exp-201-reversal-nodecoy/audit_reversal_datasets.py`,
  SHA-256 `ff44ccdafb25cd17157258643a65c54e2f544c253f237caa132cc197766c75e9`
  (the decoy-version audit is preserved at
  `~/workspace/blind-test/audit_reversal_datasets_decoy.py`).

**Name count (exact, confirmed before drawing):** 360 fresh single-token
first names needed (180 per set); only 18 remained in FIRST+FIRST2+FIRST3
after all prior sets, so FIRST4 was required and built (1,327 names in
`FIRST4_names.txt`): 394 fresh single-token candidates, margin 34.
Surnames 2,790 available, need 240. The name pool is now essentially
exhausted -- a further fresh draw would need a FIRST5.

**Audit file:** `~/robot-mind/exp-201-reversal-nodecoy/AUDIT_2026-12-03-nodecoy.md`
(random sample seed = local HHMM = 2224, PRNG random.Random(2224)).
Verdict: **PASS** (12 PASS lines: no-decoys form, pairs identical to
the decoy version, counts, filler forms, name/leakage/first-token
audits vs E1, E1b-fresh, step-4 pilot and step-4 scored, probe-string
absence, pair structure).

**History: the decoy design (dropped per R-037).** The first build
carried decoys (datasets at `~/robot-mind/exp-201-reversal/`, scored
SHA-256 `1d33155a…`, pilot `3b6ca29d…`; driver SHA-256 `fce0022c…`;
audit `AUDIT_2026-12-03.md` in both dataset dirs). Pre-lock check 2
(BM25 template choice) FAILED: neither decoy template outranks the
pair's reversed sentence, 0/40 on both sets, both templates — the
reversed sentence matches the probe's "is" (idf 1.957) where the decoy
matches the possessive "s" (1.619), and is a token shorter. Per the
draft ("if neither, stop and report") the run stopped; F-039 reported
the failure to the referee, and R-037 conceded the design could never
work and directed: no decoys and no pilot, rebuild without decoy lines,
re-run the audits, lock. Pre-lock check 2 and the behaviour pilot were
removed from this lock; R2 was redefined on the tie.

**Check status:** 1. sample-data audit -- PASS; 2. first-token +
leakage audits -- PASS (in the audit file). No open pre-lock checks
remain.

## What this lock does NOT do

- No reader test in this step.
- No scored fine-tune and no retrieval readout of any kind before
  Fable's READY on this lock (standing rule, R-021).
- No behaviour pilot in this design (removed per R-037 — it existed
  only to show decoys did not disturb answers).
- Step 4, agreement and pronouns stay in the repository as reported
  work, out of the paper (R-035). Diagnosis (#19) is parked until
  after the paper (R-035).
