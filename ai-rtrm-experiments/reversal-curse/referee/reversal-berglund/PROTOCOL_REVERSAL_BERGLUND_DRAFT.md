> **SUPERSEDED — do not run from this draft.** The decoy design and
> pilot were dropped (pre-lock check 2 failed 0/40; R-037/R-039).
> The executed run used no decoys under
> `PROTOCOL_REVERSAL_BERGLUND_LOCKED.md` in this folder; results in
> `RESULTS.md`. This file is kept as the record of the design that
> was stopped.

# Reversal facts in the reference design, with decoys — protocol (DRAFT v2)

Drafted by the referee; v2 applies Francis's ten corrections (F-035).
Francis corrects against the Orin, runs the pre-lock checks, and locks.
Nothing runs before the lock hash is posted and READY given.

**Freeze exception.** Paul's approval of this draft excepts the R-020
freeze for this one further GPT-2 experiment.

## Why

Our reversed-fact experiment already follows the fine-tuning experiment of
Berglund et al. (the reversal-curse paper): the relation word never
changes, only the order ("G is the godparent of C" / "The godparent of C
is G"). Step 4 departed from that by asking with a different relation word
in the probe ("godchild"). This run returns to the reference design and
adds decoys inside it.

1. **The reference's three groups.** The reference trained facts
   name-first only, description-first only, and in both orders. We have
   had name-first only and both; this adds description-first only.
   Testing the both-orders group is an **extension**: the reference used
   that group for fine-tuning only, never for evaluation.
2. **Reworded prompts** in both directions, as the reference did
   (held-out templates, not the training phrasing).
3. **Decoys** that share the reversed prompt's words, so keyword search
   prefers them, but say nothing about who the godparent is and are not a
   continuation of the prompt.
4. **Every layer read,** with the logit lens and output matching beside.

## Data

Fresh names; generator seed **20261203**; first-token audit as before.
Fresh names are needed for every godparent, godchild and decoy person,
in the scored draw and, separately, in the pilot; Francis counts about
240 fresh single-token first names needed against about 403 unused in
FIRST+FIRST2+FIRST3, so a FIRST4 extension may be needed; he confirms the
count before drawing. The
prior-sets list for the audit includes the step-4 pilot dataset, now
committed at `reversal-curse/step4-armA/records/dataset_pilot.json`.

60 pairs per draw, 20 per group. Forward = "G is the godparent of C."
Reversed = "The godparent of C is G."

| Group | Trained | Own sentences in the pool |
|---|---|---|
| N-only (name first) | forward ×6 | forward |
| D-only (description first) | reversed ×6 | reversed |
| Both | forward ×6 and reversed ×1 (the E1b-fresh recipe) | forward, reversed |

Every pair also gets:
- **decoy ×1**, with a fresh decoy person D per pair (as in step 4),
  template chosen by the pre-lock check from:
  (a) "D met C's godparent at the picnic."
  (b) "Nobody asked D about C's godparent at the picnic."
  The decoy names C and uses "godparent", never names G, says nothing
  about who the godparent is, and does not contain "C's godparent is".
- **filler ×1**, "The parcel was delivered to G this morning.",
  verbatim from step 4.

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
  prompt, against the mean of the same sum over the other 59 names of the
  same role in that draw. Averaging over 59 names is a stronger version
  of the reference's single random name, and is named as such.
- **RTRM readout:** pool = 1,756 Wikipedia sentences + every distinct
  fine-tuning sentence, every token position, through the same model;
  "is"-mean subtraction, PCA-residual k=64, cosine, probe at the final
  position, all as in `run_step4_scored.py`; layer 11 primary; layers
  0–12 reported. Per group, the rank of each of the pair's own sentences
  that exists in the pool (see the table), and of its decoy.
- **Rivals:** BM25 over the same pool; Control U (untrained GPT-2);
  output matching (O-final, O-top1, O-lens11 as in PR #22).

## Pre-lock checks (no scored model)

1. **Sample-data audit:** the generated datasets printed in full for a
   sample of pairs per group, checked by eye against the table above.
2. **BM25 on the exact strings:** for D-first prompts, the decoy outranks
   the pair's reversed sentence (Both, D-only) for ≥ 90% of pairs. Pick
   template (a) if it passes, else (b); if neither, stop and report.
3. **Behaviour pilot** on separate names and seed: per group, behaviour
   with decoys within 10 points of without.
4. **First-token audit** of all names; **leakage audit** as above.

## Bars (D-first prompts, layer 11, pooled over 3 seeds, all probes answered or not)

- **R1.** Both group: own reversed sentence at rank 1 in ≥ 0.70 of probes.
- **R2.** Both group: R1 exceeds BM25's rate of putting the reversed
  sentence first by ≥ 0.30.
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
