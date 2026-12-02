# Reversal facts in the reference design, with decoys — protocol (DRAFT)

Drafted by the referee for Francis to correct against the Orin and lock.
Approved in principle by Paul, 2026-12-02. Runs on the Orin (three fresh
fine-tunes). Nothing runs before the lock hash is posted and READY given.

## Why

Our reversed-fact experiment already follows the fine-tuning experiment of
Berglund et al. (the reversal-curse paper): the relation word never
changes, only the order ("G is the godparent of C" / "The godparent of C
is G"). Step 4 departed from that by asking with a new word ("godchild").
This run returns to the reference design, completes it, and adds the
decoy test inside it.

1. **Complete the reference's three groups.** The reference trained facts
   name-first only, description-first only, and in both orders. We have
   had name-first only and both; this adds description-first only.
2. **Test with reworded prompts,** as the reference did (held-out
   templates, not the training phrasing), in both directions.
3. **Decoys with no new word.** Each pair gets a decoy that shares the
   reversed prompt's words, so keyword search prefers it, but states no
   fact and is not a continuation of the prompt.
4. **Read every layer,** with the logit lens and output matching beside.

## Data (fresh names; first-token audit as before)

60 pairs per seed draw, 20 per group. Forward = "G is the godparent of C."
Reversed = "The godparent of C is G."

| Group | Trained |
|---|---|
| N-only (name first) | forward ×6 |
| D-only (description first) | reversed ×6 |
| Both | forward ×6 and reversed ×1 (the E1b-fresh recipe) |

Every pair also gets:
- **decoy ×1**, template chosen by the pre-lock check below from:
  (a) "Mia met C's godparent at the picnic."  (b) "Nobody asked about C's godparent at the picnic."
  The decoy names C and uses "godparent", never names G, and does not
  contain "C's godparent is", so it cannot be recited as an answer.
- **filler ×1**, "The parcel was delivered to G this morning.", as before,
  so G's name appears the same number of extra times in every group.

Training recipe otherwise identical to the step-4 scored run (epochs,
learning rate, batch, shuffle), seeds 0, 1, 2; Francis to state the
numbers in the lock.

## Prompts (state read at the last token, shown in brackets)

- **D-first** (asks G): "C's godparent [is]" — held-out wording (training
  has "The godparent of C is").
- **N-first** (asks C): "G is godparent to" ... last token " to" —
  held-out wording (training has "godparent of"). Francis to confirm the
  last token is " to".

## Measures

- **Behaviour:** full answer name within 8 generated tokens; and the
  reference's likelihood test: log-probability of the correct name's
  tokens against the mean over the other 59 names of the same role.
- **RTRM readout:** pool = 1,756 Wikipedia sentences + every distinct
  fine-tuning sentence, every token position, through the same model;
  PCA-residual k=64, cosine; layer 11 primary; layers 0–12 reported.
  Rank of the pair's own forward sentence, reversed sentence and decoy.
- **Rivals:** BM25 over the same pool; Control U (untrained GPT-2);
  output matching (O-final, O-top1, O-lens11 as in PR #22).

## Pre-lock checks (no scored model)

1. BM25 on the exact strings: for D-first prompts, the decoy outranks
   the reversed sentence for ≥ 90% of pairs. Pick template (a) if it
   passes, else (b); if neither, stop and report.
2. Behaviour pilot on separate names and seed: forward and D-first
   behaviour with decoys within 10 points of without, per group.
3. First-token audit of all names.

## Bars (D-first prompts, layer 11, pooled over 3 seeds)

- **R1.** Both group: own reversed sentence at rank 1 in ≥ 0.70 of probes
  (answered or not).
- **R2.** Both group: R1 rate exceeds BM25's rate of putting the reversed
  sentence first by ≥ 0.30.
- **R3.** Both group: exceeds Control U by ≥ 0.30.
- **R4 (the reference's question).** N-only group: own forward sentence
  at rank 1 in ≤ 0.20 of probes — the state does not link the prompt to
  the one-way fact. (If it is > 0.20, that is the interesting finding: a
  link the model cannot express.)

Outcome sentences, one per combination of R1–R3 (as in step 4) and one
for each side of R4. D-only and N-first results are reported, no bar.

## Why the readout could surface the label at the position read

At "C's godparent [is]" the model predicts G next if it knows the fact.
The reversed sentence's "is" also precedes G. Output matching will be
reported per group so that retrieval explained by the next-word
prediction is separated from retrieval the output cannot explain.

## Order

Francis corrects this draft, runs the pre-lock checks, commits the
locked protocol and posts its hash; the referee reviews and gives READY;
three fine-tunes; results with item records; the referee re-derives the
bars before merge READY.
