# Output-matching baseline for step 4, Arm A — protocol (locked)

Author and runner: the referee (Claude), on CPU in the referee's workspace,
from the checkpoint release `rtrm-checkpoints-2026-11`. Checker: Francis.
Readout only: no training. Proposed in R-025; Paul's standing approval for
readout-only work (R-024).

## Question

Step 4 found the target sentence at rank 1 for 178 of 178 answered probes,
and the top neighbour is the target's ` of` token, the one just before the
godchild's name, in 178 of 180. Is that explained by what the model is
about to predict? If a search over the model's next-token predictions does
as well, the honest claim shrinks to "the state finds the training position
where the model makes the same prediction".

## Construction

Everything except the similarity is as step 4: the same 49,763 pool
positions (1,756 Wikipedia sentences and the 180 fine-tuning sentences,
every token position, built with `build_ft` from
`reversal-curse/step4-armA/run_step4_scored.py`, SHA-256 `59e1e1d9…f30d73613`), the same 60
probes "G's godchild is", the same three fine-tuned models (release assets
`step4-s0.zip`, `step4-s1.zip`, `step4-s2.zip`, checked against
`SHA256SUMS`), and the same answered set (`pass_8tok_full` in
`behavior_step4.json`: 178 of 180).

At each probe's final position and at every pool position, take a
next-token distribution, and rank pool positions by the Bhattacharyya
coefficient (sum over the vocabulary of the square root of p times q;
1 means identical distributions). Three readouts:

- **O-final (primary).** Distributions from the model's output: what the
  model will say next.
- **O-lens11.** Distributions from the logit lens at hidden state 11
  (`ln_f`, then the unembedding): what layer 11 "would say". This is the
  direct comparison with the step-4 readout, which used the same layer's
  state.
- **O-top1.** From the model's output distribution (as O-final): positions
  whose top predicted token equals the probe's come first, ordered by the
  probability they give it; the rest follow, ordered the same way.

Script: `run_output_match.py` in this folder. Smoke test on base GPT-2 only
(not a step-4 model) in `SMOKE_2026-11-30.txt`.

## Scored quantity

For each readout: the share of answered probes, pooled over seeds 0–2, with
the target sentence at rank 1. Reported separately for the 97 recitations
(generation begins "the godparent of") and the 83 direct answers, as
step 4's RESULTS.md split them (answered counts within each group are
whatever the records give).

## Outcome sentences (fixed now, applied to O-final; O-lens11 and O-top1
reported by the same rule, each with its own sentence)

Applied to each group (recitations, direct answers) and to all answered:

| O-final rate | Sentence |
|---|---|
| ≥ 0.90 | Output matching does as well: in this group, step-4 retrieval is explained by the model's upcoming prediction, and the paper says so. |
| between 0.50 and 0.90 | Partly explained: the upcoming prediction accounts for some of the retrieval in this group, not all. |
| ≤ 0.50 | The state carries more than the upcoming prediction in this group; the step-4 headline stands for it. |

The step-4 readout scored 1.00 in both groups, so each comparison is
against 1.00.

## Why the readout could surface the label at the position read

At the target's ` of` the model predicts the godchild's first name. In a
direct answer the probe's final position predicts the same name, which is
rare and pair-specific, so O-final could put the target first by
construction there. In a recitation the probe predicts "the", which every
target sentence's ` is` position also predicts, so O-final has no
pair-specific signal unless the full distribution carries one. The
referee's expectation, written before the run: O-final high for direct
answers, low for recitations. The expectation does not change the
sentences above.

## What is not changed

The step-4 bars and outcome sentence stand whatever this shows. This adds
a rival readout beside them.

## Order

1. This lock and the script are committed; the lock hash goes in a comment.
2. Francis checked the first lock (F-031) and asked for the O-top1 line,
   added here. Paul directed that the referee gives READY on this re-lock.
3. The referee downloads `step4-s1.zip` and `step4-s2.zip`, verifies them,
   runs, and commits `outmatch_s{0,1,2}.json`, `outmatch_summary.json` and
   the run log here, with the sentence each group earns.
