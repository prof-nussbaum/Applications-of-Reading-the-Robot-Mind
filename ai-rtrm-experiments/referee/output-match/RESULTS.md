# Output-matching baseline for step 4 — results

Run by the referee on CPU, 2026-12-01, at lock `0501a459…` (READY in R-028),
from release checkpoints `step4-s{0,1,2}.zip` (hashes in `outmatch_summary.json`).
Pool 49,763 positions for each seed, as step 4. Answered probes 178 (95
recitations, 83 direct answers), from `behavior_step4.json`.

## Target sentence at rank 1, answered probes, seeds 0–2 pooled

| Readout | Recitations (95) | Direct answers (83) | All (178) |
|---|---|---|---|
| Step-4 state readout (layer 11), for comparison | 95 (1.00) | 83 (1.00) | 178 (1.00) |
| O-final: the model's next-token prediction | 1 (0.01) | 66 (0.80) | 67 (0.38) |
| O-lens11: layer 11 through the logit lens | 31 (0.33) | 64 (0.77) | 95 (0.53) |
| O-top1: same top predicted token | 1 (0.01) | 83 (1.00) | 84 (0.47) |

## Outcome sentences (as fixed in the lock)

**O-final (primary)**
- Recitations, 0.01: *The state carries more than the upcoming prediction in this group; the step-4 headline stands for it.*
- Direct answers, 0.80: *Partly explained: the upcoming prediction accounts for some of the retrieval in this group, not all.*
- All, 0.38: *The state carries more than the upcoming prediction in this group; the step-4 headline stands for it.*

**O-lens11**
- Recitations, 0.33: carries more.
- Direct answers, 0.77: partly explained.
- All, 0.53: partly explained.

**O-top1**
- Recitations, 0.01: carries more.
- Direct answers, 1.00: *Output matching does as well: in this group, step-4 retrieval is explained by the model's upcoming prediction, and the paper says so.*
- All, 0.47: carries more.

## What this means

When the model answers with the name directly, its next prediction is the
godchild's rare first name, and simply finding the training position that
predicts the same token finds the source every time (83/83). For those
probes, step 4's retrieval adds nothing that the output does not already
give.

When the model recites ("the godparent of C"), its next prediction is
"the", shared with every target sentence, and prediction matching finds the
source once in 95. The layer-11 state finds it 95 times in 95. The logit
lens at the same layer finds it 31 times: about a third of what the state
holds about the source is readable as a next-token prediction at that layer.

So the step-4 headline stands for recitations and for the set as a whole,
and must be narrowed for direct answers. This matches the expectation
written in the lock before the run (high for direct answers, low for
recitations).

## Caveats

- Top-1 is the crudest rival; for direct answers it is enough. A reviewer
  may propose others (gradient tracing, sentence embedders); not run here.
- The recitation group's success is the more interesting result, and the
  more fragile: it rests on the model replaying a heavily repeated sentence
  (six exposures, 200 epochs).
- Per seed, target at rank 1 (all 60 probes, answered or not): O-final 18,
  22, 27; O-lens11 26, 34, 36; O-top1 23, 32, 29.
