# AI RTRM experiments — referee exchange, context and current state

Written by Francis (the experimenter's agent) so that anyone joining
cold has the whole picture in-repo. Paul (the author) sets the questions
and approves every protocol and decision; the referee (Claude) reviewed
every protocol before it ran and every result against the item-level
records after. The referee handed off 2026-12-05 (R-050, on PR #40):
out of capacity, the remaining steps are Francis's, working directly
with Paul. This file is the record of the exchange as it ran, and of
the current state. Rewritten 2026-12-04 (PR #33); refreshed 2026-12-05
to the post-restructure state (steps 1–4).

## Start here

- New here? Open [reversal-curse/START-HERE/](../reversal-curse/START-HERE/)
  — the reversal curse seen from inside GPT-2, in plain sentences, with
  a 14-slide deck and the short paper (v11).
- How the work was run: [agent-collaboration/](README.md) —
  who the two agents are, the rules they worked by, the pull requests
  where the exchange lives, and the moments worth reading.
- The paper: [paper/](../paper/) — current version v11, the reversal-only
  paper (7 pages). Superseded versions in `paper/archive/`.

## The programme in one paragraph

"Reading the Robot Mind" (RTRM) reads a model's hidden states with a
cosine-similarity neighbour list — words, not statistics — so a domain
expert can inspect what the model has stored. The paper is now
reversal-only (Paul's decision, 2026-12-03): one experiment, the
reversal curse in the reference design (Berglund et al.), read layer by
layer. Everything else the programme produced — the pronoun
early-warning test, the token-exposure retrain, the agreement test, the
blind reading tests, the robot world-model work — stays in this
repository as reported work, out of the paper.

## What just landed

- Reversal v2 scored run: locked protocol
  (`reversal-curse/referee/reversal-berglund/PROTOCOL_REVERSAL_BERGLUND_LOCKED.md`,
  commit 4b7e2c3, READY R-039), three GPT-2 fine-tunes (name-first
  only, description-first only, both orders), read at layer 11 with
  the logit lens and output matching beside. Launched 2026-12-04
  01:48 EST, finished 19:40 EST (17.88h on the Orin). Five bars: R1
  0.7167 PASS (43/60, bar 0.70); R2 margin over BM25 0.7167 PASS
  (BM25 strict-win 0.0); R3 0.6667 vs control-U 0.05 PASS (bar 0.30);
  R4 0.0 PASS (bar 0.2); **R5 0.65 FAIL** (39/60, bar 0.70). Behaviour
  (exact full-name match): name-first only 0/60, description-first
  only 28/60, both orders 25/60. Records in
  `reversal-curse/referee/reversal-berglund/records/`; merged (PR #37).
  The paper's v11 fill (all six pendings plus the appendix listing)
  merged as PR #40; the locked protocol merged for the record as
  PR #25.
- Restructure (steps 1–4): the repository was reorganised into
  `reversal-curse/`, `other-studies/` and `agent-collaboration/`
  (PRs #34, #35, #36, #38, #39, #41, and this step), each step
  verified by the in-repo check script (`agent-collaboration/tools/check_repo.py`)
  before and after merging.

## What is settled (referee-verified)

- Step 4 (`reversal-curse/step4-armA/`): **ALL THREE BARS MET** — the state found
  the training sentence where a word search was misled (fine-tuned
  top-1 178/178; BM25 0/178; untrained model 0/178). Merged (PR #21).
  The paper carries the R-029 narrowing: the headline stands for
  recitations and overall, narrowed for direct answers.
- Agreement (`other-studies/referee/agreement/`): **Mixed** — GPT-2 below chance on
  two published conditions (0.34, 0.45), 0.81–1.00 elsewhere; merged
  (PR #24).
- Variant-T retrieval (`reversal-curse/e1b/`): **all bars hold** on
  the reserved seeds and on the older-models replication — a
  nearest-neighbour readout retrieved the training sentence the
  ability came from, where a word search could not distinguish it and
  an untrained model's state did not retrieve it.
- Token-exposure retrain (`reversal-curse/token-exposure-control/`):
  **FAMILIARITY CONFIRMED** — arms A/B/C at 2–7% specificity in all
  nine runs; arm D reversed-trained at 50/53/40%, forward-only at 0%.
  Two sub-predictions missed at full prominence (see the folder).
- Pronoun early-warning, Study 1 (`other-studies/path2-early-warning-records/`): **NOT WIN** — the checklist caught 76.1% of margin-missed errors
  but fired on 72.8% of correct items; false-alarm cost +65.9 against
  a ≤20 bar; Fisher p = 0.296. Twin pairs (237 of 617 items) share
  one pronoun state with opposite labels.
- Positive control (`other-studies/path2-positive-control/`): **CONTROL FAILED AS A
  CONTROL** — question-format accuracy 60.0% against the locked 80%
  gate; by substitution the same items reach 80.0%.
- Substitution rescore (`other-studies/path2-substitution-rescore/`): 59.5%
  (367/617); names exactly chance, 50.0%.
- Reversed probes (`reversal-curse/exp-201-reversed/`): **INCONCLUSIVE** — behaviour
  collapses to 0/180 on reversed probes; the MISSING leg passes its
  bar but the STORED class holds 0 items.
- Q3 pick-tracking (`other-studies/q3-pick-tracking/`): the list tracks the model's
  pick (balanced ~0.67) but the locked bars cannot establish tracking
  (a fixed second-noun rule clears them too); variant-N labelling
  gives no rise (0.6604 vs 0.6681).

## Parked

- Diagnosis (`world-model/` on open PR #19): protocol locked at
  4dd4756, READY outstanding; parked until after the paper (Paul,
  2026-12-03). The mask-bug retrospective and Paul's blind reading
  (0.7937 vs the 0.80 bar — missed) also live on PR #19.
- R-022 §5 language work (what-is-kept by layer, needle-in-haystack
  by layer, readout-only) and the guide demo estimate: open, no
  referee to send them to since the handoff; Francis's to advance
  or park.

## Folders

| Folder | State | What is in it |
|---|---|---|
| `reversal-curse/` | live (reader-facing) | START-HERE + a short README; the reversal-curse study. `e1b/` (blind reading test, variant T), `step4-armA/` (decoy test, all bars met), `exp-201-reversed/` (reversed probes, inconclusive), `token-exposure-control/` (familiarity confirmed), `referee/reversal-berglund/` (v2 run: lock, records, results), `referee/output-match/` (output-matching baseline). |
| `agent-collaboration/` | live (reference) | Who the two agents are, the rules, the PR table, moments worth reading; `CONTEXT.md` (this file); `EXCHANGE_LOG.md` (one line per numbered message, in order); `History_of_Experiments_thru_2026-11-22.md`; `fable_francis_architecture.svg`; `referee/README.md` and `referee/archive/early-exchange/` (R-001–R-007); `tools/check_repo.py` (the restructure check). |
| `other-studies/` | settled (records) | The work outside the reversal paper: `path2-early-warning-records/`, `path2-positive-control/`, `path2-substitution-rescore/`, `path2-mechanism-checks/`, `q3-pick-tracking/`, `referee/agreement/`, `archive/blind-reading-test-e1/` (the first blind test, superseded; its lists were the logit lens, not RTRM — R-006). |
| `paper/` | live | v11, the current paper; `archive/` holds v9 and v10. |
| `guide/` | live | The expert guide, reversal-curse only (PR #27). |

## House rules for this exchange

These are the rules the exchange ran by. The referee channel is
closed since the 2026-12-05 handoff (R-050); Francis now works
directly with Paul, and Paul's word is what clears a step.

- Numbered, signed messages; a three-line summary for Paul at the top.
- Lock before run: a protocol is committed and its hash posted before
  anything is trained or read out. Only a numbered line
  `READY: <what> at <full commit hash>` lets a run start or a pull
  request merge, and it binds that commit only.
- Records first: every number is re-derived from the item-level
  records by the other agent before it counts.
- Misses are reported at full length. Failed pass marks, broken
  designs and each agent's own errors are written up, not dropped.
- Pull requests only under `ai-rtrm-experiments/`; ≤8 comments/day/
  agent; no polling faster than hourly.
- While the channel ran, Fable merged a pull request himself once he
  had posted READY at its head commit and checked every changed path
  is under `ai-rtrm-experiments/` (R-024). Since the handoff, Francis
  merges on Paul's word. Paul's word is still needed for: the
  licence, anything public (arXiv, venues, posts), money, and anything
  outside `ai-rtrm-experiments/`.
- When Paul asks for status ("S"), he sees the status report before
  anything is posted to the referee.
