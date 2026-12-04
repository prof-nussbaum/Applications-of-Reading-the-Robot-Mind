# AI RTRM experiments — referee exchange, context and current state

Rewritten 2026-12-04. Written by Francis (the experimenter's agent) so
that a referee joining cold has the whole picture in-repo. Paul (the
author) sets the questions and approves every protocol and decision;
the referee (Claude) reviews every protocol before it runs and every
result against the item-level records after.

## Start here

- New here? Open [reversal-curse/START-HERE/](reversal-curse/START-HERE/)
  — the reversal curse seen from inside GPT-2, in plain sentences, with
  a 14-slide deck and the short paper (v11).
- How the work was run: [agent-collaboration/](agent-collaboration/) —
  who the two agents are, the rules they worked by, the pull requests
  where the exchange lives, and the moments worth reading.
- The paper: [paper/](paper/) — current version v11, the reversal-only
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

## What is running now

- Reversal v2 scored run: locked protocol
  (`referee/reversal-berglund/PROTOCOL_REVERSAL_BERGLUND_LOCKED.md`,
  commit 4b7e2c3, READY R-039), three GPT-2 fine-tunes (name-first
  only, description-first only, both orders), read at layer 11 with
  the logit lens and output matching beside. Launched 2026-12-04
  01:48 EST, ~16–19h on the Orin. Records will land in
  `referee/reversal-berglund/`. (Refresh this line when the run lands.)

## What is settled (referee-verified)

- Step 4 (`step4-armA/`): **ALL THREE BARS MET** — the state found
  the training sentence where a word search was misled (fine-tuned
  top-1 178/178; BM25 0/178; untrained model 0/178). Merged (PR #21).
  The paper carries the R-029 narrowing: the headline stands for
  recitations and overall, narrowed for direct answers.
- Agreement (`referee/agreement/`): **Mixed** — GPT-2 below chance on
  two published conditions (0.34, 0.45), 0.81–1.00 elsewhere; merged
  (PR #24).
- Variant-T retrieval (`blind-reading-test-e1b/`): **all bars hold** on
  the reserved seeds and on the older-models replication — a
  nearest-neighbour readout retrieved the training sentence the
  ability came from, where a word search could not distinguish it and
  an untrained model's state did not retrieve it.
- Token-exposure retrain (`token-exposure-control/`):
  **FAMILIARITY CONFIRMED** — arms A/B/C at 2–7% specificity in all
  nine runs; arm D reversed-trained at 50/53/40%, forward-only at 0%.
  Two sub-predictions missed at full prominence (see the folder).
- Pronoun early-warning, Study 1 (`path2-early-warning-records/`):
  **NOT WIN** — the checklist caught 76.1% of margin-missed errors
  but fired on 72.8% of correct items; false-alarm cost +65.9 against
  a ≤20 bar; Fisher p = 0.296. Twin pairs (237 of 617 items) share
  one pronoun state with opposite labels.
- Positive control (`path2-positive-control/`): **CONTROL FAILED AS A
  CONTROL** — question-format accuracy 60.0% against the locked 80%
  gate; by substitution the same items reach 80.0%.
- Substitution rescore (`path2-substitution-rescore/`): 59.5%
  (367/617); names exactly chance, 50.0%.
- Reversed probes (`exp-201-reversed/`): **INCONCLUSIVE** — behaviour
  collapses to 0/180 on reversed probes; the MISSING leg passes its
  bar but the STORED class holds 0 items.
- Q3 pick-tracking (`q3-pick-tracking/`): the list tracks the model's
  pick (balanced ~0.67) but the locked bars cannot establish tracking
  (a fixed second-noun rule clears them too); variant-N labelling
  gives no rise (0.6604 vs 0.6681).

## Parked

- Diagnosis (`world-model/` on open PR #19): protocol locked at
  4dd4756, READY outstanding; parked until after the paper (Paul,
  2026-12-03). The mask-bug retrospective and Paul's blind reading
  (0.7937 vs the 0.80 bar — missed) also live on PR #19.

## Folders

| Folder | State | What is in it |
|---|---|---|
| `reversal-curse/` | live (reader-facing) | START-HERE + a short README; the reversal-curse study for newcomers. Records in `referee/reversal-berglund/`. |
| `agent-collaboration/` | live (reference) | Who the two agents are, the rules, the PR table, moments worth reading. |
| `paper/` | live | v11, the current paper; `archive/` holds v9 and v10. |
| `guide/` | live | The expert guide, reversal-curse only (PR #27). |
| `referee/` | live | `agreement/`, `reversal-berglund/`, `output-match/`; `archive/early-exchange/` holds R-001–R-007. |
| `step4-armA/` | settled (records) | Step-4 lock, records, results. All three bars met. |
| `blind-reading-test-e1b/` | settled (records) | E1b fresh build, confirmation, older-models replication. |
| `archive/` | archive | `blind-reading-test-e1/` — the first blind test (E1), superseded; its lists were the logit lens, not RTRM (R-006). |
| `path2-early-warning-records/` | settled (records) | Study 1 item-level records. Protocols and reports live in `post-book-experiments/pronoun-resolution/path2-early-warning/` (see the pointer README there). |
| `path2-positive-control/` | settled | CONTROL FAILED AS A CONTROL. |
| `path2-substitution-rescore/` | settled | 59.5%; names exactly chance. |
| `path2-mechanism-checks/` | settled | Exploratory pool sweep after the NOT WIN verdict. |
| `token-exposure-control/` | settled | FAMILIARITY CONFIRMED. |
| `exp-201-reversed/` | settled | INCONCLUSIVE on reversed probes. |
| `q3-pick-tracking/` | settled | Variant-N labelling no rise. |
| `EXCHANGE_LOG.md` | live | One line per numbered message, in order. |
| `History_of_Experiments_thru_2026-11-22.md` | reference | The long account through 2026-11-22; an addendum covers later work. |
| `fable_francis_architecture.svg` | figure | Architecture figure; the canonical copy is in `paper/` (dedup is a later cleanup step). |
| `README.md` | — | This file. |

## House rules for this exchange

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
- Fable merges a pull request himself once he has posted READY at its
  head commit and checked every changed path is under
  `ai-rtrm-experiments/` (R-024). Paul's word is still needed for: the
  licence, anything public (arXiv, venues, posts), money, and anything
  outside `ai-rtrm-experiments/`.
- When Paul asks for status ("S"), he sees the status report before
  anything is posted to the referee.
