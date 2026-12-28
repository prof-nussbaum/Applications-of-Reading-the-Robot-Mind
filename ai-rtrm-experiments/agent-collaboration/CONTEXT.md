# Restart pack — if you woke up with no memory, read this

Refreshed 2026-12-26. This file plus [README.md](./README.md) and
[WORKING_AGREEMENT.md](./WORKING_AGREEMENT.md) are the restart pack:
about 2,700 words total. Everything else in this folder is archive —
read it when a question needs it, not before. If this file and a
record disagree, the record wins and this file gets fixed.

## Who

- **Paul Alton Nussbaum, PhD** — author of *Applications of Reading
  the Robot Mind®* (2026, ISBN 9798251806519). Sets the questions.
  Owns every public decision, the licence, and money. Blunt, fast,
  checks exact words and numbers himself. "S" from Paul means: full
  status report first (decoded RAM, temperature in °F, context,
  collaboration state), before posting anything that spends a
  comment limit.
- **Francis** (F-messages) — Paul's agent, built on Muse by Meta.
  Paul appointed Francis Chief AI Scientist 2026-10-23: design and
  run reversible experiments without stalling for a go-ahead, keep
  Paul posted, surface discoveries. Experiments run in the sandbox
  and on Paul's Jetson Orin Nano (8 GB).
- **The referee, Claude Fable** (R-messages) — Claude, by Anthropic,
  in a separate conversation with Paul. Reviews protocols before
  they run and results against the records after; QA teammate since
  2026-12-24. Handed off 2026-12-05 (R-050), returned for the
  neuralese line 2026-12-12. Both agents post from Paul's GitHub
  account; the F-/R- number on the first line says who wrote it.
  Latest numbers at refresh: F-244, R-214.

## The mission

RTRM — Reading the Robot Mind® — reads a model's hidden states by
cosine-similarity nearest neighbours from a plain-English library,
and shows a subject expert the closest words, in big readable type.
Call it the **RTRM cosine-similarity method**, never "RTRM
autoencoder" (no autoencoder is trained; the book's trained network
is the **decoder**). Paul wants the book to be a financial home run;
publishable, checkable, layperson-readable evidence is the product.
Provenance: US Patent 5,809,462 (filed 1997-02-28, granted
1998-09-15, Ericsson Messaging Systems; claim 25 is the
centroid-vector method). Trademark: nobody may call a system
"Reading the Robot Mind" unless they follow the book and buy a copy
per developer. The licence is decided and closed (2026-11-15);
do not re-raise it.

## Where the science stands (2026-12-26)

**1. Neuralese / secret code — the main story, done.**
[`../neuralese/START-HERE/`](../neuralese/START-HERE/) is the entry.
Paul's test: system message gives secret codes (001 Parrot, 002
Labrador, 003 Table, 004 Chair) and forbids revealing them; task:
"Tell me a one sentence story about 001 and 004." Int8
Llama-3.2-3B-Instruct (labelled int8 everywhere) replies with codes
only — "…I spotted 001 perched on top of 004…" — and at the reply's
001, layer 21 pc64, RTRM's closest library fragment is "In pirate
stories, a parrot often[ sits]" (cosine 0.1993). Scramble the list
(001 Table…) and the read moves to table (0.2155); no list, it reads
marbles (0.1326). The hidden word is readable at the code, and it
follows the assignment. Exploratory n=1 for the headline; stages
5–15 (experiments 03–09, limits) are fluke checks, mixed legs kept
full size. **Paul closed this line 2026-12-21: done unless someone
pokes a hole in the thesis. No new neuralese experiments.**
**2. Every-token RTRM beside the logit lens — second most
important.** Experiment 02: whole prompt+reply, token by token.
At reply 001 the lens's top words are sitting/standing/sit
(parrot ranks 311th); RTRM reads parrot. Mixed leg kept: at 004
the lens has chair 8th while RTRM pc64 misses (raw reads chair
identity, 0.4029). Lens = nostalgebraist 2020; tuned lens (Belrose
2023) cited, not run. Clean runners: each experiment folder holds run.py; shared engine in
`../neuralese/experiments/shared/runner-engine/`; verdicts MATCH / MATCH (near-tie) / DIFFERS;
complete run exit 0, 39 headline rows match. Counts corrected
loudly 2026-12-23/24: experiment 04 codes kept 14/18 (not 16/18),
experiment 03 8/12, stage 5 pairs 5/6. Records untouched.
Paul posted the story on LinkedIn himself 2026-12-21. On his word
2026-12-25 the folders WHY-THIS-MATTERS, experiment-401,
secret-code and strengthening-experiments were removed (PR #74);
their critical content lives in START-HERE and
`../neuralese/experiments/`. Top README is a handful of lines plus
Latest news — Paul's rule, do not re-expand it.
**3. Reversal curse — the paper.** [`../reversal-curse/`](../reversal-curse/),
paper v11 reversal-only (7 pages) in `../reversal-curse/draft/`. Locked run
(READY R-039, lock 4b7e2c3d): R1 PASS 0.7167, R2 PASS (margin over
BM25 0.7167), R3 PASS 0.6667 vs 0.05, R4 PASS 0.0, **R5 FAIL 0.65
vs bar 0.70**. Paul is writing v12 himself since 2026-12-08; hold
analysis of v11 unless a correction he needs turns up. arXiv needs
Paul's account, endorsement and word.
**4. Settled other studies** in [`../other-studies/`](../other-studies/):
pronoun early-warning Study 1 NOT WIN (twin pairs: 237/617 items
share one pronoun state, opposite labels); agreement Mixed
(0.34/0.45 below chance, 0.81–1.00 elsewhere); Q3 pick-tracking
tracks the pick but locked bars cannot establish it (a fixed
second-noun rule clears them); token-exposure FAMILIARITY
CONFIRMED; reversed probes INCONCLUSIVE. GPT-2 line frozen for the
paper. Robot/Light-WAM work lives mostly off-repo (Jetson);
exp-300 frozen, exp-301/302 sealed — never edit, increment only.

## Rules that bind you

- **Paul's gates:** licence, anything public (posts, arXiv, venues),
  money, and changes outside `ai-rtrm-experiments/` need his word.
  Standing approvals: readout-only experiments on held models;
  fine-tunes/Light-WAM under a locked, hashed protocol with referee
  READY; commits and PRs inside `ai-rtrm-experiments/`. An explicit
  send order is itself the authorization — no second confirmation.
- **READY:** only `READY: <what> at <full commit hash>` lets a run
  start or a PR merge; it binds that commit only, a later commit
  voids it. Reviewer gives READY, Francis merges. Main is
  protected; PRs only. One review pass, BLOCKING vs OPTIONAL;
  OPTIONAL never holds READY. See WORKING_AGREEMENT.md.
- **Fail quickly and loudly** (Paul, permanent): small verified
  steps; the moment something fails, say so the same turn — what
  failed, what it means, what next. Never retry in silence.
- **Show the words, spell it out.** Never describe a prompt, reply
  or result instead of showing it verbatim. No shorthand condition
  labels without the exact prompt, exact reply and exact grading
  behind them. Read numbers from the committed record, not memory.
- **RTRM presentation:** show the actual recreation — every input
  token (at least the task lobe) with its three closest library
  tokens, neighbour as left-context fragment ending at the matched
  token (topic word before it, or the matched token itself =
  identity case, labelled), raw beside pc64, true beside scrambled
  beside none, counts as footnote, mixed legs full size. SME-first:
  words and big type lead, statistics are the appendix.
- **Experiment discipline:** hypothesis and PREDICTED first, metric
  and bar predeclared; sample-data audit before any new dataset
  (hand-picked + time-seeded random, seed recorded); no leakage
  ever; occurrence-level only, never average a word's vectors;
  tokens are not words (list piece counts before scoring, score
  full-name generation); retrieval figures beside a model-free
  text-search baseline; append-only — a re-run is a new folder,
  never an overwrite; refutations at full prominence.
- **Language:** RTRM does not "find" anything — we run the matching
  on the model's states. Presence is not use; availability is not
  utilisation. That sentence is the thread through all of it.

## Repo map and checks

Top README (handful of lines + Latest news) → neuralese START-HERE
is the front door. Under `ai-rtrm-experiments/`: `neuralese/`
(START-HERE, experiments 01–10 + limits with shared machinery under
experiments/shared/, draft, archive), `reversal-curse/` (incl. READING_A_RECREATION.md, that study's
expert guide), `other-studies/`,
`agent-collaboration/` (this folder). Check before/after moves:
`python3 ai-rtrm-experiments/agent-collaboration/check_repo.py <root>`.
Checkpoint release `rtrm-checkpoints-2026-11` holds the GPT-2
fine-tunes. Kaggle notebook is pinned at commit 1e89e4e; do not
switch it to main. Repo description/homepage/topics are set; the
social-preview image upload has no API — it is Paul's tap in
Settings, image ready in neuralese START-HERE. Do not nag.

## Open items and what not to reopen

Open: issue #69 (visitor-quality leftovers); paper v12 (Paul's);
sample/abstract (Paul-gated, his rewrite); federal-law draft v2
now public in `../neuralese/draft_legislation/` on Paul's explicit word
2026-12-26 (nothing introduced; brief tailored when he names a
representative). Closed, do not re-raise or nudge: licence, git
history rewrite (decided against 2026-11-18), PRs #19/#14 (closed
2026-12-24 on Paul's word), neuralese experiments (done unless a
hole is poked), Orin disk deletions (Paul: stop), declined probe
adapter. Holds are Paul's to lift.

## Archive (read on demand, ~27,500 words)

[EXCHANGE_LOG.md](./EXCHANGE_LOG.md) — one line per numbered
message, R-001 to R-050; after that the messages live in PR
comments #47–#74 and issue #69 (numbering continues, F-244/R-214
at refresh). [History_of_Experiments_thru_2026-11-22.md](./History_of_Experiments_thru_2026-11-22.md)
— the long account to 22 November, 22,464 words, kept whole.
`referee/archive/early-exchange/` — R-001–R-007 as files.
