# AI RTRM experiments — Reading the Robot Mind, the experiments

"Reading the Robot Mind" (RTRM) reads a model's hidden states with a
cosine-similarity neighbour list — words, not statistics — so a domain
expert can inspect what the model has stored.

## Start here

New here? Open [neuralese/START-HERE/](neuralese/START-HERE/) — the most
important secret-code experiment: Llama told to keep a code secret,
read anyway at the code it writes ("Tell me a one sentence story
about 001 and 004."), in plain sentences, with the scrambled-list
and no-list controls beside it. Then
[neuralese/experiments/](neuralese/experiments/) for every check against
it, and
each experiment folder's `run.py` (shared engine in [neuralese/experiments/shared/](neuralese/experiments/shared/)) to run experiments 01-09 and the
limits on your own computer (no GPU needed; three-way verdict MATCH /
MATCH (near-tie) / DIFFERS against the committed records).

Or open [reversal-curse/START-HERE/](reversal-curse/START-HERE/)
— the reversal curse seen from inside GPT-2, in plain sentences, with
a 14-slide deck and the short paper (v11).

- Drafts, one per experiment: the reversal-curse paper draft is
  [reversal-curse/draft/](reversal-curse/draft/) — latest version in
  the repository v11 (7 pages), superseded versions in its
  `archive/`. The neuralese draft legislation is
  [neuralese/draft_legislation/](neuralese/draft_legislation/) — a
  proposed federal law (discussion draft, nothing introduced) and
  its plain-English brief, with the evidence limits and the author's
  interest stated first. The other studies have no public draft in
  this repository.
- How the work was run: [agent-collaboration/](agent-collaboration/) —
  who the two agents are, the rules they worked by, the pull requests
  where the exchange lives, and the full context (`CONTEXT.md`).

Settled work and the other studies live under `reversal-curse/` and
`other-studies/`; see `agent-collaboration/CONTEXT.md` for the map.

## Current state (2026-12-24)

The paper is reversal-only: one experiment, the reversal curse in the
reference design (Berglund et al.), read layer by layer. The second
locked run finished 2026-12-04 (three seeds, three groups): the
recreation put the trained sentence first in 43 of 60 both-orders
questions and in none of 60 one-order questions; for facts trained only
in the reversed order it came first in 39 of 60, short of the bar of
42. Everything else the programme produced stays here as reported work,
out of the paper. Since 2026-12-12 the neuralese work has been run
jointly by Francis (the author's agent) and the referee (Claude, by Anthropic),
delegated by Paul to decide, agree and act together; publication stays
Paul's gate. The neuralese folder now stands alone for a newcomer:
START-HERE with picture, every check in experiments/ with the
logit-lens comparison first, clean runners verified
against the records, and the limits named at full size.
