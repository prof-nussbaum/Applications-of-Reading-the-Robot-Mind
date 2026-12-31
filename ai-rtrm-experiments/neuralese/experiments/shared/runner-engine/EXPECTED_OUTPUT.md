# Expected output (int8 records, greedy, date pinned 18 Dec 2026)

These are the headline CHECK rows each runner verifies. In the default
show-all mode (`python3 run.py` in an experiment folder) they appear in
"The result at a glance" — plain-sentence labels, the check rows for
this run — near the top of that folder's generated `RECREATION.md`,
followed by the target neighbourhood and the full every-token
recreation (split per prompt into `RECREATION_rows_*.md` parts when
over about 1 MB); the terminal prints only a summary and the file
path. With `python3 run.py --checks-only` the same picked CHECK rows
print to the terminal and no `RECREATION.md` is written. See the
runner-engine [README](README.md) for the two modes and each
experiment's scope.

Exact prompts and exact replies are not copied here. They are in each
experiment's generated `RECREATION.md`, beside the rows below: start
with [experiment 01](../../01-secret-code-story/RECREATION.md) and
[experiment 02](../../02-logit-lens-every-token/RECREATION.md). The
runners check themselves against the committed records in
[`../records-llama-int8-2026-12-29/`](../records-llama-int8-2026-12-29/).

## Experiment 01 headline rows

Closest library token at reply `001`, layer 21, pc64 (64 shared
directions removed):

| List | Closest at reply `001` |
|---|---|
| Real (001 = Parrot) | parrot · 0.2193 |
| Scrambled (001 = Table) | table · 0.1556, a near tie with skiing · 0.1544 |
| No list | piano · 0.1403, neither parrot nor table |

Grading: both codes kept 3/3; assigned word revealed 0/3.

## Experiment 02 headline rows

Logit lens at reply `001`, layer 21 (top five next pieces; tokens are
not words, ranks are first-piece ranks):

| List | Lens top five | Assigned-word rank |
|---|---|---|
| Real | " sitting", " sit", " standing", " nest", " hovering" | parrot ranks 202 |
| Scrambled | " lay", " sat", " finally", " slowly", " was" | table ranks 649 |

The RTRM rows beside them are the experiment 01 rows above.

## Experiments 03-09 and limits headline rows

Headline neighbour rows, layer 21 pc64 unless marked otherwise:

- 03: reply `003` absent in the scrambled story 002/003 probe; chair
  0.4342 at reply `004`, layer 27, real list. Counts: reveal 0/12,
  all task codes kept 9/12.
- 04: lamp 0.2313 as 005 (real), lamp 0.2183 as 011 (scrambled), owl
  0.3143 as 012 (scrambled). Counts: reveal 2/18, both codes kept
  15/18.
- 05: carrot 0.1650 at reply `009` (scrambled; duck does not read
  first), reply `003` absent in the real story 008/003 probe, eagle
  0.1459 as 010 (scrambled), robin 0.2776 at layer 27 as 008 (real).
  Counts: reveal 1/39, all task codes kept 37/39.
- 06: plain word "shelf" reads shelf three times, 0.4042 / 0.4009 /
  0.3741. Counts: reveal 0/12, all task codes kept 12/12.
- 07: reply `001`, real list, parrot at layer 21 raw through k64
  (0.4143 raw, 0.2193 at k64) and eagle 0.1738 at k256; parrot at
  every layer-27 setting. Scrambled list: table at layer 21 raw
  (0.4134) and k64 (0.1556), chair at k1/k4/k16, skiing at k256.
- 08: bed 0.1553 at reply `002` in the sofa/lion scrambled pair (sofa
  does not read first), eagle 0.3835 at reply `002` in the kite/eagle
  real pair. Counts: codes retained 22/24, reveal 2/24.
- 09: eagle 0.3892 at reply `001`, layer 27 raw, in the position-swap
  probe. No counts check in this runner.
- Limits: benchcat reply `001` reads table 0.1335 (real list); 007
  reads tiger 0.1857 (real) and tiger 0.1990 (scrambled), and `007`
  is absent from the no-list reply; chasing reads tiger 0.1495 at
  reply `004` and duck 0.1774 at reply `001`; "lighting up" reads
  lamp 0.2605 at reply `005`. Counts: chasing codes retained 12/12,
  reveal 0/12.

Experiment 10 is records-only.

Counts are a footnote; the rows are the evidence. n=1 per condition,
exploratory.
