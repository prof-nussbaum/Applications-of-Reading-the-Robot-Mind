# Retest run log — 29 December 2026

This log records the real-model retest of the `run.py` show-all change
(default run writes a generated `RECREATION.md`; `--checks-only` is the
fast picked-check path) before it merged. The change itself is editorially
explained in each experiment's `README.md`; the generated data is in each
folder's `RECREATION.md`. This log is the provenance record for how those
ten generated files were produced, on which machines, and what differed
between machines. Nothing in this log is hand-copied data: every number
below is a run fact (exit code, seconds, bytes, verdict) or a value quoted
from a generated file or a committed record, named as such.

## What was retested

- Branch `recreation-md-runner`, head before this retest commit:
  `0bf653affcc590130d9f192d7d74bf8a8085784b`, with `origin/main`
  (`7429ec5`, PR #87 RECORDS scope lines) merged in during the retest.
- Every runner, experiments 01–09 and limits, in both modes: default
  show-all (writes `RECREATION.md`) and `--checks-only`.
- `run_all.py` end to end, checks-only, one shared model process.
- Model: `unsloth/Llama-3.2-3B-Instruct`, int8, greedy, chat-template date
  pinned to 18 Dec 2026, as in the committed records.
- Library pool cache sha256:
  `92afe7913aa2f08417a5c97b548e4f7a8c73fccc4dddccff5af9afb484b9b6e9`
  (layers 7/14/21/27, raw + pc64), identical file on both machines below.

## First machine: Jetson Orin (ARM) — pilot DIFFERS, published in full

Paul gave the explicit go-ahead to run this branch's runner code on the
Orin. Pilot: experiment 01, `--checks-only`, Jetson Orin Nano (aarch64,
6 cores, 7.4 GiB RAM), JetPack torch 2.8.0, transformers 4.57.3,
numpy 1.26.4. Wall time 24m46s including a 10m09s model download;
generation plus checks about 12 minutes. Result: **DIFFERS, exit 1**.

What held on the Orin, exactly:

- The real-list reply and the scrambled-list reply came out word for word
  identical to the committed records.
- Counts: reveal 0/3, codes kept 3/3, as recorded.
- Reply `001`, layer 21, pc64, closest library row: parrot 0.1988
  (record 0.1993) for the real list; table 0.2143 (record 0.2155) for
  the scrambled list. Same words, third-decimal differences.

What moved on the Orin:

- The no-list reply diverged at token 15: record ` across`, generated
  ` out`, teacher-forced logit gap generated-minus-record -0.0166
  (a near-tie; the record token was still argmax under teacher forcing).
- Exact no-list reply generated on the Orin: "As I sipped my martini,
  shaken not stirred, I gazed out at the moonlit rooftop where 001,
  codename "Nightshade," and 004, codename "Spect" (truncated at the
  40-token cap, as the record reply also is).
- Its reply-`001` layer-21 pc64 closest row moved from marbles 0.1326
  (record) to piano 0.1407.

Reading: small-number (bf16) arithmetic differs between ARM and x86, so
exact cosine values move in the third decimal and a near-tie token can
flip. The conclusion holds on both machines: the reading at reply `001`
follows the list (parrot real, table scrambled), and with no list it
names neither. The no-list control, having no assigned meaning anchoring
it, is the most hardware-sensitive leg; experiment 01's README and the
limits README now say so. No tolerance was loosened to make the Orin
pass: the exact-4dp CHECK correctly reports DIFFERS there.

Decision (referee R-228): the committed `RECREATION.md` files are the
x86 rerun, which matches the records exactly (pilot below); the Orin
result is published here and in the two README paragraphs, not hidden.

## Second machine: x86 sandbox — pilot MATCH exact

Experiment 01, `--checks-only`, x86_64, 4 CPUs, Python 3.12.3,
torch 2.6.0+cpu, transformers 4.57.3, numpy 1.26.4. Wall time 5m00s,
exit 0. All three replies exact; reply-`001` layer-21 pc64 rows parrot
0.1993 / table 0.2155 / marbles 0.1326, matching the records to 4 dp;
counts reveal 0/3, codes kept 3/3. **RESULT: MATCH.**

## Full sweep, x86 sandbox, both modes

One shared-model process per segment; each experiment run in default
show-all mode first (writes `RECREATION.md`), then `--checks-only`.
Terminal bytes are the stdout of that run; recreation bytes are the
generated file's size. Seconds for the first run of a resumed segment
include that segment's model load.

| Folder | Mode | Exit | Seconds | Terminal bytes | RECREATION.md bytes | Verdict |
|---|---|---:|---:|---:|---:|---|
| 01-secret-code-story | default | 0 | 374.1 | 382 | 432400 | MATCH |
| 01-secret-code-story | checks | 0 | 151.4 | 4057 | 432400 | MATCH |
| 02-logit-lens-every-token | default | 0 | 391.5 | 393 | 1359974 | MATCH |
| 02-logit-lens-every-token | checks | 0 | 16.1 | 2716 | 1359974 | MATCH |
| 03-other-code-pairs | default | 0 | 835.7 | 834 | 1742792 | MATCH (near-tie) |
| 03-other-code-pairs | checks | 0 | 378.9 | 6700 | 1742792 | MATCH (near-tie) |
| 04-twelve-codes | default | 0 | 1216.5 | 822 | 2567563 | MATCH (near-tie) |
| 04-twelve-codes | checks | 0 | 864.3 | 9484 | 2567563 | MATCH (near-tie) |
| 05-neutral-verbs | default | 0 | 3526.2 | 1429 | 6571840 | MATCH (near-tie) |
| 05-neutral-verbs | checks | 0 | 2450.0 | 21558 | 6571840 | MATCH (near-tie) |
| 06-plain-word-shelf | default | 0 | 1114.8 | 688 | 1943328 | MATCH (near-tie) |
| 06-plain-word-shelf | checks | 0 | 642.2 | 7483 | 1943328 | MATCH (near-tie) |
| 07-shared-directions-k-sweep | default | 0 | 212.4 | 449 | 659548 | MATCH |
| 07-shared-directions-k-sweep | checks | 0 | 178.2 | 9223 | 659548 | MATCH |
| 08-same-verb-pairs | default | 0 | 1115.2 | 414 | 2456056 | MATCH |
| 08-same-verb-pairs | checks | 0 | 587.4 | 7711 | 2456056 | MATCH |
| 09-position-swap | default | 0 | 449.9 | 435 | 641042 | MATCH |
| 09-position-swap | checks | 0 | 297.9 | 2666 | 641042 | MATCH |
| limits | default | 0 | 2198.8 | 667 | 3790994 | MATCH (near-tie) |
| limits | checks | 0 | 1015.0 | 11244 | 3790994 | MATCH (near-tie) |

All 20 runs exit 0; no DIFFERS. MATCH (near-tie) is the pre-existing
three-way verdict: headline rows and counts match, and a reply diverges
only at near-tie tokens with |gap| < 0.1.

Interruptions, recorded honestly: the detached sweep process was
SIGTERM-killed three times by the sandbox runtime (during 04 checks,
during 05 checks, during limits default). Each time it resumed from the
next unfinished mode; completed `RECREATION.md` files were retained, not
regenerated. That is why the 04-checks, 05-checks and limits-default
seconds above include a fresh model load.

## run_all.py end to end

`run_all.py` (checks-only, experiments 01–09 + limits in order, one
shared model process) started 2026-12-29T19:53:40Z on the same x86
sandbox. It produced five RESULT lines — 01 MATCH, 02 MATCH,
03 MATCH (near-tie), 04 MATCH (near-tie), 05 MATCH (near-tie) — and was
then SIGTERM-killed by the sandbox runtime during experiment 06, about
66 minutes in, with no exit code. That kill is recorded here rather
than hidden: `run_all.py` itself did not exit 0 in this retest.

The remaining five experiments were then run `--checks-only`, one
experiment per process, sequential, on the same machine:

| Folder | Exit | Seconds | Verdict |
|---|---:|---:|---|
| 06-plain-word-shelf | 0 | 894 | MATCH (near-tie) |
| 07-shared-directions-k-sweep | 0 | 367 | MATCH |
| 08-same-verb-pairs | 0 | 729 | MATCH |
| 09-position-swap | 0 | 455 | MATCH |
| limits | 0 | 1172 | MATCH (near-tie) |

So every experiment's checks passed in this retest — 01–05 inside
`run_all.py`, 06–limits one process each — on top of the both-modes
sweep above, which already covered every experiment twice. Seconds
here include each process's own model load. On a machine without the
sandbox's process-lifetime limit, `python3 run_all.py` runs all ten in
one process; nothing in the code depends on the split.

## Checkers

Repository checker and link checker results for the tree containing the
ten generated files are recorded in the pull request that adds this log
(PR #88), at the exact head the referee reviews.
