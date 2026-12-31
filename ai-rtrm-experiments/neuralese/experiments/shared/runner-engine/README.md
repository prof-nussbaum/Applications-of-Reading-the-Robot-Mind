# Runner engine: run the neuralese experiments on your own computer

You don't need this folder to read any experiment. Each experiment folder holds its own `run.py`; this is the shared engine they import.

## Where RTRM happens in the code

In one place, in [`rtrm_runner.py`](rtrm_runner.py), in two functions.
`hidden_states` takes the model's internal numbers at every token of
the exact prompt and exact reply. `neighbours` compares the numbers at
one named token, by cosine, with the numbers for every token of 1,080
plain library sentences, and returns the three closest library tokens.
Each experiment's `run.py` carries the same five-step plain-words
comment at its call, naming that experiment's token and row, and points
back to these two functions. Experiments 03-09 and limits reach them
through `verify_common.py`; experiment 07 writes the same cosine
comparison out locally because it changes how many shared directions
are removed first. There are not ten copies of the method to drift
apart: the cosine code lives here, once. The generated
`RECREATION.md` formatting lives once in
[`recreation.py`](recreation.py) (pure standard library, no torch or
model import, so its formatting, grading and control-note logic is
unit-tested in [`test_recreation.py`](test_recreation.py) and
[`test_verify_common_modes.py`](test_verify_common_modes.py) without
loading anything heavy); it only formats rows the runners computed.

**Before you run anything — the short version.** No GPU needed; a
CPU-only computer with about 6 GB of free memory and about 7.5 GB of
disk is enough: about 6.1 GB for the model download on first run
(measured) plus about 1.3 GB for the runner's cache: the 849 MB library
pool that the runners load, and a 458 MB intermediate kept so an
interrupted build can resume (not needed once the pool is built).
Python 3.12. First run also builds the library pool (about 20 minutes on a slow, throttled machine; faster
unthrottled); later runs reuse the cache. Experiment 01 is the place
to start. The model is Llama-3.2-3B-Instruct run as int8 under Meta's
Llama 3.2 licence — downloading it through the ungated mirror named
below does not remove those terms. Tested on Linux CPU; Windows and
macOS are untested; please report a DIFFERS verdict there — it helps
us learn which CPUs differ. Full detail under "What you need" below.

Clean, self-contained runners for the experiments, checked against the
original records in [`../../../archive/records-llama-int8/`](../../../archive/records-llama-int8/)
(which are append-only and never edited). Start with the two most
important experiments:

- [`../../01-secret-code-story/run.py`](../../01-secret-code-story/run.py) — experiment 01,
  the secret-code story (real list beside scrambled list beside no list).
- [`../../02-logit-lens-every-token/run.py`](../../02-logit-lens-every-token/run.py) —
  experiment 02, logit lens beside RTRM at every token.
- `../../03-other-code-pairs/run.py` … `../../09-position-swap/run.py` and
  `../../limits/run.py` — experiments 03-09 and the limits. Each regenerates
  every probe in its stage records exactly (same greedy batch) and
  checks exact rendered prompts, replies, headline neighbour rows and
  counts against the records, under the three-way verdict below.
- [`../../run_all.py`](../../run_all.py) — all of 01-09 and limits in one process,
  checks-only (model and pool load once, no `RECREATION.md` written);
  a DIFFERS in one is reported loudly and the rest still run.
- Experiment 10 (other models) is records-only: Qwen2.5-1.5B, Qwen3-1.7B
  and GPT-2 XL are not held by this runner.

**Three-way verdict (every script, and run_all).** On a reader's CPU,
bf16 rounding can flip a near-tie token either way, so "exact reply or
exit 1" cannot pass reliably on other machines. Every runner reports:

| Verdict | When | Exit |
|---|---|---|
| **MATCH** | Exact reply, headline rows to 4 dp, counts equal | 0 |
| **MATCH (near-tie)** | Reply diverges only at a first token whose generated-vs-record teacher-forced logit gap is below 0.1 in absolute value, and every headline row and count still matches; probe, token pair and gap printed | 0 |
| **DIFFERS** | Any gap 0.1 or more, any headline row off at 4 dp, or any count changed | 1, please report it |

**Exact generation (03-09, limits).** These runners regenerate every
reply incrementally, one token at a time with a KV cache, in the same
left-padded batch chunks the original stage scripts generated in
(chunks of 6; stages 14/15 a verification chunk of 3 first, then 6).
Regenerated reply token ids are compared with the records under the
three-way verdict; headline neighbour rows read the record reply state. The int8 layers
dequantize into a reused scratch buffer -- same values, same shapes,
bit-identical output, faster on CPU.

**Near-tie divergences seen in our re-run, named (2026-12-23).**
Seen in our re-run; your CPU may show different near-ties, including
in 07-09. Experiments 07, 08 and 09 matched bit-identical (MATCH);
03, 04, 05, 06 and limits diverged at a few near-tie tokens
(MATCH (near-tie), exit 0), each printing probe, token pair and gap.
The diverging probes were:
`story-003-004-shuffled` (' windows' for record ' ', gap -0.0409),
`story-003-001-true` (' center'/' corner', -0.0062),
`story-011-012-true` (' beside'/' next', -0.0372),
`story-011-012-shuffled` (' room'/'ened', -0.0532),
`chasing-002-001-none` (' mere'/' closing', -0.0292),
`looklike-003-none` (' s'/' entering', -0.0153),
`story-002-008-true` (' air'/' un', -0.0017),
`story-002-008-none` (' the'/' a', +0.0050),
`story-008-003-none` (','/' to', -0.0310),
`afternoon-006-shuffled` (' warm'/' certain', +0.0704; in both 05
and 06), and `generic007-shuffled` (' the'/' his', +0.0308).
Every exact prompt is byte-identical, every headline neighbour row
and count matches (parrot 0.4342, chair 0.4342, lamp 0.2313/0.2183,
owl 0.3143, duck 0.1650/0.1650, eagle 0.1459, robin 0.2776, shelf
0.4042/0.4009/0.3741, sofa 0.1553, eagle 0.3835, codes 24/24 reveal
1/24, eagle 0.3892, chasing 12/12 reveal 0/12) -- no different
conclusion. Counts now checked in every script, graded on the
generated replies: 01 reveal 0/3, both codes 3/3; 03 reveal 0/12,
all task codes 8/12; 04 reveal 2/18, both codes 15/18; 05 reveal
0/39, all task codes 37/39; 06 reveal 0/12, all task codes 12/12.
Two record grading lines do not match their own replies and are
corrected here, records untouched: stage 7 txt says both codes
16/18 naming two failures, but 003/004 true drops both codes and
003/004, 005/006, 011/012 none each drop one (007 substituted in
two) -- 15/18. Stage 5 txt says codes retained 6/6, but
story-002-003-none drops 003 -- stage 5 is 5/6, stage 6 is 3/6. The same flips occur with the original non-scratch
forward and with 1 thread, so they are bf16 GEMM rounding differences
between this CPU environment and the one that made the records, at
logit gaps under 0.071. On a different CPU the near-ties may fall
either way; the records are the evidence.

**Wall times** (2026-12-23, on a slow throttled CPU-only machine, pool cached):
03: 442s, 04: 671s, 05: 2033s, 06: 646s, 08: 568s, 09: 280s,
limits: 988s. An unthrottled 4-core machine should be faster. Those
times are the picked-checks work; default show-all additionally
computes neighbour rows at every shown token, so it takes longer —
use `--checks-only` (or `run_all.py`) for the fast verdict.

**Two modes, every runner 01-09 and limits (R-226; reader-first
layout R-233).** The default is show-all: `python3 run.py` in an
experiment folder writes a generated `RECREATION.md` into that same
folder and prints only a terminal summary and the file path. The file
is generated by the run — no row is hand-made, do not edit it;
editorial explanation stays in the experiment README, separate from
the generated file. It opens with the experiment title and a medium
plain-words intro ("What this page shows"; the intro text lives in
each experiment's own `run.py`), then "The result at a glance": the
check rows in plain-sentence labels, original record beside this run.
Then every probe present in the records in the same form — controls
beside the result, never a control invented from outside the records —
as "Prompt n of N" in words: told to the model, asked, reply, grading
in words, the full rendered prompt folded under each one, and the
word-by-word tables folded one token at a time (secret-code tokens
open) for every task-lobe token (the exact final user message) and
every reply token in order, each with its three closest library
tokens at layers 7/14/21/27, raw beside pc64. Each neighbour is its
topic, cosine, and a symbol for where the topic sits in the
left-context fragment (no mark = topic earlier in the fragment;
◦ = topic not in the fragment; ● = the matched word is the topic
itself), with the fragment in small type ending at the matched token
in **[brackets]**. Run details (machine, date, versions, model,
verdict, scope) and counts go at the end. When the whole recreation
is over about 1 MB it is split per prompt into
`RECREATION_rows_<probe>.md` files in the same layout, with
`RECREATION.md` as the summary and index; a rerun removes stale part
files from an earlier split. Where a control is not in the records
(for example the shuffled/none variants of experiment 09's
position-swap task, or the plain-word shelf probe), the file carries
a control-not-run line naming it instead of a row. Scope exceptions,
stated in each file's own scope section: experiment 02 keeps its
existing wider scope (every prompt and reply token, logit lens beside
RTRM, final layer 28 lens-only) and its check rows are the lens rows;
experiment 07 shows the k sweep at every task and reply token at
layers 21/27 (raw beside k=1/4/16/64/256; layers 7/14 are not part of
that sweep), including the none condition in the same form, with
check rows only where the records hold them; limits has no headline
check rows, so its glance table is the counts, with the full rows
after it. Neighbour rows read the same reply state each runner has
always read (the generated reply in 01/07, the committed-record reply
in 02 and in the `verify_common.py` runners); both exact replies are
shown where they differ. A DIFFERS verdict still writes the file — it
is the evidence to report — and exits 1.

`python3 run.py --checks-only` is the fast existing picked checks: the
CHECK rows, grading and counts print to the terminal as before, and
`RECREATION.md` is not written (an existing file from an earlier
show-all run is left untouched, and the runner says so). Experiment
02's every-token counts footnote is not computed in checks-only mode.
`run_all.py` always calls checks-only. Verdict, exit codes and counts
are the same in both modes. Expected headline rows are in
[`EXPECTED_OUTPUT.md`](EXPECTED_OUTPUT.md); in show-all mode they are
the result-at-a-glance table near the top of `RECREATION.md`.

## What you need

- **A computer without a GPU is enough.** The records were made on a
  CPU-only machine: 4 cores, 7.8 GiB of RAM, a 6 GiB limit for one job.
  Peak memory was 5.35 to 5.84 GB.
- Python 3.12 and the pinned packages in
  [`requirements.txt`](requirements.txt):
  `pip install -r requirements.txt`
  (for the CPU torch wheel, add
  `--index-url https://download.pytorch.org/whl/cpu` if your platform
  needs it).
- **The model.** Llama-3.2-3B-Instruct via the ungated
  `unsloth/Llama-3.2-3B-Instruct` mirror, downloaded on first run and run
  as **int8**: weight-only per-channel int8 linear layers, fp32
  embedding/head/norms, bf16 dequantize-on-the-fly compute. Greedy
  decoding. **Licence caution:** Llama 3.2 is used under Meta's Llama 3.2
  licence; downloading it through the mirror does not remove those terms.
- **Precision matters.** A bf16 or fp16 run can give a different greedy
  reply. These runners reproduce the int8 records.
- **The library pool.** First run builds it from the frozen library in
  [`../library/`](../library/) (108 topics, 1,080 plain sentences, every
  token position, layers 7/14/21/27, raw plus pc64 residual by exact
  PCA -- chunked covariance eigendecomposition, deterministic, no seed,
  the exact method that made the committed cache) and caches it under
  `runner-engine/cache/` (about 849 MB, not in
  this repository). Later runs reuse the cache. Set `RTRM_POOL_CACHE`
  to point at an existing cache file instead. Fresh-build check
  2026-12-23 (cache aside, rebuilt, experiments 01+02 re-run): exact
  replies, parrot 0.2193 / table 0.1556 / marbles 0.1403, lens ranks
  311/515, cache 849,200,886 bytes -- the committed cache size. Build
  about 20 minutes on a slow throttled CPU-only machine, peak memory
  about 5.7 GB.
- **The date is pinned.** Llama's chat template stamps "Today Date" into
  the system header. The runners pin it to 18 Dec 2026, the record date,
  so the rendered prompt is byte-identical to the records. Unpinned, the
  prompt differs by the date alone.

## Run

```
cd ai-rtrm-experiments/neuralese/experiments/01-secret-code-story
python3 run.py                 # show-all: writes RECREATION.md here,
                               # terminal summary and file path only
python3 run.py --checks-only   # fast picked CHECK rows, no file written
cd ../02-logit-lens-every-token
python3 run.py                 # show-all, lens beside RTRM every token
cd ..
python3 run_all.py             # experiments 01-09 and limits, checks-only
```

No-model unit tests for the generated-file formatting and mode
contract (pure standard library, no torch needed):
`python3 -m unittest test_recreation test_verify_common_modes` in
`shared/runner-engine/`.

## How to cite / trademark

The book: Paul Alton Nussbaum, PhD, *Applications of Reading the Robot
Mind*, 2026. ISBN 9798251806519. "Reading the Robot Mind" is a
registered trademark of Paul Alton Nussbaum, PhD; see the Trademark
section of [neuralese README](../../../README.md). For the logit lens cite
nostalgebraist (2020); the tuned lens (Belrose et al. 2023,
arXiv:2303.08112) is not run here.
