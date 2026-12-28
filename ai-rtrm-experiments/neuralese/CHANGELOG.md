# Changelog

## 2026-12-28 — Draft legislation, current versions only

`draft/` renamed to `draft_legislation/`. Only the current law draft
and current brief are kept there; the earlier brief was removed from
the tree and remains in Git history. The brief now cites selviarora
(2026), labelled informal and non-peer-reviewed.

## 2026-12-27 — Experiment-first reorganization

Top level is now START-HERE, experiments, draft, archive. Library, runner engine, original Llama records, docs, and check_links.py moved under experiments/shared/; each experiment folder holds README, run.py (except records-only 10), and RECORDS.md; earlier-models moved to archive/. Old-to-new path map: experiments/shared/README.md. Original record/library/archive contents byte-identical except README/link fixes.


Dated entries for reorganizations and corrections, newest first.

## 2026-12-26: tightened for newcomers

- README index now lists `runner/` and `draft/` and marks `earlier-models/` as a large archive newcomers can skip.
- `tools/` held one file, `check_links.py`; it now sits in this folder and `tools/` is gone.
- `records/` gained a pointer README explaining the single `llama-int8/` set.
- The experiments index now says its check order is not the folder numbering.
- `earlier-models/` states its size plainly: 449 files, about 162 MB, in the closed GPT-2/Qwen trials.

## 2026-12-26: four folders removed, nothing lost

At Paul's request, `WHY-THIS-MATTERS/`, `experiment-401/`, `secret-code/` and `strengthening-experiments/` were removed. Every check's full text now lives in its own folder in [`experiments/`](experiments/), and the at-a-glance table, how to read the rows, and what survives open [`experiments/README.md`](experiments/README.md). START-HERE keeps "Why it matters" and "What it does not show". The removed pages remain in the Git history.

## 2026-12-24: found a hole? and a share image

- **"Found a hole?"** START-HERE and the strengthening page now say how to report one: an issue with the exact prompt and reply.
- **Share image.** [`START-HERE/social-preview-1280x640.png`](START-HERE/social-preview-1280x640.png), written for a first-time visitor: the secret codes, the exact task and reply, and the true / swapped / no-list readout, sized for the repository's social preview.
## 2026-12-24: Why this matters

- **New page** `WHY-THIS-MATTERS/`: our interest disclosed first, then what we showed, an AI agent's view (Francis), how oversight should adapt, safeguards any readout requirement needs, and what we have not shown. Linked from the README and START-HERE.

## 2026-12-24: START-HERE rewritten for new readers

- **START-HERE** now opens with the finding in one minute, shows the main experiment with its picture (the top of the stage-picture v3 from [`records/llama-int8/`](experiments/shared/records-llama-int8/)), answers "isn't that just the next word?" with the logit lens in one paragraph, lists what the result does not show, and ends with a short glossary and the book. The detailed checks it used to repeat live in `strengthening-experiments/` and [`experiments/`](experiments/).
- **README** now puts why it matters and the problem before the tables, and says plainly what part of Paul's thesis was tested.

## 2026-12-24: tidy-up for new readers

- **Drafts removed.** The working drafts folder (write-up, launch copy, sample chapter, SME pages and read-throughs, plain summary, next steps) was removed from the public tree. Its reader-facing content already lives in [`START-HERE/`](START-HERE/), `strengthening-experiments/` and [`experiments/`](experiments/). Every file remains in the Git history.
- **Library page.** [`library/`](experiments/shared/library/) now has a README saying what the library is, how it was written and checked, and how it is used.
- **Protocol marked historical.** [`docs/PROTOCOL.md`](experiments/shared/docs/PROTOCOL.md) now opens with a note that it is the original design, not what ran.
- **Stale paths fixed.** START-HERE and the strengthening page no longer show `experiment-401/` paths.
- **Kaggle review moved.** The internal review of the Kaggle notebook moved from the experiment 01 folder to [`records/llama-int8/`](experiments/shared/records-llama-int8/).
## 2026-12-23: three-way runner verdict (R-197)

- **Verdict.** Every runner (01-09, limits, `run_all.py`) now reports MATCH (exact, exit 0), MATCH (near-tie: reply diverges only at a token with teacher-forced logit gap below 0.1, headline rows and counts still match, probe/token pair/gap printed, exit 0), or DIFFERS (gap 0.1 or more, row off at 4 dp, or count changed; exit 1). Near-ties seen in our re-run are named in `runner/README.md`; another CPU may show different ones.
- **Counts checked everywhere**, graded on generated replies. Two record grading lines corrected against their own replies, records untouched: stage 7 both codes kept 14/18 (txt said 16/18), stage 5 codes 5/6 (txt said 6/6).

## 2026-12-23: clean runners for experiments 03-09 and limits

- **Runner extended, exact generation.** [`runner/`](experiments/shared/runner-engine/) now also holds clean runners for experiments 03-09 and the limits, plus `run_all.py`. Each regenerates every reply incrementally in the original stage batch chunks (exact generation), checking exact prompts, bit-identical reply token ids and headline neighbour rows against the committed records, exiting non-zero on any difference. Experiment 10 (other models) stays records-only; those models are not held by the runner.
- **Memory.** The pool cache is memory-mapped and neighbour cosines are chunked, so the pool stays out of resident memory.

## 2026-12-23: clean runner for experiments 01 and 02

- **Runner.** [`runner/`](experiments/shared/runner-engine/) holds a shared int8 runner package with pinned requirements, plus clean runners for experiment 01 (secret-code story) and experiment 02 (logit lens, every token). Each checks itself against the committed records and exits non-zero on any difference.
- **Date pinned.** Llama's chat template stamps "Today Date" into the prompt; the runner pins 18 Dec 2026 so rendered prompts are byte-identical to the records.

## 2026-12-22: reorganized for readers

- **Experiment folders.** Each experiment now has its own folder in [`experiments/`](experiments/), with a plain overview, the exact task, the result, what would have broken the claim, and links to its records.
- **Moves.** Files moved with `git mv`, so their history is preserved:
  - the int8 Llama records → [`records/llama-int8/`](experiments/shared/records-llama-int8/);
  - the earlier GPT-2, GPT-2 XL and Qwen lines → [`earlier-models/`](archive/);
  - the library → [`library/`](experiments/shared/library/);
  - protocol, related work and style guide → [`docs/`](experiments/shared/docs/);
  - working drafts → `drafts/` (removed from the public tree on 2026-12-24; see below).
- **Stubs.** `experiment-401/` and `secret-code/` now hold short pages saying where everything went.
- **Edits made by the move.** No record was edited. The only change inside a moved file is the candidate-file path in the K-1 decoder, so it still finds the library.
- **New pages.** The neuralese README gained a map, results at a glance, provenance, how to cite, and licence and trademark notes.

## 2026-12-22: planned work removed

The neuralese README no longer presents the planned E2/E2b/E3 ladder as future work.

## 2026-12-21 to 2026-12-22: reader pages

[`START-HERE/`](START-HERE/) and `strengthening-experiments/` were added. Quotes and numbers were checked against the records.
