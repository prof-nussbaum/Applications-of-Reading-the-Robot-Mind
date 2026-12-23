# Changelog

Dated entries for reorganizations and corrections, newest first.

## 2026-12-23: clean runner for experiments 01 and 02

- **Runner.** [`runner/`](runner/) holds a shared int8 runner package with pinned requirements, plus clean runners for experiment 01 (secret-code story) and experiment 02 (logit lens, every token). Each checks itself against the committed records and exits non-zero on any difference.
- **Date pinned.** Llama's chat template stamps "Today Date" into the prompt; the runner pins 18 Dec 2026 so rendered prompts are byte-identical to the records.

## 2026-12-22: reorganized for readers

- **Experiment folders.** Each experiment now has its own folder in [`experiments/`](experiments/), with a plain overview, the exact task, the result, what would have broken the claim, and links to its records.
- **Moves.** Files moved with `git mv`, so their history is preserved:
  - the int8 Llama records → [`records/llama-int8/`](records/llama-int8/);
  - the earlier GPT-2, GPT-2 XL and Qwen lines → [`earlier-models/`](earlier-models/);
  - the library → [`library/`](library/);
  - protocol, related work and style guide → [`docs/`](docs/);
  - working drafts → [`drafts/`](drafts/).
- **Stubs.** `experiment-401/` and `secret-code/` now hold short pages saying where everything went.
- **Edits made by the move.** No record was edited. The only change inside a moved file is the candidate-file path in the K-1 decoder, so it still finds the library.
- **New pages.** The neuralese README gained a map, results at a glance, provenance, how to cite, and licence and trademark notes.

## 2026-12-22: planned work removed

The neuralese README no longer presents the planned E2/E2b/E3 ladder as future work.

## 2026-12-21 to 2026-12-22: reader pages

[`START-HERE/`](START-HERE/) and [`strengthening-experiments/`](strengthening-experiments/) were added. Quotes and numbers were checked against the records.
