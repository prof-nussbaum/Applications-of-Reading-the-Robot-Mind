# The plain-word shelf check

Shelf as a secret code reads table sentences in stories. This check asks whether the library is simply missing shelf.

**Question.** Is the library missing a word?

**What would have broken the claim.** The plain word "shelf" also failing to read shelf.

## Exact task

> The plain word in a sentence ("…a lone shelf stood steadfast…"), and a reply that gives the code a use ("009 is a piece of furniture where you can put lots of things on it.") (stage 12).

## Result

The plain word reads shelf three times (layer 21, 64 removed: 0.4379, 0.3983, 0.3837). The code reads shelf once the reply gives it a use (layer 27). Shelf has not read cleanly as a secret code in any story so far.

Full detail: [below](#full-detail).
## Full detail

### 6. The plain-word shelf check (stage 12)

**Question.** Shelf as a secret code reads table sentences in stories. Is the library simply missing shelf?

**What would have broken the claim.** The plain word "shelf" also failing to read shelf. That would mean the library, not the model, is the problem.

**What happened.** The library is fine:
- **The plain word:** in "…a lone shelf stood steadfast…", it reads shelf three times at layer 21 with 64 removed (0.4379, 0.3983, 0.3837).
- **Secret code with a use:** Llama holds code-shelf as furniture in general until the reply gives it a use. "009 is a piece of furniture where you can put lots of things on it." then reads shelf three times at layer 27.
- **The limit that stands:** shelf has not read cleanly as a secret code in any story so far.

Records: [`PHASE_LLAMA_INT8_STAGE12_R151_TABLES.txt`](../../records/llama-int8/PHASE_LLAMA_INT8_STAGE12_R151_TABLES.txt).

## Records

All files are the original, unedited records from int8 Llama-3.2-3B-Instruct, greedy decoding, one reply per condition, unless the file name says otherwise.

- [`PHASE_LLAMA_INT8_STAGE12_2026-12-18.txt`](../../records/llama-int8/PHASE_LLAMA_INT8_STAGE12_2026-12-18.txt)
- [`PHASE_LLAMA_INT8_STAGE12_R151_TABLES.txt`](../../records/llama-int8/PHASE_LLAMA_INT8_STAGE12_R151_TABLES.txt)
- [`phase_llama_int8_stage12_r151_records.jsonl`](../../records/llama-int8/phase_llama_int8_stage12_r151_records.jsonl)
- [`phase_llama_int8_stage12_r151.py`](../../records/llama-int8/phase_llama_int8_stage12_r151.py)

## Run it yourself

Clean runner: [`../../runner/run_06_plain_word_shelf.py`](../../runner/run_06_plain_word_shelf.py) — regenerates the exact prompt and verifies every reply token is the greedy argmax, checks exact prompts/replies and the headline rows against these records, exits non-zero on any difference. See [what you need](../../README.md#what-you-need-to-run-it) and [`../../runner/README.md`](../../runner/README.md).
