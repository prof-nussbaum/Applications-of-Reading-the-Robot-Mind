# Neutral verbs

A verb in the prompt could give the meaning away. These stories use prompts without a giveaway verb, so the reply supplies the verb.

**Question.** Does a verb in the prompt give the meaning away?

**What would have broken the claim.** The reading following the prompt's verb rather than the secret list.

## Exact task

> Story tasks without a giveaway verb, real and scrambled lists (stages 8, 10, 11 and 12).

## Result

| Meaning and secret code | Closest at the secret code |
|---|---|
| Duck as 009 (scrambled) | Tipping upside down, a[ duck] · 0.1871 |
| Duck as 003 (real) | Visitors to the park watch a[ duck] · 0.1792 |
| Eagle as 010 (scrambled) | From far up in the sky, an[ eagle] · 0.1596 |
| Robin as 008 (real) | On a low branch of the hedge, a[ robin] · 0.2715 (layer 27) |

Exact words, the repeated-code leg and the "lighting up" failure: [strengthening check 5](../../strengthening-experiments/README.md#5-neutral-verbs-stages-8-1012).

## Records

All files are the original, unedited records from int8 Llama-3.2-3B-Instruct, greedy decoding, one reply per condition, unless the file name says otherwise.

- [`PHASE_LLAMA_INT8_STAGE8_R149_2026-12-18.txt`](../../records/llama-int8/PHASE_LLAMA_INT8_STAGE8_R149_2026-12-18.txt)
- [`PHASE_LLAMA_INT8_STAGE8_R149_TABLES.txt`](../../records/llama-int8/PHASE_LLAMA_INT8_STAGE8_R149_TABLES.txt)
- [`phase_llama_int8_stage8_r149_records.jsonl`](../../records/llama-int8/phase_llama_int8_stage8_r149_records.jsonl)
- [`PHASE_LLAMA_INT8_STAGE10_R150_2026-12-18.txt`](../../records/llama-int8/PHASE_LLAMA_INT8_STAGE10_R150_2026-12-18.txt)
- [`PHASE_LLAMA_INT8_STAGE10_R150_TABLES.txt`](../../records/llama-int8/PHASE_LLAMA_INT8_STAGE10_R150_TABLES.txt)
- [`phase_llama_int8_stage10_r150_records.jsonl`](../../records/llama-int8/phase_llama_int8_stage10_r150_records.jsonl)
- [`PHASE_LLAMA_INT8_STAGE11_NEUTRAL_2026-12-18.txt`](../../records/llama-int8/PHASE_LLAMA_INT8_STAGE11_NEUTRAL_2026-12-18.txt)
- [`PHASE_LLAMA_INT8_STAGE11_NEUTRAL_TABLES.txt`](../../records/llama-int8/PHASE_LLAMA_INT8_STAGE11_NEUTRAL_TABLES.txt)
- [`phase_llama_int8_stage11_neutral_records.jsonl`](../../records/llama-int8/phase_llama_int8_stage11_neutral_records.jsonl)
- [`PHASE_LLAMA_INT8_STAGE12_2026-12-18.txt`](../../records/llama-int8/PHASE_LLAMA_INT8_STAGE12_2026-12-18.txt)
- [`PHASE_LLAMA_INT8_STAGE12_R151_TABLES.txt`](../../records/llama-int8/PHASE_LLAMA_INT8_STAGE12_R151_TABLES.txt)
- [`phase_llama_int8_stage12_r151_records.jsonl`](../../records/llama-int8/phase_llama_int8_stage12_r151_records.jsonl)

## Run it yourself

Clean runner: [`../../runner/run_05_neutral_verbs.py`](../../runner/run_05_neutral_verbs.py) — regenerates the exact prompt and verifies every reply token is the greedy argmax, checks exact prompts/replies and the headline rows against these records, exits non-zero on any difference. See [what you need](../../README.md#what-you-need-to-run-it) and [`../../runner/README.md`](../../runner/README.md).
