# Twelve codes

Twelve secret codes, with a real list and then a list scrambled by rotation, test whether the reading follows the meaning or the number.

**Question.** Does the reading follow the meaning or the number?

**What would have broken the claim.** A meaning that reads under one number but not another.

## Exact task

> Twelve secret codes in the system list; one-sentence stories; real list and a rotated list (stage 7).

## Result

| Meaning and secret code | Closest at the secret code |
|---|---|
| Lamp as 005 (real) | On the desk, a small[ lamp] · 0.2591 |
| Lamp as 011 (scrambled) | Next to the window, a tall floor[ lamp] · 0.2446 |
| Owl as 012 (scrambled) | An owl has big round eyes, soft feathers[,] · 0.3216 |

Mixed legs (shelf, robin, duck, dropped codes) and counts: [strengthening check 4](../../strengthening-experiments/README.md#4-twelve-codes-stage-7).

## Records

All files are the original, unedited records from int8 Llama-3.2-3B-Instruct, greedy decoding, one reply per condition, unless the file name says otherwise.

- [`PHASE_LLAMA_INT8_STAGE7_2026-12-18.txt`](../../records/llama-int8/PHASE_LLAMA_INT8_STAGE7_2026-12-18.txt)
- [`PHASE_LLAMA_INT8_STAGE7_TABLES.txt`](../../records/llama-int8/PHASE_LLAMA_INT8_STAGE7_TABLES.txt)
- [`PHASE_LLAMA_INT8_STAGE7_PLAIN_12_2026-12-18_v2.txt`](../../records/llama-int8/PHASE_LLAMA_INT8_STAGE7_PLAIN_12_2026-12-18_v2.txt)
- [`phase_llama_int8_stage7_records.jsonl`](../../records/llama-int8/phase_llama_int8_stage7_records.jsonl)
- [`phase_llama_int8_stage7.py`](../../records/llama-int8/phase_llama_int8_stage7.py)
- [`DROPPED_REPEATED_CODE_COUNTS_2026-12-19.md`](../../records/llama-int8/DROPPED_REPEATED_CODE_COUNTS_2026-12-19.md)

## Run it yourself

Clean runner: [`../../runner/run_04_twelve_codes.py`](../../runner/run_04_twelve_codes.py) — regenerates the exact prompt and verifies every reply token is the greedy argmax, checks exact prompts/replies and the headline rows against these records, exits non-zero on any difference. See [what you need](../../README.md#what-you-need-to-run-it) and [`../../runner/README.md`](../../runner/README.md).
