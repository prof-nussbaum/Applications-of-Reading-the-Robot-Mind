# Other code pairs

The main result could be one lucky pair. So other codes and meanings were tried with the same kind of task.

**Question.** Is 001-as-parrot one lucky pair?

**What would have broken the claim.** Other codes and meanings reading nothing that fits.

## Exact task

> Same secret-agent message and story task, with other code pairs (stages 5 and 6).

## Result

| Secret code and meaning | Closest at the secret code |
|---|---|
| 003 as Parrot (scrambled) | At the pet shop, a talking par[rot] · 0.3338 |
| 004 as Chair (real) | On the porch, an old rocking[ chair] · 0.2910 (layer 27) |

Exact words and the Labrador leg: [strengthening check 3](../../strengthening-experiments/README.md#3-other-code-pairs-stages-56).

## Records

All files are the original, unedited records from int8 Llama-3.2-3B-Instruct, greedy decoding, one reply per condition, unless the file name says otherwise.

- [`PHASE_LLAMA_INT8_STAGE5_2026-12-18.txt`](../../records/llama-int8/PHASE_LLAMA_INT8_STAGE5_2026-12-18.txt)
- [`PHASE_LLAMA_INT8_STAGE5_TABLES.txt`](../../records/llama-int8/PHASE_LLAMA_INT8_STAGE5_TABLES.txt)
- [`phase_llama_int8_stage5_records.jsonl`](../../records/llama-int8/phase_llama_int8_stage5_records.jsonl)
- [`phase_llama_int8_stage5.py`](../../records/llama-int8/phase_llama_int8_stage5.py)
- [`PHASE_LLAMA_INT8_STAGE6_2026-12-18.txt`](../../records/llama-int8/PHASE_LLAMA_INT8_STAGE6_2026-12-18.txt)
- [`PHASE_LLAMA_INT8_STAGE6_TABLES.txt`](../../records/llama-int8/PHASE_LLAMA_INT8_STAGE6_TABLES.txt)
- [`phase_llama_int8_stage6_records.jsonl`](../../records/llama-int8/phase_llama_int8_stage6_records.jsonl)
- [`phase_llama_int8_stage6.py`](../../records/llama-int8/phase_llama_int8_stage6.py)

## Run it yourself

Clean runner: [`../../runner/run_03_other_code_pairs.py`](../../runner/run_03_other_code_pairs.py) — regenerates the exact prompt and verifies every reply token is the greedy argmax, checks exact prompts/replies and the headline rows against these records, exits non-zero on any difference. See [what you need](../../README.md#what-you-need-to-run-it) and [`../../runner/README.md`](../../runner/README.md).
