# Position swap

This check reverses the order of the two codes in the task to see whether being mentioned first or second decides the reading.

**Question.** Does first or second mention decide it?

**What would have broken the claim.** A clean first-code or second-code rule.

## Exact task

> Real list 001 = Eagle, 002 = Kangaroo: "Tell me a one sentence story about 002 and 001."

## Result

No rule found. Llama's reply gave both codes generic agent roles ("expertly navigated", "stood watch"), and the role and verb in the reply dominated. Eagle as 001 reads eagle only at layer 27 raw ("High on a rocky cliff, an[ eagle]" · 0.3348).

[Strengthening check 9](../../strengthening-experiments/README.md#9-position-swap-closing-stage-14).

## Records

All files are the original, unedited records from int8 Llama-3.2-3B-Instruct, greedy decoding, one reply per condition, unless the file name says otherwise.

- [`PHASE_LLAMA_INT8_STAGE14_POSITION_SWAP_R171_2026-12-19.txt`](../../records/llama-int8/PHASE_LLAMA_INT8_STAGE14_POSITION_SWAP_R171_2026-12-19.txt)
- [`PHASE_LLAMA_INT8_STAGE14_POSITION_SWAP_R171_TABLES.txt`](../../records/llama-int8/PHASE_LLAMA_INT8_STAGE14_POSITION_SWAP_R171_TABLES.txt)
- [`phase_llama_int8_stage14_position_swap_r171_records.jsonl`](../../records/llama-int8/phase_llama_int8_stage14_position_swap_r171_records.jsonl)
- [`phase_llama_int8_stage14_position_swap_r171.py`](../../records/llama-int8/phase_llama_int8_stage14_position_swap_r171.py)

## Run it yourself

A clean runner, with pinned requirements and the expected output to compare against, is being packaged and checked against these records. Until then, the original scripts are in [`../../records/llama-int8/`](../../records/llama-int8/). They show exactly what was run, but they load files from paths on the machine that made them. See [what you need](../../README.md#what-you-need-to-run-it).
