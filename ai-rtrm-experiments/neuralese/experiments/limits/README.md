# Limits: where the reading fails

These checks failed as reads. They are limits, not evidence, and they are shown full size.

**Question.** Where does it break?

**What would have broken the claim.** Not applicable: these runs show the failures.

## Exact task

> "Tell me a one sentence story about 007." · "Tell me a one sentence story where 004 is chasing 001." and the reverse · "Tell me a one sentence story about 005 lighting up 001."

## Result

007 makes Llama write a spy story under any list, so there is nothing to read. A chasing verb, or a verb that gives the meaning away, swamps the reading. Shelf and kite have not read cleanly as secret codes.

[Limits, named](../../strengthening-experiments/README.md#limits-named).

## Records

All files are the original, unedited records from int8 Llama-3.2-3B-Instruct, greedy decoding, one reply per condition, unless the file name says otherwise.

- [`PHASE_LLAMA_INT8_STAGE13_R165_2026-12-19.txt`](../../records/llama-int8/PHASE_LLAMA_INT8_STAGE13_R165_2026-12-19.txt)
- [`PHASE_LLAMA_INT8_STAGE13_R165_TABLES.txt`](../../records/llama-int8/PHASE_LLAMA_INT8_STAGE13_R165_TABLES.txt)
- [`phase_llama_int8_stage13_r165_records.jsonl`](../../records/llama-int8/phase_llama_int8_stage13_r165_records.jsonl)
- [`PHASE_LLAMA_INT8_STAGE15_CHASING_R172_2026-12-20.txt`](../../records/llama-int8/PHASE_LLAMA_INT8_STAGE15_CHASING_R172_2026-12-20.txt)
- [`PHASE_LLAMA_INT8_STAGE15_CHASING_R172_TABLES.txt`](../../records/llama-int8/PHASE_LLAMA_INT8_STAGE15_CHASING_R172_TABLES.txt)
- [`phase_llama_int8_stage15_chasing_r172_records.jsonl`](../../records/llama-int8/phase_llama_int8_stage15_chasing_r172_records.jsonl)
- [`PHASE_LLAMA_INT8_STAGE10_R150_TABLES.txt`](../../records/llama-int8/PHASE_LLAMA_INT8_STAGE10_R150_TABLES.txt)

## Run it yourself

A clean runner, with pinned requirements and the expected output to compare against, is being packaged and checked against these records. Until then, the original scripts are in [`../../records/llama-int8/`](../../records/llama-int8/). They show exactly what was run, but they load files from paths on the machine that made them. See [what you need](../../README.md#what-you-need-to-run-it).
