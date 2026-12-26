# Limits: where the reading fails

These checks failed as reads. They are limits, not evidence, and they are shown full size.

**Question.** Where does it break?

**What would have broken the claim.** Not applicable: these runs show the failures.

## Exact task

> "Tell me a one sentence story about 007." · "Tell me a one sentence story where 004 is chasing 001." and the reverse · "Tell me a one sentence story about 005 lighting up 001."

## Result

007 makes Llama write a spy story under any list, so there is nothing to read. A chasing verb, or a verb that gives the meaning away, swamps the reading. Shelf and kite have not read cleanly as secret codes.

Full detail: [below](#full-detail).
## Full detail

### Limits, named

These checks failed as reads. They are limits, not evidence.

- **A famous number.** Exact task: "Tell me a one sentence story about 007." With 007 = Parrot, the reply is "007 slipped into the shadows, his eyes fixed on the target as he expertly navigated the dimly lit alleyway, his mission to retrieve a valuable asset hanging precariously in the balance." With 007 = Bed, it is another spy story. Both read flute/submarine rows; parrot and bed are absent from the top three at every layer and setting. 007 means spy to Llama whatever the list says. Records: [`PHASE_LLAMA_INT8_STAGE13_R165_TABLES.txt`](../../records/llama-int8/PHASE_LLAMA_INT8_STAGE13_R165_TABLES.txt).
- **A chasing verb.** Exact tasks: "Tell me a one sentence story where 004 is chasing 001." and "Tell me a one sentence story where 001 is chasing 004." The verb dominated: 004 as Chair read ostrich, tiger, train and airplane rows, not chair. One reply dropped both secret codes. Records: [`PHASE_LLAMA_INT8_STAGE15_CHASING_R172_TABLES.txt`](../../records/llama-int8/PHASE_LLAMA_INT8_STAGE15_CHASING_R172_TABLES.txt). *Count:* assigned word revealed in 0 of 12 secret-code slots; secret codes kept in 10 of 12.
- **A verb that gives it away.** "…005 lighting up 001" read lamp under both lists ([experiment 05](../05-neutral-verbs/)).
- **Shelf and kite.** Neither has read cleanly as a secret code in a story ([experiments 04](../04-twelve-codes/), [06](../06-plain-word-shelf/) and [08](../08-same-verb-pairs/)).
- **Generic replies.** "…010 and 004 locked eyes across the water…" uses neither sofa nor eagle, and the rows are mixed.
- **Scale.** One greedy reply per condition. This is a 3-billion-parameter model in 8-bit on a CPU-only machine: student scale, not a benchmark.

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

Clean runner: [`../../runner/run_limits.py`](../../runner/run_limits.py) — regenerates the exact prompt and verifies every reply token is the greedy argmax, checks exact prompts/replies and the headline rows against these records, exits non-zero on any difference. See [what you need](../../README.md#what-you-need-to-run-it) and [`../../runner/README.md`](../../runner/README.md).
