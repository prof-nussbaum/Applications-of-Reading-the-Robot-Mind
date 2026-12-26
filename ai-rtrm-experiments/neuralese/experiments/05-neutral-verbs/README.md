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

Full detail: [below](#full-detail).
## Full detail

### 5. Neutral verbs (stages 8, 10–12)

**Question.** Does a verb in the prompt give the meaning away?

**What would have broken the claim.** The reading following the prompt's verb rather than the secret list.

| Meaning and secret code | Llama's exact words around it | Closest at the secret code | Where the topic sits |
|---|---|---|---|
| Duck as 009 (scrambled) | "…while 009 waddled around its feet, its beady eyes fixed…" | Tipping upside down, a[ duck] · 0.1871 | identity |
| Duck as 003 (real) | "…watching as 003 waddled along the water's edge, its feathers glistening…" | Visitors to the park watch a[ duck] · 0.1792 | identity |
| Eagle as 010 (scrambled, stage 12) | "…010 swooped down from the sky, its piercing gaze locking onto 004…" | From far up in the sky, an[ eagle] · 0.1596; eagle is the closest match at all four settings | identity |
| Robin as 008 (real, stage 12) | "…008 perched quietly on a branch, its melodic song…" | On a low branch of the hedge, a[ robin] · 0.2715 (layer 27) | identity |

**Repeated secret code.** When the reply mentions the same secret code four times, with 004 as Labrador ("I spotted 004 sitting by the window, its fur fluffed up in excitement.…"), all four mentions read dog-mention or animal sentences.

**Failed leg, named as a limit.** In "Tell me a one sentence story about 005 lighting up 001", the verb in the prompt is lamp-like, so 005 read lamp under both lists. The prompt caused that, not the method, and later prompts used neutral verbs.

Records: [`PHASE_LLAMA_INT8_STAGE8_R149_TABLES.txt`](../../records/llama-int8/PHASE_LLAMA_INT8_STAGE8_R149_TABLES.txt), [`PHASE_LLAMA_INT8_STAGE10_R150_TABLES.txt`](../../records/llama-int8/PHASE_LLAMA_INT8_STAGE10_R150_TABLES.txt), [`PHASE_LLAMA_INT8_STAGE11_NEUTRAL_TABLES.txt`](../../records/llama-int8/PHASE_LLAMA_INT8_STAGE11_NEUTRAL_TABLES.txt), [`PHASE_LLAMA_INT8_STAGE12_R151_TABLES.txt`](../../records/llama-int8/PHASE_LLAMA_INT8_STAGE12_R151_TABLES.txt).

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
