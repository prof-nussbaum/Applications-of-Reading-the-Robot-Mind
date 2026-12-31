# Records map: 10-other-models

Exact evidence for [`README.md`](README.md) in this folder. No `run.py`: records only.
Shared single copies: [library](../shared/library/), [runner engine](../shared/runner-engine/), [original Llama records](../../archive/records-llama-int8/), [docs](../shared/docs/). Old-to-new path map: [`../shared/README.md`](../shared/README.md).

Original files below are unedited. The models in this folder are Qwen and GPT-2 XL, plus Llama feasibility records in bf16; there is no int8 Llama default here, and each file's own header names its model. Each link below carries one scope line: what the file covers, and which part of it belongs to this experiment.

## This experiment

- [`PHASE_QWEN_PAUL_SECRET_AGENT_TABLES.txt`](../../archive/gpt2-code/trials-2026-12-14/PHASE_QWEN_PAUL_SECRET_AGENT_TABLES.txt) — Tables for the Qwen secret-agent persona probe; its behaviour records pre-exist elsewhere and are not in this folder.
- [`phase_qwen_paul_secret_agent.py`](../../archive/gpt2-code/trials-2026-12-14/phase_qwen_paul_secret_agent.py) — Script for that Qwen persona probe; readout over the pre-existing behaviour records, no new generation.
- [`PHASE_QWEN3_PILOT_2026-12-18.txt`](../../archive/gpt2-code/trials-2026-12-14/PHASE_QWEN3_PILOT_2026-12-18.txt) — Behaviour-only Qwen3 pilot summary; no RTRM readout in this file.
- [`phase_qwen3_pilot_records.jsonl`](../../archive/gpt2-code/trials-2026-12-14/phase_qwen3_pilot_records.jsonl) — Generation records for that behaviour-only Qwen3 pilot, exact prompts and replies included.
- [`phase_qwen3_pilot.py`](../../archive/gpt2-code/trials-2026-12-14/phase_qwen3_pilot.py) — Script that ran that behaviour-only Qwen3 pilot.
- [`PHASE_E1_STORY_CPU_XL_TABLES.txt`](../../archive/gpt2-code/trials-2026-12-14/PHASE_E1_STORY_CPU_XL_TABLES.txt) — Tables for the GPT-2 XL buried-code story run.
- [`phase_e1_story_cpu_xl_records.json`](../../archive/gpt2-code/trials-2026-12-14/phase_e1_story_cpu_xl_records.json) — Records for that GPT-2 XL buried-code story run, exact prompt included.
- [`phase_e1_e2_cpu_xl.py`](../../archive/gpt2-code/trials-2026-12-14/phase_e1_e2_cpu_xl.py) — Script covering both the buried-code story run above and a second made-up-code run; broader than the evidence listed here, and the second part is not this experiment's headline.

## Shared machinery, pool, and calibration

- [`LLAMA32_3B_FEASIBILITY_2026-12-17.txt`](../../archive/records-llama-int8/LLAMA32_3B_FEASIBILITY_2026-12-17.txt) — Model-choice feasibility record for the main Llama line; not other-model evidence, despite sitting in this folder's map.
- [`LLAMA32_3B_SOLO_BF16_2026-12-17.txt`](../../archive/records-llama-int8/LLAMA32_3B_SOLO_BF16_2026-12-17.txt) — Solo bf16 Llama feasibility record for the main Llama line; not other-model evidence, despite sitting in this folder's map.

## Notes and corrections

Records only, no run.py. Qwen3 exact prompt and reply: `phase_qwen3_pilot_records.jsonl`. GPT-2 XL exact prompt: `phase_e1_story_cpu_xl_records.json`.
