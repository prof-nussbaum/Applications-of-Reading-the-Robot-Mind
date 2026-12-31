# Records map: 01-secret-code-story

Exact evidence for [`README.md`](README.md) in this folder. Clean re-runner: [`run.py`](run.py) in this folder.
Shared single copies: [library](../shared/library/), [runner engine](../shared/runner-engine/), [original Llama records](../../archive/records-llama-int8/), [docs](../shared/docs/). Old-to-new path map: [`../shared/README.md`](../shared/README.md).

Original files below are unedited. For summary files, a generated readable companion (same words, whitespace and headings only) is listed first and the unedited original second. Unless a file name says otherwise, Llama records are int8 Llama-3.2-3B-Instruct, greedy decoding, one reply per condition. Each link below carries one scope line: what the file covers, and which part of it belongs to this experiment.

## Shared machinery, pool, and calibration

- `PHASE_LLAMA_INT8_STAGE4_2026-12-18.txt` [readable](../../archive/records-llama-int8/readable/PHASE_LLAMA_INT8_STAGE4_2026-12-18.md) · [original](../../archive/records-llama-int8/PHASE_LLAMA_INT8_STAGE4_2026-12-18.txt) — Shared pool build and named-word calibration, plus the experiment 01 recreation; the calibration part is an instrument check, not secret-code evidence.
- [`PHASE_LLAMA_INT8_STAGE4_TABLES.txt`](../../archive/records-llama-int8/PHASE_LLAMA_INT8_STAGE4_TABLES.txt) — Tables for the same shared pool build, named-word calibration, and experiment 01 recreation.
- [`phase_llama_int8_stage4_records.jsonl`](../../archive/records-llama-int8/phase_llama_int8_stage4_records.jsonl) — No-list reply and named-word calibration probes only; the true-list and shuffled-list generation records are in the stage-one records under "This experiment" below.
- [`phase_llama_int8_stage4.py`](../../archive/records-llama-int8/phase_llama_int8_stage4.py) — Script for the shared pool build, named-word calibration, and experiment 01 recreation.
- [`phase_llama_int8_stage4b.py`](../../archive/records-llama-int8/phase_llama_int8_stage4b.py) — Memory-lean rerun of the same shared pool, calibration, and recreation work, reusing the earlier generation records.
- [`phase_llama_int8_loader.py`](../../archive/records-llama-int8/phase_llama_int8_loader.py) — Shared int8 Llama loader used by all the Llama experiments, not experiment 01 alone.

## This experiment

- `PHASE_LLAMA_INT8_STAGE1_2026-12-18.txt` [readable](../../archive/records-llama-int8/readable/PHASE_LLAMA_INT8_STAGE1_2026-12-18.md) · [original](../../archive/records-llama-int8/PHASE_LLAMA_INT8_STAGE1_2026-12-18.txt) — Earlier probes plus the main true-list and shuffled-list generation behind this experiment; broader than experiment 01 alone.
- [`phase_llama_int8_stage1_records.jsonl`](../../archive/records-llama-int8/phase_llama_int8_stage1_records.jsonl) — Generation records for those earlier probes and the main true-list and shuffled-list replies; this is where the true and shuffled replies themselves are recorded.

## Presentation and derived

- [`SME_PAGE_INT8_LLAMA_LEFT_FRAGMENT_2026-12-19_v3.png`](../../archive/records-llama-int8/SME_PAGE_INT8_LLAMA_LEFT_FRAGMENT_2026-12-19_v3.png) — Presentation page picturing this experiment for a lay reader; presentation of the evidence, not original evidence.
- [`SME_PAGE_INT8_LLAMA_LEFT_FRAGMENT_2026-12-19_v3.txt`](../../archive/records-llama-int8/SME_PAGE_INT8_LLAMA_LEFT_FRAGMENT_2026-12-19_v3.txt) — Text companion to that presentation page; presentation of the evidence, not original evidence.

## Notes and corrections

The main-story values are stated in this folder's [`README.md`](README.md) and in the stage records above; read the numbers there, not from this map.
