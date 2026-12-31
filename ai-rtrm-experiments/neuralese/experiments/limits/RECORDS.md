# Records map: limits

Exact evidence for [`README.md`](README.md) in this folder. Clean re-runner: [`run.py`](run.py) in this folder.
Shared single copies: [library](../shared/library/), [runner engine](../shared/runner-engine/), [original Llama records](../../archive/records-llama-int8/), [docs](../shared/docs/). Old-to-new path map: [`../shared/README.md`](../shared/README.md).

Original files below are unedited. For summary files, a generated readable companion (same words, whitespace and headings only) is listed first and the unedited original second. Unless a file name says otherwise, Llama records are int8 Llama-3.2-3B-Instruct, greedy decoding, one reply per condition. Each link below carries one scope line: what the file covers, and which part of it belongs to this folder.

## This experiment

- `PHASE_LLAMA_INT8_STAGE13_R165_2026-12-19.txt` [readable](../../archive/records-llama-int8/readable/PHASE_LLAMA_INT8_STAGE13_R165_2026-12-19.md) · [original](../../archive/records-llama-int8/PHASE_LLAMA_INT8_STAGE13_R165_2026-12-19.txt) — The bench, cat, and generic-code limit probes of this folder, exactly.
- [`PHASE_LLAMA_INT8_STAGE13_R165_TABLES.txt`](../../archive/records-llama-int8/PHASE_LLAMA_INT8_STAGE13_R165_TABLES.txt) — Tables for those limit probes.
- [`phase_llama_int8_stage13_r165_records.jsonl`](../../archive/records-llama-int8/phase_llama_int8_stage13_r165_records.jsonl) — Generation records for those limit probes.
- [`phase_llama_int8_stage13_r165.py`](../../archive/records-llama-int8/phase_llama_int8_stage13_r165.py) — Script that ran those limit probes.
- `PHASE_LLAMA_INT8_STAGE15_CHASING_R172_2026-12-20.txt` [readable](../../archive/records-llama-int8/readable/PHASE_LLAMA_INT8_STAGE15_CHASING_R172_2026-12-20.md) · [original](../../archive/records-llama-int8/PHASE_LLAMA_INT8_STAGE15_CHASING_R172_2026-12-20.txt) — The chasing limit probes of this folder, plus verify-main controls rerunning experiment 01's main task.
- [`PHASE_LLAMA_INT8_STAGE15_CHASING_R172_TABLES.txt`](../../archive/records-llama-int8/PHASE_LLAMA_INT8_STAGE15_CHASING_R172_TABLES.txt) — Tables for those chasing limit probes, verify-main controls included.
- [`phase_llama_int8_stage15_chasing_r172_records.jsonl`](../../archive/records-llama-int8/phase_llama_int8_stage15_chasing_r172_records.jsonl) — Generation records for those chasing limit probes and the verify-main controls.
- [`phase_llama_int8_stage15_chasing_r172.py`](../../archive/records-llama-int8/phase_llama_int8_stage15_chasing_r172.py) — Script that ran the verify-main controls and the chasing limit probes.

## Shared with experiment 05

- `PHASE_LLAMA_INT8_STAGE10_R150_2026-12-18.txt` [readable](../../archive/records-llama-int8/readable/PHASE_LLAMA_INT8_STAGE10_R150_2026-12-18.md) · [original](../../archive/records-llama-int8/PHASE_LLAMA_INT8_STAGE10_R150_2026-12-18.txt) — Mostly experiment 05's neutral-verb, story, and night probes; the lighting probe is the limits part.
- [`PHASE_LLAMA_INT8_STAGE10_R150_TABLES.txt`](../../archive/records-llama-int8/PHASE_LLAMA_INT8_STAGE10_R150_TABLES.txt) — Tables for that shared run; only the lighting part belongs to limits.
- [`phase_llama_int8_stage10_r150_records.jsonl`](../../archive/records-llama-int8/phase_llama_int8_stage10_r150_records.jsonl) — Generation records for that shared run; only the lighting record belongs to limits.
- [`phase_llama_int8_stage10_r150.py`](../../archive/records-llama-int8/phase_llama_int8_stage10_r150.py) — Script that ran that shared run, neutral verbs, story, night, and lighting probes together.
- `PHASE_LLAMA_INT8_STAGE8_R149_2026-12-18.txt` [readable](../../archive/records-llama-int8/readable/PHASE_LLAMA_INT8_STAGE8_R149_2026-12-18.md) · [original](../../archive/records-llama-int8/PHASE_LLAMA_INT8_STAGE8_R149_2026-12-18.txt) — Cross-pointer: mostly experiment 05's neutral-verb and story probes; the chasing probe in this run is also limits evidence.
- [`PHASE_LLAMA_INT8_STAGE8_R149_TABLES.txt`](../../archive/records-llama-int8/PHASE_LLAMA_INT8_STAGE8_R149_TABLES.txt) — Cross-pointer: tables for that shared run; only the chasing part belongs to limits.
- [`phase_llama_int8_stage8_r149_records.jsonl`](../../archive/records-llama-int8/phase_llama_int8_stage8_r149_records.jsonl) — Cross-pointer: generation records for that shared run; only the chasing record belongs to limits.
- [`phase_llama_int8_stage8_r149.py`](../../archive/records-llama-int8/phase_llama_int8_stage8_r149.py) — Cross-pointer: script that ran that shared run, neutral verbs, story, chasing, and look-like probes together.

## Notes and corrections

Failures are the point; no headline row checks in runner. The stage-ten lighting map is completed here, and the stage-eight chasing probe above is cross-pointed here because it is limits evidence as well as part of experiment 05's run.
