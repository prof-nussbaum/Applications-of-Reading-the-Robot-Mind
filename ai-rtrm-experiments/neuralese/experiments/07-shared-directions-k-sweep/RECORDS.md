# Records map: 07-shared-directions-k-sweep

Exact evidence for [`README.md`](README.md) in this folder. Clean re-runner: [`run.py`](run.py) in this folder.
Shared single copies: [library](../shared/library/), [runner engine](../shared/runner-engine/), [original Llama records](../../archive/records-llama-int8/), [docs](../shared/docs/). Old-to-new path map: [`../shared/README.md`](../shared/README.md).

Original files below are unedited. For summary files, a generated readable companion (same words, whitespace and headings only) is listed first and the unedited original second. Unless a file name says otherwise, Llama records are int8 Llama-3.2-3B-Instruct, greedy decoding, one reply per condition. Each link below carries one scope line: what the file covers, and which part of it belongs to this experiment.

## This experiment

- `PHASE_LLAMA_INT8_K_SWEEP_2026-12-19.txt` [readable](../../archive/records-llama-int8/readable/PHASE_LLAMA_INT8_K_SWEEP_2026-12-19.md) · [original](../../archive/records-llama-int8/PHASE_LLAMA_INT8_K_SWEEP_2026-12-19.txt) — The shared-directions sweep of this experiment, run cache-only over experiment 01's replies; it reuses those replies and makes no new generation.
- [`PHASE_LLAMA_INT8_K_SWEEP_TABLES_2026-12-19.txt`](../../archive/records-llama-int8/PHASE_LLAMA_INT8_K_SWEEP_TABLES_2026-12-19.txt) — Tables for that sweep over the reused experiment 01 replies.
- [`phase_llama_int8_k_sweep_2026_12_19.py`](../../archive/records-llama-int8/phase_llama_int8_k_sweep_2026_12_19.py) — Script for that cache-only sweep; readout only, no new generation.

## Shared machinery, pool, and calibration

- `PHASE_LLAMA_INT8_PCA_VARIANCE_BY_K_2026-12-18.txt` [readable](../../archive/records-llama-int8/readable/PHASE_LLAMA_INT8_PCA_VARIANCE_BY_K_2026-12-18.md) · [original](../../archive/records-llama-int8/PHASE_LLAMA_INT8_PCA_VARIANCE_BY_K_2026-12-18.txt) — A property of the shared pool itself, measured as a pool diagnostic; not a secret-code reading.
- [`phase_llama_int8_pca_variance_by_k.py`](../../archive/records-llama-int8/phase_llama_int8_pca_variance_by_k.py) — Script for that shared-pool diagnostic.

## Notes and corrections

No-list reply in runner conditions is truncated; later verify-main record is longer. State which record the sweep used; do not merge silently.
