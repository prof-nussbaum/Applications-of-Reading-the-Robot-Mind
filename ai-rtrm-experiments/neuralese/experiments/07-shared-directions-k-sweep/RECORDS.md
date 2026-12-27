# Records map: 07-shared-directions-k-sweep

Exact evidence for [`README.md`](README.md) in this folder. Clean re-runner: [`run.py`](run.py) in this folder.
Shared single copies: [library](../shared/library/), [runner engine](../shared/runner-engine/), [original Llama records](../shared/records-llama-int8/), [docs](../shared/docs/). Old-to-new path map: [`../shared/README.md`](../shared/README.md).

Original files below are unedited. Unless a file name says otherwise, Llama records are int8 Llama-3.2-3B-Instruct, greedy decoding, one reply per condition.

- [`PHASE_LLAMA_INT8_K_SWEEP_2026-12-19.txt`](../shared/records-llama-int8/PHASE_LLAMA_INT8_K_SWEEP_2026-12-19.txt)
- [`PHASE_LLAMA_INT8_K_SWEEP_TABLES_2026-12-19.txt`](../shared/records-llama-int8/PHASE_LLAMA_INT8_K_SWEEP_TABLES_2026-12-19.txt)
- [`phase_llama_int8_k_sweep_2026_12_19.py`](../shared/records-llama-int8/phase_llama_int8_k_sweep_2026_12_19.py)
- [`PHASE_LLAMA_INT8_PCA_VARIANCE_BY_K_2026-12-18.txt`](../shared/records-llama-int8/PHASE_LLAMA_INT8_PCA_VARIANCE_BY_K_2026-12-18.txt)
- [`phase_llama_int8_pca_variance_by_k.py`](../shared/records-llama-int8/phase_llama_int8_pca_variance_by_k.py)

## Notes and corrections

No-list reply in runner conditions is truncated; later verify-main record is longer. State which record the sweep used; do not merge silently.
