# How many shared directions to remove (the k sweep)

RTRM removes a few directions that almost every state shares before matching. This check asks whether one tuned setting created the parrot row.

**Question.** Does one tuned setting create it?

**What would have broken the claim.** Parrot appearing at one setting only.

## Exact task

> The main reply's `001`, with 0, 1, 4, 16, 64 and 256 shared directions removed, at layers 7, 14, 21 and 27.

## Result

| Layer | Raw | 1 to 64 removed | 256 removed |
|---|---|---|---|
| 21 | parrot · 0.4026 | parrot | eagle · 0.1916 |
| 27 | parrot · 0.4218 | parrot | eagle · 0.1795 (parrot second · 0.1653) |

The scrambled list and early layers: [strengthening check 7](../../strengthening-experiments/README.md#7-how-many-shared-directions-to-remove-the-k-sweep).

## Records

All files are the original, unedited records from int8 Llama-3.2-3B-Instruct, greedy decoding, one reply per condition, unless the file name says otherwise.

- [`PHASE_LLAMA_INT8_K_SWEEP_2026-12-19.txt`](../../records/llama-int8/PHASE_LLAMA_INT8_K_SWEEP_2026-12-19.txt)
- [`PHASE_LLAMA_INT8_K_SWEEP_TABLES_2026-12-19.txt`](../../records/llama-int8/PHASE_LLAMA_INT8_K_SWEEP_TABLES_2026-12-19.txt)
- [`phase_llama_int8_k_sweep_2026_12_19.py`](../../records/llama-int8/phase_llama_int8_k_sweep_2026_12_19.py)
- [`PHASE_LLAMA_INT8_PCA_VARIANCE_BY_K_2026-12-18.txt`](../../records/llama-int8/PHASE_LLAMA_INT8_PCA_VARIANCE_BY_K_2026-12-18.txt)
- [`phase_llama_int8_pca_variance_by_k.py`](../../records/llama-int8/phase_llama_int8_pca_variance_by_k.py)

## Run it yourself

A clean runner, with pinned requirements and the expected output to compare against, is being packaged and checked against these records. Until then, the original scripts are in [`../../records/llama-int8/`](../../records/llama-int8/). They show exactly what was run, but they load files from paths on the machine that made them. See [what you need](../../README.md#what-you-need-to-run-it).
