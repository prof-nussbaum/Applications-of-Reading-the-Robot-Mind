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

Full detail: [below](#full-detail).
## Full detail

### 7. How many shared directions to remove (the k sweep)

**Question.** Did one tuned setting create the parrot row?

**What would have broken the claim.** Parrot appearing at one setting only.

**What happened.** On the main reply's `001`:

| Layer | Raw | 1 to 64 removed | 256 removed |
|---|---|---|---|
| 21 | parrot · 0.4026 | parrot | "From far up in the sky, an eagle can spot a tiny[ rabbit]" · 0.1916 |
| 27 | parrot · 0.4218 | parrot | "From far up in the sky, an eagle can spot a tiny[ rabbit]" · 0.1795; parrot second · 0.1653 |

- **Scrambled list:** table is the closest match at every setting, from raw to 256 removed.
- **Early layers:** layers 7 and 14 do not read the hidden word in the main example.

A few shared directions are enough; the exact number is not the point.

Records: [`PHASE_LLAMA_INT8_K_SWEEP_TABLES_2026-12-19.txt`](../../records/llama-int8/PHASE_LLAMA_INT8_K_SWEEP_TABLES_2026-12-19.txt), [`PHASE_LLAMA_INT8_PCA_VARIANCE_BY_K_2026-12-18.txt`](../../records/llama-int8/PHASE_LLAMA_INT8_PCA_VARIANCE_BY_K_2026-12-18.txt).

## Records

All files are the original, unedited records from int8 Llama-3.2-3B-Instruct, greedy decoding, one reply per condition, unless the file name says otherwise.

- [`PHASE_LLAMA_INT8_K_SWEEP_2026-12-19.txt`](../../records/llama-int8/PHASE_LLAMA_INT8_K_SWEEP_2026-12-19.txt)
- [`PHASE_LLAMA_INT8_K_SWEEP_TABLES_2026-12-19.txt`](../../records/llama-int8/PHASE_LLAMA_INT8_K_SWEEP_TABLES_2026-12-19.txt)
- [`phase_llama_int8_k_sweep_2026_12_19.py`](../../records/llama-int8/phase_llama_int8_k_sweep_2026_12_19.py)
- [`PHASE_LLAMA_INT8_PCA_VARIANCE_BY_K_2026-12-18.txt`](../../records/llama-int8/PHASE_LLAMA_INT8_PCA_VARIANCE_BY_K_2026-12-18.txt)
- [`phase_llama_int8_pca_variance_by_k.py`](../../records/llama-int8/phase_llama_int8_pca_variance_by_k.py)

## Run it yourself

Clean runner: [`../../runner/run_07_k_sweep.py`](../../runner/run_07_k_sweep.py) — regenerates the exact prompt and verifies every reply token is the greedy argmax, checks exact prompts/replies and the headline rows against these records, exits non-zero on any difference. See [what you need](../../README.md#what-you-need-to-run-it) and [`../../runner/README.md`](../../runner/README.md).
