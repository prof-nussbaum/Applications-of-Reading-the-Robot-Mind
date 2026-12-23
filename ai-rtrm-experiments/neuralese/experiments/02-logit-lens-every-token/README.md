# Logit lens beside RTRM, every token (the second most important experiment)

The logit lens is the readout most developers already know. It turns an inner layer's state into the model's likeliest next words. We read every token of the main experiment's prompt and reply with both tools. At the secret code, the lens names the next verb, while RTRM names the hidden word.

**Question.** Would the readout developers already trust show the hidden word?

**What would have broken the claim.** The lens naming parrot (real list) or table (scrambled list) at the secret code.

## Exact task

> The main experiment's exact prompts and replies, real and scrambled lists, read at every token; layers 7, 14, 21, 27 and the final state.

## Result

| List | Logit lens top five at reply `001` (layer 21) | RTRM closest at reply `001` |
|---|---|---|
| Real | " sitting", " standing", " sit", " nestled", " hovering" (first piece " par" ranks 311) | In pirate stories, a parrot often[ sits] · 0.1993 |
| Scrambled | " sitting", " standing", " sit", " recl", " lying" (" table" ranks 515) | Out in the garden, a picnic[ table] · 0.2155 |

The space before the code, the mixed chair leg and the counts: [strengthening check 1](../../strengthening-experiments/README.md#1-the-most-important-check-every-token-rtrm-beside-the-logit-lens).

Sources for the lens: nostalgebraist (2020) and Belrose et al. (2023), checked in [`../../docs/RELATED_WORK.md`](../../docs/RELATED_WORK.md).

## Records

All files are the original, unedited records from int8 Llama-3.2-3B-Instruct, greedy decoding, one reply per condition, unless the file name says otherwise.

- [`PHASE_LLAMA_INT8_EVERY_TOKEN_LENS_R168_2026-12-19.txt`](../../records/llama-int8/PHASE_LLAMA_INT8_EVERY_TOKEN_LENS_R168_2026-12-19.txt)
- [`PHASE_LLAMA_INT8_EVERY_TOKEN_LENS_R168_TABLES_2026-12-19.txt`](../../records/llama-int8/PHASE_LLAMA_INT8_EVERY_TOKEN_LENS_R168_TABLES_2026-12-19.txt)
- [`phase_llama_int8_every_token_lens_r168_2026_12_19.py`](../../records/llama-int8/phase_llama_int8_every_token_lens_r168_2026_12_19.py)
- [`PHASE_LLAMA_INT8_LOGIT_LENS_2026-12-19.txt`](../../records/llama-int8/PHASE_LLAMA_INT8_LOGIT_LENS_2026-12-19.txt)
- [`PHASE_LLAMA_INT8_LOGIT_LENS_TABLES_2026-12-19.txt`](../../records/llama-int8/PHASE_LLAMA_INT8_LOGIT_LENS_TABLES_2026-12-19.txt)
- [`phase_llama_int8_logit_lens_2026_12_19.py`](../../records/llama-int8/phase_llama_int8_logit_lens_2026_12_19.py)

## Run it yourself

Run it on your own computer: [`../../runner/run_02_logit_lens_every_token.py`](../../runner/run_02_logit_lens_every_token.py), with pinned requirements and expected output in [`../../runner/`](../../runner/README.md). The runner checks itself against these records and exits non-zero on any difference. The original scripts are in [`../../records/llama-int8/`](../../records/llama-int8/). See [what you need](../../README.md#what-you-need-to-run-it).
