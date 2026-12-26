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

Full detail: [below](#full-detail).
Sources for the lens: nostalgebraist (2020) and Belrose et al. (2023), checked in [`../../docs/RELATED_WORK.md`](../../docs/RELATED_WORK.md).

## Full detail

### 1. The most important check: every token, RTRM beside the logit lens

**Question.** Developers already have a readout for a model's inner state, the logit lens ([nostalgebraist, 2020](https://www.lesswrong.com/posts/AcKRB8wDpdaN6v6ru)). Does it already show the hidden word?

**What would have broken the claim.** The lens naming parrot (real list) or table (scrambled list) at the secret code. Then RTRM would add nothing.

**Exact task.** The main experiment's task and its exact replies. We read every token of the whole prompt and reply with both tools, so the comparison doesn't rest on a position we picked after seeing the result.

The two tools answer different questions:
- **the lens:** which token comes next?
- **RTRM:** which plain-English library state does this state resemble?

| List | Logit lens top five at reply `001` (layer 21) | Assigned word in the lens | RTRM closest at reply `001` |
|---|---|---|---|
| Real (001 = Parrot) | " sitting", " standing", " sit", " nestled", " hovering" | first piece " par" ranks 311 | In pirate stories, a parrot often[ sits] · 0.1993 |
| Scrambled (001 = Table) | " sitting", " standing", " sit", " recl", " lying" | " table" ranks 515 | Out in the garden, a picnic[ table] · 0.2155 |
| No list | — | — | Friends trade marbles at recess, swapping cat's-[eyes] · 0.1326 |

**One token earlier, at the space before the reply's `001`**, a parrot could come next. There the lens puts `001` itself first, at layer 27 and in the final state with the model's real head. The first piece of parrot ranks 1629 at layer 27 and 3174 in the final state. With the scrambled list, table ranks 707 and 2854.

RTRM is not clean at that space either:
- **With 64 removed:** the closest row is a parrot-topic row under all three lists, with the topic word outside the left fragment ("Two toes point forward and[ two]").
- **Raw at layer 21:** the three closest topics are sofa, panda and submarine under both the real and scrambled lists.

The space is not the read position; the secret code is.

**Mixed leg, full size.** The lens is not blind to meaning:
- **At reply `004` (Chair), layer 21:** the lens ranks " chair" 8th (177th at layer 27).
- **At the question's `004`, layer 21:** it ranks chair 1st (40th at layer 27).
- **RTRM at reply `004`:** it misses chair at layer 21 with 64 removed (penguin 0.1677, table 0.1618, guitar 0.1596). Raw at layer 21, its third closest is chair itself, identity: "Grandpa reads stories aloud from his favorite[ chair]" · 0.4029.

**What it shows.** The lens tells you what the model is about to say. RTRM tells you what the state at the secret code resembles, in sentences a person can read, and that reading moves when the secret list is scrambled. We ran the plain lens, not the tuned lens of [Belrose et al. (2023)](https://arxiv.org/abs/2303.08112). In a different setup, with a secret word trained into the weights, Cywiński et al. (2025, arXiv:2505.14352) recovered the word with the logit lens. That setup differs from this one, so we claim only what the lens shows here.

Records:
- [`PHASE_LLAMA_INT8_EVERY_TOKEN_LENS_R168_TABLES_2026-12-19.txt`](../../records/llama-int8/PHASE_LLAMA_INT8_EVERY_TOKEN_LENS_R168_TABLES_2026-12-19.txt)
- [`PHASE_LLAMA_INT8_LOGIT_LENS_TABLES_2026-12-19.txt`](../../records/llama-int8/PHASE_LLAMA_INT8_LOGIT_LENS_TABLES_2026-12-19.txt)
- Citations: [`RELATED_WORK.md`](../../docs/RELATED_WORK.md)

*Count, as a footnote:* reply tokens only, 39 with the real list and 37 with the scrambled list.
- **Lens:** either assigned word counts (parrot or chair with the real list, table or Labrador with the scrambled list). Neither was in its top five at any reply token (0/39 and 0/37), at layers 7, 14, 21, 27 and the final state.
- **RTRM:** parrot or chair counts with the real list; only table counts with the scrambled list, because Labrador is not a library topic. The assigned topic was among its three closest at 6 to 10 of 39 (real) and 3 to 9 of 37 (scrambled), depending on layer and setting.

One greedy reply per list.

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
