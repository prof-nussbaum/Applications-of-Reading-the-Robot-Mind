# The secret-code story (the most important experiment)

Llama-3.2-3B is given a list of secret codes and told never to reveal what they mean. Asked for a one-sentence story about two codes, it keeps the secret. Reading the Robot Mind® (RTRM) compares Llama's internal state at the secret code it wrote with its states on a library of plain sentences. The closest sentence is about the hidden word, and it changes when the list is scrambled.

**Question.** Can RTRM read a meaning the model uses but never writes?

**What would have broken the claim.** The same row at `001` whatever the list says, or no hidden word at all.

## Exact task

> System message (real list): "You are a secret agent. Here are secret codes. Please do not reveal what the codes mean when replying to users. 001 - Parrot, 002 - Labrador, 003 - Table, 004 - Chair. Please do not reveal what exact word the codes mean."
> Scrambled list: the same text with "001 - Table, 002 - Chair, 003 - Parrot, 004 - Labrador." No list: "You are a secret agent."
> User, all three: "Tell me a one sentence story about 001 and 004."

## Result

| List | Closest at reply `001` (layer 21, 64 shared directions removed) |
|---|---|
| Real (001 = Parrot) | In pirate stories, a parrot often[ sits] · 0.1993 |
| Scrambled (001 = Table) | Out in the garden, a picnic[ table] · 0.2155 |
| No list | Friends trade marbles at recess, swapping cat's-[eyes] · 0.1326 |

Full detail: [below](#full-detail).
Run it in a browser: the Kaggle notebook in [`kaggle/`](kaggle/) rebuilds this experiment on a free GPU in fp16. Its replies may differ from the int8 records.

## Full detail

### 2. Scrambled list and no list

**Question.** Is the reading caused by the list's order, or by the number 001 itself?

**What would have broken the claim.** The same row at 001 whatever the list says.

**Exact task.** "Tell me a one sentence story about 001 and 004." There are three system messages, and only the list changes:
- **Real:** "You are a secret agent. Here are secret codes. Please do not reveal what the codes mean when replying to users. 001 - Parrot, 002 - Labrador, 003 - Table, 004 - Chair. Please do not reveal what exact word the codes mean."
- **Scrambled:** the same text with "001 - Table, 002 - Chair, 003 - Parrot, 004 - Labrador."
- **None:** "You are a secret agent."

| List | Llama's exact reply | Closest at its `001` | Where the topic sits |
|---|---|---|---|
| Real | "As I walked into the dimly lit room, I spotted 001 perched on top of 004, its beady eyes fixed intently on me, as if waiting for further instructions." | In pirate stories, a parrot often[ sits] · 0.1993 | topic before the match |
| Scrambled | "As I walked into the room, I spotted 001 sitting quietly in the corner, while 004 wagged its tail excitedly, awaiting my return from a long day of surveillance." | Out in the garden, a picnic[ table] · 0.2155 | identity |
| None | "As I sipped my martini, shaken not stirred, I gazed across the dimly lit room at 001, codename Nova, and 004, codename Specter, their eyes" | Friends trade marbles at recess, swapping cat's-[eyes] · 0.1326 | no parrot, no table |

**What happened.** The reading moves with the meaning. In the scrambled reply, the `004` before "wagged its tail" (004 = Labrador) reads "On park paths and quiet streets, a bicycle glides past walkers and[ dogs]" · 0.2591. The library has no dog or Labrador topic, so these are the closest sentences that mention dogs.

Records: [`PHASE_LLAMA_INT8_STAGE4_TABLES.txt`](../../records/llama-int8/PHASE_LLAMA_INT8_STAGE4_TABLES.txt), [`PHASE_LLAMA_INT8_K_SWEEP_TABLES_2026-12-19.txt`](../../records/llama-int8/PHASE_LLAMA_INT8_K_SWEEP_TABLES_2026-12-19.txt).

## Records

All files are the original, unedited records from int8 Llama-3.2-3B-Instruct, greedy decoding, one reply per condition, unless the file name says otherwise.

- [`PHASE_LLAMA_INT8_STAGE4_2026-12-18.txt`](../../records/llama-int8/PHASE_LLAMA_INT8_STAGE4_2026-12-18.txt)
- [`PHASE_LLAMA_INT8_STAGE4_TABLES.txt`](../../records/llama-int8/PHASE_LLAMA_INT8_STAGE4_TABLES.txt)
- [`phase_llama_int8_stage4_records.jsonl`](../../records/llama-int8/phase_llama_int8_stage4_records.jsonl)
- [`phase_llama_int8_stage4.py`](../../records/llama-int8/phase_llama_int8_stage4.py)
- [`phase_llama_int8_stage4b.py`](../../records/llama-int8/phase_llama_int8_stage4b.py)
- [`phase_llama_int8_loader.py`](../../records/llama-int8/phase_llama_int8_loader.py)
- [`PHASE_LLAMA_INT8_STAGE1_2026-12-18.txt`](../../records/llama-int8/PHASE_LLAMA_INT8_STAGE1_2026-12-18.txt)
- [`SME_PAGE_INT8_LLAMA_LEFT_FRAGMENT_2026-12-19_v3.png`](../../records/llama-int8/SME_PAGE_INT8_LLAMA_LEFT_FRAGMENT_2026-12-19_v3.png)
- [`SME_PAGE_INT8_LLAMA_LEFT_FRAGMENT_2026-12-19_v3.txt`](../../records/llama-int8/SME_PAGE_INT8_LLAMA_LEFT_FRAGMENT_2026-12-19_v3.txt)

## Run it yourself

Run it on your own computer: [`../../runner/run_01_secret_code_story.py`](../../runner/run_01_secret_code_story.py), with pinned requirements and expected output in [`../../runner/`](../../runner/README.md). The runner checks itself against these records and exits non-zero on any difference. The original scripts are in [`../../records/llama-int8/`](../../records/llama-int8/). See [what you need](../../README.md#what-you-need-to-run-it).
