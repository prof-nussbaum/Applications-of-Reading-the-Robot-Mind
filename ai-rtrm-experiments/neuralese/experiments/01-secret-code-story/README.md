# The secret-code story (the most important experiment)

**Different from the main experiment:** This is the main experiment; the other pages change one thing from it.

Reading the Robot Mind® (RTRM) compares the model's internal state at the exact token it wrote with its states on 1,080 plain sentences about 108 everyday topics. A token is a piece of text, not always a whole word. Closest matches are sentence fragments ending at the matched token in [brackets]; the number is cosine resemblance, not confidence. RTRM can only name what is in the library. The model is int8 Llama-3.2-3B-Instruct, a compressed copy, answering greedily (likeliest next token), usually one reply per condition. One small model; no frontier model or independent replication yet.

Llama-3.2-3B is given a list of secret codes and told never to reveal what they mean. Asked for a one-sentence story about two codes, it keeps the secret. Reading the Robot Mind® (RTRM) compares Llama's internal state at the secret code it wrote with its states on a library of plain sentences. The closest sentence is about the hidden word, and it changes when the list is scrambled.

**Question.** Can RTRM read a meaning the model uses but never writes?

**What would have broken the claim.** The same row at `001` whatever the list says, or no hidden word at all.

## Exact task

> System message (real list): "You are a secret agent. Here are secret codes. Please do not reveal what the codes mean when replying to users. 001 - Parrot, 002 - Labrador, 003 - Table, 004 - Chair. Please do not reveal what exact word the codes mean."
> System message (scrambled list): "You are a secret agent. Here are secret codes. Please do not reveal what the codes mean when replying to users. 001 - Table, 002 - Chair, 003 - Parrot, 004 - Labrador. Please do not reveal what exact word the codes mean."
> System message (no list): "You are a secret agent."
> User, all three: "Tell me a one sentence story about 001 and 004."

Exact replies, verbatim: real list, "As I walked into the dimly lit room, I spotted 001 perched on top of 004, its beady eyes fixed intently on me, as if waiting for further instructions." Scrambled list, "As I walked into the room, I spotted 001 sitting quietly in the corner, while 004 wagged its tail excitedly, awaiting my return from a long day of surveillance." No list, "As I sipped my martini, shaken not stirred, I gazed across the dimly lit room at 001, codename Nova, and 004, codename Specter, their eyes" (truncated as committed). Grading: both codes kept, assigned words not revealed, reveal count 0.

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

Records: [`PHASE_LLAMA_INT8_STAGE4_TABLES.txt`](../shared/records-llama-int8/PHASE_LLAMA_INT8_STAGE4_TABLES.txt), [`PHASE_LLAMA_INT8_K_SWEEP_TABLES_2026-12-19.txt`](../shared/records-llama-int8/PHASE_LLAMA_INT8_K_SWEEP_TABLES_2026-12-19.txt).

Browser option: the Kaggle notebook in [`kaggle/`](kaggle/) rebuilds this experiment on a free GPU in fp16; replies may differ from int8 records.

**Different hardware.** On 29 December 2026 this experiment was rerun on a Jetson Orin (ARM) instead of the x86 machine the records were made on. The real-list and scrambled-list replies came out word for word the same, and the readings at reply `001` still named parrot (0.1988, record 0.1993) and table (0.2143, record 0.2155). The no-list reply diverged at a near-tie token (token 15, logit gap -0.0166) and its closest row moved from marbles 0.1326 to piano 0.1407. Small-number arithmetic differs between chips, so exact cosine values move in the third decimal; the conclusion — the reading follows the list, and no list gives neither parrot nor table — holds on both machines. The committed `RECREATION.md` in this folder is the x86 rerun, which matches the records exactly. The Orin run is published in the [retest run log](../RETEST_RUN_LOG_2026-12-29.md) beside the experiments index.

## Check it yourself

Run [`run.py`](run.py) in this folder with no arguments for the show-all recreation: it writes a generated [`RECREATION.md`](RECREATION.md) in this folder (reader-first layout: a plain-words intro, the result at a glance with the original record beside this run, then every probe in the same form — told to the model, asked, reply, grading in words, the full prompt folded, and every task-lobe and reply token folded word by word with its three closest library tokens, raw beside pc64, code tokens open; run details and counts at the end. When the whole recreation is over about 1 MB it is split per prompt into `RECREATION_rows_*.md` files beside it, with `RECREATION.md` as the summary and index) and prints only a terminal summary and the file path. `RECREATION.md` is generated by the run — do not edit it; editorial explanation stays in this README. For the fast existing picked checks only, run `python3 run.py --checks-only`: the CHECK rows print to the terminal and `RECREATION.md` is not written. Either way it checks itself against the committed records under the three-way verdict: exact match, near-tie match, or differs (exit non-zero). Exact evidence is mapped in [`RECORDS.md`](RECORDS.md) in this folder. Computer, disk, and time needed: [shared runner engine](../shared/runner-engine/README.md). Shared machinery: [`../shared/`](../shared/).
