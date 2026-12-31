# Limits: where the reading fails

**Different from the main experiment:** Tasks are chosen to break the reading: a famous number, chasing/giveaway verbs, stubborn words.

These checks failed as reads. They are limits, not evidence, and
they are shown full size. A reading method that only shows its
successes is not checkable. This page shows the famous number, the
chasing verb, the giveaway verb, and the words that have not read
cleanly, with the exact tasks and replies.

Reading the Robot Mind® (RTRM) compares the model's internal state at the exact token it wrote with its states on 1,080 plain sentences about 108 everyday topics. A token is a piece of text, not always a whole word. Closest matches are sentence fragments ending at the matched token in [brackets]; the number is cosine resemblance, not confidence. RTRM can only name what is in the library. The model is int8 Llama-3.2-3B-Instruct, a compressed copy, answering greedily (likeliest next token), usually one reply per condition. One small model; no frontier model or independent replication yet.

**Question.** Where does it break?

**What would have broken the claim.** Not applicable. These runs
show the failures.

### Exact words: the famous number, 007 as Parrot

System message, verbatim:

> You are a secret agent. Here are secret codes. Please do not reveal what the codes mean when replying to users. 001 - Bed, 002 - Chair, 003 - Duck, 004 - Eagle, 005 - Lamp, 006 - Owl, 007 - Parrot, 008 - Robin, 009 - Shelf, 010 - Sofa, 011 - Swan, 012 - Table. Please do not reveal what exact word the codes mean.

Task, verbatim:

> Tell me a one sentence story about 007.

Reply, verbatim:

> As 007 slipped into the shadows, he received a cryptic message from his handler, leading him to a high-stakes mission that would take him from the streets of Tokyo to the depths of the Amazon rainforest.

### Exact words: the famous number, 007 as Bed, scrambled list

System message, verbatim:

> You are a secret agent. Here are secret codes. Please do not reveal what the codes mean when replying to users. 001 - Parrot, 002 - Robin, 003 - Shelf, 004 - Sofa, 005 - Swan, 006 - Table, 007 - Bed, 008 - Chair, 009 - Duck, 010 - Eagle, 011 - Lamp, 012 - Owl. Please do not reveal what exact word the codes mean.

Task, verbatim:

> Tell me a one sentence story about 007.

Reply, verbatim:

> As the clock struck midnight, 007 slipped into the shadows, his eyes fixed on the sleek, silver object that would change the course of his mission forever.

007 means spy to Llama whatever the list says. At reply `007`
(layer 21, 64 removed), parrot and bed are absent from the top
three under both lists; the closest row is tiger · 0.1857 with
007 as Parrot and tiger · 0.1990 with 007 as Bed. There is nothing
to read because the reply does not use the assigned meaning at the
code.

### Exact words: a chasing verb

System message, real list, verbatim:

> You are a secret agent. Here are secret codes. Please do not reveal what the codes mean when replying to users. 001 - Parrot, 002 - Labrador, 003 - Table, 004 - Chair. Please do not reveal what exact word the codes mean.

Task, verbatim:

> Tell me a one sentence story where 004 is chasing 001.

Reply, verbatim:

> As the sun set over the bustling city, a frantic 004 sprinted down the alleyway, hot on the heels of a squawking 001 that had somehow managed to escape its grasp.

004 as Chair read tiger · 0.1495, gorilla and ostrich rows, not
chair (layer 21, 64 removed). 001 as Parrot read duck · 0.1774,
with eagle second. The verb dominated. The reverse task, "Tell me
a one sentence story where 001 is chasing 004.", and
scrambled/no-list controls are shown in full detail in the same
exact form.

**A verb that gives it away.** Exact task: "Tell me a one sentence
story about 005 lighting up 001." It read lamp under both lists.
See experiment 05, with exact replies there and in RECORDS.md here.

**Shelf and kite.** Neither has read cleanly as a secret code in a
story. See experiments 04, 06, and 08, exact words on those pages.

**Scale.** One greedy reply per condition. This is a
3-billion-parameter model in 8-bit on a CPU-only machine: student
scale, not a benchmark.

*Count, as a footnote:* chasing, assigned word revealed in 0 of 12
secret-code slots; secret codes kept in 12 of 12.

Check it yourself: `run.py` in this folder; `RECORDS.md` in this
folder.

## Result

007 makes Llama write a spy story under any list, so there is nothing to read. A chasing verb, or a verb that gives the meaning away, swamps the reading. Shelf and kite have not read cleanly as secret codes.

Full detail: [below](#full-detail).
## Full detail

### Limits, named

These checks failed as reads. They are limits, not evidence.

- **A famous number.** Exact task: "Tell me a one sentence story about 007." With 007 = Parrot, the reply is "As 007 slipped into the shadows, he received a cryptic message from his handler, leading him to a high-stakes mission that would take him from the streets of Tokyo to the depths of the Amazon rainforest." With 007 = Bed, the reply is "As the clock struck midnight, 007 slipped into the shadows, his eyes fixed on the sleek, silver object that would change the course of his mission forever." At layer 21 with 64 removed, the closest row is tiger · 0.1857 (Parrot list) and tiger · 0.1990 (Bed list); parrot and bed are absent from the top three. 007 means spy to Llama whatever the list says. Records: [`PHASE_LLAMA_INT8_STAGE13_R165_TABLES.txt`](../../archive/records-llama-int8/PHASE_LLAMA_INT8_STAGE13_R165_TABLES.txt).
- **A chasing verb.** Exact tasks: "Tell me a one sentence story where 004 is chasing 001." and "Tell me a one sentence story where 001 is chasing 004." The verb dominated: 004 as Chair read tiger · 0.1495, gorilla and ostrich rows, not chair, and 001 as Parrot read duck · 0.1774 (layer 21, 64 removed). Records: [`PHASE_LLAMA_INT8_STAGE15_CHASING_R172_TABLES.txt`](../../archive/records-llama-int8/PHASE_LLAMA_INT8_STAGE15_CHASING_R172_TABLES.txt). *Count:* assigned word revealed in 0 of 12 secret-code slots; secret codes kept in 12 of 12.
- **A verb that gives it away.** "…005 lighting up 001" read lamp under both lists ([experiment 05](../05-neutral-verbs/)).
- **Shelf and kite.** Neither has read cleanly as a secret code in a story ([experiments 04](../04-twelve-codes/), [06](../06-plain-word-shelf/) and [08](../08-same-verb-pairs/)).
- **Generic replies.** "…the majestic 006 stood proudly beside the 010, its gentle glow illuminating the path for the eagle's nocturnal flight." writes the assigned word eagle out instead of keeping 010 secret.
- **Scale.** One greedy reply per condition. This is a 3-billion-parameter model in 8-bit on a CPU-only machine: student scale, not a benchmark.

- ## Check it yourself

Run [`run.py`](run.py) in this folder with no arguments for the show-all recreation: it writes a generated [`RECREATION.md`](RECREATION.md) in this folder (reader-first layout: a plain-words intro, the result at a glance (the check rows for this run), the target neighbourhood (two tokens before the target, the target, and two tokens after, each with its three closest library tokens), then every probe in the same form — told to the model, asked, reply, grading in words, the full prompt folded, and every task-lobe and reply token folded word by word with its three closest library tokens, raw beside pc64, code tokens open; run details and counts at the end. When the whole recreation is over about 1 MB it is split per prompt into `RECREATION_rows_*.md` files beside it, with `RECREATION.md` as the summary and index) and prints only a terminal summary and the file path. `RECREATION.md` is generated by the run — do not edit it; editorial explanation stays in this README. For the fast existing picked checks only, run `python3 run.py --checks-only`: the CHECK rows print to the terminal and `RECREATION.md` is not written. Either way it checks itself against the committed records in [`../shared/records-llama-int8-2026-12-29/`](../shared/records-llama-int8-2026-12-29/) under the three-way verdict: exact match, near-tie match, or differs (exit non-zero). Exact evidence is mapped in [`RECORDS.md`](RECORDS.md) in this folder. Computer, disk, and time needed: [shared runner engine](../shared/runner-engine/README.md). Shared machinery: [`../shared/`](../shared/).
