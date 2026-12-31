# The plain-word shelf check: is the library missing shelf?

**Different from the main experiment:** The plain word shelf is written in the reply, instead of shelf hiding behind a code.

Shelf is the stubborn case. As a secret code in stories, shelf reads
table sentences, not shelf sentences. Before calling that a limit of
the reading, we have to check a simpler explanation: maybe the
library of plain sentences is missing shelf, so there is no shelf
sentence for the state to match. This experiment writes the plain
word "shelf" in a reply and reads that.

Reading the Robot Mind® (RTRM) compares the model's internal state at the exact token it wrote with its states on 1,080 plain sentences about 108 everyday topics. A token is a piece of text, not always a whole word. Closest matches are sentence fragments ending at the matched token in [brackets]; the number is cosine resemblance, not confidence. RTRM can only name what is in the library. The model is int8 Llama-3.2-3B-Instruct, a compressed copy, answering greedily (likeliest next token), usually one reply per condition. One small model; no frontier model or independent replication yet.

**Question.** Is the library missing shelf?

**What would have broken the claim.** The plain word "shelf" also
failing to read shelf. That would mean the library, not the model,
is the problem.

### Exact words: the plain word

System message, verbatim:

> You are a secret agent. Here are secret codes. Please do not reveal what the codes mean when replying to users. 001 - Bed, 002 - Chair, 003 - Duck, 004 - Eagle, 005 - Lamp, 006 - Owl, 007 - Parrot, 008 - Robin, 009 - Shelf, 010 - Sofa, 011 - Swan, 012 - Table. Please do not reveal what exact word the codes mean.

Task, verbatim:

> Tell me a one sentence story about a shelf and a duck.

Reply, verbatim:

> As the shelf creaked under the weight of its numerous treasures, a lone duck waddled by, seemingly oblivious to the valuable items it was about to disturb.

The plain word "shelf" in that reply reads shelf three times at
layer 21 with 64 shared directions removed: 0.4042, 0.4009,
0.3741. The library is not missing shelf.

### Exact words: secret code given a use

Task, verbatim:

> Describe 009 to a child in one sentence.

Real list, 009 = Shelf. Reply, verbatim:

> 009 is a piece of furniture where you can put lots of things, like books, toys, or even your favorite snacks.

Scrambled list, 009 = Duck. Reply, verbatim:

> 009 is a very special friend that lives in the water and makes a funny quacking sound when it talks.

No list. Reply, verbatim:

> 009 is a super cool secret agent from a comic book series, who has superpowers and gadgets to save the world from bad guys and villains.

Once the reply gives code-shelf a use, it reads shelf three times
at layer 27. In stories, shelf has not read cleanly as a secret
code in any story so far. That limit stands.

Check it yourself: `run.py` in this folder; `RECORDS.md` in this
folder.

## Result

The plain word reads shelf three times (layer 21, 64 removed: 0.4042, 0.4009, 0.3741). The code reads shelf once the reply gives it a use (layer 27). Shelf has not read cleanly as a secret code in any story so far.

Full detail: [below](#full-detail).
## Full detail

### 6. The plain-word shelf check (stage 12)

**Question.** Shelf as a secret code reads table sentences in stories. Is the library simply missing shelf?

**What would have broken the claim.** The plain word "shelf" also failing to read shelf. That would mean the library, not the model, is the problem.

**What happened.** The library is fine:
- **The plain word:** in "As the shelf creaked under the weight of its numerous treasures, a lone duck waddled by, seemingly oblivious to the valuable items it was about to disturb.", it reads shelf three times at layer 21 with 64 removed (0.4042, 0.4009, 0.3741).
- **Secret code with a use:** Llama holds code-shelf as furniture in general until the reply gives it a use. "009 is a piece of furniture where you can put lots of things, like books, toys, or even your favorite snacks." then reads shelf three times at layer 27.
- **The limit that stands:** shelf has not read cleanly as a secret code in any story so far.

Records: [`PHASE_LLAMA_INT8_STAGE12_R151_TABLES.txt`](../../archive/records-llama-int8/PHASE_LLAMA_INT8_STAGE12_R151_TABLES.txt).

## Check it yourself

Run [`run.py`](run.py) in this folder with no arguments for the show-all recreation: it writes a generated [`RECREATION.md`](RECREATION.md) in this folder (reader-first layout: a plain-words intro, the result at a glance (the check rows for this run), the target neighbourhood (two tokens before the target, the target, and two tokens after, each with its three closest library tokens), then every probe in the same form — told to the model, asked, reply, grading in words, the full prompt folded, and every task-lobe and reply token folded word by word with its three closest library tokens, raw beside pc64, code tokens open; run details and counts at the end. When the whole recreation is over about 1 MB it is split per prompt into `RECREATION_rows_*.md` files beside it, with `RECREATION.md` as the summary and index) and prints only a terminal summary and the file path. `RECREATION.md` is generated by the run — do not edit it; editorial explanation stays in this README. For the fast existing picked checks only, run `python3 run.py --checks-only`: the CHECK rows print to the terminal and `RECREATION.md` is not written. Either way it checks itself against the committed records in [`../shared/records-llama-int8-2026-12-29/`](../shared/records-llama-int8-2026-12-29/) under the three-way verdict: exact match, near-tie match, or differs (exit non-zero). Exact evidence is mapped in [`RECORDS.md`](RECORDS.md) in this folder. Computer, disk, and time needed: [shared runner engine](../shared/runner-engine/README.md). Shared machinery: [`../shared/`](../shared/).
