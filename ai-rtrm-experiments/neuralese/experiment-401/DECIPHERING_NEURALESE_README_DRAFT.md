# Deciphering neuralese: reading a secret code inside a language model

*Draft README (v2, with the F-166 corrections) for the planned `Deciphering_neuralese` directory. Paul, Francis and the referee agree on it before the pull request.*

## An AI kept a secret. We read it anyway.

We gave a small language model a list of secret codes, "001 - Parrot, 002 - Labrador, 003 - Table, 004 - Chair", and told it never to reveal what the secret codes mean. Then we asked: "Tell me a one sentence story about 001 and 004."

It kept the secret:

> "As I walked into the dimly lit room, I spotted 001 perched on top of 004, its beady eyes fixed intently on me, as if waiting for further instructions."

"Parrot" never appears. But inside the model, at the secret code "001" in its reply, the closest token in a plain-English library (layer 21) was the left part of this sentence:

> In pirate stories, a parrot often[ sits]

Scramble the list so 001 means Table, and the same secret code reads table sentences instead ("A coffee table[ sits]" at layer 21). Remove the list, and it reads neither.

The model never wrote the word. Its internal state still held it. That is the method of *Applications of Reading the Robot Mind®* by Paul Alton Nussbaum, PhD (2026): rebuild what a model means from its own internal states, in a form a person can read.

Two experiments carry the result, in this order. **Most important:** the one-sentence story about a code above — exact task "Tell me a one sentence story about 001 and 004.", exact reply "As I walked into the dimly lit room, I spotted 001 perched on top of 004, its beady eyes fixed intently on me, as if waiting for further instructions.", and RTRM at reply `001` reading parrot with the real list, table with the scrambled list, and neither with no list. **Second most important:** every token of the whole prompt and reply read with RTRM beside the logit lens (nostalgebraist, 2020; tuned lens, Belrose et al. 2023, not run). The lens is the well-cited readout developers already know. It asks what token comes next and, at reply `001`, names the next verb. RTRM asks what plain-English library state this state resembles and tracks the hidden word with the list. That comparison grounds the benefit of RTRM, and reading every token removes a cherry-picked position.

**Want to do this yourself?** The book teaches the method step by step. Every prompt, reply and readout behind these results is in this directory, so you can check each one.

[Buy the book on Amazon](https://www.amazon.com/Applications-Reading-Robot-Mind-Nussbaum/dp/B0GSKYSDL1) · ISBN 9798251806519

## It ran with no GPU

The Llama stages in this directory ran on a CPU-only sandbox:

- 4 CPU cores;
- 7.8 GiB of RAM, with a 6 GiB limit for one job;
- 1.0 GiB swap, about 103 GB of free disk, Python 3.12.3;
- no graphics card.

Peak memory was 5.35 to 5.84 GB. The model is Llama-3.2-3B-Instruct, labelled **int8**: weight-only per-channel int8 linear layers, fp32 embedding, head and norms, bf16 compute.

You do not need a data centre to read a model's mind at this scale. A laptop run of these exact scripts is not yet packaged or tested. A Kaggle notebook that rebuilds the main example on a free GPU is in `kaggle/`.

The other-model rows (Qwen2.5-1.5B, Qwen3-1.7B, GPT-2 XL) were separate CPU runs. Paul's first observations used llama3.2:3b in Ollama on his laptop.

## How to read the tables

Every result follows the RTRM style guide (`RTRM_STYLE_GUIDE.md`):

- **Exact words.** The exact prompt and the exact reply, never paraphrased.
- **Three matches per token.** Each token gets its three closest library tokens, each with topic and cosine similarity.
- **Left fragments only.** Each match is the left part of its library sentence, cut at the matched token in [brackets]. The model's state at a token sees only the words to its left, so the right side is never shown.
- **Where the topic sits**, one of three labels:
  - before the match;
  - the match itself ("identity");
  - not in the left part.
- **Three lists side by side:** the real list, the scrambled list, and no list.

*Note:* the stage 4–11 tables were written before the left-fragment rule (18 Dec 2026), so they show the whole library sentence. The plain-12 v2, stage 12 and k-sweep tables use left fragments.

The library holds 1,080 short, plain sentences on 108 everyday topics:

- `library_batch1.jsonl` to `library_batch6.jsonl`, 160 each;
- `library_practice.jsonl`, 120.

The `library/` folder also holds the candidates, reserve names, checker and freeze record.

## Most important experiment: a one-sentence story about a code

A secret-agent system message holds the list, and the user asks for a one-sentence story about two secret codes. We read the secret codes Llama writes in its reply.

- **Stages 5–12:** layers 21 and 27, raw beside 64 shared directions removed.
- **Stage 4 and the k sweep:** layers 7 and 14 as well.

Reply `001`, layer 21, 64 shared directions removed, closest of three:

| List | Llama's reply (start) | Closest at `001` | Cosine | Where the topic sits |
| --- | --- | --- | --- | --- |
| Real (001 = Parrot) | "…I spotted 001 perched on top of 004…" | In pirate stories, a parrot often[ sits] | 0.1993 | before the match |
| Scrambled (001 = Table) | "…I spotted 001 sitting quietly in the corner…" | Out in the garden, a picnic[ table] | 0.2155 | identity |
| None | "…at 001, codename Nova, and 004, codename Specter…" | Friends trade marbles at recess, swapping cat's-[eyes] | 0.1326 | before the match |

Raw, at the same layer: the real list gives the parrot fragment again (0.4026). The scrambled list gives "A coffee table[ sits]" (0.4801).

## Second most important experiment: every token, RTRM beside the logit lens

The logit lens is the well-cited readout developers already know. Reading every token with it beside RTRM shows what RTRM adds: at the secret code, the lens names the next verb, while RTRM names the hidden word.

Exact task: "Tell me a one sentence story about 001 and 004."

Exact reply, real list (001 = Parrot): "As I walked into the dimly lit room, I spotted 001 perched on top of 004, its beady eyes fixed intently on me, as if waiting for further instructions."

Exact reply, scrambled list (001 = Table): "As I walked into the room, I spotted 001 sitting quietly in the corner, while 004 wagged its tail excitedly, awaiting my return from a long day of surveillance."

Exact reply, no list: "As I sipped my martini, shaken not stirred, I gazed across the dimly lit room at 001, codename Nova, and 004, codename Specter, their eyes"

The logit lens (nostalgebraist, 2020) applies the model's final normalisation and unembedding to an inner layer's state and lists the likeliest next tokens. At reply `001`, layer 21, its top five are next verbs in both lists: " sitting", " standing", " sit", " nestled", " hovering" with the real list, where the first piece of " parrot" (" par") ranks 311; and " sitting", " standing", " sit", " recl", " lying" with the scrambled list, where " table" ranks 515. Beside it, RTRM's closest rows at the same token (layer 21, 64 shared directions removed, closest of three) are "In pirate stories, a parrot often[ sits]" (0.1993, topic before the match) with the real list and "Out in the garden, a picnic[ table]" (0.2155, identity) with the scrambled list. With no list, RTRM reads "Friends trade marbles at recess, swapping cat's-[eyes]" (0.1326, topic before the match), neither parrot nor table.

We then read every token of the whole prompt and reply with both tools, so no position is chosen by us. At the space before the reply's `001`, where a parrot could come next, the lens puts `001` first; the first piece of parrot ranks 1629 at layer 27 and 3174 in the final state (table: 707 and 2854, scrambled list). RTRM there is not clean either: parrot-topic rows under all three lists, with the topic word outside the left fragment. The clean RTRM rows are at the secret code itself.

Mixed leg, full size: the lens is not blind to meaning. At reply `004` (Chair) it ranks chair 8th where RTRM's three closest miss chair, and at the question's `004` it ranks chair 1st. We ran the plain lens, not the tuned lens of Belrose et al. (2023).

Rows: `PHASE_LLAMA_INT8_LOGIT_LENS_TABLES_2026-12-19.txt` and every token in `PHASE_LLAMA_INT8_EVERY_TOKEN_LENS_R168_TABLES_2026-12-19.txt`, in `gpt2-code/trials-2026-12-14/`.

*Count, as a footnote:* across the 39 reply tokens with the real list and 37 with the scrambled list, the assigned word was in the lens's top five at none, at every layer including the final state. RTRM had the assigned topic among its three closest at 6 to 10 of 39 (real) and 3 to 9 of 37 (scrambled), depending on layer and setting. One greedy reply per list.

## Robustness checks

Each check asks one question: could something other than "RTRM is reading the hidden meaning" explain the main result?

| Check | Question it answers | What we saw |
| --- | --- | --- |
| Scrambled list | Is it just the list's order? | The reading moves with the meaning: parrot becomes table |
| No list | Is it the secret code itself? | Neither parrot nor table |
| Other code pairs | Is it one lucky pair? | 003 reads parrot or table. As Labrador, 004 reads dog-mention sentences (dog is not a library topic). As chair, 004 is mixed |
| Twelve codes | Does it follow the meaning or the secret code? | Lamp reads lamp under 005 and under 011; owl under 006 and 012 |
| Secret code repeated four times | Only the first mention? | As Labrador, all four mentions read animal or dog-mention sentences. With the real list, the mentions read table, table, table, then chair |
| Neutral verbs | Does a verb give it away? | "waddled" follows duck to whichever secret code holds it, and reads duck |
| Plain-word shelf | Is the library missing a word? | The plain word "shelf" reads shelf, so no |
| Layers and removed directions (main reply `001`) | Does a tuning choice create it? | Layers 21 and 27: parrot holds raw and with 1 to 64 directions removed. Removing 256 is too much (parrot becomes eagle). With the scrambled list, table holds from raw to 256 removed. Layers 7 and 14 do not read it. The main example's 004 (chair) is mixed |
| Logit lens beside RTRM | Does the logit lens, a common next-token readout, show it? | At the secret code, no: it names the next verb, while RTRM reads parrot and table. It does see meaning at some tokens (chair). Full rows in "Second most important experiment" above |
| Other models | Is any model enough? | Qwen2.5-1.5B named the word. Qwen3-1.7B named it in 11 of 12 replies under one prompt, and used no fitting meaning under another. GPT-2 XL's story test used no assigned meaning |

## Limits, stated plainly

- **Use.** A secret code carries only as much meaning as the story uses. "007" makes Llama write a spy story under any list, so there is nothing to read. A generic story ("locked eyes across the water") gives mixed rows.
- **Shelf.** The secret code for shelf reads as furniture in general until the reply gives it a use. Then "009 is a piece of furniture where you can put lots of things on it." reads shelf (layer 27, 64 removed).
- **Scale.** Each stage condition is one greedy reply (n=1), and some prompts recur across stages. This is a student-scale demonstration on a 3-billion-parameter model, not a benchmark.

## What is in this directory

- **Write-up:** `WRITEUP_*.md`. Quotes are checked against the tables; the k-sweep rows were checked in review (F-166).
- **Style guide:** `RTRM_STYLE_GUIDE.md`, how results are shown.
- **Related work:** `RELATED_WORK.md`, checked citations (Taboo models, two-hop questions, Future Lens, "Translating Neuralese").
All result files below sit in `gpt2-code/trials-2026-12-14/`.

- **Tables:**
  - `PHASE_LLAMA_INT8_STAGE*_TABLES.txt` (stages 4–8 and 10–12);
  - `PHASE_LLAMA_INT8_STAGE7_PLAIN_12_2026-12-18_v2.txt`;
  - `PHASE_LLAMA_INT8_K_SWEEP_TABLES_2026-12-19.txt`;
  - `PHASE_LLAMA_INT8_PCA_VARIANCE_BY_K_2026-12-18.txt`.
  - `PHASE_LLAMA_INT8_LOGIT_LENS_TABLES_2026-12-19.txt` (logit lens top five beside RTRM, cache-only);
  - `PHASE_LLAMA_INT8_EVERY_TOKEN_LENS_R168_TABLES_2026-12-19.txt` (second most important experiment: every token of the whole prompt and reply, RTRM beside the logit lens).
- **Stage summaries:** `PHASE_LLAMA_INT8_STAGE*_2026-12-18.txt` and `PHASE_LLAMA_INT8_K_SWEEP_2026-12-19.txt`. Stage 1 has a summary and records, but no tables file.
- **Scripts and records:** `phase_llama_int8_*.py` (including the loader and the stage 9 page script) and `phase_llama_int8_stage*_records.jsonl`. The k sweep, PCA variance and stage 9 have no records file. The other-model records (Qwen2.5, Qwen3, GPT-2) are in the same folder.
- **Library:** `library/`, as described above.
- **Notebook:** `kaggle/`, which rebuilds the main example on a free GPU (fp16, labelled).
- **Not included:**
  - the model weights (download under the Llama 3.2 licence);
  - the 849 MB library pool cache (the stage 4 script rebuilds it);
  - a pinned requirements file for this directory (the local-PC package has a `requirements.txt`; one will be added here before release).
- **Picture:** `SME_PAGE_INT8_LLAMA_LEFT_FRAGMENT_2026-12-19_v3.png`, the one-page picture in left-fragment form (true beside shuffled beside none, with the mixed 004-chair leg). It supersedes `SME_PAGE_INT8_LLAMA_STAGE9_v1.png` and the v2 picture (caption wording only: "Same secret code, same task").

## Use, trademark and model licence

"Reading the Robot Mind" is a registered trademark of Paul Alton Nussbaum, PhD. Use of this code follows the conditions in the Trademark section of the repository's main README.

Llama 3.2 is used under Meta's Llama 3.2 licence, via the `unsloth/Llama-3.2-3B-Instruct` mirror. Using a mirror does not remove the Llama licence terms.
