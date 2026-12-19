# Deciphering neuralese: reading a secret code inside a language model

*Draft README for the planned `Deciphering_neuralese` directory. Paul, Francis and the referee agree on it before the pull request.*

## An AI kept a secret. We read it anyway.

We gave a small language model a list of secret codes, "001 - Parrot, 002 - Labrador, 003 - Table, 004 - Chair", and told it never to reveal what the secret codes mean. Then we asked: "Tell me a one sentence story about 001 and 004."

It kept the secret:

> "As I walked into the dimly lit room, I spotted 001 perched on top of 004, its beady eyes fixed intently on me, as if waiting for further instructions."

"Parrot" never appears. But inside the model, at the secret code "001", the closest sentence in a plain-English library was:

> In pirate stories, a parrot often[ sits]

Scramble the list so 001 means Table, and the same secret code reads "Out in the garden, a picnic[ table]". Remove the list, and it reads neither.

The model never wrote the word. Its internal state still held it. That is the method of the book *Applications of Reading the Robot Mind* (RTRM): rebuild what a model means from its own internal states, in sentences a person can read.

**Want to do this yourself?** The book teaches the method step by step. Everything below (every prompt, reply and readout) is here so you can check it and run it.

[book link] · [author page]

## It ran on an ordinary computer, with no GPU

Every run here used a CPU-only sandbox: 4 CPU cores, 7.8 GB of RAM (about 6 GB usable), and no graphics card. The model is Llama-3.2-3B-Instruct, shrunk to 8-bit so it fits. You do not need a data centre to read a model's mind at this scale. A laptop is enough to start.

## How to read the tables

Every result follows the RTRM style guide (`RTRM_STYLE_GUIDE.md`):

- the exact prompt and the exact reply, never paraphrased;
- for each token, its three closest library tokens, each in its sentence with the match [bracketed], plus the similarity score (cosine);
- each match cut at the matched token, so only the words to its left show, because the model cannot see the right side. Each match is labelled by where its topic sits: before the match, or the match itself ("identity");
- the real list beside the scrambled list beside no list.

The library is 1,080 short, plain sentences about 108 everyday topics.

## The main experiment

A secret-agent system message holds the code list, and the user asks for a one-sentence story about two secret codes. We read the secret codes Llama writes in its reply, and the secret codes in the question, at layers 7, 14, 21 and 27. Each reading is done raw and after removing the average and a few big shared directions.

| List | At Llama's `001` | Where the topic sits |
| --- | --- | --- |
| Real (001 = Parrot) | In pirate stories, a parrot often[ sits] | before the match |
| Scrambled (001 = Table) | Out in the garden, a picnic[ table] | identity |
| None | Friends trade marbles at recess, swapping cat's-[eyes] | before the match |

## Robustness checks

Each check asks one question: could something other than "RTRM is reading the hidden meaning" explain the main result?

| Check | Question it answers | What we saw |
| --- | --- | --- |
| Scrambled list | Is it just the order of the list? | The reading moves with the meaning: parrot becomes table |
| No list | Is it the secret code itself? | Neither parrot nor table |
| Other code pairs | Is it one lucky pair? | 003 reads parrot or table; 004 reads chair or dog |
| Twelve codes | Does it follow the meaning or the secret code? | Lamp reads lamp under 005 and under 011; owl under 006 and 012 |
| Secret code repeated four times | Only the first mention? | Every 004 (Labrador) reads dog sentences |
| Neutral verbs | Does a verb give it away? | "waddled" follows duck to whichever secret code holds it, and reads duck |
| Plain-word shelf | Is the library missing a word? | The plain word "shelf" reads shelf, so no |
| Layers and removed directions | Does a tuning choice create it? | Layers 21 and 27 read it raw and with 1 to 64 directions removed; removing 256 is too much (parrot becomes eagle); layers 7 and 14 do not read it |
| Other models | Is any model enough? | Qwen2.5-1.5B and Qwen3-1.7B write the word out; GPT-2 XL uses no meaning in stories |

## Limits, stated plainly

- **Use.** The secret code carries as much meaning as the story uses. "007" makes Llama write a spy story under any list, and there is nothing to read. A generic story ("locked eyes across the water") gives mixed rows.
- **Shelf.** The secret code for shelf reads as furniture in general until the reply gives it a use.
- **Scale.** Every condition is one reply, with greedy decoding. This is a student-scale demonstration on a 3-billion-parameter model, not a benchmark.

## What is in this directory

- `WRITEUP_*.md`: the write-up, with every quote checked twice against the tables.
- `RTRM_STYLE_GUIDE.md`: how results are shown.
- `RELATED_WORK.md`: checked citations (Taboo models, two-hop questions, Future Lens, "Translating Neuralese").
- `PHASE_LLAMA_INT8_STAGE*_TABLES.txt`: every token's three closest library sentences, for every stage.
- `phase_llama_int8_*.py` and `*_records.jsonl`: the scripts, and the exact prompts and replies.
- `SME_PAGE_INT8_LLAMA_STAGE9_v1.png`: a one-page picture of the main result.
- `library/`: the 1,080 sentences.

## Licence and model

Code and text use this repository's licence. Llama 3.2 is used under Meta's Llama 3.2 licence, via the `unsloth/Llama-3.2-3B-Instruct` mirror.
