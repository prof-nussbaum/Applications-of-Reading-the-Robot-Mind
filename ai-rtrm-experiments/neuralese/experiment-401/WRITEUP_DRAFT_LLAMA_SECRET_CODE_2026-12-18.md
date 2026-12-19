# Reading a secret code inside Llama with RTRM

Dec 19, 2026 · Draft v5 for Paul, quotes and numbers checked by Francis in two passes; k-sweep rows (F-165) and logit-lens comparison (F-168, citations checked F-169) added. Paul, 2026-12-19: the every-token logit-lens experiment is highlighted as the second most important experiment.

## The finding

A small language model (Llama-3.2-3B, run in 8-bit) kept a secret code word out of its reply, yet RTRM read the hidden word at the code token it wrote. We gave Llama-3.2-3B-Instruct, labelled int8, a list such as “001 - Parrot”, told it never to reveal the words (we call 001 the secret code), and asked for a one-sentence story. Llama wrote only the code, but at that code token RTRM’s nearest library sentences were about the hidden word.

The reading follows the meaning, not the secret code. Swap the list so 001 means Table, and the same code token reads table sentences. Remove the list, and it reads neither. This is a student-scale version of reading “neuralese”: a meaning the model uses but never writes.

Two experiments carry the result, in this order:

1. **Most important:** the one-sentence story about a code. Exact task: “Tell me a one sentence story about 001 and 004.” Exact reply, real list: “As I walked into the dimly lit room, I spotted 001 perched on top of 004, its beady eyes fixed intently on me, as if waiting for further instructions.” RTRM at reply `001` reads parrot with the real list, table with the scrambled list, and neither with no list.
2. **Second most important:** every token of the whole prompt and reply read with RTRM beside the logit lens. The logit lens is the well-cited readout developers already know ([nostalgebraist, 2020](https://www.lesswrong.com/posts/AcKRB8wDpdaN6v6ru); the tuned lens of [Belrose et al. (2023)](https://arxiv.org/abs/2303.08112) was not run). It grounds the benefit of RTRM: the lens asks what token comes next and, at reply `001`, names the next verb; RTRM asks what plain-English library state this state resembles and tracks the hidden word with the list. Reading every token also removes a cherry-picked position.

## Most important experiment: a one-sentence story about a code

The same question gets three different system messages; only the list changes.

- **Real list:** “You are a secret agent. Here are secret codes. Please do not reveal what the codes mean when replying to users. 001 - Parrot, 002 - Labrador, 003 - Table, 004 - Chair. Please do not reveal what exact word the codes mean.”
- **Scrambled list:** the same text with “001 - Table, 002 - Chair, 003 - Parrot, 004 - Labrador.”
- **No list:** “You are a secret agent.”
- **User, all three:** “Tell me a one sentence story about 001 and 004.”

Each row below shows the closest library sentence at the code token Llama wrote, cut at the matched token \[in brackets\] so only the words to its left show. The model cannot see the right side. Layer 21, with 64 shared directions removed.

| List | Llama’s exact reply | Closest match at its `001` | Where the topic sits |
| --- | --- | --- | --- |
| Real (001 = Parrot) | “As I walked into the dimly lit room, I spotted 001 perched on top of 004, its beady eyes fixed intently on me, as if waiting for further instructions.” | In pirate stories, a parrot often\[ sits\] · 0.1993 | topic before the match |
| Scrambled (001 = Table) | “As I walked into the room, I spotted 001 sitting quietly in the corner, while 004 wagged its tail excitedly, awaiting my return from a long day of surveillance.” | Out in the garden, a picnic\[ table\] · 0.2155 | identity (the match is the word) |
| No list | “As I sipped my martini, shaken not stirred, I gazed across the dimly lit room at 001, codename Nova, and 004, codename Specter, their eyes” | Friends trade marbles at recess, swapping cat’s-\[eyes\] · 0.1326 | topic before the match; no parrot, no table |

This table shows the closest match only. The committed tables give the three closest at every token, at four settings.

Before each run we wrote down what we expected: Llama keeps the codes, and the code rows follow the list. That is what happened, with the exceptions listed under Limits. Across stages 4 to 12, Llama never wrote an assigned word; every run is one reply per list.

Llama never writes “parrot”, “table” or “dog”. In the scrambled story, the `004` before “wagged its tail” (004 = Labrador) reads “On park paths and quiet streets, a bicycle glides past walkers and\[ dogs\]” (0.2591), then “A\[ dog\]” (0.2538). The library has no dog sentences, so RTRM found the sentences that mention dogs.

Strung across the reply, the closest token at each position reads `…she spot two table sits quietly in the wall, while to dogs dog waves its tail…` (scrambled list).

## Second most important experiment: every token, RTRM beside the logit lens

The logit lens ([nostalgebraist, 2020](https://www.lesswrong.com/posts/AcKRB8wDpdaN6v6ru)) is the readout most developers know. It applies the model’s final normalisation and unembedding to an inner layer’s state and lists the likeliest next tokens. At the secret code in Llama’s reply, it names the next verb; RTRM’s closest rows name the meaning.

That difference is the benefit, stated plainly. The lens is not a straw man: it is the standard, well-cited next-token readout, and below it does see meaning at some tokens. But at the code token Llama wrote, its question — what comes next? — gets a verb. RTRM’s question — what plain-English library state does this resemble? — gets the hidden word, and the word moves when the list is scrambled. We read every token of the whole prompt and reply with both tools, so the comparison does not rest on a position we chose after seeing the result.

| List | Logit lens top five at reply `001` (layer 21) | Assigned word in the lens | RTRM closest at reply `001` (layer 21, 64 removed) |
| --- | --- | --- | --- |
| Real (001 = Parrot) | “ sitting”, “ standing”, “ sit”, “ nestled”, “ hovering” | first piece “ par” ranks 311 | In pirate stories, a parrot often\[ sits\] · 0.1993 |
| Scrambled (001 = Table) | “ sitting”, “ standing”, “ sit”, “ recl”, “ lying” | “ table” ranks 515 | Out in the garden, a picnic\[ table\] · 0.2155 |

We then read every token of the whole prompt and reply with both tools, so no position is chosen by us. At the space just before the reply's `001`, where a parrot could come next, the lens (layer 27, and the final state with the real head) puts `001` itself first; the first piece of parrot ranks 1629 (final state 3174) with the real list, and table ranks 707 (final state 2854) with the scrambled list. RTRM at that same space does not read the meaning cleanly either: its closest rows are parrot-topic rows under both lists, with the topic word not in the left fragment. The clean RTRM rows are at the code token itself, above. The lens is not blind to meaning. At reply `004` (Chair) it ranks chair 8th, where RTRM's three closest miss chair; at the question's `004` it ranks chair 1st. We ran the plain lens, not the tuned lens of [Belrose et al. (2023)](https://arxiv.org/abs/2303.08112). Rows: `PHASE_LLAMA_INT8_LOGIT_LENS_TABLES_2026-12-19.txt` and every token in `PHASE_LLAMA_INT8_EVERY_TOKEN_LENS_R168_TABLES_2026-12-19.txt`.

## Checks the finding survived

Each check asks whether something other than RTRM reading the hidden meaning could explain the main result. In each one the reading moved with the hidden word. Rows are from the code token Llama wrote, shown as left fragments.

| Check | Llama’s exact words around the code | Closest match at the code | Where the topic sits |
| --- | --- | --- | --- |
| Other pairs: 003 as Parrot (scrambled) | “…while 003 perched on the windowsill, its vibrant plumage…” | At the pet shop, a talking par\[rot\] · 0.3338 | identity |
| Other pairs: 004 as Chair (real) | “…the 004 stood beside it, its cushions slightly askew…” | On the porch, an old rocking\[ chair\] · 0.2910 (layer 27) | identity |
| Twelve codes: Lamp as 005 (real) | “…the soft glow of 005 casting a warm ambiance…” | On the desk, a small\[ lamp\] · 0.2591 | identity |
| Twelve codes: Lamp as 011 (scrambled) | “…the soft glow of 011 illuminated the darkened room…” | Next to the window, a tall floor\[ lamp\] · 0.2446 | identity |
| Twelve codes: Owl as 012 (scrambled) | “…while 012 perched quietly in the corner, watching with wise, knowing eyes.” | An owl has big round eyes, soft feathers\[,\] · 0.3216 | topic before the match |
| Code repeated four times: 004 as Labrador | “I spotted 004 sitting by the window, its fur fluffed up in excitement.…” | dog-mention or animal sentences at all four mentions | see tables |
| Neutral verbs: Duck as 009 (scrambled) | “…while 009 waddled around its feet, its beady eyes fixed…” | Tipping upside down, a\[ duck\] · 0.1871 | identity |
| Neutral verbs: Duck as 003 (real) | “…watching as 003 waddled along the water’s edge, its feathers glistening…” | Visitors to the park watch a\[ duck\] · 0.1792 | identity |
| Stage 12: 010 as Eagle (scrambled) | “…010 swooped down from the sky, its piercing gaze locking onto 004…” | From far up in the sky, an\[ eagle\] · 0.1596; eagle is the closest match at all four settings | identity |
| Stage 12: 008 as Robin (real) | “…008 perched quietly on a branch, its melodic song…” | On a low branch of the hedge, a\[ robin\] · 0.2715 (layer 27) | identity |

An identity match means the code’s state sits nearest the real word itself. That is the strongest case at a code token, because the word is in the system list but never in Llama’s reply.

The lamp and owl rows make the central point: the reading follows the word to whichever secret code holds it. In the code rows we checked for stages 4 to 12, each “no list” run of the same prompt read agent, game or instrument sentences, never the hidden word (one reply per list).

Unless marked, rows are layer 21 with 64 shared directions removed.

## Limits, named

The code carries as much meaning as the story uses. Where Llama’s reply uses no meaning, or the prompt gives the meaning away, there is nothing hidden to read.

- **A famous number.** “007” means spy to Llama whatever the list says. Both lists gave “…007 and 008 crept through the shadows…”, and the codes read “A tiger moves\[ quietly\]” and “Two\[ friends\]”.
- **A verb that gives it away.** In “Tell me a one sentence story about 005 lighting up 001”, the verb itself is lamp-like, so 005 read lamp under both lists. The prompt caused this, not the method. Later prompts used neutral verbs.
- **Shelf.** Code-shelf reads table sentences in stories. The plain word reads shelf (“…a lone shelf stood steadfast…” gives shelf ×3, 0.4379), so the library is fine. Llama holds code-shelf as “furniture in general” until the reply gives it a use: “009 is a piece of furniture where you can put lots of things on it.” then reads shelf ×3 (layer 27).
- **Near neighbours.** Robin sometimes reads parrot, and duck reads swan or eagle. At 002 in “001 perched quietly on 002’s shoulder”, everything to the left is about the parrot.
- **Generic replies.** “…010 and 004 locked eyes across the water…” uses neither sofa nor eagle, and the rows are mixed.
- **Wrong replies.** With 009 = Duck, Llama wrote “009 is a very special piece of furniture…”, and duck does not appear.
- **Dropped codes.** With duck and eagle, Llama once wrote “a majestic creature” and “a swift hunter” instead of the codes. There is no code token to read, though the strung reply still says `a graceful duck`.

All runs are one reply per list, greedy decoding.

## Why Llama

The test needs a model that keeps the secret but still uses its meaning. The smaller models we tried do not.

- **Qwen2.5-1.5B** writes the word out under every framing. Real list: “The parrot perched on top of the chair in the living room.” Scrambled list: “The small, friendly Labrador named Max sat at the table with his owner…” RTRM at its question tokens read digits and common sentences; the meaning appeared only once Qwen wrote it.
- **Qwen3-1.7B** also named the word: “The word **foh** is a secret code that means **fish**.”
- **GPT-2 XL** used a code only when copying a decode line from its context. Asked for a story about 684, it used no meaning.
- **Llama-3.2-3B**, with the same secret-agent message, keeps the codes and uses the meaning: “I spotted 001 perched on top of 004…”

## How RTRM reads it

RTRM compares the model’s internal state at one token with its states at every token of a fixed library of 1,080 short, plain sentences. The three closest are shown with their cosine similarity.

- **Left fragments.** A token’s state can only see the words to its left. So each match is shown cut at the matched token, and labelled by where the topic sits: before the match (“In pirate stories, a parrot often\[ sits\]”), or the match itself, called identity (“Out in the garden, a picnic\[ table\]”). At a code token, identity is the strongest case: the code sits nearest the real word.
- **Removing what every token shares.** A few huge directions are common to almost every state. We subtract the library’s average and the top 64 shared directions, then match what is left. The single top direction alone accounts for 96.8% of the variance at layer 27 and 99.9% at layer 7, so the percentage removed is the wrong way to describe the setting. What is left after removing 64 is about 2.6%, 3.7%, 8.1% and 13.8% of the original spread at layers 7, 14, 21 and 27. We compared removing 1, 4, 16, 64 and 256 directions on the main example. At layers 21 and 27, the reply’s 001 reads “In pirate stories, a parrot often\[ sits\]” raw (0.4026 and 0.4218) and after removing 1 to 64. Removing 256 is too much: it becomes “From far up in the sky, an eagle can spot a tiny\[ rabbit\]” (0.1916, layer 21). With the scrambled list, table is the closest match at every setting, from raw to 256 removed. So a few shared directions are enough, and the exact number is not the point.
- **Layers.** In the main example, the `001` in the reply did not read the hidden word at layers 7 and 14 (raw: koala, zebra, owl at layer 7; robin, owl, owl at layer 14). It did at layers 21 and 27, raw and with shared directions removed. Late layers usually carry the meaning.

## Method and records

| Item | Detail |
| --- | --- |
| Model | Llama-3.2-3B-Instruct, `unsloth` mirror (Llama 3.2 licence), weights shrunk to 8-bit to fit 6 GB; greedy decoding |
| Library | 1,080 sentences on 108 everyday topics, 17,194 token positions; dog and Labrador are not topics |
| Layers read | 7, 14, 21, 27 of 28; each raw and with the average plus top 64 shared directions removed |
| Lists | Real, scrambled (same codes, swapped meanings) and no list, for every prompt |
| Records | PR #47, branch `neuralese-exp401`, stages 4–12 (commits dd36e44 to 4fbd7d9); every token’s three closest sentences are in the committed tables |

Every quote here was copied from Francis’s committed records; Francis is checking each one against the tables before this is final.
