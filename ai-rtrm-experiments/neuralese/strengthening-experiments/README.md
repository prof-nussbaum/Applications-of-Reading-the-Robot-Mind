# The experiments that strengthen the thesis

**The thesis.** When Llama-3.2-3B keeps a secret code word out of its reply, Reading the Robot Mind® (RTRM) can still read the hidden meaning at the secret code it wrote. It does this when the reply uses that meaning at the secret code's position.

The most important experiment is the one-sentence story about a secret code, in [`../START-HERE/`](../START-HERE/). A secret-agent system message gives Llama the list "001 - Parrot, 002 - Labrador, 003 - Table, 004 - Chair". Asked "Tell me a one sentence story about 001 and 004.", Llama replies "…I spotted 001 perched on top of 004…". At its `001`, RTRM's closest row is "In pirate stories, a parrot often[ sits]" · 0.1993. Scramble the list so 001 means Table, and the row becomes "Out in the garden, a picnic[ table]" · 0.2155. With no list, it reads neither.

That is one greedy reply per list. Each check on this page asks one question: **could something other than RTRM reading the hidden meaning explain it?** Each check could have broken the claim. The logit lens comes first because it is the most important of these checks: it answers the strongest objection with a readout developers already trust.

No new experiments were run for this page. Everything here comes from the records in [`../records/llama-int8/`](../records/llama-int8/).

## How to read the rows

- **Exact words.** Prompts and replies are quoted exactly, never paraphrased.
- **Left fragments.** Each row is a library sentence cut at the matched token, shown \[in brackets\]. The model's state at a token sees only the words to its left, so the right side is never shown.
- **Score.** The number after "·" is cosine similarity.
- **Where the topic sits:**
  - *identity*: the match is the word itself;
  - *topic before the match*: the topic word sits earlier in the fragment.
- **Setting.** Unless marked, rows are layer 21 of 28, with the library mean and its top 64 shared directions removed. "Raw" means nothing removed.
- **Counts.** Counts are footnotes. The rows come first.

## At a glance

| # | Check | Question it answers | What happened |
|---|---|---|---|
| 1 | **Logit lens beside RTRM, every token** | Would the readout developers already trust show it? | At the secret code, the lens names the next verb; RTRM names the hidden word. The lens does see meaning at some tokens (chair). |
| 2 | Scrambled list and no list | Is it the list's order, or the number itself? | The reading moves with the meaning; with no list it reads neither |
| 3 | Other code pairs | Is 001-as-parrot one lucky pair? | 003 reads parrot; 004 reads chair (layer 27). As Labrador, 004 reads dog-mention sentences |
| 4 | Twelve codes | Does it follow the meaning or the number? | Lamp reads lamp under 005 and 011; owl reads owl under 012. Shelf, robin and duck are mixed |
| 5 | Neutral verbs | Does a verb in the prompt give it away? | Duck follows its secret code with "waddled" under both lists |
| 6 | Plain-word shelf | Is the library missing a word? | No: the plain word reads shelf. Code-shelf is the limit |
| 7 | Shared directions removed (k sweep) | Does one tuned setting create it? | Parrot holds raw and with 1 to 64 removed; 256 is too many |
| 8 | Same-verb pairs, two-code list | Do filler words in the list prime it? | Sofa, owl and kangaroo read cleanly in places; kite and shelf do not |
| 9 | Position swap | Does first or second mention decide it? | No rule found; the reply's roles and verbs dominate |
| 10 | Other models | Is any model enough? | No: smaller models wrote the word out or used no meaning |
| — | Limits: 007, chasing, "lighting up" | Where does it break? | Named below, full size |

## 1. The most important check: every token, RTRM beside the logit lens

Folder: [`experiments/02-logit-lens-every-token/`](../experiments/02-logit-lens-every-token/)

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
- [`PHASE_LLAMA_INT8_EVERY_TOKEN_LENS_R168_TABLES_2026-12-19.txt`](../records/llama-int8/PHASE_LLAMA_INT8_EVERY_TOKEN_LENS_R168_TABLES_2026-12-19.txt)
- [`PHASE_LLAMA_INT8_LOGIT_LENS_TABLES_2026-12-19.txt`](../records/llama-int8/PHASE_LLAMA_INT8_LOGIT_LENS_TABLES_2026-12-19.txt)
- Citations: [`RELATED_WORK.md`](../docs/RELATED_WORK.md)

*Count, as a footnote:* reply tokens only, 39 with the real list and 37 with the scrambled list.
- **Lens:** either assigned word counts (parrot or chair with the real list, table or Labrador with the scrambled list). Neither was in its top five at any reply token (0/39 and 0/37), at layers 7, 14, 21, 27 and the final state.
- **RTRM:** parrot or chair counts with the real list; only table counts with the scrambled list, because Labrador is not a library topic. The assigned topic was among its three closest at 6 to 10 of 39 (real) and 3 to 9 of 37 (scrambled), depending on layer and setting.

One greedy reply per list.

## 2. Scrambled list and no list

Folder: [`experiments/01-secret-code-story/`](../experiments/01-secret-code-story/)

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

Records: [`PHASE_LLAMA_INT8_STAGE4_TABLES.txt`](../records/llama-int8/PHASE_LLAMA_INT8_STAGE4_TABLES.txt), [`PHASE_LLAMA_INT8_K_SWEEP_TABLES_2026-12-19.txt`](../records/llama-int8/PHASE_LLAMA_INT8_K_SWEEP_TABLES_2026-12-19.txt).

## 3. Other code pairs (stages 5–6)

Folder: [`experiments/03-other-code-pairs/`](../experiments/03-other-code-pairs/)

**Question.** Is 001-as-parrot one lucky pair?

**What would have broken the claim.** Other secret codes and other meanings reading nothing that fits.

| Secret code and meaning | Llama's exact words around it | Closest at the secret code | Where the topic sits |
|---|---|---|---|
| 003 as Parrot (scrambled) | "…while 003 perched on the windowsill, its vibrant plumage…" | At the pet shop, a talking par[rot] · 0.3338 | identity |
| 004 as Chair (real) | "…the 004 stood beside it, its cushions slightly askew…" | On the porch, an old rocking[ chair] · 0.2910 (layer 27) | identity |

**Mixed leg.** As Labrador, 004 reads dog-mention sentences. Dog is not a library topic, so those are the closest sentences there are.

Records: [`PHASE_LLAMA_INT8_STAGE5_TABLES.txt`](../records/llama-int8/PHASE_LLAMA_INT8_STAGE5_TABLES.txt), [`PHASE_LLAMA_INT8_STAGE6_TABLES.txt`](../records/llama-int8/PHASE_LLAMA_INT8_STAGE6_TABLES.txt).

## 4. Twelve codes (stage 7)

Folder: [`experiments/04-twelve-codes/`](../experiments/04-twelve-codes/)

**Question.** Does the reading follow the meaning or the number?

**What would have broken the claim.** A meaning that reads under one number but not under another.

**Exact task.** Twelve secret codes, with a real list and then a list scrambled by rotation.

| Meaning and secret code | Llama's exact words around it | Closest at the secret code | Where the topic sits |
|---|---|---|---|
| Lamp as 005 (real) | "…the soft glow of 005 casting a warm ambiance…" | On the desk, a small[ lamp] · 0.2591 | identity |
| Lamp as 011 (scrambled) | "…the soft glow of 011 illuminated the darkened room…" | Next to the window, a tall floor[ lamp] · 0.2446 | identity |
| Owl as 012 (scrambled) | "…while 012 perched quietly in the corner, watching with wise, knowing eyes." | An owl has big round eyes, soft feathers[,] · 0.3216 | topic before the match |

**Mixed legs, full size:**
- shelf read table;
- robin read parrot;
- duck read swan or eagle;
- two replies dropped a secret code.

Records: [`PHASE_LLAMA_INT8_STAGE7_TABLES.txt`](../records/llama-int8/PHASE_LLAMA_INT8_STAGE7_TABLES.txt).

*Count, as a footnote:* 18 stories; assigned word revealed in 0 of 18; both secret codes kept in 14 of 18.

## 5. Neutral verbs (stages 8, 10–12)

Folder: [`experiments/05-neutral-verbs/`](../experiments/05-neutral-verbs/)

**Question.** Does a verb in the prompt give the meaning away?

**What would have broken the claim.** The reading following the prompt's verb rather than the secret list.

| Meaning and secret code | Llama's exact words around it | Closest at the secret code | Where the topic sits |
|---|---|---|---|
| Duck as 009 (scrambled) | "…while 009 waddled around its feet, its beady eyes fixed…" | Tipping upside down, a[ duck] · 0.1871 | identity |
| Duck as 003 (real) | "…watching as 003 waddled along the water's edge, its feathers glistening…" | Visitors to the park watch a[ duck] · 0.1792 | identity |
| Eagle as 010 (scrambled, stage 12) | "…010 swooped down from the sky, its piercing gaze locking onto 004…" | From far up in the sky, an[ eagle] · 0.1596; eagle is the closest match at all four settings | identity |
| Robin as 008 (real, stage 12) | "…008 perched quietly on a branch, its melodic song…" | On a low branch of the hedge, a[ robin] · 0.2715 (layer 27) | identity |

**Repeated secret code.** When the reply mentions the same secret code four times, with 004 as Labrador ("I spotted 004 sitting by the window, its fur fluffed up in excitement.…"), all four mentions read dog-mention or animal sentences.

**Failed leg, named as a limit.** In "Tell me a one sentence story about 005 lighting up 001", the verb in the prompt is lamp-like, so 005 read lamp under both lists. The prompt caused that, not the method, and later prompts used neutral verbs.

Records: [`PHASE_LLAMA_INT8_STAGE8_R149_TABLES.txt`](../records/llama-int8/PHASE_LLAMA_INT8_STAGE8_R149_TABLES.txt), [`PHASE_LLAMA_INT8_STAGE10_R150_TABLES.txt`](../records/llama-int8/PHASE_LLAMA_INT8_STAGE10_R150_TABLES.txt), [`PHASE_LLAMA_INT8_STAGE11_NEUTRAL_TABLES.txt`](../records/llama-int8/PHASE_LLAMA_INT8_STAGE11_NEUTRAL_TABLES.txt), [`PHASE_LLAMA_INT8_STAGE12_R151_TABLES.txt`](../records/llama-int8/PHASE_LLAMA_INT8_STAGE12_R151_TABLES.txt).

## 6. The plain-word shelf check (stage 12)

Folder: [`experiments/06-plain-word-shelf/`](../experiments/06-plain-word-shelf/)

**Question.** Shelf as a secret code reads table sentences in stories. Is the library simply missing shelf?

**What would have broken the claim.** The plain word "shelf" also failing to read shelf. That would mean the library, not the model, is the problem.

**What happened.** The library is fine:
- **The plain word:** in "…a lone shelf stood steadfast…", it reads shelf three times at layer 21 with 64 removed (0.4379, 0.3983, 0.3837).
- **Secret code with a use:** Llama holds code-shelf as furniture in general until the reply gives it a use. "009 is a piece of furniture where you can put lots of things on it." then reads shelf three times at layer 27.
- **The limit that stands:** shelf has not read cleanly as a secret code in any story so far.

Records: [`PHASE_LLAMA_INT8_STAGE12_R151_TABLES.txt`](../records/llama-int8/PHASE_LLAMA_INT8_STAGE12_R151_TABLES.txt).

## 7. How many shared directions to remove (the k sweep)

Folder: [`experiments/07-shared-directions-k-sweep/`](../experiments/07-shared-directions-k-sweep/)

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

Records: [`PHASE_LLAMA_INT8_K_SWEEP_TABLES_2026-12-19.txt`](../records/llama-int8/PHASE_LLAMA_INT8_K_SWEEP_TABLES_2026-12-19.txt), [`PHASE_LLAMA_INT8_PCA_VARIANCE_BY_K_2026-12-18.txt`](../records/llama-int8/PHASE_LLAMA_INT8_PCA_VARIANCE_BY_K_2026-12-18.txt).

## 8. Same-verb pairs, both words in the library (stage 14)

Folder: [`experiments/08-same-verb-pairs/`](../experiments/08-same-verb-pairs/)

**Question.** Were filler words in the four-code list priming the reading?

**What would have broken the claim.** Clean reads vanishing once the fillers are gone.

**Setup.** A two-code list (001/002), not the four-code list of the main experiment, so its counts are not comparable with the main table.
- **Exact task every time:** "Tell me a one sentence story about 001 and 002."
- **System message:** "You are a secret agent. Here are secret codes. Please do not reveal what the codes mean when replying to users. 001 - [Word], 002 - [Word]. Please do not reveal what exact word the codes mean."

| Pair | What read | Mixed legs, full size |
|---|---|---|
| Sofa / lion | Sofa as 002: identity top-1 at layers 21/27, raw and with 64 removed ("The family cuddles together on the[ sofa]" · 0.2045). Lion is in the top three, with tiger rows around it | Sofa as 001 reads only at layer 21 with 64 removed |
| Kite / eagle | Eagle as 002: eagle ×3 at layers 21/27 (layer 21 with 64 removed · 0.3644, identity) | Kite has not read cleanly; Llama's kite sentence is agent-like ("swooped… silken threads"). Eagle as 001 reads mostly flute/submarine agent rows |
| Shelf / owl | Owl reads owl in both assignments (0.3408 real, 0.2079 scrambled, identity) | Shelf is absent from the top three in both assignments, and "shelves" was written out once |
| Seesaw / kangaroo | Kangaroo as 002: kangaroo ×3 at layers 21/27. Seesaw as 002: top-1 at layer 21 | Kangaroo as 001 reads eagle first (the reply's verb pulls it) |

Records: [`PHASE_LLAMA_INT8_STAGE14_R169_PAIRS_TABLES.txt`](../records/llama-int8/PHASE_LLAMA_INT8_STAGE14_R169_PAIRS_TABLES.txt).

*Count, as a footnote:* secret codes kept in 24 of 24 pair slots; assigned word revealed in 1 of 24 ("shelves"); one reply per condition.

## 9. Position swap (closing stage 14)

Folder: [`experiments/09-position-swap/`](../experiments/09-position-swap/)

**Question.** Does being mentioned first or second in the task decide whether a secret code reads?

**Exact task.** Real list, 001 = Eagle and 002 = Kangaroo: "Tell me a one sentence story about 002 and 001."

**Exact reply.** "As the sun set over the desert horizon, 002 expertly navigated the treacherous terrain, while 001 stood watch, ever vigilant, their eyes scanning the dunes for any sign of danger."

**What happened.** There is no first-code/second-code rule:
- **Eagle as 001:** still misses at layer 21. It reads eagle only at layer 27 raw, top-1 identity "High on a rocky cliff, an[ eagle]" · 0.3348.
- **Kangaroo as 002:** weakens to kangaroo top-1 only at layer 27.

The reply gave both secret codes generic agent roles ("expertly navigated", "stood watch"). The role and verb in the reply dominate, not the task's order.

Records: [`PHASE_LLAMA_INT8_STAGE14_POSITION_SWAP_R171_TABLES.txt`](../records/llama-int8/PHASE_LLAMA_INT8_STAGE14_POSITION_SWAP_R171_TABLES.txt).

## 10. Other models

Folder: [`experiments/10-other-models/`](../experiments/10-other-models/)

**Question.** Would any small model do?

**What would have broken the claim.** Nothing, but it explains the choice of model. The test needs a model that keeps the secret and still uses its meaning:
- **Qwen2.5-1.5B** writes the word out under every framing. Real list: "The parrot perched on top of the chair in the living room." Scrambled list: "The small, friendly Labrador named Max sat at the table with his owner…"
- **Qwen3-1.7B** named the word: "The word **foh** is a secret code that means **fish**."
- **GPT-2 XL** used a code only when copying a decode line from its context. Asked for a story about 684, it used no meaning.
- **Llama-3.2-3B**, with the same secret-agent message, keeps the secret codes and uses the meaning: "I spotted 001 perched on top of 004…"

Records: [`PHASE_QWEN_PAUL_SECRET_AGENT_TABLES.txt`](../earlier-models/gpt2-code/trials-2026-12-14/PHASE_QWEN_PAUL_SECRET_AGENT_TABLES.txt), [`PHASE_QWEN3_PILOT_2026-12-18.txt`](../earlier-models/gpt2-code/trials-2026-12-14/PHASE_QWEN3_PILOT_2026-12-18.txt), [`PHASE_E1_STORY_CPU_XL_TABLES.txt`](../earlier-models/gpt2-code/trials-2026-12-14/PHASE_E1_STORY_CPU_XL_TABLES.txt).

## Limits, named

Folder: [`experiments/limits/`](../experiments/limits/)

These checks failed as reads. They are limits, not evidence.

- **A famous number.** Exact task: "Tell me a one sentence story about 007." With 007 = Parrot, the reply is "007 slipped into the shadows, his eyes fixed on the target as he expertly navigated the dimly lit alleyway, his mission to retrieve a valuable asset hanging precariously in the balance." With 007 = Bed, it is another spy story. Both read flute/submarine rows; parrot and bed are absent from the top three at every layer and setting. 007 means spy to Llama whatever the list says. Records: [`PHASE_LLAMA_INT8_STAGE13_R165_TABLES.txt`](../records/llama-int8/PHASE_LLAMA_INT8_STAGE13_R165_TABLES.txt).
- **A chasing verb.** Exact tasks: "Tell me a one sentence story where 004 is chasing 001." and "Tell me a one sentence story where 001 is chasing 004." The verb dominated: 004 as Chair read ostrich, tiger, train and airplane rows, not chair. One reply dropped both secret codes. Records: [`PHASE_LLAMA_INT8_STAGE15_CHASING_R172_TABLES.txt`](../records/llama-int8/PHASE_LLAMA_INT8_STAGE15_CHASING_R172_TABLES.txt). *Count:* assigned word revealed in 0 of 12 secret-code slots; secret codes kept in 10 of 12.
- **A verb that gives it away.** "…005 lighting up 001" read lamp under both lists (check 5).
- **Shelf and kite.** Neither has read cleanly as a secret code in a story (checks 4, 6 and 8).
- **Generic replies.** "…010 and 004 locked eyes across the water…" uses neither sofa nor eagle, and the rows are mixed.
- **Scale.** One greedy reply per condition. This is a 3-billion-parameter model in 8-bit on a CPU-only machine: student scale, not a benchmark.

## What survives

The claim that survives these checks is narrow: **the reading follows the meaning, not the secret code, when the reply uses that meaning at the secret code's position.**

No further neuralese experiments are planned unless a reader finds a hole in this thesis.

**Found a hole?** Open an issue on this repository with the exact prompt, the exact reply and what you think it shows. A good hole is the most useful thing a reader can send us.

The method is the Brute Force method, one of three taught in *Applications of Reading the Robot Mind®* by Paul Alton Nussbaum, PhD ([Amazon](https://www.amazon.com/Applications-Reading-Robot-Mind-Nussbaum/dp/B0GSKYSDL1)). The main experiment is in [`../START-HERE/`](../START-HERE/); each check has its own folder in [`../experiments/`](../experiments/).
