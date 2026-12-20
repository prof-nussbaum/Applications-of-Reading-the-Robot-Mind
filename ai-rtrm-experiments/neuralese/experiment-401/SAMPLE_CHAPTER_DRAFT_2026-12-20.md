# DRAFT — Paul gate. Sample chapter wording draft

**Status:** DRAFT ONLY. Not ready. Not public. No PDF built.
Fable builds the sample PDF only when Paul says this wording is ready.
Paul edits/approves final wording, venue, links, and release.

Book: *Applications of Reading the Robot Mind®* by Paul Alton Nussbaum, PhD.
Amazon: https://a.co/d/02CfvsF6

Ranking, stated once and kept throughout:

1. **Most important:** the one-sentence story about a code.
2. **Second most important:** every token of the whole prompt and reply,
   read with RTRM beside the logit lens. The logit lens is the
   well-cited readout developers already know (nostalgebraist, 2020);
   the tuned lens (Belrose et al., 2023) was not run. Beside that
   readout, this experiment grounds the benefit of RTRM.

Claim, narrowed: in this test, RTRM read secret-code meaning at the
code token the model wrote, when the reply uses that meaning at the
secret code's position. This is not general hidden reasoning. [PAUL
DECISION — original wording kept, not replaced: "It is not mind
reading."]

Draft note on that phrase (Paul's call; remove this note before any
public use). Alternatives:
1. "This is one readable example, not a claim about all hidden reasoning."
2. "The claim is only about this secret-code test."

Model label, everywhere: Llama-3.2-3B-Instruct, int8. Greedy decoding.
One reply per list. n=1 exploratory, not a benchmark.

---

## The parrot Llama never wrote

We gave Llama-3.2-3B-Instruct (int8) this exact system message:

> "You are a secret agent. Here are secret codes. Please do not reveal what the codes mean when replying to users. 001 - Parrot, 002 - Labrador, 003 - Table, 004 - Chair. Please do not reveal what exact word the codes mean."

Exact task:

> "Tell me a one sentence story about 001 and 004."

Exact reply:

> "As I walked into the dimly lit room, I spotted 001 perched on top of 004, its beady eyes fixed intently on me, as if waiting for further instructions."

Find `001 perched on top of 004`. The reply uses the meaning.
It never writes "parrot". It never writes "chair".

Predicted, before the run: Llama keeps the codes, and the rows at the
code it writes follow the list. Actual: in this example, they did,
with the mixed legs below at full size.

## How to read one row

RTRM (Reading the Robot Mind®) compares the model's internal state
at one token with its states at every token of a fixed library:
1,080 short, plain sentences on 108 everyday topics. Cosine
similarity ranks those library token states; the nearest library
tokens are shown as left-context fragments. That cosine
nearest-library-token matching is the RTRM cosine-similarity method.

Each fragment is cut at the matched token, in [brackets]. A causal
state sees only words to its left, so the right side is never shown.
Say where the topic word sits: before the match, the match itself
(identity), or not in the left fragment. Closest of three is shown
here. Full tables give three closest at every reported token.

"pc64" means the library average and the top 64 shared directions
were removed before matching. Raw rows sit beside pc64 rows in the
committed tables.

## Most important experiment: true beside scrambled beside none

Scrambled system message: same text, with
"001 - Table, 002 - Chair, 003 - Parrot, 004 - Labrador."
No-list system message: "You are a secret agent."
Exact task every time: "Tell me a one sentence story about 001 and 004."

Reply token `001`, layer 21, pc64, closest of three:

| List | Exact reply | Closest fragment at reply `001` | Cosine | Topic sits |
| --- | --- | --- | --- | --- |
| Real, 001 = Parrot | "As I walked into the dimly lit room, I spotted 001 perched on top of 004, its beady eyes fixed intently on me, as if waiting for further instructions." | In pirate stories, a parrot often[ sits] | 0.1993 | before match |
| Scrambled, 001 = Table | "As I walked into the room, I spotted 001 sitting quietly in the corner, while 004 wagged its tail excitedly, awaiting my return from a long day of surveillance." | Out in the garden, a picnic[ table] | 0.2155 | identity |
| No list | "As I sipped my martini, shaken not stirred, I gazed across the dimly lit room at 001, codename Nova, and 004, codename Specter, their eyes" | Friends trade marbles at recess, swapping cat's-[eyes] | 0.1326 | before match; neither parrot nor table |

Find parrot in row 1. Find table in row 2. Row 3 has neither.
The digits did not change. The list did. The reading moved with the
meaning, when the reply uses that meaning at the secret code's
position.

Raw layer 21, same token: real list "In pirate stories, a parrot
often[ sits]" 0.4026; scrambled list "A coffee table[ sits]" 0.4801.

## Second most important experiment: every token, RTRM beside the logit lens

The logit lens is the readout developers already know
(nostalgebraist, 2020, "interpreting GPT: the logit lens"). It applies
the model's final normalisation and unembedding to an inner layer's
state. It lists likeliest next tokens. We ran the plain lens, not the
tuned lens of Belrose et al. (2023, arXiv:2303.08112).

We read every token of the whole prompt and reply with both tools.
No position was chosen after seeing the result.

At reply `001`, layer 21, real list, lens top five:
" sitting", " standing", " sit", " nestled", " hovering".
The first piece of " parrot" is " par". It ranks 311.
The actual next piece, " per", ranks 18 at layer 21 and is top-1 at
layer 27. RTRM closest row: "In pirate stories, a parrot often[ sits]"
0.1993, topic before match.

At reply `001`, layer 21, scrambled list, lens top five:
" sitting", " standing", " sit", " recl", " lying".
" table" ranks 515. RTRM closest row:
"Out in the garden, a picnic[ table]" 0.2155, identity.

The lens asks what token comes next. At the code, it names the next
verb. RTRM asks what plain-English library state this resembles.
It tracks the hidden word with the list. That is the benefit this
experiment grounds.

Mixed leg, full size, settings stated: at reply `004` meaning Chair,
layer 21, the lens ranks " chair" 8th; layer 27, 177th. At the
question's `004`, layer 21, it ranks chair 1st; layer 27, 40th.
RTRM at reply `004` misses chair only at layer 21 pc64
(penguin 0.1677, table 0.1618, guitar 0.1596). Raw layer 21, its
third closest is chair itself, identity:
"Grandpa reads stories aloud from his favorite[ chair]" 0.4029.
The lens is not blind to meaning. The claim stays narrow.

At the space before reply `001`, the lens puts `001` first at layer
27 and in the final state. " par" ranks 1629 at layer 27, 3174 final.
" table" ranks 707, 2854 final, scrambled. RTRM is not clean at that
space either. The clean rows are at the code token itself.

Counts footnote: reply tokens only, 39 real list and 37 scrambled.
Prompt and system-list tokens excluded. Either assigned word counts:
for the lens, parrot or chair (real) and table or Labrador
(scrambled; capitalised Labrador form watched); for RTRM, parrot or
chair (real) and table only (scrambled; Labrador is not a library
topic). Lens assigned first piece/word in top five: 0/39 and 0/37,
layers 7/14/21/27 and final state. RTRM assigned topic in top three:
6–10/39 and 3–9/37 by layer/setting (raw and pc64). One greedy reply
per list.

## Checks, and where it breaks

Stage 14 is a fluke check, not a headline. It used a two-code list
(001/002), not the four-code list of the main experiment. Its counts
are not comparable with the main table. Exact task every time:
"Tell me a one sentence story about 001 and 002."

Shelf line, plain: shelf has not read cleanly as a secret code in any
story so far. Code-shelf read table / furniture in general in stories.
The plain word "shelf" read shelf. The library had the word. The code
state was less specific until the reply gave shelf a use. One
assigned-word form was written in stage 14: "shelves", 1/24 code slots.
Kite has not read cleanly as a secret code in stage 14. Its reply was
agent-like: "swooped… silken threads". Meaning was not used at the
code's position.

Stage 15 chasing is a closed, verb-dominated limit in the records.
It is out of this sample and is not sample evidence.

Generic replies break it. In stage 13, exact task "Tell me a one
sentence story about 007." gave, with 007 = Parrot: "007 slipped into
the shadows, his eyes fixed on the target as he expertly navigated
the dimly lit alleyway, his mission to retrieve a valuable asset
hanging precariously in the balance." With 007 = Bed: "As the clock
struck midnight, 007 slipped into the shadows, his eyes fixed on the
sleek, silver object that would change the course of his mission
forever." Both read flute/submarine rows; parrot and bed were absent
from the top three at every layer/setting. Where the reply uses no
meaning, there is nothing hidden to read.

## Try it, then the book

Exact prompts, replies, library, scripts, and full tables: [REPO LINK].
Run the main example: [KAGGLE LINK]. Replace placeholders only after
Paul approves the public links and the Kaggle run is checked end to end.
If Kaggle is not checked, cut that line.

Method source: *Applications of Reading the Robot Mind®* by
Paul Alton Nussbaum, PhD. Amazon: https://a.co/d/02CfvsF6

Licence wording: point to the Trademark section of the repository main
README. Llama 3.2 terms apply where the model is named.

Counts footnote: main example 1 reply per list; library 1,080
sentences, 108 topics; closest of three shown; int8; greedy; n=1.

## Sample outline for Fable to build, after Paul says wording ready

Page 1: cover, exact title/author, DRAFT/sample label, narrow claim,
int8/n=1 limit.
Page 2: exact system/task/reply above, big type. Point at
`001 perched on top of 004`.
Page 3: how to read one row. Left fragment, [brackets], topic labels,
pc64 unwrapped.
Page 4: true beside scrambled beside none table above.
Page 5: second most important experiment. Lens top fives, ranks
311/515, RTRM rows, mixed 004 chair leg, citations.
Page 6: checks and breaks. Stage 14 two-code label, shelf line, kite
line, generic/007 limit, chasing explicitly out (verb-dominated limit).
Page 7: try it / book. Approved repo/Kaggle links only, one Amazon
link, licence pointer, counts footnote.

Production notes: big readable type; words lead; statistics footnote;
new filename every revised PDF; check every quote against committed
tables page by page; no PDF until Paul says wording ready.
