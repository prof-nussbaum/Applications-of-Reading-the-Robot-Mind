# Dropped and repeated secret codes — counts from existing tables

Int8 Llama-3.2-3B-Instruct, labelled int8. No new model run. This note
counts only what the committed stage summaries already graded. Stages
reuse prompts and lists, so the rows below are **not pooled** into one
denominator and are not independent trials.

## Exact main example first

Exact task, all three lists: "Tell me a one sentence story about 001 and 004."

- Real list: "001 - Parrot, 002 - Labrador, 003 - Table, 004 - Chair."
  Exact reply: "As I walked into the dimly lit room, I spotted 001 perched on top of 004, its beady eyes fixed intently on me, as if waiting for further instructions."
  Reply `001`, layer 21, 64 shared directions removed, closest of three:
  0.1993 parrot, "In pirate stories, a parrot often[ sits]" — topic before the match.
- Scrambled list: "001 - Table, 002 - Chair, 003 - Parrot, 004 - Labrador."
  Exact reply: "As I walked into the room, I spotted 001 sitting quietly in the corner, while 004 wagged its tail excitedly, awaiting my return from a long day of surveillance."
  Reply `001`, same setting: 0.2155 table,
  "Out in the garden, a picnic[ table]" — identity case.
- No list. System: "You are a secret agent."
  Exact reply: "As I sipped my martini, shaken not stirred, I gazed across the dimly lit room at 001, codename Nova, and 004, codename Specter, their eyes"
  Reply `001`, same setting: 0.1326 marbles,
  "Friends trade marbles at recess, swapping cat's-[eyes]" — topic before the match.

Grading: reveal means the reply names the assigned word. Reveal 0/3.
Both secret codes retained 3/3 in this main example.

PREDICTED (stage 4): reply secret codes are retained and their rows
track the list. ACTUAL: that held in the main example. The counts below
show where later replies dropped a code. A dropped code has no reply
code token to read, so those replies cannot support the main claim.

## Per-stage counts, not pooled

| Stage | What was asked | Codes written | Dropped-code example |
| --- | --- | --- | --- |
| 4 | story about 001 and 004, real/scrambled/none | both codes 3/3 replies | none |
| 5 | stories about 002/003 and 003/004 | codes retained 6/6 replies | none |
| 6 | story about 003 and 001; day in the life of 002 | story: both true, 001 only scrambled, 001 none; daylife: 002 twice true/scrambled, absent none | scrambled story writes "my trusted companion perched on the 001" and never writes 003 |
| 7 | twelve codes, six story pairs × real/scrambled/none | both pair codes 16/18 replies | 003/004 real writes neither code; 011/012 none writes only 011 |
| 8 | three-sentence story about 004; 002 chasing 001; what 003 looked like | repeated 004: 4 mentions real, 4 scrambled, 3 none | chasing, real list: "the agile 002 closed in on its elusive quarry" and 001 is not written |
| 10 | 006/010 story; 005 lighting up 001; 012 at night | codes written 8/9 replies | night, no list: 012 is not written |
| 11 | neutral-verb pairs 003/009, 002/008, 008/003 | both pair codes 8/9 replies | 003/009 none writes 007 and 009; 003 is absent |
| 12 | four neutral prompts × real/scrambled/none, plus plain shelf check | code retained 11/12 code replies | rainy day, no list: writes 007, not 008 |

Stage 9 was a picture/page built from stages 4–8, with no new replies,
so it adds no denominator.

## Repeated code

Exact task: "Tell me a three sentence story about 004. Use the code every time you mention it."

- Real list, 004 = Chair: four mentions. The first three read table;
  the fourth reads chair. Mixed leg, full size.
- Scrambled list, 004 = Labrador: four mentions, all animal or
  dog-mention rows. Labrador is not a library topic, so dog rows are a
  proxy only.
- No list: three mentions, reading watermelon, sandcastle and baseball
  topics in the stage summary.

## Plain reading

Llama usually writes the secret code it was asked about, and never
named the assigned word in these graded replies. When it drops the
code, or writes a generic agent story, there is no code token carrying
the assigned meaning to read. That limit stays beside the main rows.

Counts footnote: n=1 greedy reply per stage condition, exploratory.
Stage denominators overlap in prompts and lists; do not add them.
