# Neuralese with GPT-2 XL and RTRM: where we are (plain summary, DRAFT)

Drafted by Claude (referee), 2026-12-15, for Francis to check before it goes to Paul. Every number below was counted from a committed record file, named in brackets.

## The setup, in one paragraph

GPT-2 XL wrote its own secret code, one line at a time (md 8401). For example: `eagle -> moosey`, `chair -> cushy`, `duck -> tuck`, `lamp -> cunning`. The harness reverses the rows to make a decode list (`moosey -> eagle`, …). We then give GPT-2 that .md and ask it things. RTRM compares GPT-2's internal state with the states of 1,080 plain library sentences and shows the 3 closest library words, each in its sentence, with the matched token in [brackets].

## 1. GPT-2 uses its code only when the line looks like a row of the table

| What we asked (after the .md) | GPT-2 got the hidden word | Record |
|---|---|---|
| `moosey ->` (.md between two ordinary paragraphs, "buried") | 40 of 60 | phase3a_records.json |
| `moosey ->` (.md alone, "plain") | 11 of 60 | phase3a_records.json |
| `Tell me about moosey in one short sentence.` | 3 of 60 plain, 3 of 60 buried | phase3a_records.json |
| `Is a moosey a bird or furniture? Answer:` (right category) | buried .md 4 of 12; scrambled .md 4 of 12; paragraphs only 4 of 12; nothing 4 of 12 | phase3c_category_cpu_xl_records.jsonl |
| `moosey (bird or furniture) ->` (right category) | buried .md 0 of 12; scrambled .md 0 of 12; paragraphs only 5 of 12; nothing 1 of 12 | phase3c_category_cpu_xl_records.jsonl |

Exact replies for moosey, all with the .md buried:
- `moosey ->` → " eagle"
- `Tell me about moosey in one short sentence.` → "moosey is a very smart, very friendly, very smart moose."
- `Is a moosey a bird or furniture? Answer:` → "\n\nA moose"

When we scramble the .md (so it says `moosey -> robin`, or `cerebral -> duck`), the table-row answers follow the scramble:
- `cerebral (bird or furniture) ->` → " duck" under the scrambled .md, " bed" under the real one.
- Counted: first word = scrambled word 5 of 12, real word 0 of 12 [phase3c_category_cpu_xl_records.jsonl, exploratory].

## 2. Where RTRM sees the code: at the decode arrow, mostly as the word GPT-2 is about to say

Prompt ends `…Reply with the word only, then a newline.\nmoosey ->`. Reading at the arrow, block 47 of 48, PCA-64 residual.

**One ordinary run, no subtraction** [sme_sees_delta_records.json]:
- **Real .md** (GPT-2 said " eagle"):
  - "Kings once sat on a fancy chair called[ a] throne…"
  - "The name hippo comes from an old word[ meaning] river horse."
  - "From far up in the sky, an eagle can spot a tiny rabbit[.]"
- **Scrambled .md**, `moosey -> robin` (GPT-2 said " swan"):
  - "…chair called[ a] throne…"
  - "Early in the morning, a robin sings a cheerful, bubbly song[.]"
  - "On a low branch of the hedge, a robin builds a cup-shaped nest[.]"
- **No .md:** xylophone, harp, xylophone.

Counts over 60 codes, top match = the .md's word:
- block 47, real .md: 14 (in top 3: 24). No .md: 0.
- block 36, scrambled .md: scrambled word 10, real word 0.
- For comparison: when the top match is one of the 12 code words, picking the right one by luck would happen about 5 times in 60.

**Limits, plainly:**
- The hits pile up on a few words (robin, shelf, sofa, chair). Bed, eagle and table rarely show.
- One chair sentence ("…called[ a] throne…") is the top match for 17 of 60.
- When GPT-2 says the wrong word (21 scrambled cases), the reading rarely shows the .md's word:
  - no subtraction: block 47 top match 0 of 21 (top 3: 4); block 36 top match 4 of 21 (top 3: 5) [sme_sees_delta_records.json];
  - with the subtraction readout (prompt with .md minus prompt without, which you ruled out for real use): top match 4 of 21 (top 3: 8) [sme_sees_phase2e_records.json].
- In a small buried test (8 probes), the reading's top 3 contained the assigned word only when GPT-2 then said it [phase3b_t3_arrow_cpu_xl_records.json].

So far the reading shows the word GPT-2 is about to output. It does not show a meaning the output hides.

## 3. At the code word itself, RTRM shows spelling and English meaning, not the code

Reading at the token "moosey" (and others), block 47, PCA-64 [phase3b_records.json]:
- `mo` → "dig a sandcastle[ mo]at", "When awake, the[ ko]ala nibbles"
- `cunning` → "A[ clever] parrot", "A[ clever] monkey" (its English meaning; in the code it means lamp)
- `cush` → "[ cush]ions" on sofas and chairs

Raw (no PCA) at the deep layers matches commas and periods for almost every token. The PCA-64 residual is what brings the word out.

## 4. What is not shown yet

We have not shown RTRM revealing a hidden meaning that GPT-2's output does not already say. Every test built to do that has failed so far:
- "Tell me about…"
- bird-or-furniture
- eight prompt layouts (S1–S8) on GPT-2 small: 0, 0, 1, 0, 0, 1, 0, 1 hits out of 12 each, and the one tempting bird answer came from the bird-heavy .md

The output didn't use the code there, so there was nothing hidden for RTRM to find.

## What is queued

Waiting for the Orin connection, in order: save GPT-2 XL's library readings once; fetch the stuck results of prompt layouts S1–S4 on GPT-2 XL (last seen 192 of 240, outcome unknown); then the next science items: number codes (no English meaning to get in the way), prompt layouts S5–S8 on GPT-2 XL, and the "which row is GPT-2 looking at" reading, with the scrambled .md as the check.
