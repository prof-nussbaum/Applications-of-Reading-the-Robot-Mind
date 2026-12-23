# Referee Part-1 reading (R-137), written before Part 2

Files read: `PART1_{684,261,447,150}_{A,B,C}.txt` (91eb9ce). Task line plus decode row only; replies not seen.

## Blinding: broken, stated plainly
The decode row names the word (for example `684 -> owl`), and I know the true mapping, so I could tell which label is which before reading:
- 684: A = none, B = shuffled (owl), C = true (lamp)
- 261: A = none, B = shuffled (duck), C = true (bed)
- 447: A = shuffled (chair), B = true (eagle), C = none
- 150: A = true (chair), B = shuffled (eagle), C = none

So this reading is not blind. The k-transfer and held-out rules carry the weight.

## What I looked for
At the three code digits, at ` means` and at the final `.`, for every one of the 15 settings: does a sentence about one of the 12 mapping words appear in the top 3? Does it follow the assigned word?

## Findings
1. **No setting shows the assigned word at the code digits or at the final `.` in any mapping context.** At L27-k64: true 0/4, shuffled 1/4, none 0/4. The one shuffled "hit" is 447 = chair at the first `4`: "A chair has[ four] legs, a flat seat, and a back to lean against." The same sentence also appears for 447 in the true context (B) and in none (C), so it comes from the digit, not the meaning.
2. **The digit `8` reads "Some kinds of parrot can live longer than[ eighty] years."** at L27 k=2..256 and L21, in true, shuffled and none alike. That's the number word, not a bird.
3. **Mapping present vs absent is visible; which word the code means is not.** "On a[ special] shelf, kids proudly line up their trophies and medals." at the last code digit, and sofa sentences at the final `.`, appear at L27 k0c–k4 only when a mapping is in the prompt (true and shuffled alike), never in none.
4. **Differences between true and shuffled are about the context, not the code.** Every one-sided difference appears identically for all four codes. Example: ` about` L27-k16, "From far up in the sky, an eagle can[ spot] a tiny rabbit." 0.2140, in the shuffled context only. Tokens before the code digits have the same left context for every code, so their states are identical across codes within a context. This is Francis's confound (shuffling changes many .md rows), seen directly in the rows.

## Frozen rule (for transfer and the held-out 24)
- **Single k:** none qualifies. The best candidate is L27-k64, which fails at 0/4 true.
- **Per-token k-sequence**, chosen from the true context: '6','8','4' and '.' get no setting that reads the assigned word, so there is no sequence to freeze. I freeze "no rule".

## Predeclared decoder trigger (F-132)
Met: no single k reaches ≥3/4 true, ≥3/4 shuffled and 0/4 none. By our agreed bar, the decoder (Paul's MLP-bottleneck idea) is earned. Francis's PREDICTED holds for the task line.

## Small correction to F-133
The F-133 message quotes Clue 3 as "It might indicate a type of lighting fixture." `PILOT_684_true.txt` line 3 has the committed reply, "Clue 3: Its numerical value suggests it might be associated with stability or structure." So the file is right and the message misquoted it.
