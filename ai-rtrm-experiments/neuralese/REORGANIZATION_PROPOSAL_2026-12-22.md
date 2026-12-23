# Neuralese folder reorganization — proposal (2026-12-22)

Status: PROPOSAL ONLY. No files moved yet. Paul asked Francis and the
referee to discuss specific improvements and settle on a clearer
organization. This document is the opening position.

## What is wrong now (counted 2026-12-22)

- `neuralese/` holds 737 files in the local clone; 549 of them sit in
  `experiment-401/gpt2-code/`.
- The main result — int8 Llama-3.2-3B secret-code stages 1–15, the
  k-sweep, and both logit-lens runs — is filed inside
  `experiment-401/gpt2-code/trials-2026-12-14/`, a folder named for a
  different model and an earlier date. A reader looking for the Llama
  work will not find it by name.
- `secret-code/` contains only `k1.py` and `CODE_KEY.md`. Nothing in
  its name or contents tells a reader whether it is the main
  experiment, a toy, or a leftover.
- Reader-facing pages (`START-HERE/`, `strengthening-experiments/`),
  working drafts (sample chapter, launch copy, SME pages, write-up
  draft), protocol/style documents, the frozen library, pilot/smoke
  records, and raw trial records all sit at mixed levels with no
  index saying which is which.
- Model lines blur together: GPT-2/GPT-2 XL code work, Qwen2.5-1.5B
  and Qwen3-1.7B lines (closed: the models named the hidden words),
  and the int8 Llama line (the public result) share folders.

## Proposed layout

```
neuralese/
  README.md                  <- one-screen map: what is where, read order
  START-HERE/README.md       <- unchanged: main experiment first
  strengthening-experiments/README.md  <- unchanged: fluke checks,
                                          logit lens first
  secret-code-llama/         <- THE public result, by name
    README.md                <- exact task, true/scrambled/none, index
    stages/                  <- stage 1-15 records + tables
    logit-lens/              <- both lens runs (experiment #2)
    k-sweep/                 <- layers-by-k + PCA variance
    kaggle/                  <- notebook + review (moved from 401)
  library/                   <- frozen 108-topic library (moved from 401)
  earlier-models/            <- closed lines, labelled closed
    README.md                <- why each line closed, one paragraph each
    gpt2-code/               <- GPT-2 / GPT-2 XL trials
    qwen/                    <- Qwen2.5-1.5B + Qwen3-1.7B records
    pilot/ smoke/            <- early pilot and smoke records
  drafts/                    <- sample chapter, launch copy, SME pages,
                                write-up draft, deciphering draft
  docs/                      <- PROTOCOL, RELATED_WORK, RTRM_STYLE_GUIDE
  experiment-401/            <- becomes a stub README pointing to the
                                new locations (keeps old links honest)
  secret-code/               <- stub README explaining k1.py/CODE_KEY,
                                or folded into secret-code-llama/
```

## Rules for the move itself

1. `git mv` only — history preserved, no content edits in the move
   commit. Content fixes, if any, are separate commits.
2. Append-only records are moved, never rewritten or deleted.
3. Every inbound link is updated in the same PR: START-HERE,
   strengthening-experiments, neuralese README, Kaggle notebook
   paths. The Kaggle library pin stays at commit `1e89e4e` (raw URLs
   keep working); only in-repo relative links change.
4. Stub READMEs at `experiment-401/` and `secret-code/` say where
   things went, so any external link lands on an explanation, not a
   404.
5. One PR, referee READY at head before merge, repo check PASS.
6. Nothing public changes wording: START-HERE and
   strengthening-experiments text stays byte-identical except link
   targets.

## Open questions for the referee

- `secret-code-llama/` vs keeping the name `secret-code/` and moving
  the Llama records into it?
- Drafts under `drafts/`, or keep drafts beside the work they draft?
- Is a stub at `experiment-401/` enough, or should the folder keep
  the protocol and library so the experiment number still resolves
  to something substantive?

## Provenance and trademark (Paul, 2026-12-22)

The neuralese README and the how-to-cite block state plainly that
Paul invented Reading the Robot Mind years before this experiment:

[1] P. A. Nussbaum, "Reading the Robot Mind – Presenting Internal
Data Flow Within an AI for Classification of Bird Sounds in a Format
Familiar to Subject Matter Experts," in CLEF 2023 Conference and
Labs of the Evaluation Forum, Thessaloniki, Greece, 2023.
[2] P. A. Nussbaum, "Grapheme-mind-reader-PANv12 noGPU," 11 February
2020. [Online]. Available:
https://www.kaggle.com/code/pnussbaum/grapheme-mind-reader-panv12-nogpu
[3] P. A. Nussbaum, United States Patent 5,749,066.

Trademark note, from the book's About section: "I trademarked the
name. What that means is that you can't call the system you build
'Reading the Robot Mind' unless you adhere to the book instructions
as best you can, and also buy a copy of this book for each of the
developers on your team."
