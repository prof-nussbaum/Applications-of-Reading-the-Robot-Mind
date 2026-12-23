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
