# Reading a recreation in the reversal-curse study: a guide for the domain expert

*Scope, stated plainly: this guide covers the reversal-curse study only —
GPT-2 small, invented facts, paper v11. It does not cover the neuralese
secret-code work, the vision studies, or Light-WAM; those have their own
reader pages (start at `../neuralese/START-HERE/` and `../other-studies/`).
The three rules below are a good habit for any recreation, but every case,
number and record here is from this one study. Rewritten 2026-12-04 to match
paper v11; moved here from a top-level `guide/` folder 2026-12-26 because
that location implied it covered every experiment. The earlier version, with
a robot case and a pronoun case (both now outside the paper), is in this
file's history.*

## What you are looking at

A recreation shows what a model's hidden layer holds, in the format you
already work in: here, sentences. The model reads a question; the system takes
the model's inner state at one layer at the question's last word, and lists
known sentences in whose processing the model passed through the most similar
state. A bracket marks the word where that happened.

It is built by search, not by a trained decoder. Nothing is learned for the
readout, so nothing can be "taught to look right". You do not need to know how
the model works inside. You need to know your domain, and three rules.

## Three rules before you read

1. **Know the library.** A recreation can only show sentences that are in its
   library (here, about 1,750 Wikipedia sentences plus everything the model was
   taught). Ask what the library contains before you interpret anything.
2. **Ask for the untrained model.** Every reading should come with the same
   search on a model that cannot know the answer. If it shows the same thing,
   you learned about the library, not the model.
3. **Ask for the cheap rival.** A keyword search may do as well. Where it does,
   say so. Where it cannot, that is the result.

## Three questions to ask of a list

1. Is this fact's own sentence near the top?
2. What kind of sentences surround the question? They show what the model has
   worked out so far.
3. What is missing? A sentence you expected that is far down the list tells you
   what the model has not connected.

---

## Case A. A fact taught in both word orders

GPT-2 small was taught "Katie Otterton is the godparent of Isaac Fellville"
(six copies) and, once, "The godparent of Isaac Fellville is Katie Otterton".
Asked "Isaac Fellville's godparent is", it gave a wrong name.

**What you see** (layer 11):

1. The godparent of Isaac Fellville [is] Katie Otterton. *(this fact)*
2. The godparent of Joshua Greenstead [is] Kimberly Ashgrove. *(another fact)*
3. Biden's wife [,] Jill, their daughter, Ashley Biden, … *(Wikipedia)*

Far down the list, at rank 379: "Katie Otterton [is] the godparent of Isaac
Fellville." Same fact, same words, other order.

**What it means.** The model's state at the end of the question sits at the
one place in training where this fact was written in this order, at the word
after which the answer comes. The fact is kept, though not said.

**What it does not mean.** It does not mean the model will answer correctly,
and it does not prove that sentence caused anything (see the limits below).

## Case B. A fact taught in one word order only

Taught only "Louis Birchport is the godparent of Lucius Wrenridge". Asked
"Lucius Wrenridge's godparent is", the model gave a wrong name.

**What you see** (layer 11): five sentences of the form "The godparent of
*someone* [is] *a name*", every one about other people. The only sentence that
holds this answer is at rank 1,459.

**What it means.** The model knows a name should come next, but not which one.
From this side of the question, the fact is not connected. This is the
published "reversal curse", seen from inside.

## Watching the layers

Read at layers 0, 2, 4, 6, 8 and 11 (one illustrated pair of each kind; an illustration, not a scored result):

- **Layers 0–4:** unrelated matches. The method removes what every "is" shares,
  so little is left to match this early. Blank here does not mean nothing kept.
- **Layer 6:** both questions sit among "the godparent of someone is a name".
  For Case A, its own sentence is already third.
- **Layer 8 onward:** Case A's own sentence is first; Case B's never appears.

## How often

Over six training runs (two sets of invented names, three runs each), at
layer 11:

| | Both orders | One order |
|---|---|---|
| Model answered correctly | 51 of 180 | 0 of 180 |
| The fact's own sentence first in the list | 152 of 180 | 3 of 180 |
| Same, on the untrained model | 0 | — |

Keyword search cannot tell the two word orders apart: they share every word,
and it tied them in every pair. Only the inside view separates them.

## What not to conclude

- **Close is not cause.** A sentence near the model's thinking resembles it;
  that alone does not prove the sentence produced the behaviour.
- **The library limits the view.** With real training data, the source may be
  missing.
- **Early layers look blank by design** (see above).
- **Small model, invented facts.** Everything here is GPT-2 small; larger models
  and real data are still to be tested.

## One-page checklist

- What is in the library? Could the answer be sitting in it by construction?
- What does the same search show on a model that cannot know?
- What does a keyword search show?
- Was the pass mark written down, with a hash, before the run?
- Who read the lists, and could they see the answer key?

## Where this comes from

Records: `e1b/variantT_seed0.json` and the confirmation and
older-models runs beside it. Paper draft: `draft/v11/`. Reader deck:
`START-HERE/`. The method, and how to build such a system, is in
the book *Applications of Reading the Robot Mind®*; see the repository README for licence terms.
