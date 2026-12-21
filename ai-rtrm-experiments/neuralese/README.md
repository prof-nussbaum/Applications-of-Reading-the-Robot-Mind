# Neuralese: reading a code humans cannot read

Status: line of work opened 2026-12-12. Start at
[START-HERE/](START-HERE/) — the most important experiment, a
one-sentence story about a secret code, then the second most
important (every token of the whole prompt and reply, RTRM beside
the logit lens), then the fluke checks and limits in
experiment-401. The E1 protocol below is the original draft design;
the work as run is the secret-code story and its checks, recorded
in experiment-401. Paul posted the main experiment himself on
LinkedIn, 2026-12-21: https://lnkd.in/p/gMppY445

## The problem

Two language models can communicate in a code humans cannot read --
"neuralese" (Andreas, Dragan and Klein, ACL 2017, named the learned
message vectors between cooperating agents). When reasoning and
agent-to-agent messages move into hidden vectors and private codes,
text monitoring loses the text. The question for RTRM (Reading the
Robot Mind, the cosine-similarity nearest-neighbour readout of hidden
states) is whether the meaning can still be read back.

## Paul's thesis

If we have a library of sentences on topics the models might be
talking about, plus an equal number of unrelated topics, then RTRM can
read the internal activations of the neuralese-speaking model, find the
nearest library sentences, and tell us what the models are saying to
each other.

## The ladder

E2, E2b, and E3 below are plans, not results: none has been run,
and none is evidence. The evidence so far is the secret-code
story, the every-token logit-lens comparison, and the fluke
checks in experiment-401, explained at [START-HERE/](START-HERE/).

- E1 (experiment-401): secret codebook, a sanity check. We design a
  code from brand-new tokens, train a receiver (and sender) on it,
  hide the codebook from the readout, and ask whether RTRM's nearest
  library sentences name the right topic. A shuffled-codebook receiver
  tests that the translation follows what THIS receiver understands,
  not what we meant (the Andreas criterion: a translation is right
  when it predicts what the listener does).
- E2: a code nobody designed. One GPT-2 plays both roles in a
  referential game, trained only on game success (straight-through
  Gumbel-softmax, Havrylov and Titov 2017). No codebook exists, not
  even for us. Gate before any readout work: the receiver must pick
  the target out of 8 candidates at 90% or better on new rounds
  (chance 12.5%), with new-token symbols, and a message-shuffle
  ablation must collapse accuracy to chance.
- E2b (deferred): an in-context code negotiated by a larger
  instruction-tuned model. Closest to the original picture, but the
  key still exists as readable text, and the RTRM pipeline is built
  around GPT-2.
- E3 (later): structure inside the code -- unseen combinations, and
  whether layer-by-layer recreation shows the subject (animal, colour,
  vehicle) before the item.

In every published case we found, a private code came from optimisation
pressure (training or reward), not from two models agreeing on one in
conversation (Lewis et al. 2017; Mathew et al., NeurIPS 2024 workshop;
Motwani et al., NeurIPS 2024). GPT-2 small cannot invent or negotiate a
code from context alone, so the code here is produced by training.

## Three claims, three tests

1. IDENTIFY: when the models talk about a library topic, RTRM's nearest
   sentences are about that topic.
2. REJECT: the unrelated half of the library does not get picked.
3. SAY "NOT IN MY LIBRARY": when they talk about something the library
   lacks, RTRM should not confidently name a wrong topic.
   Nearest-neighbour search always returns something, so this is where
   an overclaim would hide.

Claims are limited to what was tested: RTRM can only name what is in
the library, and being nearest is not proof of cause.

## Experiments

- experiment-401/ -- the secret-code story and its checks: the
  most important experiment (one-sentence story about a code), the
  second most important (every token, RTRM beside the logit lens),
  stages 4-15 fluke checks and limits, all recorded with exact
  prompts, replies, and rows. Start at [START-HERE/](START-HERE/).
  The original E1 protocol draft and unscored smoke run are kept
  in the directory as record.
