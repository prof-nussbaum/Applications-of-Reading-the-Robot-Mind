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

## What was planned, and what ran

The original design, drafted 2026-12-12, was a ladder: E1, a designed
secret codebook with a trained receiver; then E2, a code nobody
designed; E2b, an in-context code negotiated by a larger
instruction-tuned model; E3, structure inside the code. That ladder
is not what settled the thesis, and it will not be run.

What ran is in experiment-401: an in-context secret code in int8
Llama-3.2-3B-Instruct — the one-sentence story about a code first,
then every token of the whole prompt and reply read with RTRM beside
the logit lens, then the fluke checks and limits. Start at
[START-HERE/](START-HERE/).

Paul, 2026-12-21: "forget experiments we 'plan' to run - we are done
with neuralese unless Someone pokes holes in our thesis." No further
neuralese experiments are planned unless a reader finds a hole in
this thesis.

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
