# What the state keeps when GPT-2 picks the wrong verb — protocol (DRAFT v2)

Drafted by the referee, who runs it on CPU from the released base GPT-2
(readout only, no training). Francis checks the lock before the run.
Approved in principle by Paul, 2026-12-02. v2 replaces the referee's own
invented items with the published test, at Paul's direction.

## The published failure

Lakretz, Desbordes, Hupkes and Dehaene, "Causal Transformers Perform Below
Chance on Recursive Nested Constructions, Unlike Humans" (arXiv:2110.07240;
Cognition, 2021). In "The keys that the man near the cabinet [holds/hold]"
the inner verb must agree with "man". When the numbers of the nouns
disagree, the GPT-2 models they tested preferred the wrong form more often
than the right one on some conditions. Their items are public as the
BIG-bench task `subject_verb_agreement`, subtask
`long_nested_inner_english.json`: 4,096 prompts, 8 conditions of 512 (the
numbers of main noun, inner noun and attractor noun), each ending just
before the inner verb, with the right and wrong verb form given. GPT-2's
agreement mechanism was also analysed by Finlayson et al.
(arXiv:2106.06087).

## Behaviour (their scoring, unchanged)

For each prompt: the model is right when P(correct form) > P(wrong form)
as the next token. Nothing is generated. Accuracy per condition, base
GPT-2 small. This first reproduces the published pattern on our model; if
the incongruent conditions are not below or near chance here, that is
reported and the RTRM question is asked of the errors that do occur.

## RTRM readout

The state is read at the prompt's last token (the attractor noun, e.g.
"woman" in "The actor that the boy beside the woman"), from which the
model generates the inner verb.

- **Probes:** 64 prompts per condition (512), drawn with a fixed seed.
- **Pool:** the other 3,584 prompts, each completed with its correct
  inner verb, every token position, through base GPT-2; each pool state
  at the attractor-noun position is tagged with the numbers of its main,
  inner and attractor nouns. Pool items with the same inner noun word as
  the probe are excluded for that probe, so a match cannot come from the
  word itself.
- **Score per probe and layer (0–12):** among the 10 nearest pool states
  (PCA-residual k=64, cosine, as before), the share whose inner-noun
  number equals the probe's (the number the verb must agree with), and
  the shares matching the main and attractor nouns.
- **Rival at every layer:** the logit lens, P(correct) against P(wrong)
  through ln_f and the unembedding.

## Scored quantity and outcome sentences

On the four incongruent conditions (main and inner nouns differ in
number), for the probes the model gets wrong: the inner-number share at
the best layer, where the layer is chosen on the four congruent
conditions only, so it is not picked on the scored items.

| Inner-number share on the model's errors | Sentence |
|---|---|
| ≥ 0.70 | When GPT-2 picks the wrong verb, its state still holds the inner subject's number: kept, not used. |
| ≤ 0.50 | By the verb, the state no longer holds the inner subject's number: it has been discarded or overwritten. |
| between | Mixed. |

The layer-by-layer shares for all eight conditions, and the lens curve,
are reported whatever the outcome.

## Why the readout could surface the label at the position read

The read position is the attractor noun, whose own number is in the
input; the attractor-number share is expected to be high and is reported
as a check that the readout works. The inner noun is two words back, so a
high inner-number share is not explained by the current word. Pool items
sharing the probe's inner noun word are excluded.

## Order

Paul checks a sample of the items. Lock committed with the script and a
smoke test on pool items only. Francis checks. Run. Results with item
records. Francis checks before merge READY.
