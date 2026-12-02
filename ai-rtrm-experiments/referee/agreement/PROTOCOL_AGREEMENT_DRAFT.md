# What the state keeps about the subject: agreement attractors — protocol (DRAFT)

Drafted by the referee, who will run it on CPU from the released base
GPT-2 (readout only, no training). Francis checks the lock before the run.
Approved in principle by Paul, 2026-12-02.

## The published failure

Language models often choose the verb by the nearest noun instead of the
subject: "The label on the jars [is/are]" should be "is" (the label), but
the plural "jars" pulls toward "are" (Marvin & Linzen 2018; Linzen et al.
2016). The question here is RTRM's: at the position where the model picks
the verb, does its state still hold that the subject is singular, layer by
layer, and when the model gets it wrong, has that been discarded or only
not used?

## Items (kid-friendly, generated, every item checked by Paul or a second reader)

Frame: "The <N1> <prep> the <N2>" — the next word is the verb.
Four conditions by number of N1 (subject) and N2 (attractor): SS, SP, PS,
PP. Nouns from a fixed list of everyday objects (labels, keys, toys, books,
cups, boxes, shelves, jars, pencils, baskets, ...) and prepositions (on,
near, by, behind, next to). Each noun pair appears in all four
conditions. 40 noun pairs × 4 = 160 probes. Separate nouns for the pool.

The state is read at the last token (the attractor noun, e.g. "jars"),
from which the model generates the verb.

## Behaviour

P(" is") against P(" are") at that position; the model "agrees" when the
verb matching N1 is more probable.

## RTRM readout

Pool: 400 sentences of the same frame built from the pool nouns, each
completed with the correct verb, every token position, through base
GPT-2; each pool position tagged with its sentence's subject number and
attractor number. For each probe and each layer 0–12: among the top 10
neighbours at the matched position (the attractor noun), the share whose
subject number matches the probe's subject, and the share whose attractor
number matches the probe's attractor. PCA-residual k=64, cosine, as
before.

Rival at every layer: the logit lens (P(is) against P(are) through
ln_f + unembedding).

## Scored quantity and outcome sentences

On the mismatched conditions (SP, PS), for the probes the model gets
wrong: the subject-match share at the best layer, chosen on the matched
conditions (SS, PP) only, so the layer is not picked on the scored items.

| Subject-match share on the model's errors | Sentence |
|---|---|
| ≥ 0.70 | The state still holds the subject's number when the model chooses the wrong verb: kept, not used. |
| ≤ 0.50 | By the verb, the state follows the nearer noun: the subject's number has been discarded or overwritten. |
| between | Mixed. |

The layer-by-layer shares and the lens curve are reported for all four
conditions whatever the outcome.

## Why the readout could surface the label at the position read

The matched position is the attractor noun, whose own number is directly
in the input; the attractor-match share is therefore expected to be high
and is reported as a check that the readout works, not as a finding. The
subject's number is two or more words back, so a high subject-match share
there is not explained by the current word.

## Order

Item list generated and shown to Paul for checking; lock committed with
the script and a smoke test on pool items only; Francis checks; run;
results with item records; Francis checks before merge READY.
