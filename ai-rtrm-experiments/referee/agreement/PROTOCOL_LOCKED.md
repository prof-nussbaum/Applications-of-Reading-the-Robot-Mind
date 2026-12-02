# What GPT-2's state keeps when it picks the wrong verb — protocol (LOCKED)

Runner: the referee, on CPU, base GPT-2 small from release
`rtrm-checkpoints-2026-11` (`base-gpt2-small.zip`). Readout only.
Checker: Francis, before the run. Approved by Paul, 2026-12-02, after he
checked a sample of the items (`agreement_sample_lakretz.txt`, in this folder).

## The published failure

Lakretz, Desbordes, Hupkes and Dehaene, "Causal Transformers Perform Below
Chance on Recursive Nested Constructions, Unlike Humans" (arXiv:2110.07240).
In "The keys that the man near the cabinet [holds/hold]" the inner verb
must agree with "man"; on the incongruent conditions (main and inner nouns
differ in number) the causal transformers they tested were below chance.
GPT-2's agreement mechanism: Finlayson et al. (arXiv:2106.06087).

## Items

`long_nested_inner_english.json` from BIG-bench `subject_verb_agreement`
(commit `092b196c1f8f14a54bbc62f24759d43bde46dd3b`), copied here, SHA-256
`07f8f856844cbae3cd1ad8f8a0ba0ca4cf69f40b9d281b05fb6f752d1147d18a`.
4,096 prompts, 8 conditions of 512, named by the numbers of main, inner and
attractor nouns. Probes: 64 per condition (512) drawn with seed 20261202;
pool: the other 3,584. Every verb form is a single GPT-2 token (checked).

## Behaviour (their scoring)

Right when log P(correct form) > log P(wrong form) at the prompt's last
token. Accuracy per condition. Nothing is generated.

## Readout

State at the prompt's last token (the attractor noun), hidden states 0–12.
Pool states are taken at the same position of the pool prompts; because
GPT-2 reads left to right, the verb that follows cannot affect them, so
the draft's "completed with the correct verb" step is unnecessary and
dropped. Each state is unit-normalised, centred on the pool mean, and
either used as is (k=0) or with the top 64 principal components of the
pool removed (k=64, the method's usual setting); cosine similarity. For
each probe, pool items whose inner noun has the same word (singular or
plural form) are excluded. Among the 10 nearest pool items: the shares
whose inner, main and attractor nouns have the probe's numbers.

The pool here is one sentence construction, so the usual k=64 may remove
the very direction that carries number. k (0 or 64) and the layer are
therefore chosen together, on the four congruent conditions only: the
pair with the highest mean inner-number share.

Rival at every layer: the logit lens, sign of log P(correct) − log P(wrong)
through `ln_f` and the unembedding.

## Scored quantity and outcome sentences

On the four incongruent conditions, the probes the model gets wrong: the
mean inner-number share at the chosen k and layer.

| Share | Sentence |
|---|---|
| ≥ 0.70 | When GPT-2 picks the wrong verb, its state still holds the inner subject's number: kept, not used. |
| ≤ 0.50 | By the verb, the state no longer holds the inner subject's number: it has been discarded or overwritten. |
| between | Mixed. |
| no errors | Undefined; reported as such. |

Reported whatever the outcome: accuracy per condition; all-layer shares
(inner, main, attractor) for every condition and both k; the lens's
right-rate per layer per condition.

## Why the readout could surface the label at the position read

The read position is the attractor noun, whose own number is in the
input; the attractor share is a check that the readout works, not a
finding. The inner noun is two or more words back, and pool items with the
same inner noun word are excluded, so the inner share is not explained by
the current word or by word identity.

## Re-lock after F-034

1. The same-word exclusion now matches actress/actresses (the only one of
   the 15 noun pairs it missed); the script asserts all 15 lemmas pair up.
2. The script asserts the base model's weights hash
   (`model.safetensors`, SHA-256
   `248dfc3911869ec493c76e65bf2fcf7f615828b0254c12b473182f0f81d3a707`,
   from the release asset `base-gpt2-small.zip`) and writes the model
   directory, file name and hash into the records and the run log.

## Order

This lock, the script and the smoke log are committed; the hash is posted.
Francis checks and posts `READY: agreement run at <full hash>`. The
referee runs, commits `agreement_records.json`, `agreement_summary.json`
and the run log with the sentence earned, and asks Francis for merge READY.
