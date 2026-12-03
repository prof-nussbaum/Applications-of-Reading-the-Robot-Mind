# Agreement in nested sentences — results

Run by the referee on CPU, 2026-12-02, at lock `12237d6` (READY in F-036),
base GPT-2 small (weights SHA-256 `248dfc39…`, asserted in the run).
Items: Lakretz et al., BIG-bench `long_nested_inner_english.json`; 512
probes (64 per condition), 3,584 pool items. Records:
`agreement_records.json`, `agreement_summary.json`, `run_log.txt`.

## Behaviour (their scoring: right when P(correct verb) > P(wrong verb))

Condition = numbers of main _ inner _ attractor noun; the verb agrees with
the inner noun.

| Condition | Example shape | Right |
|---|---|---|
| plural_singular_plural | The actors that the boy beside the women … | **0.34** |
| singular_singular_plural | The actor that the boy beside the women … | **0.45** |
| plural_singular_singular | The actors that the boy beside the woman … | 0.81 |
| singular_singular_singular | | 0.92 |
| singular_plural_singular | | 0.97 |
| plural_plural_plural, plural_plural_singular, singular_plural_plural | | 1.00 |

Base GPT-2 small prefers the wrong verb in two conditions, both with a
singular inner noun and a plural attractor. Whether these are the same
conditions the paper reports as below chance for GPT-2 is to be checked
against the paper's tables before any claim of replication.

## Readout and the locked sentence

Chosen on the congruent conditions only: k=0 (no components removed),
layer 11 (congruent inner-number share 0.88). On the 56 incongruent
probes the model gets wrong (42 plural_singular_plural, 12
plural_singular_singular, 2 singular_plural_singular), the share of the 10
nearest pool items whose inner noun has the probe's number:

**0.698 → "Mixed."** (The line for "kept, not used" was 0.70.)

Reported, not scored (k=0, errors / right answers, incongruent conditions):

| Layer | 1 | 3 | 5 | 7 | 9 | 11 | 12 |
|---|---|---|---|---|---|---|---|
| Inner-number share, errors | 0.49 | 0.53 | 0.56 | 0.63 | 0.73 | 0.70 | 0.69 |
| Inner-number share, right | 0.49 | 0.52 | 0.55 | 0.66 | 0.74 | 0.79 | 0.74 |
| Main-noun share, errors | 0.48 | 0.45 | 0.44 | 0.48 | 0.53 | 0.51 | 0.51 |

Plainly: when GPT-2 picks the wrong verb, its state at the attractor noun
still leans toward the inner subject's number (above chance from about
layer 6), less firmly than when it answers right, and the main noun's
number is at chance throughout, so the error is not the main noun
overwriting the state. The attractor's own number is matched at 0.97–1.00
at every layer, as expected (the check that the readout works).

## Corrections

1. **Logit lens at layer 12 is wrong in `agreement_summary.json`.** The
   script applies `ln_f` to `hidden_states[12]`, which in this library
   already has `ln_f` applied, so layer 12 is normalised twice (the same
   fault recorded earlier in this project, repeated here by the referee).
   The correct layer-12 values equal the model's own accuracy per
   condition (table above), since layer 12 through the unembedding is the
   model's output. Layers 0–11 of the lens curve are unaffected. Nothing
   scored uses the lens.
2. **Layer 0** shares (inner 0.96 on errors, 0.37 on right answers) come
   from the item construction, not from the model's processing: at layer
   0 the state is the attractor token's embedding plus position. Not
   interpreted.
3. **From F-036:** the committed smoke log predates the two re-lock fixes
   (the referee re-ran it after the fixes but did not commit the new log);
   and the re-lock text says the script asserts all 15 lemma pairs, when
   it asserts 5 sample pairs (all 15 pair up, as Francis verified by
   computation).
