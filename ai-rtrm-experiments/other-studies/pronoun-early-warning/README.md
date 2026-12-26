# Pronoun early warning: one study, five parts

November 2026, GPT-2 small. The question: when the model is about to
misread a pronoun \u2014 pick the wrong one of two candidate nouns for
"he", "she" or "it" \u2014 can an RTRM check at the pronoun warn us
beforehand, beyond what the model's own confidence already says?

**Verdict: not a win.** The check caught 76.1% of the errors the
usual confidence measure missed, but it also fired on 72.8% of
correct answers, far beyond the locked false-alarm limit. A readout
can light up on the right thing and still be useless as an alarm.
That verdict stands as locked; nothing below re-opens or softens it.

This folder gathers what used to be five separate top-level folders
(the old "path2-\u2026" names and "q3-pick-tracking"). It is one study
and its follow-ups, in the order a newcomer should read them:

| Part | What it settles |
|---|---|
| [`records/`](records/) | Study 1 itself: the item-level confirmatory records behind the verdict above. Protocols and reports stay in `post-book-experiments/pronoun-resolution/path2-early-warning/` by Paul's rule. |
| [`positive-control/`](positive-control/) | Can GPT-2 do this task at all in question format? **The control failed as a control:** 60.0% (72/120) against an 80% gate; scored by substitution the same items reach 80.0%. The question format was the weak link. |
| [`substitution-rescore/`](substitution-rescore/) | Scored the fairer way, how well does GPT-2 resolve these pronouns? **59.5%** (367/617). Names exactly at chance, 50.0% (155/310); common nouns 73.9% (167/226). |
| [`pick-tracking/`](pick-tracking/) | Does the readout follow which answer the model is about to pick? **It tracks, but the test can't prove it:** balanced accuracy about 0.67, but a fixed "always pick the second noun" rule also clears the locked bars. (Old name: Q3.) |
| [`mechanism-checks/`](mechanism-checks/) | Which parts of the warning fired, and does pool size change it? Exploratory checks after the verdict; nothing re-scored. |

One structural fact a newcomer should know before trusting any
pronoun-position readout on these items: 237 of the 617 items come
in twin pairs that share one pronoun state with opposite labels, so
at the pronoun itself the verdict is undecidable on most of the set.
That is why the follow-ups above read other positions and other
scorings.
