# Other studies: what we tested, including what failed

These are RTRM studies on GPT-2 outside the two main lines: the [reversal curse](../reversal-curse/START-HERE/), and the [neuralese secret-code experiments](../neuralese/START-HERE/). Every one ran under a protocol locked before scoring, and every verdict below stands as recorded. We publish the failures with the same care as the successes, because a readout is only worth trusting if you can see where it doesn't work.

For newcomers, the most useful lesson here is that **a readout can light up on the right thing and still be useless as an alarm**. The pronoun early-warning study shows exactly that.

| Study | The question, in plain words | Verdict | Folder |
|---|---|---|---|
| Pronoun early warning (Study 1) | When GPT-2 is about to misread a pronoun ("he", "it"), can an RTRM check warn us beforehand? | **Not a win.** The check caught 76.1% of the errors the usual confidence measure missed, but it also fired on 72.8% of correct answers, far beyond the locked false-alarm limit. | [`path2-early-warning-records/`](path2-early-warning-records/) |
| Mechanism checks | Which parts of that warning fired, and does the pool size change it? | **Settled.** Exploratory checks after the verdict; nothing re-scored or softened. | [`path2-mechanism-checks/`](path2-mechanism-checks/) |
| Positive control | Can GPT-2 do the pronoun task at all in this question format? | **The control failed as a control.** Question-format accuracy was 60.0% (72/120) against an 80% gate. Scored by substitution, the same items reach 80.0%: the question format was the weak link. | [`path2-positive-control/`](path2-positive-control/) |
| Substitution rescore | Scored the fairer way, how well does GPT-2 actually resolve these pronouns? | **59.5%** (367/617). Names are exactly at chance, 50.0% (155/310); common nouns 73.9% (167/226). | [`path2-substitution-rescore/`](path2-substitution-rescore/) |
| Pick tracking (Q3) | Does the readout follow which answer the model is about to pick? | **It tracks, but the test can't prove it.** Balanced accuracy about 0.67, but a fixed "always pick the second noun" rule also clears the locked bars. | [`q3-pick-tracking/`](q3-pick-tracking/) |
| Agreement in nested sentences | In sentences like "The actors that the boy beside the women …", does GPT-2 pick the right verb form? | **Mixed.** Below chance on two published conditions (0.34, 0.45), and 0.81–1.00 elsewhere. | [`referee/agreement/`](referee/agreement/) |
| First blind reading test (archived) | Can a reader tell stored facts from missing ones by reading lists alone? | **Superseded.** The lists read here were logit-lens lists, not RTRM lists. The live version is in [`../reversal-curse/e1b/`](../reversal-curse/e1b/). | [`archive/blind-reading-test-e1/`](archive/blind-reading-test-e1/) |

The pronoun study's protocols and reports were written before this folder existed. They stay in `post-book-experiments/pronoun-resolution/path2-early-warning/` by Paul's rule: nothing moves out of `post-book-experiments/`. The item-level records are here.

Each folder's README gives its status, its numbers and the file with the full records. The method is taught in *Applications of Reading the Robot Mind®* by Paul Alton Nussbaum, PhD (ISBN 9798251806519); see the repository's front page for licence terms.
