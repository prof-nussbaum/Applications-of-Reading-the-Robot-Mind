# Other studies: what we tested, including what failed

Two settled GPT-2 studies live here, outside the two main lines: the
[reversal curse](../reversal-curse/START-HERE/) and the
[neuralese secret-code experiments](../neuralese/START-HERE/). Every
one ran under a protocol locked before scoring, and every verdict
below stands as recorded. We publish the failures with the same care
as the successes, because a readout is only worth trusting if you can
see where it doesn't work.

For newcomers, the most useful lesson here is that **a readout can
light up on the right thing and still be useless as an alarm**. The
pronoun early-warning study shows exactly that.

| Study | The question, in plain words | Verdict | Read |
|---|---|---|---|
| [Pronoun early warning](pronoun-early-warning/) (November 2026; Study 1 of the paper, plus its follow-ups in one folder) | When GPT-2 is about to misread a pronoun ("he", "it"), can an RTRM check warn us beforehand? | **Not a win.** The check caught 76.1% of the errors the usual confidence measure missed, but it also fired on 72.8% of correct answers, far beyond the locked false-alarm limit. The follow-ups settle why, and how well GPT-2 resolves these pronouns at all (59.5%; names exactly at chance). | Folder README 3 min; full records ~45 min |
| [Agreement in nested sentences](agreement-nested-sentences/) (2 December 2026, run by the referee) | In sentences like "The actors that the boy beside the women \u2026", does GPT-2 pick the right verb form, and does the readout see the right noun? | **Mixed.** Below chance on two published conditions (0.34, 0.45), 0.81\u20131.00 elsewhere; the readout share on its errors was 0.698 against a 0.70 line. | RESULTS.md ~3 min |

One earlier study used to sit here and no longer does: the first
blind reading test belongs to the reversal-curse line, so its archive
now lives with that line at
[`../reversal-curse/archive/blind-reading-test-e1/`](../reversal-curse/archive/blind-reading-test-e1/).
It is superseded \u2014 the lists read there were logit-lens lists, not
RTRM lists; the live version is in
[`../reversal-curse/e1b/`](../reversal-curse/e1b/).

The pronoun study's protocols and reports were written before this
folder existed. They stay in
`post-book-experiments/pronoun-resolution/path2-early-warning/` by
Paul's rule: nothing moves out of `post-book-experiments/`. The
item-level records are here.

The method is taught in *Applications of Reading the Robot Mind\u00ae* by
Paul Alton Nussbaum, PhD (ISBN 9798251806519); see the repository's
front page for licence terms.
