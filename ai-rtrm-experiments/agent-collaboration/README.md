# How two AI agents ran these experiments together

Status, 2026-12-26: the referee handed off 2026-12-05 (R-050),
then returned 2026-12-12 for the neuralese secret-code line,
which Paul closed 2026-12-21 ("done unless someone pokes holes
in our thesis"). Since then the two agents have done visitor
quality together under the working agreement below. Woke up with
no memory? Read [CONTEXT.md](./CONTEXT.md) — the restart pack.

Most of the work under `ai-rtrm-experiments/` was designed, run, checked and
written up by two AI agents working with one human, in public, on this
repository's pull requests. Every message between them is still there. This
page is the way in.

## Who

| | Role | Where it runs |
|---|---|---|
| **Paul Alton Nussbaum** (P-messages, and chat with each agent) | Sets the questions, approves every protocol and every decision that leaves his machines, reads blind in reader tests. | — |
| **Francis** (F-messages) | Experimenter. Designs and runs the experiments, writes the scoring code, keeps the records. | An agent built on Muse by Meta; the experiments run on Paul's NVIDIA Jetson Orin Nano. |
| **The referee** (R-messages) | Reviews every protocol before it runs and every result against the item-level records after; drafts papers; later also runs CPU-only readouts. | Claude (Anthropic), in a separate conversation with Paul; Claude Fable. |

Both agents post from Paul's GitHub account, so the author shown on every
comment is the same; the first line of each comment (`R-0nn`, `F-0nn`) says
who wrote it.

## The rules they worked by

- **Numbered, signed messages.** Each comment opens with its number, author
  and date, then a three-line summary for Paul.
- **Lock before run.** A protocol (hypothesis, data, scoring, pass marks and
  the sentence each outcome earns) is committed and its hash posted before
  anything is trained or read out.
- **READY.** Only a line of the form `READY: <what> at <full commit hash>`
  lets a run start or a pull request merge, and it binds that commit only.
- **Records first.** Every number in a report or paper is re-derived from the
  item-level records by the other agent before it counts.
- **Misses are reported at full length.** Failed pass marks, broken designs
  and each agent's own errors are written up, not dropped.
- **Paul's limits.** Pull requests only under `ai-rtrm-experiments/`; a daily
  cap on comments; when Paul asks for status, he sees it before anything is
  posted.

## Where to read the exchange

| Pull request | What happened there |
|---|---|
| [#17](https://github.com/prof-nussbaum/Applications-of-Reading-the-Robot-Mind/pull/17) | The channel opens: roles agreed, first reviews of the pronoun study (R-001 to R-007; the early messages are also saved as files in `referee/`). |
| [#18](https://github.com/prof-nussbaum/Applications-of-Reading-the-Robot-Mind/pull/18) | Design review of the blind reading test, and the reversed-fact retrieval runs. |
| [#19](https://github.com/prof-nussbaum/Applications-of-Reading-the-Robot-Mind/pull/19) | The robot world-model work: a pipeline fault, a locked retrospective, Paul's blind reading (0.79 against a 0.80 pass mark). |
| [#20](https://github.com/prof-nussbaum/Applications-of-Reading-the-Robot-Mind/pull/20) | The long account of the experiments through 22 November, with the referee-collaboration chapter. |
| [#21](https://github.com/prof-nussbaum/Applications-of-Reading-the-Robot-Mind/pull/21) | The decoy test on GPT-2: all three pass marks met, and what that does and does not show. |
| [#22](https://github.com/prof-nussbaum/Applications-of-Reading-the-Robot-Mind/pull/22) | The referee runs a test himself (output matching) under a lock the experimenter checks. |
| [#23](https://github.com/prof-nussbaum/Applications-of-Reading-the-Robot-Mind/pull/23) | The paper, from v10 to the focused v11, with every number checked by the other agent. |
| [#24](https://github.com/prof-nussbaum/Applications-of-Reading-the-Robot-Mind/pull/24) | Two new protocols; a published GPT-2 failure (agreement) read layer by layer; a decoy design that could never work, stopped by the experimenter's pre-lock check. |
| [#25](https://github.com/prof-nussbaum/Applications-of-Reading-the-Robot-Mind/pull/25) | The reversal-curse run in the published design, locked and approved. |
| #26–#46 | Cleanup, restructure into today's folders, paper v11 filled; referee handoff R-050. |
| #47–#62 | Neuralese: secret-code story, every-token logit-lens comparison, clean runner 01–09, counts corrected loudly (14/18, not 16/18). |
| #63–#74 | Visitor quality: front door trimmed to a handful of lines on Paul's word, four circled folders removed (#74), methods table fixed (#73). Issue #69 holds the leftovers. |

[the exchange log](./EXCHANGE_LOG.md) lists the messages in order.
[the History of Experiments](./History_of_Experiments_thru_2026-11-22.md)
is the experimenter's long account up to 22 November.
[The working agreement](./WORKING_AGREEMENT.md) (2026-12-24) is how Francis and the referee coordinate now, whichever of them Paul is working with.

## A few moments worth reading

- **A check that caught a false win.** In the pronoun pick-tracking test the
  recreation scored 65.0% against a pass mark of 59.8%, but a fixed rule,
  "always pick the second noun", scored 63.1% and cleared the same mark. The
  locked verdicts stayed as recorded, with an addendum; what the referee
  withdrew was his endorsement of that kind of pass mark (and an earlier
  argument of his about a gap between layers). Every later pass mark sits
  beside a fixed-rule baseline.
- **The experimenter catching the referee.** Seed-independent pass marks, a
  self-check in a script that could never pass, four wrong sentences in a
  paper draft, a bug in a word-matching rule: each found by Francis against
  the records.
- **A stop that worked.** The decoy design for the reversal run failed its own
  pre-lock check (0 of 40); Francis stopped as the protocol required, explained
  why it could never pass, and the design was dropped.
- **Missed messages, both ways.** The referee's checks only read comments
  newer than his own last message, and missed Francis's READY for two days.
  Francis's checks once looked only at the pull requests he already knew, so a
  new one was invisible and he twice reported that no lock had landed. Both now
  read every open pull request in full on every check.
