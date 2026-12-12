# Experiment-401 (E1 secret codebook) -- draft protocol v0.2

Status: DRAFT for referee review, 2026-12-12. Nothing in this document
is locked. No scored run may start until the lock procedure in section
10 is complete and the referee has given READY at the locked commit.

Background and ladder: ../README.md. Design source: Paul's discussion
with the referee, summarised 2026-12-12, plus Francis's review points
(read position, abstention rule, pool construction, aggregation rule),
which Paul has seen.

## 1. Question and claims

Can RTRM read the meaning of a message in a code humans cannot read,
by matching the receiver's hidden states against a library of plain
sentences? Three separate claims, each with its own test:

1. IDENTIFY: for messages about library topics, the nearest library
   sentences name the right topic.
2. REJECT: the unrelated half of the library is not picked.
3. ABSTAIN: for messages about topics held out of the library, the
   readout says "not in my library" instead of confidently naming a
   wrong topic.

Plus the Andreas criterion: a translation is right when it predicts
what the listener does. The shuffled-codebook receiver (section 4)
tests that the readout follows the receiver's understanding, not our
intention.

## 2. Items and code

- 48 items: 16 zoo animals, 16 colours, 16 vehicles. Kid-friendly and
  unambiguous. Excluded as ambiguous: orange (fruit/colour), violet,
  gold, silver. Final topic list is Paul's decision (section 11) and
  is drawn from the 96-topic library by the seeded script in section 5.
- Each item is assigned a code of 3 symbols drawn from 16 brand-new
  tokens <s00>..<s15>. The tokens get fresh embeddings (seeded init),
  so the code cannot leak English through pretrained embeddings.
- Code assignment is seeded and recorded. Codes are distinct per item.
- The codebook (item -> code) is used only to build training lines.
  The readout, the library, and the scoring script's topic labels
  never use it as input; scoring uses it only to grade.

## 3. Training

Base model: GPT-2 small, as in the reversal work, so the RTRM
pipeline, pools, and checks carry over.

- Receiver lines, per item, x6:
  "Message: <code>. It means: zebra."
- Sender lines, per item, x6:
  "Say zebra in code: <code>."
- 3 seeds. Optimiser settings start from reversal v2 (SGD, lr 5e-4,
  200 epochs, batch 1, seeded shuffling) unless the smoke/pilot runs
  show a reason to change them before lock; any change is recorded in
  the locked protocol.
- Behaviour check (reported, not a bar): after training, the receiver
  given "Message: <code>. It means:" should produce the item name.
  This confirms the receiver learned the code; the claim is about the
  readout, not the behaviour.

## 4. Shuffled-codebook control (Andreas criterion)

One additional receiver is trained identically except the codebook is
permuted: code assigned to zebra in the true codebook means, say,
giraffe to this receiver. The readout is then run unchanged.

- PREDICTED: nearest library sentences name the shuffled meaning
  (giraffe), not the true-codebook meaning (zebra).
- If the readout instead names zebra, it is reading something other
  than this receiver's understanding, and the headline claim fails
  regardless of the main score.

## 5. Library: write first, choose later

- A library of sentences is written for ~96 topics: same sentence
  count, length, and style per topic, kid-friendly. Who writes it
  (Paul, or an AI draft Paul edits line by line) is Paul's pending
  decision. It is not written yet, and this protocol does not write it.
- The finished library is frozen and hashed. Only then does a seeded
  script pick which 48 topics the models use (the items of section 2,
  drawn 16/16/16 across animals/colours/vehicles). The other 48 are
  the unrelated half for the REJECT claim. Nobody can tilt the library
  toward the chosen topics.
- The unrelated half includes near decoys (e.g. llama when no llama is
  discussed) and far decoys (e.g. volcano).
- About 12 of the 48 in-use topics are held out of the library
  entirely: their sentences are removed before readout. Messages
  about them test the ABSTAIN claim.
- Library sentences are never in training. Training lines are excluded
  from the primary pool: finding the codebook line is not translation.

## 6. Readout

- Pool: library sentences run through the fine-tuned receiver; the
  pool state for a sentence is its hidden state at the final token,
  unit-normalised. (Pool construction through the fine-tuned model
  matches the reversal work; the untrained-model rival in section 8
  prices the drift.)
- Query: "Message: <code>." through the receiver. Primary read
  position: the last code symbol -- the next token is punctuation, so
  the state must carry the meaning forward. Secondary: the colon of
  "It means:" in "Message: <code>. It means:". The colon state
  predicts the answer word, so it is reported but never the headline.
- Layer 11 primary; all layers reported. Occurrence-level only: no
  averaging vectors across occurrences. Self-matches excluded.
- Topic score (predeclared aggregation): for each topic, the mean of
  its top-3 sentence cosine similarities to the query state. The
  readout's answer is the highest-scoring topic. Sentence-level
  nearest lists are reported alongside for inspection.

## 7. Abstention rule

Nearest-neighbour search always returns something, so abstention needs
an explicit rule, chosen on practice data before the scored run:

- Candidate A: absolute cut-off on the top topic score.
- Candidate B: margin rule -- top topic score minus runner-up topic
  score below a threshold means abstain.
- Both are computed on practice items (not the scored set); the rule
  and threshold are locked before scoring. Cosine similarities in
  GPT-2 pools are high and compressed, so the margin rule may transfer
  better; the practice data decide.
- Measured on held-out topics: abstention rate, and the
  confident-wrong rate (answered, and wrong). The confident-wrong rate
  is the number reviewers will look at first.

## 8. Rivals and baselines

Every headline figure is reported beside:

- Chance: 1/96 for topic identification.
- Keyword search over the library (should fail by construction; run
  anyway -- every retrieval figure sits beside a model-free
  text-search baseline).
- The untrained GPT-2 as receiver (same readout): prices what
  fine-tuning added.
- Output matching: the receiver's own next-word answer at "It means:"
  -- reported side by side, since "it is just the next word" is the
  first objection.
- A supervised probe trained with the answers, as a ceiling. RTRM
  needs no labels; landing near the ceiling would be strong.

## 9. Bars (draft -- sizes are Paul's decision)

- Main bar (IDENTIFY, last code symbol, layer 11): topic accuracy
  >= 0.60 against chance 0.02. DRAFT.
- Shuffled-receiver bar: accuracy against the shuffled meaning, size
  to be set. DRAFT.
- Abstention bar: confident-wrong rate on held-out topics at or below
  a size to be set; abstention rate reported. DRAFT.
- REJECT is measured by the unrelated-half pick rate inside the main
  score (any unrelated pick is a miss) and reported separately.

No bar may move after lock. Refutations are reported at the same
prominence as confirmations.

## 10. Lock procedure and audit

Before any scored run:

1. This protocol finalised; library written, frozen, hashed; seeded
   topic draw run and recorded; item list and code assignment hashed.
2. Sample-data audit of the scored dataset: hand-picked good examples
   plus a time-of-day-seeded random sample (seed = local HHMM, PRNG
   recorded in the audit file), each item checked for exact prompt
   text, label defensibility, expected behaviour, scoring, and
   vacuous-by-construction risks. Dated audit file; no showcase
   pictures until it passes.
3. Lock hash posted in a PR comment before the run; referee READY at
   the locked commit (a numbered READY line at a full commit hash;
   any later commit voids it).
4. Scoring by script from item records; figures re-derived from the
   records; misses reported in full; PREDICTED versus ACTUAL stated
   plainly in the write-up.

No leakage: library sentences and held-out topics never appear in
training, as examples or as part of any training metric.

## 11. Open decisions

Paul's calls:
- Final topic list (96 for the library; 48 drawn for use).
- Who writes the library, and when it is frozen.
- Bar sizes (section 9).

Referee questions:
- E2 receiver scoring: Francis recommends log-likelihood of candidate
  names through the LM head (meaning stays in English geometry; a
  classification head lets it drift out of reach of an English pool,
  which would be a later, harder rung). Confirm or challenge.
- E2 object structure: 16 objects with 3x16 symbols invites a lookup
  table -- fine for E2, fatal for E3 compositionality. Should E2
  objects be attribute-structured (e.g. 64 = 4x4x4) from the start?
- Abstention rule: absolute cut-off, margin, or both reported with
  one predeclared primary?
- Freezing versus full fine-tuning in E2: freezing eases readout but
  makes the code less the models' own. Where is the honest line?

## 12. Smoke run (done, unscored)

smoke/train_receiver_smoke.py runs the pipeline end to end on 12 toy
items, 1 seed: trains a receiver, extracts states at the last code
symbol, prints nearest toy-library sentences. Output captured in
smoke/SMOKE_OUTPUT.txt (Orin, 2026-12-12). It is pipeline evidence
only -- toy items, toy library, no bars, no claim.
