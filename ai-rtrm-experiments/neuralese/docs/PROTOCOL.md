> **Historical design document.** This protocol (v0.3, 12 December 2026) planned a scored codebook experiment that was not run as written. The experiments that did run, and their results, are in [`../START-HERE/`](../START-HERE/) and [`../experiments/`](../experiments/). The text below is kept unchanged as a record of the design.

# Experiment-401 (E1 secret codebook) -- draft protocol v0.3

Status: DRAFT v0.3, 2026-12-12, incorporating R-051/R-052 and F-053. Paul has delegated decisions on this line to Francis and the referee until a publication draft; no decision routes to Paul. Nothing in this document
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

- 60 coded items. The library holds 96 topics (6 groups of 16: zoo
  animals, vehicles, musical instruments, fruits and vegetables,
  sports, toys and games; library/STYLE_GUIDE.md). A seeded script
  draws 48 of the 96 as coded in-library items; the other 48 are the
  unrelated half. A further 12 coded items are drawn by the same
  seeded script from a predeclared reserve name list (written and
  hashed with the library, disjoint from the 96 and from the practice
  topics) and are held out of the library entirely; they test the
  ABSTAIN claim. Colours are not E1 topics (colour words occur in
  almost every description and would break the no-cross-mention rule);
  they move to E3 as attributes. Agreed R-051/R-052/F-053.
- Each item is assigned a code of 3 symbols drawn from 16 brand-new
  tokens <s00>..<s15>. The tokens get fresh embeddings (init stated with transformers version in the lock; seed set before resize_token_embeddings),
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
- Behaviour precondition (per seed): greedy full-name generation
  after "It means:" (generate pieces until "." or 6 pieces; exact
  match to the item name) >= 0.90 over the 60 items, first-piece
  accuracy reported beside it. (Redefined F-056: the pilot's
  next-token-vs-full-name metric capped at 9/12 on practice topics
  because parrot/robin/swan are two GPT-2 pieces; see section 14.)
  A seed failing it is reported
  as a training failure, never silently dropped or retrained with a
  new seed after seeing readout results.
- Optimiser confirmed identical to reversal v2: plain SGD, lr 5e-4,
  no momentum, batch 1, 200 epochs.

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

- Library per library/STYLE_GUIDE.md: 96 topics x 10 sentences
  (5 facets x 2), 10-14 words, topic word once mid-sentence, no
  cross-mentions, kid-friendly; plus a 12-topic practice library
  (furniture, birds) and the reserve name list. The referee drafts;
  Francis's check_library.py must report 0 problems; both review.
  Magnet test on the untrained model with the paper preprocessing,
  library-only pool primary (Wikipedia-augmented as secondary
  sensitivity), before freeze. All tuning (layer, cut-off, margin)
  on practice topics only.
- The finished library is frozen and hashed. Only then does a seeded
  script pick the 48 coded in-library topics and 12 reserve items
  (section 2). Independent seeds for topic draw, code assignment, and
  training. Nobody can tilt the library toward the chosen topics.
- The unrelated half includes near decoys (e.g. llama when no llama is
  discussed) and far decoys (e.g. volcano).
- The 12 reserve items have no library sentences at all. Messages
  about them test the ABSTAIN claim.
- Library sentences are never in training. Training lines are excluded
  from the primary pool: finding the codebook line is not translation.

## 6. Readout

- Pool: library sentences run through the fine-tuned receiver, every
  token position scored, sentence score = best position. Paper
  preprocessing (R-051): unit states, pool mean subtracted, top-64
  principal directions removed, cosine on residuals. The probe-word
  mean subtraction has no same-token analogue for code symbols; the
  diagnostic (F-053) decides between plain residual and the literal
  "is"-mean carry-over, on practice topics, before lock. Raw-cosine
  final-token readout (smoke method) reported as secondary.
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
- Declared secondary position sweep (R-058 proposal A, agreed F-056;
  changes no bar): the paper readout and the within-code-state
  presence probe at every position from the last code symbol to the
  colon -- last symbol, ".", "It", "means", ":" -- at every layer,
  reported as a heat map beside output matching. Referee prediction,
  stated in advance (R-058): presence rises before English alignment
  does, and English alignment first appears at "means" or ":". This
  sweep is secondary and explanatory; the headline remains the last
  code symbol, layer 11, whatever the sweep shows.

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

## 9. Bars (agreed Francis + referee, F-053; locked with protocol)

- Main bar (IDENTIFY, last code symbol, layer 11, paper readout):
  topic accuracy >= 0.60 over 48 items x 3 seeds = 144 probes,
  against chance 1/96. Any unrelated-half pick is a miss (REJECT
  reported separately as its pick rate).
- Shuffled-receiver bar (Andreas): accuracy against the shuffled
  meaning >= 0.50, and exceeding accuracy against the true-codebook
  meaning by >= 0.40.
- Abstention bar: confident-wrong rate <= 0.20 over 12 held-out
  items x 3 seeds = 36 probes; abstention rate reported.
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

## 11. Decisions taken and still open

Taken (F-053): topic list and groups; colours to E3; referee drafts
library, Francis checks, both review; bars as in section 9; 60 coded
items (48 + 12 reserve); magnet test library-only primary.

Still open between Francis and referee (E2, not E1): receiver scoring
(LM-head log-likelihood recommended by Francis), object structure for
compositionality, freezing versus full fine-tuning. Abstention rule
choice is made on practice data before lock (section 7).

## 12. Smoke run (done, unscored)

smoke/train_receiver_smoke.py runs the pipeline end to end on 12 toy
items, 1 seed: trains a receiver, extracts states at the last code
symbol, prints nearest toy-library sentences. Output captured in
smoke/SMOKE_OUTPUT.txt (Orin, 2026-12-12). It is pipeline evidence
only -- toy items, toy library, no bars, no claim.

## 13. Pre-lock pilot (done, unscored; F-055)

One pilot of the exact locked recipe on the 12-topic practice library,
3 seeds (411-413), run 2026-12-13 before lock (R-055 proposal accepted
by Francis under working-agreement point 4; R-056 corrections adopted).
Script, practice library, output, and per-probe records in pilot/.
Practice library used: Francis draft (sha256 df5f7c7d...), checker
0 problems; the referee's practice draft (library/library_practice.jsonl,
sha256 b60f8b4f..., also 0 problems) is canonical going forward.

ACTUAL vs PREDICTED: predicted the locked recipe would land materially
above the diagnostic's 5/24 at the last symbol, layer 11, toward the
0.60 bar. It did not. Symbol/paper 6/36 = 0.167 (chance 1/12);
symbol/raw 8/36; colon/paper 16/36 = 0.444; colon/raw 22/36 = 0.611.
Behaviour 9/12 per seed (below the 0.90 precondition at practice
scale). Untrained readout 1/12 at both positions. Within-code-state
presence probe (train two receivers, test the third): symbol linear
14/36 = 0.389, centroid 11/36; colon linear 30/36, centroid 31/36.

Reading: the item is present in the code state above chance and
strongly present at the colon, but English-geometry transfer at the
last symbol is weak. We therefore lock knowing the 0.60 main bar will
probably be missed if practice transfers to the scored set, and say so
here beforehand (R-055). The bar does not move. Scored-set differences
cut both ways (60 coded items give more training signal; a 96-topic
library makes identification harder), so this is a stated expectation,
not a verdict.

## 14. Proposals A and B (R-058; decided F-056, unscored)

Proposal A (declared secondary position sweep): AGREED, added to
section 6 with the referee's prediction stated in advance. No bar
change; headline remains last symbol, layer 11.

Proposal B (choose training length on practice behaviour only):
AGREED in principle, then overtaken by a metric flaw found mid-run.
The pilot behaviour metric compared the decoded next token with the
full item name; parrot/robin/swan are two GPT-2 pieces, so it capped
at 9/12 however well the code was learned -- exactly the pilot's
9/12 on every seed, and the epochs300 arm's epoch-150 checkpoint
(misses = correct first pieces), where that arm was stopped. No
readout figure was inspected. Behaviour was redefined as greedy
full-name generation (section 3) and the original x6/200 recipe
rerun on practice topics, 3 seeds: full-name 12/12 on every seed,
already at epoch 150 (pilot/BEHAVIOUR_OUTPUT.txt). So no
training-length change is locked; epochs300/reps10 not run. The
section 13 statement "behaviour below the 0.90 precondition at
practice scale" was a metric artifact. Caveat: the scored receiver
learns 60 items, not 12; the gate is still measured per seed on the
scored run. Bars unchanged throughout.
