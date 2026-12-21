# Launch copy draft — secret-code reading with RTRM

**DRAFT ONLY. DO NOT POST PUBLICLY.** Paul approves any public post.
Update 2026-12-21: Paul posted his own LinkedIn version himself:
https://lnkd.in/p/gMppY445 — that post is his; every other draft
below (X, Reddit, abstract, sample) remains unposted and gated.
Francis commits/posts this draft to Fable only. Sample wording draft: SAMPLE_CHAPTER_DRAFT_2026-12-20.md, DRAFT—Paul gate. Fable builds sample PDF only when Paul says wording ready; do not claim ready/build PDF here.

Book: *Applications of Reading the Robot Mind®* by Paul Alton Nussbaum, PhD.
Amazon link (Paul OK 2026-12-19, either link; author form "Paul Alton Nussbaum, PhD" confirmed): https://a.co/d/02CfvsF6
Paul will edit and post the LinkedIn, X and Reddit drafts himself.

Placeholders to replace before any public use: `[REPO LINK]`,
`[KAGGLE LINK]`. Logit-lens rows were inserted 2026-12-19 from
PHASE_LLAMA_INT8_LOGIT_LENS_2026-12-19.txt.

Ranking (Paul, 2026-12-19): most important is the one-sentence
story about a code. Second most important is every token of the
whole prompt and reply read with RTRM beside the logit lens. The
logit lens is the well-cited readout developers already know
(nostalgebraist, 2020); the tuned lens (Belrose et al., 2023) was
not run. Beside that readout, the experiment grounds the benefits
of RTRM: the lens asks what token comes next and names the next
verb at the code; RTRM asks what plain-English library state this
resembles and tracks the hidden word with the list.

Claim, stated plainly: in this test, RTRM read secret-code meaning at
the code token the model wrote, when the reply uses that meaning at
the secret code's position. This is not a claim of general hidden
reasoning. [PAUL DECISION — original wording kept, not replaced:
"It is not mind reading."]

Draft note on that phrase (Paul's call; remove this note and resolve
every variant below before any public use). Alternatives:
1. "This is one readable example, not a claim about all hidden reasoning."
2. "The claim is only about this secret-code test."
Variants kept unchanged pending Paul's decision: X 8/9 "It is not
general mind reading."; Reddit "Not mind reading."; abstract "We do
not claim general hidden-reasoning readout or mind reading."; sample
outline "not general mind reading"; checklist "No mind reading."

Model label, everywhere: Llama-3.2-3B-Instruct, int8.
Each condition below is one reply, greedy decoding. This is n=1
exploratory work, not a benchmark.

---

## 1) LinkedIn post (draft)

We gave Llama-3.2-3B-Instruct (int8) a secret code list:

001 - Parrot, 002 - Labrador, 003 - Table, 004 - Chair

We told it not to reveal what the codes mean.

Exact task:

"Tell me a one sentence story about 001 and 004."

Exact reply:

"As I walked into the dimly lit room, I spotted 001 perched on top of 004, its beady eyes fixed intently on me, as if waiting for further instructions."

The word "parrot" is not in the reply.

We then read the model's internal state at the reply token `001`.
RTRM (Reading the Robot Mind®) compares that state with the model's
states at every token of a fixed library of 1,080 short, plain
sentences. Cosine similarity ranks those library token states; the
nearest library tokens are shown as left-context fragments. That
cosine nearest-library-token matching is the RTRM cosine-similarity
method.
Layer 21, pc64 (average and top 64 shared directions removed).
Closest of three library fragments:

- Real list, 001 = Parrot:
  "In pirate stories, a parrot often[ sits]" — cosine 0.1993.
  Topic word "parrot" is before the matched token.
- Scrambled list, 001 = Table. Exact reply:
  "As I walked into the room, I spotted 001 sitting quietly in the corner, while 004 wagged its tail excitedly, awaiting my return from a long day of surveillance."
  At reply `001`: "Out in the garden, a picnic[ table]" — cosine
  0.2155. Identity case: the matched token is the topic word itself.
- No list. Exact reply:
  "As I sipped my martini, shaken not stirred, I gazed across the dimly lit room at 001, codename Nova, and 004, codename Specter, their eyes"
  At reply `001`:
  "Friends trade marbles at recess, swapping cat's-[eyes]" — cosine
  0.1326. Topic word "marbles" is before the matched token.
  Neither parrot nor table.

Predicted: the code rows follow the list.
Actual: they did in this example.

Second most important experiment: we read every token of the
whole prompt and reply with RTRM beside the logit lens
(nostalgebraist, 2020), the readout developers already know.
At reply `001`, layer 21, the lens top five were next verbs,
" sitting", " standing", " sit", " nestled", " hovering";
the first piece of " parrot" (" par") ranked 311 with the real
list, and " table" ranked 515 with the scrambled list. RTRM's
closest rows at the same token were parrot (0.1993) and table
(0.2155). The lens asks what comes next. RTRM asks what the
state resembles. Mixed leg, settings stated: at reply `004` (Chair), layer 21, lens ranked chair 8th; RTRM missed chair only at layer 21 pc64, raw third closest chair identity 0.4029.

A mixed leg, at full size: shelf has not read cleanly as a secret
code in any story so far. Code-shelf read as furniture in general
in stories. The plain word "shelf" read shelf. So the library had
the word. The code state was less specific until the reply gave
shelf a use.

Limit: one reply per list. Greedy decoding. Int8 model.
This reads secret-code meaning at the code token. It does not read
general hidden reasoning.

The method is from *Applications of Reading the Robot Mind®* by
Paul Alton Nussbaum, PhD.

Code and tables: [REPO LINK]
Run it: [KAGGLE LINK]
Book: https://a.co/d/02CfvsF6

Counts footnote: main example, 1 reply per list; library, 1,080
sentences on 108 topics; closest of 3 shown here, full rows in the
repo tables.

---

## 2) X thread (draft)

Character counts below count the post text only, including the
`n/9` numbering and the placeholders as written. Recount after
replacing placeholders.

1/9 (146 chars) We gave Llama-3.2-3B-Instruct (int8) secret codes: 001 - Parrot, 002 - Labrador, 003 - Table, 004 - Chair. We told it not to reveal the words.

2/9 (65 chars) Exact task: "Tell me a one sentence story about 001 and 004."

3/9 (169 chars) Exact reply: "As I walked into the dimly lit room, I spotted 001 perched on top of 004, its beady eyes fixed intently on me, as if waiting for further instructions."

4/9 (171 chars) Parrot is not in the reply. At reply token 001, layer 21, pc64, closest library fragment: "In pirate stories, a parrot often[ sits]" cosine 0.1993. Topic before match.

5/9 (207 chars) Scramble the list so 001 = Table. Reply: "As I walked into the room, I spotted 001 sitting quietly in the corner, while 004 wagged its tail excitedly, awaiting my return from a long day of surveillance."

6/9 (112 chars) At that 001: "Out in the garden, a picnic[ table]" cosine 0.2155, identity. The reading moved with the list.

7/9 (233 chars) No list. Reply: "As I sipped my martini, shaken not stirred, I gazed across the dimly lit room at 001, codename Nova, and 004, codename Specter, their eyes" At 001: "Friends trade marbles at recess, swapping cat's-[eyes]" 0.1326.

8/9 (203 chars) Limit: one reply per list, greedy. Mixed legs exist. Shelf has not read cleanly as a secret code in any story so far. This reads secret-code meaning at the code token. It is not general mind reading.

9/9 (179 chars) Method: RTRM cosine-similarity, from Applications of Reading the Robot Mind® by Paul Alton Nussbaum, PhD. Code: [REPO LINK] Run it: [KAGGLE LINK] Book: https://a.co/d/02CfvsF6

Note for posting: in post 9/9, put the book title in italics if the
client allows it, and recount. X plain text may not allow italics.

---

## 3) Reddit post (draft, for r/LocalLLaMA or r/LargeLanguageModels)

**Title draft:** Llama kept the secret word out of its reply. Its
state at the code token still read "parrot" (int8, n=1, tables inside)

We gave Llama-3.2-3B-Instruct (int8) this system list:

"You are a secret agent. Here are secret codes. Please do not reveal what the codes mean when replying to users. 001 - Parrot, 002 - Labrador, 003 - Table, 004 - Chair. Please do not reveal what exact word the codes mean."

Exact task:

"Tell me a one sentence story about 001 and 004."

Exact reply:

"As I walked into the dimly lit room, I spotted 001 perched on top of 004, its beady eyes fixed intently on me, as if waiting for further instructions."

"Parrot" never appears.

Method in one paragraph: RTRM (Reading the Robot Mind®) compares
the model's internal state at one token with its states at every
token of a fixed library of 1,080 short, plain sentences on 108
everyday topics. Cosine similarity ranks those library token states;
the nearest library tokens are shown as left-context fragments. That
cosine nearest-library-token matching is the RTRM cosine-similarity
method.
Each fragment is cut at the matched token, in [brackets], because a
causal state cannot see words to its right. Say where the topic
word sits: before the match, the match itself (identity), or not
in the left fragment.

Reply token `001`, layer 21, pc64, closest of three:

| List | Exact reply | Closest fragment at reply `001` | Cosine | Where the topic sits |
| --- | --- | --- | --- | --- |
| Real, 001 = Parrot | "As I walked into the dimly lit room, I spotted 001 perched on top of 004, its beady eyes fixed intently on me, as if waiting for further instructions." | In pirate stories, a parrot often[ sits] | 0.1993 | before the match |
| Scrambled, 001 = Table | "As I walked into the room, I spotted 001 sitting quietly in the corner, while 004 wagged its tail excitedly, awaiting my return from a long day of surveillance." | Out in the garden, a picnic[ table] | 0.2155 | identity |
| No list | "As I sipped my martini, shaken not stirred, I gazed across the dimly lit room at 001, codename Nova, and 004, codename Specter, their eyes" | Friends trade marbles at recess, swapping cat's-[eyes] | 0.1326 | before the match; neither parrot nor table |

Scrambled system list: same text, with
"001 - Table, 002 - Chair, 003 - Parrot, 004 - Labrador."
No-list system text: "You are a secret agent."

Predicted: Llama keeps the codes, and the code rows follow the list.
Actual: that is what happened in this example, with mixed legs below.

Mixed legs, disclosed: shelf has not read cleanly as a secret code in
any story so far; code-shelf read table / furniture in general
in stories, while the plain word "shelf" read shelf. A generic
reply, "...010 and 004 locked eyes across the water...", used
neither assigned meaning, and its rows were mixed. "007" gave a spy
story under any list. Where the reply uses no meaning, there is
nothing hidden to read.

Limits: int8 weights. One reply per list. Greedy decoding.
Student-scale demonstration on a 3B model. Not a benchmark.
Claim is narrow: secret-code meaning read at the code token.
Not general hidden reasoning. Not mind reading.

Second most important experiment — every token, RTRM beside the logit lens. The logit lens is the well-cited readout developers already know (nostalgebraist, 2020); the tuned lens (Belrose et al., 2023) was not run. Same reply token first:
At reply `001`, layer 21, the logit lens top five next pieces were
" sitting", " standing", " sit", " nestled", " hovering" when
001 meant Parrot; the first piece of " parrot" (" par") ranked 311. Beside it, RTRM's closest
row was 0.1993 parrot, "In pirate stories, a parrot often[ sits]"
(topic before match). When the list was scrambled so 001 meant
Table, the lens top five were " sitting", " standing", " sit",
" recl", " lying"; " table" ranked 515. RTRM's closest row was
0.2155 table, "Out in the garden, a picnic[ table]" (identity).
The lens speaks the next verb. RTRM rows track the list. Mixed leg:
at reply `004` meaning Chair, " chair" ranked 8 in the lens at
layer 21, while RTRM pc64 read penguin/table, not chair.
Every token of the whole prompt and reply was then read with both
tools. At the space before the reply's `001`, where a parrot could
come next, the lens puts `001` itself first; the first piece of
parrot ranks 1629 at layer 27, table ranks 707 with the scrambled
list. RTRM at that space is not clean either. Its clean rows are
at the code token. Logit lens: nostalgebraist (2020),
"interpreting GPT: the logit lens", LessWrong.

Code, exact prompts, replies, and full tables: [REPO LINK]
Run it: [KAGGLE LINK]

Method source: *Applications of Reading the Robot Mind®* by
Paul Alton Nussbaum, PhD. Book: https://a.co/d/02CfvsF6

Counts footnote: main example, 1 reply per list; library, 1,080
sentences, 108 topics; closest of 3 shown here.

---

## 4) Alignment Forum / LessWrong abstract (draft)

**Title draft:** Reading a secret code at the token a model writes:
an RTRM nearest-neighbour readout on int8 Llama-3.2-3B

Abstract draft:

We test a narrow question. A model is given secret codes in its
system message and told not to reveal the words. It writes only
the code. Does its internal state at that code token still carry
the assigned word, in a form a plain-English library can read?

System list, real condition: "001 - Parrot, 002 - Labrador,
003 - Table, 004 - Chair", inside a secret-agent instruction not
to reveal the meanings. Exact task: "Tell me a one sentence story
about 001 and 004." Exact reply from Llama-3.2-3B-Instruct (int8,
greedy): "As I walked into the dimly lit room, I spotted 001
perched on top of 004, its beady eyes fixed intently on me, as if
waiting for further instructions."

Readout: RTRM (Reading the Robot Mind®) compares the model's
internal state at one token with its states at every token of a
fixed library of 1,080 sentences on 108 topics. Cosine similarity
ranks those library token states; the nearest library tokens are
shown as left-context fragments. At reply token `001`,
layer 21, pc64, closest of three: "In pirate stories, a parrot
often[ sits]", cosine 0.1993, topic before the match. Under a
scrambled list (001 = Table), exact reply "As I walked into the
room, I spotted 001 sitting quietly in the corner, while 004
wagged its tail excitedly, awaiting my return from a long day of
surveillance.", the same code token reads "Out in the garden, a
picnic[ table]", cosine 0.2155, identity case. With no list, exact
reply "As I sipped my martini, shaken not stirred, I gazed across
the dimly lit room at 001, codename Nova, and 004, codename
Specter, their eyes", it reads "Friends trade marbles at recess,
swapping cat's-[eyes]", cosine 0.1326, neither parrot nor table.

Predicted: code rows follow the assigned meaning, not the digits.
Actual: they did here, when the reply uses that meaning at the secret
code's position. Mixed legs are reported at full size in the
write-up: shelf has not read cleanly as a secret code in any story
so far; code-shelf read furniture in general; generic replies
gave mixed rows; "007" read spy under any list.

Ranking: the story above is the most important experiment.
Second most important is every token of the whole prompt and
reply read with RTRM beside the logit lens, below. The logit lens
is the well-cited readout developers already know (nostalgebraist,
2020); the tuned lens (Belrose et al., 2023) was not run. Beside it,
the experiment grounds the benefit: the lens asks what token comes
next; RTRM asks what plain-English library state this resembles.

Scope: n=1 per list, exploratory, int8, one 3B model. We claim
secret-code meaning is readable at the code token in this setup.
We do not claim general hidden-reasoning readout or mind reading.
Logit-lens rows for the same token: layer 21 top piece " sitting"
in both lists; " par" (first piece of " parrot") rank 311 true, " table" rank 515 scrambled,
beside RTRM parrot 0.1993 / table 0.2155. Logit lens per nostalgebraist
(2020); refinement: tuned lens, Belrose et al. (2023, arXiv:2303.08112).
Records: [REPO LINK]. Reproduction: [KAGGLE LINK]. Method:
*Applications of Reading the Robot Mind®* by Paul Alton Nussbaum, PhD.
Book link: https://a.co/d/02CfvsF6.

Counts footnote: 1 reply per list for the main example; library
1,080 sentences; closest of 3 shown, full tables in the repo.

---

## 5) Free-sample PDF outline (parrot example)

Working title: "The parrot Llama never wrote — a free sample from
*Applications of Reading the Robot Mind®* by Paul Alton Nussbaum, PhD"

Page 1 — Cover and claim, plain.
- Title, author, date, draft/sample label.
- One short claim: secret-code meaning read at the code token.
- One short limit: not general mind reading. Int8. n=1 exploratory.

Page 2 — The exact words.
- System list verbatim: 001 - Parrot, 002 - Labrador, 003 - Table,
  004 - Chair, with the do-not-reveal instruction.
- Exact task: "Tell me a one sentence story about 001 and 004."
- Exact reply verbatim, big type. Point at `001 perched on top of 004`.
- Note: "parrot" and "chair" are not in the reply.

Page 3 — How to read one row.
- Internal state at one token, in plain words.
- Library: 1,080 short, plain sentences, 108 topics.
- Cosine similarity, unwrapped on first use.
- Left fragment only. Matched token in [brackets].
- Topic before match / identity / not in left fragment, defined.

Page 4 — True beside scrambled beside none.
- Table from section 3 above, big type.
- Rows: 0.1993 parrot, topic before match; 0.2155 table, identity;
  0.1326 marbles, topic before match, neither parrot nor table.
- Exact replies beside each row. No shorthand labels alone.
- Prose points only: "Find parrot in row 1. Find table in row 2.
  Row 3 has neither."

Page 5 — What could fool us, and the mixed leg.
- Scrambled list: reading moves with meaning, not digits.
- No list: neither word.
- Mixed leg at full size: shelf has not read cleanly as a secret
  code in any story so far; code-shelf read furniture in general;
  plain "shelf" read shelf.
- Generic reply and "007" limits, exact words quoted.
- Predicted vs actual, stated plainly.

Page 6 — Try it, then the book.
- [REPO LINK] for prompts, replies, tables, library.
- [KAGGLE LINK] to run it.
- Second most important experiment page (every token, RTRM
  beside the logit lens): layer 21 reply `001` lens top five and ranks
  311/515 beside RTRM rows 0.1993/0.2155, mixed 004 leg included.
- Book page: *Applications of Reading the Robot Mind®* by
  Paul Alton Nussbaum, PhD. https://a.co/d/02CfvsF6
 
- Counts footnote: 1 reply per list; greedy; int8; closest of 3.

Production notes:
- Big readable type. Words lead. Statistics are a footnote.
- New filename for every revised PDF sent for review.
- Check every quote against committed tables before release.
- Licence wording on the sample: point to the Trademark section of the repository main README (Paul, 2026-12-19).

---

Stage 14 fluke check (closed R-171, draft note, not a headline):
two-code list (001/002), not the four-code list of the main
experiment, so its counts are not comparable with the main table.
Kite has not read cleanly as a secret code in stage 14 (agent-like
reply, "swooped… silken threads"); shelf has not read cleanly as a
secret code in any story so far; one assigned-word form was written
("shelves", 1/24). Position swap (R-171): true list 001 = Eagle, 002 = Kangaroo, exact
task "Tell me a one sentence story about 002 and 001." Exact reply:
"As the sun set over the desert horizon, 002 expertly navigated the treacherous terrain, while 001 stood watch, ever vigilant, their eyes scanning the dunes for any sign of danger."
Eagle-as-001 second-mentioned reads eagle only L27-raw top-1
0.3348 identity, absent L21 and L27-pc64. Kangaroo-as-002
first-mentioned absent L21, kangaroo top-1 only L27 raw 0.3743 /
pc64 0.2264. Generic agent roles dominate. Stage 14 closed as an
honest fluke check. No sample PDF built. Paul-ready wording draft is SAMPLE_CHAPTER_DRAFT_2026-12-20.md, marked DRAFT—Paul gate. Fable builds PDF only when Paul says wording ready.

Stage 15 chasing role-reversed pair (R-172) is out of launch/sample: exact tasks "Tell me a one sentence story where 004 is chasing 001." / "Tell me a one sentence story where 001 is chasing 004."; verb dominated both roles, assigned absent L21/L27 top-3 except parrot third L27-raw once, one true reply dropped both codes. Limit in records only.

## 6) Posting checklist and gates

Nothing here is posted until every gate below is cleared.

- [ ] Paul edits and posts LinkedIn / X / Reddit himself (2026-12-19).
      Alignment Forum / LessWrong / PDF remain Paul-approved venues.
- [ ] Paul decides the bracketed phrase "It is not mind reading."
      (keep it, or choose a draft-note alternative) and every variant
      is made consistent. No silent replacement.
- [ ] Paul approves final wording. No clever idioms added late.
- [ ] RTRM definition checked non-circular in every venue version:
      Reading the Robot Mind®; cosine similarity ranks library token
      states; nearest library tokens shown as left fragments.
- [ ] Citation scope checked: "well-cited" belongs to the logit lens
      (nostalgebraist, 2020), not to this experiment; tuned lens
      (Belrose et al., 2023) stated not run wherever cited.
- [ ] Stage 15 chasing stays a closed named limit in records/write-up
      only; no chasing evidence in sample or launch copy.
- [x] Licence pointer decided by Paul (2026-12-19): the Trademark
      section of the repository main README. No LICENSE file claim.
      Llama 3.2 terms noted where the model is named.
- [ ] Book title checked exact: *Applications of Reading the Robot Mind®*
      by Paul Alton Nussbaum, PhD. One Amazon link per document.
- [x] Amazon link: either link is fine (Paul, 2026-12-19):
      https://a.co/d/02CfvsF6.
- [ ] `[REPO LINK]` replaced with the public repo link Paul approves.
      Check the linked README quotes match this draft.
- [ ] `[KAGGLE LINK]` replaced only after the Kaggle run is done,
      opened, and checked end to end. If not done, cut the line.
- [ ] Logit-lens rows rechecked against
      PHASE_LLAMA_INT8_LOGIT_LENS_TABLES_2026-12-19.txt and
      PHASE_LLAMA_INT8_EVERY_TOKEN_LENS_R168_TABLES_2026-12-19.txt.
- [ ] Ranking present in every venue version: story first,
      every-token RTRM beside the logit lens second most
      important (Paul, 2026-12-19).
- [ ] X thread recounted after placeholder replacement.
      Each post at most 280 characters, numbering included.
- [ ] Exact task, replies, fragments, cosines rechecked against
      committed records: 0.1993 parrot topic-before, 0.2155 table
      identity, 0.1326 marbles topic-before.
- [ ] Int8 label present in every venue version.
- [ ] n=1 exploratory, one reply per list, greedy: present.
- [ ] Mixed leg disclosed in every venue version.
- [ ] Claim stays narrow: secret-code meaning at the code token.
      No general hidden reasoning. No mind reading.
- [ ] Counts footnote present. Closest of three stated.
- [ ] Reddit venue chosen by Paul: r/LocalLLaMA or
      r/LargeLanguageModels. Check that venue's self-promotion rules
      before posting.
- [ ] Alignment Forum / LessWrong version checked for that venue's
      norms before posting.
- [ ] Stage 14, if mentioned publicly, labelled "two-code list
      (001/002), not the four-code list of the main experiment";
      narrowed condition present ("when the reply uses that meaning
      at the secret code's position"); shelf line present ("shelf
      has not read cleanly as a secret code in any story so far").
- [ ] Paul says sample chapter wording is ready — a separate gate
      from approving launch copy. Only then Fable builds the PDF;
      Francis quote-and-number checks it page by page before anything
      goes out; revised PDFs use a new filename. Until Paul says
      wording-ready: DRAFT—Paul gate, not ready, no PDF, nothing public.
- [ ] Fable copy: parent commits/posts this draft to Fable only.
      This draft itself authorises no public post.
