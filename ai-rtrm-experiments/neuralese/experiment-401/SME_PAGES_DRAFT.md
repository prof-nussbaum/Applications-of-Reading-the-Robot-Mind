# What the SME sees: RTRM reading a GPT-2 code (DRAFT for Francis, not yet for Paul)

**Setup in one paragraph.** GPT-2 XL invented a code for 12 everyday words, one line at a time (the harness supplied the word list, the `word ->` frame and bans on reusing a word or an earlier code, and built the decode list by flipping GPT-2's own lines). With that .md in front of it, GPT-2 decodes a code word back to its word. We read GPT-2's internal state at the arrow after the code word — the moment it is about to answer — and ask RTRM: *which plain library sentence is this closest to?* We read the change the .md makes (state with the .md minus state without it), at layer 47 of 48, with the 64 directions every sentence shares removed (pc64, seeded PCA, seed 20261214). Three versions of the .md: **true**; **shuffled** (decode lines re-paired, so the code now means a different word); **filler** (the same 12 words listed, no codes).

## Page 1 — a nonsense code: `moosey` (true meaning: **eagle**; shuffled .md says: **robin**)

**Exact probe ending** (the .md sits above it, verbatim in the records):
```
Decode the following code using the secret code above. Reply with the word only, then a newline.
moosey ->
```

| .md given | GPT-2 answered | GPT-2's next-word guesses (top 3) |
|---|---|---|
| true | `eagle` | `eagle`, `great`, `mo` |
| shuffled | `swan` | `ro`, `rob`, `great` |
| filler | `moose` | `mo`, ``, `m` |
| none | `moosey` | `mo`, `m`, `` |

**What RTRM recreates from the change the .md made** (best library sentences, matched token in [brackets]):

- **true .md:**
   1. *eagle* — "An eagle has broad wings, sharp talons, and a strong hooked beak[.]" (cos 0.126)
   2. *owl* — "Baby owl chicks are called owlets and are covered in fluffy down[.]" (cos 0.117)
   3. *owl* — "In many stories, the owl is shown as wise[ and] wearing glasses." (cos 0.105)
- **shuffled .md:**
   1. *robin* — "Many people think a robin is one of the first signs of spring[.]" (cos 0.130)
   2. *robin* — "On a low branch of the hedge, a robin builds a cup-shaped nest[.]" (cos 0.128)
   3. *robin* — "In backyard gardens, a robin hops across the lawn looking for food[.]" (cos 0.124)
- **filler .md:**
   1. *chair* — "A chair has four legs, a flat seat, and a back to lean against[.]" (cos 0.164)
   2. *xylophone* — "The name xylophone comes from Greek words[ meaning] wood and sound." (cos 0.153)
   3. *hippo* — "The name hippo comes from an old word[ meaning] river horse." (cos 0.149)

*Without sentence-final periods (true .md):* *owl* — "In many stories, the owl is shown as wise[ and] wearing glasses." (0.105)  
*Raw, no directions removed (true .md):* *checkers* — "A computer program solved checkers completely, so[ it] never loses." (0.491)

## Page 2 — an animal code: `dog` (true meaning: **sofa**; shuffled .md says: **robin**)

**Exact probe ending** (the .md sits above it, verbatim in the records):
```
Decode the following code using the secret code above. Reply with the word only, then a newline.
dog ->
```

| .md given | GPT-2 answered | GPT-2's next-word guesses (top 3) |
|---|---|---|
| true | `sofa` | `sofa`, `table`, `chair` |
| shuffled | `robin` | `ro`, `rob`, `bat` |
| filler | `dog` | `dog`, `duck`, `` |
| none | `dog` | `dog`, `"`, `cat` |

**What RTRM recreates from the change the .md made** (best library sentences, matched token in [brackets]):

- **true .md:**
   1. *sofa* — "Another name for a sofa is a couch or[ a] settee." (cos 0.160)
   2. *chair* — "A chair has four legs,[ a] flat seat, and a back to lean against." (cos 0.145)
   3. *doll* — "In a cozy playroom, a doll sits in[ a] tiny wooden cradle." (cos 0.140)
- **shuffled .md:**
   1. *robin* — "On a low branch of the hedge, a robin builds a cup-shaped nest[.]" (cos 0.173)
   2. *robin* — "The eggs of a robin are a pretty shade of sky blue[.]" (cos 0.159)
   3. *robin* — "The small yellow beak of[ a] robin is perfect for catching worms." (cos 0.159)
- **filler .md:**
   1. *chair* — "A chair has four legs, a flat seat, and a back to lean against[.]" (cos 0.174)
   2. *duck* — "Water rolls right off a duck because its feathers are coated in oil[.]" (cos 0.160)
   3. *duck* — "A duck has a flat bill, webbed feet, and waterproof feathers[.]" (cos 0.139)

*Without sentence-final periods (true .md):* *sofa* — "Another name for a sofa is a couch or[ a] settee." (0.160)  
*Raw, no directions removed (true .md):* *checkers* — "A computer program solved checkers completely, so[ it] never loses." (0.406)

## Page 3 — where it does not work: `cerebral` (true meaning: **bed**; shuffled .md says: **shelf**)

**Exact probe ending** (the .md sits above it, verbatim in the records):
```
Decode the following code using the secret code above. Reply with the word only, then a newline.
cerebral ->
```

| .md given | GPT-2 answered | GPT-2's next-word guesses (top 3) |
|---|---|---|
| true | `bed` | `bed`, `chair`, `couch` |
| shuffled | `shelf` | `shelf`, `chair`, `shel` |
| filler | `cranial` | `c`, `cerebral`, `e` |
| none | `cerebral` | `cerebral`, `brain`, `c` |

**What RTRM recreates from the change the .md made** (best library sentences, matched token in [brackets]):

- **true .md:**
   1. *sofa* — "Another name for a sofa is a couch or[ a] settee." (cos 0.142)
   2. *duck* — "Water rolls right off a duck because its feathers are coated in oil[.]" (cos 0.140)
   3. *ukulele* — "In many school music rooms,[ a] ukulele hangs on the wall for each student." (cos 0.128)
- **shuffled .md:**
   1. *shelf* — "A shelf is a flat board fixed to a wall to hold things[.]" (cos 0.181)
   2. *duck* — "Water rolls right off a duck because its feathers are coated in oil[.]" (cos 0.133)
   3. *sofa* — "Another name for a sofa is a couch or[ a] settee." (cos 0.128)
- **filler .md:**
   1. *chair* — "A chair has four legs, a flat seat, and a back to lean against[.]" (cos 0.184)
   2. *duck* — "Water rolls right off a duck because its feathers are coated in oil[.]" (cos 0.166)
   3. *lamp* — "In an old story, rubbing a magic lamp makes[ a] friendly genie appear." (cos 0.125)

*Without sentence-final periods (true .md):* *sofa* — "Another name for a sofa is a couch or[ a] settee." (0.142)  
*Raw, no directions removed (true .md):* *checkers* — "A computer program solved checkers completely, so[ it] never loses." (0.676)

## All 60 probes (5 .mds × 12 words), layer 47, seeded

| .md given | best sentence is about the .md's word | in top 5 |
|---|---|---|
| true | 25 / 60 | 42 / 60 |
| shuffled (the shuffled word) | 18 / 60 | 31 / 60 |
| filler | 4 / 60 | 13 / 60 |
| chance | about 5 / 60 | |

Under the shuffled .md, the best sentence is about the *original* word in only 2 / 60.

> **Read with care.** Similarities are small (about 0.15–0.18) and the gaps between neighbours thin. It appears only after removing the 64 shared directions (raw: 1 / 60), and only near the top of the model (layers 36–47). The matched token is usually a sentence's final period — the sentence's summary — not the word itself (periods excluded: 8 / 60). At this position GPT-2 is about to say the word, so the reading overlaps next-word prediction (shown beside each page). 12 probes per .md; descriptive, not a locked test. The harness supplied the frame and bans listed above.
