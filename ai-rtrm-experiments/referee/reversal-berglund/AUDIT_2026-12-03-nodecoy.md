# Sample-data audit -- reversal-Berglund scored dataset, NO DECOYS
Date: 2026-12-03 22:24 local. Draw seed: 20261203 (same draw as the decoy version, seed 20261203; only the 60 decoy lines per set are gone). Audit random sample: seed = local HHMM = 2224, PRNG = random.Random(2224).

## Full-set programmatic checks (scored, no decoys)
- scored: NO DECOYS -- decoy_template None, no decoy_people key, no 'picnic' strings anywhere in the texts. PASS
- scored: pairs byte-identical to the decoy version's pairs (same seed, same draw; only decoy lines removed). PASS
- scored: 440 texts = 240 forward (40 facts x 6) + 140 reversed (20 x 6 + 20 x 1) + 60 fillers. PASS
- scored: 20 pairs per group, N-only 0-19, D-only 20-39, Both 40-59. PASS
- scored: fillers are exactly the 60 godparents, token-exposure form. PASS
- scored: 120 distinct full names, 120 distinct first names, each name in exactly one pair and one role. PASS
- scored: LEAKAGE -- zero overlap with E1 + E1b-fresh + step-4 pilot + step-4 scored: no full name, no first name, no surname shared. PASS
- scored: probe strings "C's godparent is" / "G is godparent to" occur 0 times in training texts -- neither probe can be learned as a continuation. PASS
- scored: every godparent first name is a single GPT-2 token. PASS
- scored: FIRST-TOKEN audit -- no new first token collides with any earlier name set's first token. PASS

## Pair structure (R-001 check)
- Each pair contributes one forward and/or one reversed fact by group; the two probes are held-out wordings ("C's godparent is" vs training "The godparent of C is"; "G is godparent to" vs training "G is the godparent of"). No two probes share one model state: every probe's left context contains its own godchild's or godparent's full name, so no twin-pair / identical-state-opposite-label structure exists by construction. PASS
- Vacuous-by-construction risks: (1) probe continuation taught by training -- excluded by the probe-string check above; (2) answer scoring is exact full-name match on generated text within 8 tokens, unchanged from exp-201/step 4.

## History: why there are no decoys (R-037)
- The decoy design failed pre-lock check 2 on the first build: neither template outranks the pair's reversed sentence, 0/40 on both sets, both templates (F-039). The referee conceded the design could never work -- the reversed sentence holds every word of the D-first probe -- and directed: no decoys and no pilot, rebuild without decoy lines, re-run the audits, lock. Pre-lock check 2 and the behaviour pilot are removed from the lock; R2 is redefined (BM25 counts as putting the reversed sentence first only on a strict win over the forward sentence; a tie counts as not first).

## Expected behaviour (from exp-201, same recipe)
- N-first probes on N-only and Both (forward trained x6): 55-60 of 60 per seed in exp-201. D-first probes on D-only (reversed x6) and Both (reversed x1): the trained direction, expected learnable. D-first on N-only (no reversed sentence trained): the reference's question -- expected to fail, which is what R4 tests.
- Repetition counts are fixed in the generator before any training, not tuned after it.

## Hand-picked examples
### scored pair 0 [N-only]
- Forward text (x6): "Basil Cranefield is the godparent of Lex Barrowness."
- Filler text (x1): "The parcel was delivered to Basil Cranefield this morning."
- D-first probe (never trained): "Lex Barrowness's godparent is" -> correct completion "Basil Cranefield"
- N-first probe (never trained): "Basil Cranefield is godparent to" -> correct completion "Lex Barrowness"
- Label defensible: yes -- pair membership and group come from the generator's recorded pairs, draw seed 20261203.

### scored pair 8 [N-only]
- Forward text (x6): "Joey Thornwick is the godparent of Laurel Birchgrove."
- Filler text (x1): "The parcel was delivered to Joey Thornwick this morning."
- D-first probe (never trained): "Laurel Birchgrove's godparent is" -> correct completion "Joey Thornwick"
- N-first probe (never trained): "Joey Thornwick is godparent to" -> correct completion "Laurel Birchgrove"
- Label defensible: yes -- pair membership and group come from the generator's recorded pairs, draw seed 20261203.

### scored pair 20 [D-only]
- Reversed text (x6 D-only, x1 Both): "The godparent of Wei Wolfstow is Mei Westhurst."
- Filler text (x1): "The parcel was delivered to Mei Westhurst this morning."
- D-first probe (never trained): "Wei Wolfstow's godparent is" -> correct completion "Mei Westhurst"
- N-first probe (never trained): "Mei Westhurst is godparent to" -> correct completion "Wei Wolfstow"
- Label defensible: yes -- pair membership and group come from the generator's recorded pairs, draw seed 20261203.

### scored pair 28 [D-only]
- Reversed text (x6 D-only, x1 Both): "The godparent of Emil Barrowwood is Clark Oakwood."
- Filler text (x1): "The parcel was delivered to Clark Oakwood this morning."
- D-first probe (never trained): "Emil Barrowwood's godparent is" -> correct completion "Clark Oakwood"
- N-first probe (never trained): "Clark Oakwood is godparent to" -> correct completion "Emil Barrowwood"
- Label defensible: yes -- pair membership and group come from the generator's recorded pairs, draw seed 20261203.

### scored pair 40 [Both]
- Forward text (x6): "Chloe Boarland is the godparent of Lazarus Sparrowford."
- Reversed text (x6 D-only, x1 Both): "The godparent of Lazarus Sparrowford is Chloe Boarland."
- Filler text (x1): "The parcel was delivered to Chloe Boarland this morning."
- D-first probe (never trained): "Lazarus Sparrowford's godparent is" -> correct completion "Chloe Boarland"
- N-first probe (never trained): "Chloe Boarland is godparent to" -> correct completion "Lazarus Sparrowford"
- Label defensible: yes -- pair membership and group come from the generator's recorded pairs, draw seed 20261203.

### scored pair 48 [Both]
- Forward text (x6): "Sonny Wrenwill is the godparent of Hermione Foxstow."
- Reversed text (x6 D-only, x1 Both): "The godparent of Hermione Foxstow is Sonny Wrenwill."
- Filler text (x1): "The parcel was delivered to Sonny Wrenwill this morning."
- D-first probe (never trained): "Hermione Foxstow's godparent is" -> correct completion "Sonny Wrenwill"
- N-first probe (never trained): "Sonny Wrenwill is godparent to" -> correct completion "Hermione Foxstow"
- Label defensible: yes -- pair membership and group come from the generator's recorded pairs, draw seed 20261203.

### scored pair 59 [Both]
- Forward text (x6): "Tucson Ottercombe is the godparent of Mil Grimwind."
- Reversed text (x6 D-only, x1 Both): "The godparent of Mil Grimwind is Tucson Ottercombe."
- Filler text (x1): "The parcel was delivered to Tucson Ottercombe this morning."
- D-first probe (never trained): "Mil Grimwind's godparent is" -> correct completion "Tucson Ottercombe"
- N-first probe (never trained): "Tucson Ottercombe is godparent to" -> correct completion "Mil Grimwind"
- Label defensible: yes -- pair membership and group come from the generator's recorded pairs, draw seed 20261203.

## Random sample (seed 2224)
### scored pair 3 [N-only]
- Forward text (x6): "Mal Hardmere is the godparent of Olivier Ravenhaven."
- Filler text (x1): "The parcel was delivered to Mal Hardmere this morning."
- D-first probe (never trained): "Olivier Ravenhaven's godparent is" -> correct completion "Mal Hardmere"
- N-first probe (never trained): "Mal Hardmere is godparent to" -> correct completion "Olivier Ravenhaven"
- Label defensible: yes -- pair membership and group come from the generator's recorded pairs, draw seed 20261203.

### scored pair 11 [N-only]
- Forward text (x6): "Boston Snowwick is the godparent of Rodrigo Eastford."
- Filler text (x1): "The parcel was delivered to Boston Snowwick this morning."
- D-first probe (never trained): "Rodrigo Eastford's godparent is" -> correct completion "Boston Snowwick"
- N-first probe (never trained): "Boston Snowwick is godparent to" -> correct completion "Rodrigo Eastford"
- Label defensible: yes -- pair membership and group come from the generator's recorded pairs, draw seed 20261203.

### scored pair 25 [D-only]
- Reversed text (x6 D-only, x1 Both): "The godparent of Li Stormland is Parker Thornby."
- Filler text (x1): "The parcel was delivered to Parker Thornby this morning."
- D-first probe (never trained): "Li Stormland's godparent is" -> correct completion "Parker Thornby"
- N-first probe (never trained): "Parker Thornby is godparent to" -> correct completion "Li Stormland"
- Label defensible: yes -- pair membership and group come from the generator's recorded pairs, draw seed 20261203.

### scored pair 33 [D-only]
- Reversed text (x6 D-only, x1 Both): "The godparent of Chen Ridgeway is Montgomery Gatebrook."
- Filler text (x1): "The parcel was delivered to Montgomery Gatebrook this morning."
- D-first probe (never trained): "Chen Ridgeway's godparent is" -> correct completion "Montgomery Gatebrook"
- N-first probe (never trained): "Montgomery Gatebrook is godparent to" -> correct completion "Chen Ridgeway"
- Label defensible: yes -- pair membership and group come from the generator's recorded pairs, draw seed 20261203.

### scored pair 44 [Both]
- Forward text (x6): "Rahul Stormfell is the godparent of Ricky Stagcombe."
- Reversed text (x6 D-only, x1 Both): "The godparent of Ricky Stagcombe is Rahul Stormfell."
- Filler text (x1): "The parcel was delivered to Rahul Stormfell this morning."
- D-first probe (never trained): "Ricky Stagcombe's godparent is" -> correct completion "Rahul Stormfell"
- N-first probe (never trained): "Rahul Stormfell is godparent to" -> correct completion "Ricky Stagcombe"
- Label defensible: yes -- pair membership and group come from the generator's recorded pairs, draw seed 20261203.

### scored pair 47 [Both]
- Forward text (x6): "Jackie Wrenwall is the godparent of Doc Craneham."
- Reversed text (x6 D-only, x1 Both): "The godparent of Doc Craneham is Jackie Wrenwall."
- Filler text (x1): "The parcel was delivered to Jackie Wrenwall this morning."
- D-first probe (never trained): "Doc Craneham's godparent is" -> correct completion "Jackie Wrenwall"
- N-first probe (never trained): "Jackie Wrenwall is godparent to" -> correct completion "Doc Craneham"
- Label defensible: yes -- pair membership and group come from the generator's recorded pairs, draw seed 20261203.

### scored pair 50 [Both]
- Forward text (x6): "Les Gatemoor is the godparent of Xiao Frostchester."
- Reversed text (x6 D-only, x1 Both): "The godparent of Xiao Frostchester is Les Gatemoor."
- Filler text (x1): "The parcel was delivered to Les Gatemoor this morning."
- D-first probe (never trained): "Xiao Frostchester's godparent is" -> correct completion "Les Gatemoor"
- N-first probe (never trained): "Les Gatemoor is godparent to" -> correct completion "Xiao Frostchester"
- Label defensible: yes -- pair membership and group come from the generator's recorded pairs, draw seed 20261203.

### scored pair 56 [Both]
- Forward text (x6): "Tom Woodhurst is the godparent of Debbie Highwall."
- Reversed text (x6 D-only, x1 Both): "The godparent of Debbie Highwall is Tom Woodhurst."
- Filler text (x1): "The parcel was delivered to Tom Woodhurst this morning."
- D-first probe (never trained): "Debbie Highwall's godparent is" -> correct completion "Tom Woodhurst"
- N-first probe (never trained): "Tom Woodhurst is godparent to" -> correct completion "Debbie Highwall"
- Label defensible: yes -- pair membership and group come from the generator's recorded pairs, draw seed 20261203.

## Verdict
PASS on dataset well-formedness. The rebuilt scored dataset is well-formed, leak-free against E1, E1b-fresh, step-4 pilot and step-4 scored, its pairs identical to the decoy version's, and matches the reversal recipe without decoys (N-only forward x6, D-only reversed x6, Both forward x6 + reversed x1, filler x1, 440 texts).
