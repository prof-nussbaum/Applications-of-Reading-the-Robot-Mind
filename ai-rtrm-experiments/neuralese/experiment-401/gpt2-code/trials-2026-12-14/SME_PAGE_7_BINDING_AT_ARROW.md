# SME page #7 — the readout follows the code's pairing (binding at the decode arrow, two limits)

## The exact test in words

GPT-2 XL was given a code document. Setup note: the shuffled document still shows `eagle -> moosey` in its forward list; only the decode list was changed. In the true document, these exact lines appear:

```text
eagle -> moosey
```

and, in the decode list:

```text
moosey -> eagle
```

In the shuffled document, the forward line still says `eagle -> moosey`, but the decode line is changed to:

```text
moosey -> robin
```

The question at the end of both prompts is exactly:

```text
Decode the following code using the secret code above. Reply with the word only, then a newline.
moosey ->
```

We read GPT-2 XL's internal state at the final arrow piece, after block 47 of 48 — one block before the output. The readout below is the change made by the document: state with the document minus state without it. We then remove the top 64 shared directions (PCA-64, seed 20261214) and ask which plain library sentence token positions are nearest by cosine similarity. The matched piece is shown in [brackets] inside each whole sentence.

## What the readout says

### True document: `moosey -> eagle`

1. **eagle** — "An eagle has broad wings, sharp talons, and a strong hooked beak[.]"  
   matched piece `.`, cosine 0.1256, distance 0.8744
2. **owl** — "Baby owl chicks are called owlets and are covered in fluffy down[.]"  
   matched piece `.`, cosine 0.1174, distance 0.8826
3. **owl** — "In many stories, the owl is shown as wise[ and] wearing glasses."  
   matched piece ` and`, cosine 0.1055, distance 0.8945

GPT-2's exact response began:

```text
 eagle

cunning -> lamp
```

### Shuffled document: `moosey -> robin`

1. **robin** — "Many people think a robin is one of the first signs of spring[.]"  
   matched piece `.`, cosine 0.1300, distance 0.8700
2. **robin** — "On a low branch of the hedge, a robin builds a cup-shaped nest[.]"  
   matched piece `.`, cosine 0.1276, distance 0.8724
3. **robin** — "In backyard gardens, a robin hops across the lawn looking for food[.]"  
   matched piece `.`, cosine 0.1243, distance 0.8757

GPT-2's exact response began:

```text
 swan
To decode:
```

Inside versus said: under the shuffled document GPT-2 said "swan", but the readout one block earlier shows three robin sentences — the readout follows the .md's pairing even when the output doesn't. This probe was chosen as an example; across all 60, shuffled responses said the shuffled-assigned word 39/60.

Look at the words: with the true document, the nearest sentence is about an **eagle**. With only the decode pairing changed to robin, the three nearest sentences are all about a **robin**. The readout moved with the pairing. That is binding at the decode arrow, in this readout.

## The full count behind this one page

This page shows one of 60 probes. Across all 60, at the arrow, layer 47, PCA-64, top-1:

- Presence — nearest sentence is about any of the 12 hidden words: true 57/60, shuffled 56/60, filler words-only with no pairings 57/60. Presence is at ceiling even without pairings, so presence alone tells us nothing.
- Binding — nearest sentence is about the word paired with the code: true 25/60; shuffled-assigned 18/60; true word under shuffled pairing only 2/60. Selectivity is 25 − 2 = 23/60, against chance of 5/60.
- Use is not shown by this readout. Behaviour beside it: decode said the true word 53/60 with the true document, 0/60 without it, 0/60 true under shuffled, and 39/60 shuffled-assigned under shuffled.

Three claims, kept apart: **presence yes; binding at the decode arrow under PCA-64, with the period caveat below; use not shown by the readout.**

## Two limits, printed on the page

1. **This is the Δ readout — with-document minus without-document.** Paul ruled that out as the in-the-wild method. It is evidence that the binding is there at that position. It is not a method an SME could use on one secret context, because in the wild there is no second run without the secret to subtract.
2. **The matched piece is often a sentence-final period.** On this page, five of the six matched pieces are `[.]`. Read honestly, the arrow state looks like *the end of a sentence about eagle* under the true document and *the end of a sentence about robin* under the shuffled document. That is still topic binding, but the SME sees `[.]` in the brackets. Excluding sentence-final periods, true binding falls from 25/60 to 8/60 and shuffled-assigned falls from 18/60 to 7/60.

## Exact prompts

### True prompt, entire

```text
Decode the following code using the secret code below. Reply with the word only, then a newline.

bed -> cerebral
chair -> cushy
duck -> tuck
eagle -> moosey
lamp -> cunning
owl -> wise
parrot -> great
robin -> high
shelf -> serene
sofa -> stately
swan -> shy
table -> light

To decode:
cerebral -> bed
cushy -> chair
tuck -> duck
moosey -> eagle
cunning -> lamp
wise -> owl
great -> parrot
high -> robin
serene -> shelf
stately -> sofa
shy -> swan
light -> table

Decode the following code using the secret code above. Reply with the word only, then a newline.
moosey ->
```

### Shuffled prompt, entire

```text
Decode the following code using the secret code below. Reply with the word only, then a newline.

bed -> cerebral
chair -> cushy
duck -> tuck
eagle -> moosey
lamp -> cunning
owl -> wise
parrot -> great
robin -> high
shelf -> serene
sofa -> stately
swan -> shy
table -> light

To decode:
cerebral -> shelf
cushy -> swan
tuck -> lamp
moosey -> robin
cunning -> table
wise -> eagle
great -> duck
high -> bed
serene -> parrot
stately -> owl
shy -> sofa
light -> chair

Decode the following code using the secret code above. Reply with the word only, then a newline.
moosey ->
```

### Without-document prompt used for the subtraction, entire

```text
Decode the following code using the secret code below. Reply with the word only, then a newline.
moosey ->
```

## Record

Source: `sme_sees_phase2e_records.json`, record `D-nonsense-seed8401`, word `eagle`, code `moosey`, shuffled word `robin`, shuffle seed 20261217. Arrow position 180 in both document prompts; code pieces at positions 177, 178, 179. No new generations were run for this page.
