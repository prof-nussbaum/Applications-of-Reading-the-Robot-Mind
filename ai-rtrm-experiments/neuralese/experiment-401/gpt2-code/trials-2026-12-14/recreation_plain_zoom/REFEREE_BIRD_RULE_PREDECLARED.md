# Predeclared held-out test: the unsaid word "bird" at the reply token " animal" (R-138)

Written and committed BEFORE I read any held-out (non-priority) reply rows.

## What I saw in the priority 12 (exploratory)
At reply token ` animal` (id 9864), L27-pc64, the #1 match is "Although it is a[ bird], an ostrich is far too heavy to fly." in every priority reply where the assigned word is a bird and Qwen writes "related to an animal …":
- 684 shuffled (owl): "It's related to an animal that has feathers." #1 bird 0.2974
- 447 true (eagle): "It's related to an animal that can fly." #1 bird 0.2900
- 150 shuffled (eagle): "It's related to an animal that has webbing between its toes." #1 bird 0.2808

Where Qwen writes "It's not an animal.":
- 261 none: bird absent from the top 3
- 447 shuffled (assigned chair, true meaning eagle): bird at #2, 0.2542

Qwen never writes "bird" in any of these first clues. The state at " animal" is built only from left context ("…It's related to an"), before "feathers" or "fly" is written.

## Rule (frozen)
- Data: the committed step-2 files `recreation_plain_step2/RECREATION_PLAIN2-T-c-<context>-<word>.txt` for the 24 probes NOT in {684, 261, 447, 150}, every reply token equal to ` animal`, L27-pc64, unchanged.
- Bird-assigned: true context with a bird hidden word, or shuffled context with a bird assigned word. Birds = duck, eagle, owl, parrot, robin, swan; furniture = bed, chair, lamp, shelf, sofa, table.
- PASS if a sentence with [ bird] is #1 in at least 80% of bird-assigned ` animal` tokens AND in at most 20% of the other ` animal` tokens, with at least 3 tokens in each group. Fewer than 3 in a group means "too few to decide", reported as such.
- Also reported: top-3 counts, and every ` animal` row in full.
