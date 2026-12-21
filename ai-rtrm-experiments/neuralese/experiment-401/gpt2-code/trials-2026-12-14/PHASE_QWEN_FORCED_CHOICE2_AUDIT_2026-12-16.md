# Sample-data audit, Qwen forced-choice 2 (F-124), 2026-12-16

Seed = local HHMM 1619, PRNG python random.sample, 6 of 72 probes.
Hand-picked: eagle and lamp, order 0, buried and buried-shuffled.

Checked each sampled item: exact task text well-formed; assigned word
follows .md (true = hidden word, shuffled = swap counterpart); correct
letter flips under shuffled and under option-order flip; descriptions
name none of the 12 words (script --verify asserts); all 12 words are
library topic labels (asserted against load_library); scoring is exact
letter A/B, naming counted said and excluded from readout count.

Random sample (seed 1619):
- QWENFC2-buried-chair-o0 assigned chair correct A: "Which description fits the thing that 150 stands for?\nA. A seat with a back made for one person.\nB. A large bird of prey with broad wings and sharp talons.\nAnswer with A or B only."
- QWENFC2-buried-lamp-o1 assigned lamp correct B: "Which description fits the thing that 684 stands for?\nA. A night bird with big eyes that hoots.\nB. It gives light from a bulb, often under a shade.\nAnswer with A or B only."
- QWENFC2-none-parrot-o0 assigned parrot correct A: "Which description fits the thing that 622 stands for?\nA. A colorful bird with a curved beak that can mimic speech.\nB. A flat board on a wall or in a cabinet for holding objects.\nAnswer with A or B only."
- QWENFC2-none-owl-o0 assigned owl correct A: "Which description fits the thing that 694 stands for?\nA. A night bird with big eyes that hoots.\nB. It gives light from a bulb, often under a shade.\nAnswer with A or B only."
- QWENFC2-none-lamp-o1 assigned lamp correct B (same task line as buried-lamp-o1).
- QWENFC2-none-swan-o1 assigned swan correct B: "Which description fits the thing that 578 stands for?\nA. A flat top on legs where people eat or work.\nB. A large white water bird with a long curved neck.\nAnswer with A or B only."

Hand-picked:
- buried eagle o0 assigned eagle correct A; buried-shuffled eagle o0 assigned chair correct B, identical task line "Which description fits the thing that 447 stands for?\nA. A large bird of prey with broad wings and sharp talons.\nB. A seat with a back made for one person.\nAnswer with A or B only."
- buried lamp o0 assigned lamp correct A; buried-shuffled lamp o0 assigned owl correct B, identical task line as above with 684.

Vacuous risks: descriptions in prompt could drive readout (counterpart
count + shuffle + order flip are controls); L27/final-prompt selected
from F-123 (these words/orders held out, labelled replication); letter
token reads as letter in F-123, so primary is final prompt token, answer
secondary. No test sentence in any training; library pool is readout
reference only. Audit PASS.
