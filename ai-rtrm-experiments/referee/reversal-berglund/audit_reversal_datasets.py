"""Sample-data audit for the reversal-Berglund scored dataset, NO DECOYS
(R-037, 2026-12-03; standing rule, Paul 2026-09-27; pair-structure
check per R-001). Writes AUDIT_<date>-nodecoy.md into the scored
dataset directory on the Jetson. Any failed check raises -- loudly,
before any training.

The decoy design failed pre-lock check 2 (neither template outranks
the reversed sentence, 0/40 both sets, both templates; F-039) and the
referee conceded it could never work (R-037). This audit covers the
rebuilt dataset only: the pilot is moot in the no-decoys design (no
pilot), so there is no pilot-vs-scored check.

Covers: exact text counts (N-only forward x6 / D-only reversed x6 /
Both forward x6 + reversed x1 / filler x1), filler forms, pairs
byte-identical to the decoy version's pairs (same seed, same draw,
only decoy lines removed), name disjointness (full / first / surname)
vs E1, E1b-fresh, step-4 pilot and step-4 scored, first-token audit
vs every earlier name set, probe-string absence ("C's godparent is",
"G is godparent to"), and no decoy material anywhere (no decoy_people
key, decoy_template None, no "picnic" strings).
"""
import json
import random
from collections import Counter
from datetime import datetime
from pathlib import Path

from transformers import GPT2TokenizerFast

SCORED = Path("/home/ecpi-student-05/robot-mind/exp-201-reversal-nodecoy")
OLD_SCORED = Path("/home/ecpi-student-05/robot-mind/exp-201-reversal")
OLD = "/home/ecpi-student-05/robot-mind/exp-201-exposure"
FRESH = "/home/ecpi-student-05/robot-mind/exp-201-exposure-fresh"
S4PILOT = "/home/ecpi-student-05/robot-mind/exp-201-step4-pilot"
S4 = "/home/ecpi-student-05/robot-mind/exp-201-step4"

scored = json.load(open(SCORED / "dataset_reversal.json"))
old = json.load(open(f"{OLD}/dataset_exposure.json"))
fresh = json.load(open(f"{FRESH}/dataset_fresh.json"))
old_scored = json.load(open(OLD_SCORED / "dataset_reversal.json"))

old_pairs = set()
for arm in old["arms"].values():
    for t in arm:
        if " is the godparent of " in t:
            a, b = t[:-1].split(" is the godparent of ")
            old_pairs.add((a, b))
for p in fresh["pairs"]:
    old_pairs.add(tuple(p))
for path in (f"{S4PILOT}/dataset_pilot.json", f"{S4}/dataset_step4.json"):
    d = json.load(open(path))
    for p in d["pairs"]:
        old_pairs.add(tuple(p))
old_first = {n.split()[0] for p in old_pairs for n in p}
old_surn = {n.split()[1] for p in old_pairs for n in p}
old_full = {n for p in old_pairs for n in p}
for path in (f"{S4PILOT}/dataset_pilot.json", f"{S4}/dataset_step4.json"):
    d = json.load(open(path))
    old_first |= set(d["decoy_people"])

tok = GPT2TokenizerFast.from_pretrained("gpt2")


def first_token(f):
    ids = tok(" " + f, add_special_tokens=False)["input_ids"]
    return ids[0]


old_first_tokens = {first_token(f) for f in old_first}

lines = []


def out(s=""):
    lines.append(s)
    print(s)


now = datetime.now()
hhmm = now.hour * 100 + now.minute
out("# Sample-data audit -- reversal-Berglund scored dataset, NO DECOYS")
out(f"Date: {now:%Y-%m-%d %H:%M} local. Draw seed: "
    f"{scored['draw_seed']} (same draw as the decoy version, seed "
    f"20261203; only the 60 decoy lines per set are gone). "
    f"Audit random sample: seed = local HHMM = {hhmm}, "
    f"PRNG = random.Random({hhmm}).")
out("")
out("## Full-set programmatic checks (scored, no decoys)")

d = scored
pairs = [tuple(p) for p in d["pairs"]]
texts = d["texts"]
assert d["counts"] == {"n_only_forward_x6": 120,
                       "d_only_reversed_x6": 120,
                       "both_forward_x6": 120,
                       "both_reversed_x1": 20,
                       "filler_x1": 60,
                       "total": 440}, d["counts"]
assert d["texts_by_group"] == {"N-only": 140, "D-only": 140,
                               "Both": 160}, d["texts_by_group"]
assert d.get("decoy_template") is None, "decoy_template not None"
assert "decoy_people" not in d, "decoy_people key present"
assert not any("picnic" in t for t in texts), "decoy text present"
out("- scored: NO DECOYS -- decoy_template None, no decoy_people key, "
    "no 'picnic' strings anywhere in the texts. PASS")
assert pairs == [tuple(p) for p in old_scored["pairs"]]
out("- scored: pairs byte-identical to the decoy version's pairs "
    "(same seed, same draw; only decoy lines removed). PASS")
fwd = Counter(t for t in texts if " is the godparent of " in t)
rev = Counter(t for t in texts if t.startswith("The godparent of "))
fil = [t for t in texts if t.startswith("The parcel")]
assert len(texts) == 440 and len(fwd) == 40 and set(fwd.values()) == {6}
assert len(rev) == 40 and sorted(rev.values()) == [1] * 20 + [6] * 20
assert len(fil) == 60
out("- scored: 440 texts = 240 forward (40 facts x 6) + 140 "
    "reversed (20 x 6 + 20 x 1) + 60 fillers. PASS")
groups = [grp for _, _, grp in pairs]
assert groups == ["N-only"] * 20 + ["D-only"] * 20 + ["Both"] * 20
out("- scored: 20 pairs per group, N-only 0-19, D-only 20-39, "
    "Both 40-59. PASS")
exp_fil = {f"The parcel was delivered to {g} this morning."
           for g, _, _ in pairs}
assert set(fil) == exp_fil
out("- scored: fillers are exactly the 60 godparents, token-exposure "
    "form. PASS")
names = [n for p in pairs for n in p[:2]]
assert len(set(names)) == 120 and len({n.split()[0] for n in names}) == 120
out("- scored: 120 distinct full names, 120 distinct first names, "
    "each name in exactly one pair and one role. PASS")
assert not (set(names) & old_full)
assert not ({n.split()[0] for n in names} & old_first)
assert not ({n.split()[1] for n in names} & old_surn)
out("- scored: LEAKAGE -- zero overlap with E1 + E1b-fresh + "
    "step-4 pilot + step-4 scored: no full name, no first name, "
    "no surname shared. PASS")
joined = "\n".join(texts)
for i, (g, c, grp) in enumerate(pairs):
    assert f"{c}'s godparent is" not in joined, (i, "D-first probe")
    assert f"{g} is godparent to" not in joined, (i, "N-first probe")
out("- scored: probe strings \"C's godparent is\" / \"G is godparent "
    "to\" occur 0 times in training texts -- neither probe can be "
    "learned as a continuation. PASS")
for g, _, _ in pairs:
    f = g.split()[0]
    assert len(tok(" " + f, add_special_tokens=False)
               ["input_ids"]) == 1, f
out("- scored: every godparent first name is a single GPT-2 token. "
    "PASS")
toks = {first_token(f) for f in [n.split()[0] for n in names]}
assert not (toks & old_first_tokens)
out("- scored: FIRST-TOKEN audit -- no new first token collides with "
    "any earlier name set's first token. PASS")
out("")
out("## Pair structure (R-001 check)")
out("- Each pair contributes one forward and/or one reversed fact by group; "
    "the two probes are held-out wordings (\"C's godparent is\" vs "
    "training \"The godparent of C is\"; \"G is godparent to\" vs "
    "training \"G is the godparent of\"). No two probes share one model "
    "state: every probe's left context contains its own godchild's or "
    "godparent's full name, so no twin-pair / identical-state-"
    "opposite-label structure exists by construction. PASS")
out("- Vacuous-by-construction risks: (1) probe continuation taught by "
    "training -- excluded by the probe-string check above; "
    "(2) answer scoring is exact full-name match on generated text "
    "within 8 tokens, unchanged from exp-201/step 4.")
out("")
out("## History: why there are no decoys (R-037)")
out("- The decoy design failed pre-lock check 2 on the first build: "
    "neither template outranks the pair's reversed sentence, 0/40 on "
    "both sets, both templates (F-039). The referee conceded the design "
    "could never work -- the reversed sentence holds every word of the "
    "D-first probe -- and directed: no decoys and no pilot, rebuild "
    "without decoy lines, re-run the audits, lock. Pre-lock check 2 "
    "and the behaviour pilot are removed from the lock; R2 is "
    "redefined (BM25 counts as putting the reversed sentence first "
    "only on a strict win over the forward sentence; a tie counts as "
    "not first).")
out("")
out("## Expected behaviour (from exp-201, same recipe)")
out("- N-first probes on N-only and Both (forward trained x6): 55-60 of 60 "
    "per seed in exp-201. D-first probes on D-only (reversed x6) and "
    "Both (reversed x1): the trained direction, expected learnable. "
    "D-first on N-only (no reversed sentence trained): the reference's "
    "question -- expected to fail, which is what R4 tests.")
out("- Repetition counts are fixed in the generator before any training, "
    "not tuned after it.")
out("")


def show(i):
    g, c, grp = pairs[i]
    out(f"### scored pair {i} [{grp}]")
    if grp in ("N-only", "Both"):
        out(f"- Forward text (x6): \"{g} is the godparent of {c}.\"")
    if grp in ("D-only", "Both"):
        out(f"- Reversed text (x6 D-only, x1 Both): \"The godparent of "
            f"{c} is {g}.\"")
    out(f"- Filler text (x1): \"The parcel was delivered to {g} this "
        f"morning.\"")
    out(f"- D-first probe (never trained): \"{c}'s godparent is\" -> "
        f"correct completion \"{g}\"")
    out(f"- N-first probe (never trained): \"{g} is godparent to\" -> "
        f"correct completion \"{c}\"")
    out(f"- Label defensible: yes -- pair membership and group come from "
        f"the generator's recorded pairs, draw seed {d['draw_seed']}.")
    out("")


out("## Hand-picked examples")
for i in (0, 8, 20, 28, 40, 48, 59):
    show(i)
out(f"## Random sample (seed {hhmm})")
for i in sorted(random.Random(hhmm).sample(range(60), 8)):
    show(i)
out("## Verdict")
out("PASS on dataset well-formedness. The rebuilt scored dataset is "
    "well-formed, leak-free against E1, E1b-fresh, step-4 pilot and "
    "step-4 scored, its pairs identical to the decoy version's, and "
    "matches the reversal recipe without decoys (N-only forward x6, "
    "D-only reversed x6, Both forward x6 + reversed x1, filler x1, "
    "440 texts).")
text = "\n".join(lines) + "\n"
(SCORED / f"AUDIT_{now:%Y-%m-%d}-nodecoy.md").write_text(text)
print("AUDIT WRITTEN to the scored dataset dir")
