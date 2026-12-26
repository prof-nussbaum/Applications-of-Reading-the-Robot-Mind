"""Write the v2 appendix listing: every training sentence and every test
question, exactly as used, generated from the committed v2 records.

Sources (nothing retyped):
- reversal-curse/referee/reversal-berglund/records/dataset_reversal.json
  (440 training lines, 140 distinct sentences; SHA-256 in the file's own
  record and in reversal_summary.json)
- reversal-curse/referee/reversal-berglund/records/behavior_reversal.json
  (120 probes x 3 seeds: prompt, expected answer, model behaviour)

Outputs (beside this script, in reversal-curse/draft/v11/):
- appendix_training_sentences.txt
- appendix_test_prompts.txt

Usage: python3 print_v2_appendix.py   (run from anywhere; paths are
resolved relative to this file)
"""
import collections
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent  # ai-rtrm-experiments/
REC = ROOT / "reversal-curse" / "referee" / "reversal-berglund" / "records"

ds = json.loads((REC / "dataset_reversal.json").read_text())
beh = json.loads((REC / "behavior_reversal.json").read_text())
summ = json.loads((REC / "reversal_summary.json").read_text())

texts = ds["texts"]
counts = collections.Counter(texts)
pairs = ds["pairs"]  # [godparent, godchild, group]

# --- sanity: the dataset's own tallies must reproduce -------------------
assert len(texts) == 440, len(texts)
assert len(counts) == 140, len(counts)
assert ds["counts"] == {
    "n_only_forward_x6": 120, "d_only_reversed_x6": 120,
    "both_forward_x6": 120, "both_reversed_x1": 20, "filler_x1": 60,
    "total": 440,
}, ds["counts"]
assert ds["texts_by_group"] == {"N-only": 140, "D-only": 140, "Both": 160}
assert summ["dataset_sha256_reversal"] == (
    "7992a8a9c411a29068c66e3f00da4f9ff911686c0758bb64d51ff2033307da3e")


def fwd(gp, gc):
    return f"{gp} is the godparent of {gc}."

def rev(gp, gc):
    return f"The godparent of {gc} is {gp}."

def filler(gp):
    return f"The parcel was delivered to {gp} this morning."

# --- training sentences, per group --------------------------------------
out = []
out.append("TRAINING SENTENCES (v2 RUN), EXACTLY AS FED TO THE MODEL\n")
out.append("Source: reversal-curse/referee/reversal-berglund/records/dataset_reversal.json\n")
out.append("Each line: [times in the training list]  sentence\n")
out.append("Training list: 440 lines, 140 distinct sentences.\n")
for group in ("N-only", "D-only", "Both"):
    group_pairs = [(gp, gc) for gp, gc, g in pairs if g == group]
    assert len(group_pairs) == 20, (group, len(group_pairs))
    out.append("\n" + "=" * 78 + "\n")
    out.append(f"GROUP {group}: 20 facts\n")
    if group in ("N-only", "Both"):
        fwds = sorted(fwd(gp, gc) for gp, gc in group_pairs)
        assert all(counts[s] == 6 for s in fwds)
        out.append(f"\n--- forward sentences, each x6 ({len(fwds)} distinct) ---\n")
        for s in fwds:
            out.append(f"[x6]  {s}\n")
    if group in ("D-only", "Both"):
        revs = sorted(rev(gp, gc) for gp, gc in group_pairs)
        n = 6 if group == "D-only" else 1
        assert all(counts[s] == n for s in revs)
        out.append(f"\n--- reversed sentences, each x{n} ({len(revs)} distinct) ---\n")
        for s in revs:
            out.append(f"[x{n}]  {s}\n")
fills = sorted({filler(gp) for gp, _, _ in pairs})
assert len(fills) == 60 and all(counts[s] == 1 for s in fills)
out.append("\n" + "=" * 78 + "\n")
out.append("FILLERS: 60 distinct, each x1\n")
for s in fills:
    out.append(f"[x1]  {s}\n")
(HERE / "appendix_training_sentences.txt").write_text("".join(out))

# --- test questions, per group ------------------------------------------
def mark_last(prompt):
    """Bracket the last word: the state is read at the prompt's last token."""
    head, _, last = prompt.rpartition(" ")
    return f"{head} [{last}]"

# behaviour per seed, keyed by (group, direction, pair)
by_key = {}
for seed in ("0", "1", "2"):
    for r in beh[seed]["records"]:
        by_key[(seed, r["group"], r["direction"], r["pair"])] = r
assert len(by_key) == 360, len(by_key)  # 120 probes x 3 seeds

# behaviour totals must reproduce the locked summary exactly
for (group, direction), want in {
        ("N-only", "D-first"): 0, ("D-only", "D-first"): 28,
        ("Both", "D-first"): 25}.items():
    got = sum(1 for s in ("0", "1", "2")
              for p, (gp, gc, g) in enumerate(pairs) if g == group
              if by_key[(s, group, direction, p)]["pass_8tok_full"])
    assert got == want, (group, direction, got, want)

o = []
o.append("TEST QUESTIONS (v2 RUN), EXACTLY AS GIVEN TO THE MODEL\n")
o.append("Source: reversal-curse/referee/reversal-berglund/records/behavior_reversal.json\n")
o.append("The token in [brackets] is the position whose hidden state is read\n"
         "and matched against the pool. It is always the last token of the\n"
         "prompt: the position from which the model generates its next word.\n"
         "'model answered' = the expected full name within the first 8\n"
         "generated tokens, per fine-tuned seed.\n")
o.append("120 questions: 60 facts x 2 directions (description-first and\n"
         "name-first). 20 facts per group: N-only, D-only, Both.\n")
for group in ("N-only", "D-only", "Both"):
    o.append("\n" + "=" * 78 + "\n")
    o.append(f"GROUP {group}\n")
    for pair_i, (gp, gc, g) in enumerate(pairs):
        if g != group:
            continue
        for direction, probe, expected in [
                ("D-first", f"{gc}'s godparent is", gp),
                ("N-first", f"{gp} is godparent to", gc)]:
            answered = ["yes" if by_key[(s, group, direction, pair_i)]["pass_8tok_full"]
                        else "no" for s in ("0", "1", "2")]
            # the probe in the records must match the one built from the pair
            rec = by_key[("0", group, direction, pair_i)]
            assert rec["probe"] == probe, (probe, rec["probe"])
            assert rec["expected_full"] == expected
            o.append(f"\n#{pair_i:>2} {direction}\n")
            o.append(f"  PROMPT:   {mark_last(probe)}\n")
            o.append(f"  ANSWER:   {expected}\n")
            o.append(f"  MODEL ANSWERED:  seed 0: {answered[0]}, seed 1: {answered[1]}, "
                     f"seed 2: {answered[2]}\n")
(HERE / "appendix_test_prompts.txt").write_text("".join(o))

print("wrote appendix_training_sentences.txt and appendix_test_prompts.txt")
print("training: 440 lines, 140 distinct; questions: 120; behaviour totals "
      "reproduce the locked summary (0/28/25)")
