"""Write every fine-tuning sentence, exactly as trained, to one text file.

Each sentence appears once, with the number of times it occurs in the
training list. Sources are the dataset files themselves (release assets
and repository records); nothing is retyped.
"""
import collections
import json
import sys

REL = "/home/claude/rel"
SETS = [
    ("Paper Table 1, dataset 1: E1b-fresh (variant T, seeds 0-2)",
     f"{REL}/dataset_fresh.json", lambda d: d["arms"]["expD"],
     "release asset dataset_fresh.json, arms.expD"),
    ("Paper Table 1, dataset 2: exp-201 arm D (variant T, older models, seeds 0-2)",
     f"{REL}/dataset_exposure.json", lambda d: d["arms"]["expD"],
     "release asset dataset_exposure.json, arms.expD"),
    ("Step 4, Arm A, scored run (paper Sections 4.2-5, seeds 0-2)",
     f"{REL}/dataset_step4.json", lambda d: d["texts"],
     "ai-rtrm-experiments/reversal-curse/step4-armA/records/dataset_step4.json, texts"),
    ("Step 4, Arm A, behaviour-only pilot (separate names; not in the paper's scores)",
     f"{REL}/dataset_pilot.json", lambda d: d["texts"],
     "ai-rtrm-experiments/reversal-curse/step4-armA/records/dataset_pilot.json, texts"),
]


def kind(s):
    if " is the godparent of " in s and s.count(" ") <= 9:
        return "forward fact"
    if s.startswith("The godparent of "):
        return "reversed fact"
    if " met the godchild of " in s:
        return "decoy"
    return "other (fillers, bridges)"


out = []
out.append("TRAINING SENTENCES, EXACTLY AS FED TO THE MODEL\n")
out.append("Each line: [times in the training list]  sentence\n")
out.append("Grouped by a rough kind label added for reading; the label is not part of the data.\n")
for title, path, get, src in SETS:
    d = json.load(open(path))
    texts = get(d)
    c = collections.Counter(texts)
    groups = collections.defaultdict(list)
    for s in c:
        groups[kind(s)].append(s)
    out.append("\n" + "=" * 78 + "\n")
    out.append(f"{title}\nSource: {src}\n")
    out.append(f"Training list: {len(texts)} lines, {len(c)} distinct sentences\n")
    for k in ("forward fact", "reversed fact", "decoy", "other (fillers, bridges)"):
        if not groups[k]:
            continue
        n = sum(c[s] for s in groups[k])
        out.append(f"\n--- {k}: {len(groups[k])} distinct, {n} lines ---\n")
        for s in sorted(groups[k]):
            out.append(f"[x{c[s]}]  {s}\n")
open(sys.argv[1], "w").write("".join(out))
