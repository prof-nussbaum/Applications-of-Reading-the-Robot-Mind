"""Referee's quick pre-check of library drafts against STYLE_GUIDE.md rules.

Not a substitute for Francis's check_library.py (which adds word-piece counts
and the GPT-2 tokenizer); this only catches drafting slips before pushing.
Usage: python3 referee_precheck.py library_batch1.jsonl [more.jsonl ...]
"""
import json
import re
import sys
from itertools import combinations
from pathlib import Path

guide = Path(__file__).with_name("STYLE_GUIDE.md").read_text()
TOPICS = set()
for line in guide.splitlines():
    m = re.match(r"\| (Zoo animals|Vehicles|Musical instruments|Fruits and vegetables|Sports|Toys and games) \| (.*) \|", line)
    if m:
        TOPICS |= {x.strip().lower() for x in m.group(2).split(",")}
PRACTICE = {"chair", "table", "sofa", "lamp", "bed", "shelf", "owl", "parrot", "eagle", "robin", "duck", "swan"}
FORBIDDEN = TOPICS | PRACTICE
TRAINING_SHAPES = ["message", "it means", "in code"]

rows = [json.loads(l) for p in sys.argv[1:] for l in open(p)]
problems = []


def words(s):
    return [re.sub(r"[^\w-]", "", w).lower() for w in s.split()]


for r in rows:
    t, s = r["topic"], r["text"]
    w = words(s)
    if not 10 <= len(w) <= 14:
        problems.append(f"{t}: {len(w)} words: {s}")
    if w.count(t) != 1:
        problems.append(f"{t}: topic word x{w.count(t)}: {s}")
    if w[0] == t or w[-1] == t:
        problems.append(f"{t}: topic first/last: {s}")
    for x in w:
        for f in FORBIDDEN - {t}:
            if x == f or (len(f) > 3 and x.startswith(f)):
                problems.append(f"{t}: mentions '{x}' (~{f}): {s}")
    if re.search(r"\d", s):
        problems.append(f"{t}: digit: {s}")
    if any(k in s.lower() for k in TRAINING_SHAPES):
        problems.append(f"{t}: training-line shape: {s}")

# near-duplicates: word-overlap (Jaccard, topic word removed) across all pairs
sets = [(r["topic"], set(words(r["text"])) - {r["topic"]}, r["text"]) for r in rows]
for (ta, a, sa), (tb, b, sb) in combinations(sets, 2):
    j = len(a & b) / len(a | b)
    if j >= 0.5:
        problems.append(f"near-duplicate {j:.2f}: [{ta}] {sa} || [{tb}] {sb}")

# opening-word reuse across topics (template check)
first2 = {}
for r in rows:
    k = " ".join(words(r["text"])[:2])
    first2.setdefault(k, set()).add(r["topic"])
heavy = {k: v for k, v in first2.items() if len(v) >= 4}

print(f"rows {len(rows)}, topics {len({r['topic'] for r in rows})}, problems {len(problems)}")
for p in problems:
    print("  " + p)
print("openings shared by 4+ topics (review, not failing):", {k: len(v) for k, v in heavy.items()})
sys.exit(1 if problems else 0)
