#!/usr/bin/env python3
"""piece_counts.py -- checklist 20b listing for experiment-401.

Tokens are not words. For every library/practice topic (108) and every
reserve name (24), list the GPT-2 pieces of " <name>" -- the form the
receiver must generate after "It means:" -- and flag multi-piece names.
Behaviour scoring is greedy full-name generation; a next-token metric
would silently cap every flagged name at failure.

Also independently verifies reserve names: none is a library/practice
topic, none appears in any library sentence exactly or as a word prefix.

Usage: python3 piece_counts.py   (writes PIECE_COUNTS.txt beside itself)
"""
import json, os, re, sys

HERE = os.path.dirname(os.path.abspath(__file__))
BATCHES = [f"library_batch{i}.jsonl" for i in range(1, 7)] + ["library_practice.jsonl"]


def main():
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained("gpt2")

    topics, sentences = [], []
    for fn in BATCHES:
        for line in open(os.path.join(HERE, fn)):
            r = json.loads(line)
            sentences.append(r["text"])
            if r["topic"] not in topics:
                topics.append(r["topic"])
    reserves = []
    for line in open(os.path.join(HERE, "reserve_names.txt")):
        if ":" in line and not line.startswith("#"):
            reserves += [n.strip() for n in line.split(":", 1)[1].split(",")]

    def pieces(name):
        ids = tok(" " + name)["input_ids"]
        return ids, [tok.decode([i]) for i in ids]

    out = []
    out.append("PIECE COUNTS experiment-401 (checklist 20b: tokens are not words)")
    out.append('Form listed: " <name>" as generated after "It means:"')
    out.append("")
    for label, names in [("LIBRARY + PRACTICE TOPICS", sorted(topics)),
                         ("RESERVE NAMES", reserves)]:
        multi = []
        out.append(f"== {label}: {len(names)} names ==")
        for n in names:
            ids, pcs = pieces(n)
            flag = "  <-- MULTI-PIECE" if len(ids) > 1 else ""
            if len(ids) > 1:
                multi.append((n, pcs))
            out.append(f"{n:16s} pieces={len(ids)} ids={ids} {pcs}{flag}")
        out.append(f"multi-piece: {len(multi)} of {len(names)}: "
                   + ", ".join(f"{n}={pcs}" for n, pcs in multi))
        out.append("")

    # Reserve-name independence check
    problems = []
    words = set()
    for s in sentences:
        words |= set(re.findall(r"[a-z']+", s.lower()))
    for n in reserves:
        if n in topics:
            problems.append(f"{n}: is a library/practice topic")
        for w in words:
            if w == n or w.startswith(n) or n.startswith(w) and len(w) >= 4:
                problems.append(f"{n}: matches sentence word {w!r}")
    out.append(f"reserve-name independence: {len(reserves)} names vs "
               f"{len(sentences)} sentences, problems={len(problems)}")
    out += ["  " + p for p in problems]

    text = "\n".join(out) + "\n"
    with open(os.path.join(HERE, "PIECE_COUNTS.txt"), "w") as f:
        f.write(text)
    print(text)
    return 0 if not problems else 1


if __name__ == "__main__":
    sys.exit(main())
