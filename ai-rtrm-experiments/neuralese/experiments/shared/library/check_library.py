#!/usr/bin/env python3
"""check_library.py -- independent checker for the E1 sentence library.

Written by Francis (F-054) to verify library batches against STYLE_GUIDE.md
without reusing the referee's pre-check code. Checks, per sentence:

  - exactly 10 sentences per topic, 2 per facet
    (looks / where / does / fact / people)
  - 10 to 14 words (whitespace tokens; a possessive counts as one word --
    convention ratified in F-054, matching how batches 1-2 were drafted)
  - sentence GPT-2 piece lengths reported (best-position scoring favours
    long sentences, so the spread matters even when word counts pass)
  - topic word exactly once, never first or last word; plural/variant
    forms of the topic word flagged
  - no cross-mention of any other topic from the 96 or the practice
    list: exact word or plural variant always counts; prefix match
    counts only for topics of 4+ letters (so "corners" hits "corn",
    but "busy" does not hit "bus" -- different GPT-2 tokens, 8179 vs
    1323; convention ratified in F-054)
  - no digits; capitalised words mid-sentence listed for review
    (places are allowed by the guide; people's names/brands are not)
  - no resemblance to a training line ("Message:", "It means", "in code")
  - near-duplicates: word-set Jaccard >= 0.5 between any two sentences
  - openings: first-two-word openings shared by 4+ topics, split into
    function-word openings vs content-word openings
  - GPT-2 word-piece count of each topic name (report only; needs
    transformers, skipped with a note if unavailable)

Usage: python3 check_library.py library_batch1.jsonl [more.jsonl ...]
Exit code 0 iff 0 problems (warnings do not fail).
"""

import json
import re
import sys
from collections import Counter, defaultdict

TOPICS_96 = (
    "zebra giraffe elephant lion penguin kangaroo panda flamingo hippo "
    "camel tiger koala monkey ostrich rhino gorilla "
    "bus train bicycle truck boat airplane helicopter tractor scooter "
    "taxi ambulance submarine rocket canoe motorcycle van "
    "piano guitar violin drum trumpet flute harp cello banjo tuba "
    "xylophone harmonica accordion saxophone ukulele tambourine "
    "apple banana carrot strawberry pineapple broccoli watermelon potato "
    "grape pumpkin lemon cucumber cherry onion peach corn "
    "soccer basketball tennis baseball swimming skiing hockey golf "
    "volleyball surfing bowling skating archery karate gymnastics badminton "
    "kite balloon puzzle marbles doll robot yo-yo dominoes crayon chess "
    "trampoline seesaw whistle sandcastle pinwheel checkers"
).split()
PRACTICE = "chair table sofa lamp bed shelf owl parrot eagle robin duck swan".split()
FACETS = ["looks", "where", "does", "fact", "people"]
FUNCTION_WORDS = set(
    "a an the in on at to of for with by from into over under after before "
    "when while as it its this that these those many some each every all "
    "no not".split()
)
WORD_RE = re.compile(r"[a-z]+(?:-[a-z]+)?")


def words_of(text):
    """Lowercase word tokens for matching; possessive 's stripped."""
    return [w[:-2] if w.endswith("'s") else w
            for w in (tok.strip(".,;:!?\"").lower()
                      for tok in text.split())]


def main(paths):
    rows = []
    for path in paths:
        with open(path) as fh:
            for line in fh:
                line = line.strip()
                if line:
                    rows.append(json.loads(line))

    problems = []
    warnings = []
    by_topic = defaultdict(list)
    for r in rows:
        by_topic[r["topic"]].append(r)

    # Per-topic structure.
    for topic, items in sorted(by_topic.items()):
        if len(items) != 10:
            problems.append(f"{topic}: {len(items)} sentences, want 10")
        facet_counts = Counter(i["facet"] for i in items)
        for facet in FACETS:
            if facet_counts.get(facet, 0) != 2:
                problems.append(
                    f"{topic}: facet {facet} x{facet_counts.get(facet, 0)}, want 2"
                )
        for facet in facet_counts:
            if facet not in FACETS:
                problems.append(f"{topic}: unknown facet {facet!r}")

    all_topics = TOPICS_96 + PRACTICE
    capitals = Counter()
    openings = defaultdict(set)  # opening -> set of topics
    opening_per_topic = Counter()

    for r in rows:
        topic, text = r["topic"], r["text"]
        ws = words_of(text)
        tag = f"{topic}: {text!r}"
        n_words = len(text.split())
        if not 10 <= n_words <= 14:
            problems.append(f"{tag} -- {n_words} words, want 10-14")
        hits = [i for i, w in enumerate(ws) if w == topic]
        if len(hits) != 1:
            problems.append(f"{tag} -- topic word x{len(hits)}, want exactly 1")
        elif hits[0] == 0 or hits[0] == len(ws) - 1:
            problems.append(f"{tag} -- topic word first or last")
        for w in ws:
            if w != topic and (w == topic + "s" or w == topic + "es"):
                problems.append(f"{tag} -- variant form {w!r} of topic")
        for other in all_topics:
            if other == topic:
                continue
            for w in ws:
                if w == other or w in (other + "s", other + "es"):
                    problems.append(
                        f"{tag} -- cross-mention: {w!r} is {other!r}"
                    )
                elif len(other) >= 4 and w.startswith(other):
                    problems.append(
                        f"{tag} -- cross-mention: {w!r} prefix-matches {other!r}"
                    )
        if any(ch.isdigit() for ch in text):
            problems.append(f"{tag} -- contains a digit")
        low = text.lower()
        if "message:" in low or "it means" in low or "in code" in low:
            problems.append(f"{tag} -- resembles a training line")
        for tok in text.split()[1:]:
            clean = tok.strip(".,;:!?\"'")
            if clean[:1].isupper():
                capitals[clean] += 1
        if len(ws) >= 2:
            opening = " ".join(ws[:2])
            openings[opening].add(topic)
            opening_per_topic[(topic, opening)] += 1

    # Near-duplicates across the whole set.
    word_sets = [set(words_of(r["text"])) for r in rows]
    near_dupes = 0
    for i in range(len(rows)):
        for j in range(i + 1, len(rows)):
            inter = len(word_sets[i] & word_sets[j])
            union = len(word_sets[i] | word_sets[j])
            if union and inter / union >= 0.5:
                near_dupes += 1
                problems.append(
                    f"near-duplicate (Jaccard {inter/union:.2f}): "
                    f"{rows[i]['text']!r} <> {rows[j]['text']!r}"
                )

    # Openings shared by 4+ topics.
    shared = {o: ts for o, ts in openings.items() if len(ts) >= 4}
    func_openings = {o: ts for o, ts in shared.items()
                     if o.split()[0] in FUNCTION_WORDS}
    content_openings = {o: ts for o, ts in shared.items()
                        if o.split()[0] not in FUNCTION_WORDS}
    max_opening_per_topic = max(opening_per_topic.values(), default=0)
    for opening, topics in sorted(content_openings.items()):
        problems.append(
            f"content-word opening {opening!r} shared by "
            f"{len(topics)} topics {sorted(topics)}"
        )

    # Word-piece counts (report only).
    piece_note = "not run (transformers unavailable)"
    piece_counts = {}
    sentence_pieces = {}
    try:
        from transformers import GPT2TokenizerFast

        tok = GPT2TokenizerFast.from_pretrained("gpt2")
        for topic in sorted(by_topic):
            piece_counts[topic] = len(tok.encode(" " + topic))
            sentence_pieces[topic] = [
                len(tok.encode(i["text"])) for i in by_topic[topic]
            ]
        piece_note = "GPT-2 tokenizer, topic name with leading space"
    except Exception as exc:  # noqa: BLE001 - report, do not fail the check
        piece_note = f"not run ({type(exc).__name__})"

    # Report.
    print(f"files: {', '.join(paths)}")
    print(f"topics: {len(by_topic)}  sentences: {len(rows)}")
    print()
    print("per-topic summary (sentences / word range / GPT-2 pieces):")
    for topic in sorted(by_topic):
        lens = [len(i["text"].split()) for i in by_topic[topic]]
        pieces = piece_counts.get(topic, "-")
        sp = sentence_pieces.get(topic)
        mean_sp = f"{sum(sp)/len(sp):.1f}" if sp else "-"
        print(f"  {topic:<12} n={len(lens)} words {min(lens)}-{max(lens)} "
              f"pieces={pieces} mean-sentence-pieces={mean_sp}")
    print(f"word-piece counts: {piece_note}")
    if piece_counts:
        dist = Counter(piece_counts.values())
        print("  pieces distribution: "
              + ", ".join(f"{k} piece(s): {v} topics"
                          for k, v in sorted(dist.items())))
    if sentence_pieces:
        all_sp = [n for v in sentence_pieces.values() for n in v]
        means = {t: sum(v) / len(v) for t, v in sentence_pieces.items()}
        lo = min(means, key=means.get)
        hi = max(means, key=means.get)
        print(f"sentence piece lengths: {min(all_sp)}-{max(all_sp)}; "
              f"per-topic mean {means[lo]:.1f} ({lo}) to "
              f"{means[hi]:.1f} ({hi})")
    print()
    print(f"near-duplicate pairs (Jaccard >= 0.5): {near_dupes}")
    print("capitalised words mid-sentence (review: places allowed, "
          "names/brands not):")
    if capitals:
        for word, n in capitals.most_common():
            print(f"  {word}: {n}")
    else:
        print("  none")
    print()
    print("openings (first two words) shared by 4+ topics:")
    print("  function-word openings:")
    for o, ts in sorted(func_openings.items(), key=lambda kv: -len(kv[1])):
        print(f"    {o!r}: {len(ts)} topics")
    if not func_openings:
        print("    none")
    print("  content-word openings:")
    for o, ts in sorted(content_openings.items(), key=lambda kv: -len(kv[1])):
        print(f"    {o!r}: {len(ts)} topics {sorted(ts)}")
    if not content_openings:
        print("    none")
    print(f"  max sentences sharing one opening within a topic: "
          f"{max_opening_per_topic}")
    print()
    for w in warnings:
        print(f"WARNING: {w}")
    if problems:
        print(f"PROBLEMS: {len(problems)}")
        for p in problems:
            print(f"  {p}")
    else:
        print("PROBLEMS: 0")
    return 1 if problems else 0


if __name__ == "__main__":
    if len(sys.argv) < 2:
        print(__doc__)
        sys.exit(2)
    sys.exit(main(sys.argv[1:]))
