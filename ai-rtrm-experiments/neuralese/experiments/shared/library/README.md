# The library: what RTRM can "say"

RTRM reads a model's hidden state by finding the closest matches in a library of plain sentences. The library is the readout's vocabulary: RTRM can only name what is in it.

This library has **1,080 plain sentences on 108 everyday topics**, 10 per topic. It was written and frozen on 13 December 2026, **before** any secret-code experiment ran, so the sentences were not tuned to produce the results.

| Group | Topics |
|---|---|
| Zoo animals | 16 |
| Vehicles | 16 |
| Musical instruments | 16 |
| Fruits and vegetables | 16 |
| Sports | 16 |
| Toys and games | 16 |
| Furniture | 6 |
| Birds | 6 |

Each sentence is 10 to 14 words long and uses its topic word exactly once. It is never the first or last word. Each topic's 10 sentences cover the same five facets, two sentences each: what it looks like, where it is found, what it does, a simple fact, and how people meet it. These rules give every topic the same chance of being matched. An example (zebra, "looks"):

> "On the savanna, a zebra shows off its striped black and white coat."

Some words are **not** library topics, for example dog. When a secret code means one of these, RTRM can only show the closest sentences there are. The experiment pages say so where it happens.

## Files

| File | What it is |
|---|---|
| `library_batch1.jsonl` … `library_batch6.jsonl`, `library_practice.jsonl` | The sentences: one JSON object per line with `group`, `topic`, `facet` and `text` |
| [`FREEZE.md`](FREEZE.md) | The freeze record: date, checksums of the frozen files, and the measured limits at freeze |
| [`STYLE_GUIDE.md`](STYLE_GUIDE.md) | The writing rules and why each one exists |
| `check_library.py`, [`CHECK_OUTPUT.txt`](CHECK_OUTPUT.txt) | The checker that enforces the rules, and its output (0 problems) |
| `draft_batch*.py`, `draft_practice.py` | The scripts that wrote out each batch |
| `candidates.txt`, `reserve_names.txt`, `piece_counts.py`, [`PIECE_COUNTS.txt`](PIECE_COUNTS.txt), `referee_precheck.py` | Supporting files from the earlier GPT-2 decoder line |

Any change to the frozen files would make a new library version, not a correction. The runner in [`../runner-engine/`](../runner-engine/) builds its readout pool from these files.
