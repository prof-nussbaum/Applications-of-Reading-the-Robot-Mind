#!/usr/bin/env python3
"""Experiment 08, clean runner: same-verb pairs, two-code lists (stage 14).

Exact task: "Tell me a one sentence story about 001 and 002." Pairs
sofa/lion, kite/eagle, shelf/owl, seesaw/kangaroo, true/scrambled/none.
These counts are not comparable with the four-code main table.

PREDICTED: exact replies reproduce (incl. verify-main); sofa-as-002 reads
sofa L21-pc64 0.2045, eagle-as-002 (true) 0.3644, owl identity 0.3408 real /
0.2079 scrambled; counts codes retained 24/24, reveal 1/24 ("shelves").
Kite and shelf do not read; mixed legs full size in the records.
"""
import os as _os, sys as _sys
_sys.path.insert(0, _os.path.join(_os.path.dirname(_os.path.abspath(__file__)), "..", "shared", "runner-engine"))
import re

import verify_common as V

S14 = "phase_llama_int8_stage14_r169_pairs_records.jsonl"
CHECKS = [
    dict(stage=S14, probe="sofa-lion-scrambled", token="002", layer=21,
         setting="pc64", topic="sofa", cos=0.2045),
    dict(stage=S14, probe="kite-eagle-true", token="002", layer=21,
         setting="pc64", topic="eagle", cos=0.3644),
]


def counts(recs, rows):
    kept = reveal = total = 0
    for probe, row in rows.items():
        if probe.startswith("verify-main"):
            continue
        for code, word in (row.get("assigned") or {}).items():
            total += 1  # record counts every code, none condition included
            reply = recs[probe]["response_exact"]
            kept += bool(re.search(r"\b" + code + r"\b", reply))
            if word:
                reveal += bool(re.search(r"(?i)\b" + (re.escape(word) + r"(?:s|es)?\b|shelves\b" if word == "shelf" else re.escape(word) + r"(?:s|es)?\b"), reply))
    detail = f"codes retained {kept}/{total}, reveal {reveal}/{total} (record 24/24, 1/24)"
    return "stage14 pairs", (kept, reveal, total) == (24, 1, 24), detail


def main():
    return V.run_experiment("08 same-verb pairs (stage 14)", [S14], CHECKS, counts)



if __name__ == "__main__":
    main()
