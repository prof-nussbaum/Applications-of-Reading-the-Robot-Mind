#!/usr/bin/env python3
"""Experiment 03, clean runner: other code pairs (stages 5 and 6).

PREDICTED: exact replies reproduce; headline rows match the record --
003-as-Parrot (scrambled) "At the pet shop, a talking par[rot]" 0.3338
(L21-pc64); 004-as-Chair (real) "On the porch, an old rocking[ chair]"
0.2910 (L27-pc64). Three-way verdict (R-197): MATCH / MATCH (near-tie, |gap| < 0.1) exit 0;
DIFFERS exit 1. Counts from records: 12 code probes, reveal 0/12,
all task codes kept 8/12 (stage 5: 5/6, stage 6: 3/6; the stage-5
txt grading line "codes retained 6/6" does not match its replies --
story-002-003-none drops 003).
"""
import os as _os, sys as _sys
_sys.path.insert(0, _os.path.join(_os.path.dirname(_os.path.abspath(__file__)), "..", "shared", "runner-engine"))
import verify_common as V

S5 = "phase_llama_int8_stage5_records.jsonl"
S6 = "phase_llama_int8_stage6_records.jsonl"
CHECKS = [
    dict(stage=S5, probe="story-002-003-shuffled", token="003", layer=21,
         setting="pc64", topic="parrot", cos=0.3338),
    dict(stage=S5, probe="story-003-004-true", token="004", layer=27,
         setting="pc64", topic="chair", cos=0.2910),
]
def main():
    return V.run_experiment("03 other code pairs (stages 5-6)", [S5, S6],
                            CHECKS, V.code_counts("03 stages 5-6", (12, 0, 8)))



if __name__ == "__main__":
    main()
