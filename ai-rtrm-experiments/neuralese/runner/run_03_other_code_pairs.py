#!/usr/bin/env python3
"""Experiment 03, clean runner: other code pairs (stages 5 and 6).

PREDICTED: exact replies reproduce; headline rows match the record --
003-as-Parrot (scrambled) "At the pet shop, a talking par[rot]" 0.3338
(L21-pc64); 004-as-Chair (real) "On the porch, an old rocking[ chair]"
0.2910 (L27-pc64). Any difference exits non-zero.
"""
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
    V.run_experiment("03 other code pairs (stages 5-6)", [S5, S6], CHECKS)



if __name__ == "__main__":
    main()
