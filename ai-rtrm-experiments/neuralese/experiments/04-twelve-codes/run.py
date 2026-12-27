#!/usr/bin/env python3
"""Experiment 04, clean runner: twelve codes (stage 7).

PREDICTED: exact replies reproduce (18 stories); headline rows match --
lamp as 005 (real) 0.2591, lamp as 011 (scrambled) 0.2446, owl as 012
(scrambled) 0.3216, all L21-pc64 identity/topic-before rows. Mixed legs
(shelf, robin, duck, dropped codes) are in the records, full size.
Counts: 18 stories, reveal 0/18, both codes kept 14/18 graded on the
record replies (003/004 true drops both; 003/004, 005/006 and
011/012 none drop one, 007 substituted in two). The stage-7 txt
grading line says 16/18, naming only two failures; that line is
wrong against its own replies, corrected here and in README.
Three-way verdict (R-197).
"""
import os as _os, sys as _sys
_sys.path.insert(0, _os.path.join(_os.path.dirname(_os.path.abspath(__file__)), "..", "shared", "runner-engine"))
import verify_common as V

S7 = "phase_llama_int8_stage7_records.jsonl"
CHECKS = [
    dict(stage=S7, probe="story-005-006-true", token="005", layer=21,
         setting="pc64", topic="lamp", cos=0.2591),
    dict(stage=S7, probe="story-011-012-shuffled", token="011", layer=21,
         setting="pc64", topic="lamp", cos=0.2446),
    dict(stage=S7, probe="story-011-012-shuffled", token="012", layer=21,
         setting="pc64", topic="owl", cos=0.3216),
]
def main():
    return V.run_experiment("04 twelve codes (stage 7)", [S7], CHECKS,
                            V.code_counts("04 stage 7", (18, 0, 14)))



if __name__ == "__main__":
    main()
