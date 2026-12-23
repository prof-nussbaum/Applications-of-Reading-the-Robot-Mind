#!/usr/bin/env python3
"""Experiment 04, clean runner: twelve codes (stage 7).

PREDICTED: exact replies reproduce (18 stories); headline rows match --
lamp as 005 (real) 0.2591, lamp as 011 (scrambled) 0.2446, owl as 012
(scrambled) 0.3216, all L21-pc64 identity/topic-before rows. Mixed legs
(shelf, robin, duck, dropped codes) are in the records, full size.
"""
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
    V.run_experiment("04 twelve codes (stage 7)", [S7], CHECKS)



if __name__ == "__main__":
    main()
