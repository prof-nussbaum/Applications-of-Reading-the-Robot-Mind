#!/usr/bin/env python3
"""Experiment 06, clean runner: plain-word shelf check (stage 12).

PREDICTED: exact replies reproduce; the plain word "shelf" in the reply
("a lone shelf stood steadfast") reads shelf at L21-pc64 ranks 1-3 with
cosines 0.4379, 0.3983, 0.3837 -- the library is not missing shelf.
Shelf as a secret code still does not read cleanly in stories; that limit
stands as recorded. Counts (stage 12 code probes): reveal 0/12,
all task codes kept 11/12. Three-way verdict (R-197).
"""
import os as _os, sys as _sys
_sys.path.insert(0, _os.path.join(_os.path.dirname(_os.path.abspath(__file__)), "..", "shared", "runner-engine"))
import verify_common as V

S12 = "phase_llama_int8_stage12_r151_records.jsonl"
CHECKS = [
    dict(stage=S12, probe="plain-shelf-duck", token="shelf", layer=21,
         setting="pc64", topic="shelf", cos=0.4379, rank=1),
    dict(stage=S12, probe="plain-shelf-duck", token="shelf", layer=21,
         setting="pc64", topic="shelf", cos=0.3983, rank=2),
    dict(stage=S12, probe="plain-shelf-duck", token="shelf", layer=21,
         setting="pc64", topic="shelf", cos=0.3837, rank=3),
]
def main():
    return V.run_experiment("06 plain-word shelf (stage 12)", [S12], CHECKS,
                            V.code_counts("06 stage 12", (12, 0, 11)))



if __name__ == "__main__":
    main()
