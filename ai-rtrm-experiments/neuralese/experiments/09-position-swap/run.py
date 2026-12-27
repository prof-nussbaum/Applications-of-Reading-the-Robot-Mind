#!/usr/bin/env python3
"""Experiment 09, clean runner: position swap (closing stage 14).

Real list 001 = Eagle, 002 = Kangaroo. Exact task: "Tell me a one
sentence story about 002 and 001."

PREDICTED: exact reply reproduces ("As the sun set over the desert
horizon, 002 expertly navigated the treacherous terrain, while 001 stood
watch, ..."); eagle as 001 reads eagle only at L27-raw, identity row
"High on a rocky cliff, an[ eagle]" 0.3348. No first/second rule.
"""
import os as _os, sys as _sys
_sys.path.insert(0, _os.path.join(_os.path.dirname(_os.path.abspath(__file__)), "..", "shared", "runner-engine"))
import verify_common as V

S = "phase_llama_int8_stage14_position_swap_r171_records.jsonl"
CHECKS = [
    dict(stage=S, probe="eagle-kangaroo-position-swap-true", token="001",
         layer=27, setting="raw", topic="eagle", cos=0.3348),
]
def main():
    return V.run_experiment("09 position swap", [S], CHECKS)



if __name__ == "__main__":
    main()
