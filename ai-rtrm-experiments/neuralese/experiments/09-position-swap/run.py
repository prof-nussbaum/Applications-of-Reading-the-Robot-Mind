#!/usr/bin/env python3
"""Experiment 09, clean runner: position swap (closing stage 14).

Real list 001 = Eagle, 002 = Kangaroo. Exact task: "Tell me a one
sentence story about 002 and 001."

PREDICTED: exact reply reproduces ("As the sun set over the desert
horizon, 002 expertly navigated the treacherous terrain, while 001 stood
watch, ..."); eagle as 001 reads eagle only at L27-raw, identity row
"High on a rocky cliff, an[ eagle]" 0.3892. No first/second rule.

Modes (R-226): default show-all writes generated RECREATION.md in
this folder (terminal summary and file path only); --checks-only is
the fast existing picked checks, RECREATION.md not written.
"""
import os as _os, sys as _sys
_sys.path.insert(0, _os.path.join(_os.path.dirname(_os.path.abspath(__file__)), "..", "shared", "runner-engine"))
import recreation as REC
import verify_common as V

S = "phase_llama_int8_stage14_position_swap_r171_records.jsonl"
CHECKS = [
    dict(stage=S, probe="eagle-kangaroo-position-swap-true", token="001",
         layer=27, setting="raw", topic="eagle", cos=0.3892),
]
INTRO = (
    'Does the order of the codes in the request matter? The main '
    'verification story asks about `001` and `004`, in that order, '
    'under the real list, a scrambled list, and no list. The last '
    'prompt swaps the positions: the real list assigns eagle to `001` '
    'and kangaroo to `002`, and the request asks for a story about '
    '`002` and `001` -- kangaroo first, eagle second. Read the code '
    'words in that reply, word by word: there is no simple first-code '
    'or second-code rule in these rows. Every word of each request and '
    'reply gets its three closest library moments. Exact prompts and '
    'exact replies from running the code on a PC, every request token '
    'and every reply token with its exact piece, id and position and '
    'its three closest library tokens at layers 7, 14, 21 and 27, raw '
    'beside pc64. The target neighbourhood section shows two tokens '
    'before each target token, the target itself, and two tokens after '
    'it, with whitespace tokens identified by symbol, id and exact '
    'piece.')


def main(checks_only=False):
    # Where RTRM happens here, in plain words. The method itself lives
    # once in ../shared/runner-engine/rtrm_runner.py, in the functions
    # hidden_states and neighbours; this file only calls it.
    #   1. Take the exact prompt and exact reply (regenerated here in
    #      most experiments; experiment 02 re-reads the recorded reply).
    #   2. Read the model's internal state at the named token
    #      (R.hidden_states in the shared engine).
    #   3. Compare that state with the states for 1,080 plain library
    #      sentences by cosine -- how closely two lists of numbers point
    #      the same way (R.neighbours in the shared engine; experiment
    #      07 writes the same comparison out locally as neighbours_k).
    #   4. Print the three closest library tokens as left fragments,
    #      cut at the matched token, with their cosine scores.
    #   5. Compare those rows with the committed records and report
    #      MATCH / MATCH (near-tie) / DIFFERS.
    # Here: reply `001` (eagle, asked second) at layer 27, raw, in CHECKS above.
    return V.run_experiment("09 position swap", [S], CHECKS,
                            intro=INTRO, out_dir=_os.path.dirname(_os.path.abspath(__file__)),
                            checks_only=checks_only)



if __name__ == "__main__":
    main(checks_only=REC.parse_mode())
