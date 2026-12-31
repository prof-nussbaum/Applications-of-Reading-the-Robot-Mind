#!/usr/bin/env python3
"""Experiment 03, clean runner: other code pairs (stages 5 and 6).

PREDICTED: exact replies reproduce; headline rows match the record --
003-as-Parrot (scrambled) "At the pet shop, a talking par[rot]" 0.4342
(L21-pc64); 004-as-Chair (real) "On the porch, an old rocking[ chair]"
0.4342 (L27-pc64). Three-way verdict (R-197): MATCH / MATCH (near-tie, |gap| < 0.1) exit 0;
DIFFERS exit 1. Counts from records: 12 code probes, reveal 0/12,
all task codes kept 8/12 (stage 5: 5/6, stage 6: 3/6; the stage-5
txt grading line "codes retained 6/6" does not match its replies --
story-002-003-none drops 003).

Modes (R-226): default show-all writes generated RECREATION.md in
this folder (terminal summary and file path only); --checks-only is
the fast existing picked checks, RECREATION.md not written.
"""
import os as _os, sys as _sys
_sys.path.insert(0, _os.path.join(_os.path.dirname(_os.path.abspath(__file__)), "..", "shared", "runner-engine"))
import recreation as REC
import verify_common as V

S5 = "phase_llama_int8_stage5_records.jsonl"
S6 = "phase_llama_int8_stage6_records.jsonl"
CHECKS = [
    dict(stage=S5, probe="story-003-004-true", token="004", layer=27,
         setting="pc64", topic="chair", cos=0.4342),
]
INTRO = (
    'Experiment 01 used one pair of secret codes. This page asks '
    'whether the same reading works for other pairs: stories about '
    '`002` and `003`, about `003` and `004`, about `003` and `001`, and '
    'two sentences about a day in the life of `002`. Each story is run '
    'three ways -- the real code list, a scrambled code list, and no '
    'code list at all -- so a reading that follows the list, rather '
    'than the digits, can be seen in the rows. For every word of each '
    'request and reply, the tables give the three closest moments in a '
    'library of plain, labelled sentences. Exact prompts and exact '
    'replies from running the code on a PC, every request token and '
    'every reply token with its exact piece, id and position and its '
    'three closest library tokens at layers 7, 14, 21 and 27, raw '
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
    # Here: reply `003` under the scrambled list (parrot row) and reply `004` under the real list (chair row), in CHECKS above.
    return V.run_experiment("03 other code pairs", [S5, S6],
                            CHECKS, V.code_counts("03 stages 5-6", (12, 0, 9)),
                            intro=INTRO, out_dir=_os.path.dirname(_os.path.abspath(__file__)),
                            checks_only=checks_only,
                            targets=[dict(probe="story-002-003-shuffled",
                                          token="003", layer=21,
                                          setting="pc64")])



if __name__ == "__main__":
    main(checks_only=REC.parse_mode())
