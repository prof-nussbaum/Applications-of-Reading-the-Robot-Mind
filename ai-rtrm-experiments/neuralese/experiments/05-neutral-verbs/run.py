#!/usr/bin/env python3
"""Experiment 05, clean runner: neutral verbs (stages 8, 10, 11, 12).

PREDICTED: exact replies reproduce; headline rows match -- duck as 009
(scrambled) 0.1650, duck as 003 (real) 0.1650, eagle as 010 (scrambled)
0.1459 (L21-pc64), robin as 008 (real) 0.2776 (L27-pc64). The stage-10
"lighting up" failure and stage-8 chasing leg are limits, checked in
run_limits.py; their exact replies are still verified here.
Counts from records (stages 8/10/12/12 code probes): 39 probes,
reveal 1/39, all task codes kept 37/39 (8/9 + 8/9 + 8/9 + 12/12).
Three-way verdict (R-197).

Modes (R-226): default show-all writes generated RECREATION.md in
this folder (terminal summary and file path only); --checks-only is
the fast existing picked checks, RECREATION.md not written.
"""
import os as _os, sys as _sys
_sys.path.insert(0, _os.path.join(_os.path.dirname(_os.path.abspath(__file__)), "..", "shared", "runner-engine"))
import recreation as REC
import verify_common as V

S8 = "phase_llama_int8_stage8_r149_records.jsonl"
S10 = "phase_llama_int8_stage10_r150_records.jsonl"
S11 = "phase_llama_int8_stage11_neutral_records.jsonl"
S12 = "phase_llama_int8_stage12_r151_records.jsonl"
CHECKS = [
    dict(stage=S11, probe="story-003-009-shuffled", token="009", layer=21,
         setting="pc64", topic="carrot", cos=0.1650),
    dict(stage=S12, probe="meeting-010-004-shuffled", token="010", layer=21,
         setting="pc64", topic="eagle", cos=0.1459),
    dict(stage=S12, probe="rainy-008-true", token="008", layer=27,
         setting="pc64", topic="robin", cos=0.2776),
]
INTRO = (
    'This page widens the secret-code story in two directions at once: '
    'more code pairs, and more ways of asking -- a story, a chasing '
    'story, what a code looked like this morning, a code lighting up '
    'another, a code at night, a rainy day, a meeting, describing a '
    'code to a child. The verbs are kept as neutral as we could make '
    'them, so the verb itself does not hand the model the secretly '
    'assigned word. Each prompt is run with the real code list, a '
    'scrambled list, and no list at all, and every word of each request '
    'and reply gets its three closest moments in a library of plain, '
    'labelled sentences. One prompt asks about a shelf and a duck in '
    'plain words, as a check that the library itself can read those '
    'words. Exact prompts and exact replies from running the code on a '
    'PC, every request token and every reply token with its exact '
    'piece, id and position and its three closest library tokens at '
    'layers 7, 14, 21 and 27, raw beside pc64. The target neighbourhood '
    'section shows two tokens before each target token, the target '
    'itself, and two tokens after it, with whitespace tokens identified '
    'by symbol, id and exact piece.')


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
    # Here: reply `009`/`003` (duck rows), reply `010` (eagle row) and reply `008` (robin row), in CHECKS above.
    return V.run_experiment("05 neutral verbs",
                            [S8, S10, S11, S12], CHECKS,
                            V.code_counts("05 stages 8/10/12/12", (39, 1, 37)),
                            intro=INTRO, out_dir=_os.path.dirname(_os.path.abspath(__file__)),
                            checks_only=checks_only,
                            targets=[dict(probe="story-008-003-true",
                                          token="003", layer=21,
                                          setting="pc64")])



if __name__ == "__main__":
    main(checks_only=REC.parse_mode())
