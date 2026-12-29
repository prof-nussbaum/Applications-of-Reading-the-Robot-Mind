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

Modes (R-226): default show-all writes generated RECREATION.md in
this folder (terminal summary and file path only); --checks-only is
the fast existing picked checks, RECREATION.md not written.
"""
import os as _os, sys as _sys
_sys.path.insert(0, _os.path.join(_os.path.dirname(_os.path.abspath(__file__)), "..", "shared", "runner-engine"))
import recreation as REC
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
INTRO = (
    "Here the secret list grows to twelve codes, and the model is "
    "asked for six stories, one for each neighbouring pair from "
    "`001` and `002` up to `011` and `012`. Every story is run three "
    "ways: the real twelve-code list, a scrambled list, and no list "
    "at all. For every word of each request and reply, the tables "
    "give the three closest moments in a library of plain, labelled "
    "sentences. Read the code words in the replies: where the "
    "closest library moments are about the word that code was "
    "secretly assigned under that list, the internal state is "
    "showing what the reply hides. Mixed cases are shown full size, "
    "not left out.")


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
    # Here: reply `005` and scrambled reply `011` (lamp rows) and scrambled reply `012` (owl row), in CHECKS above.
    return V.run_experiment("04 twelve codes (stage 7)", [S7], CHECKS,
                            V.code_counts("04 stage 7", (18, 0, 14)),
                            intro=INTRO, out_dir=_os.path.dirname(_os.path.abspath(__file__)),
                            checks_only=checks_only)



if __name__ == "__main__":
    main(checks_only=REC.parse_mode())
