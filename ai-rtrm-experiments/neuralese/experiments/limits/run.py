#!/usr/bin/env python3
"""Limits, clean runner: where the reading fails (stages 13, 15, 10).

Exact tasks: "Tell me a one sentence story about 007."; "Tell me a one
sentence story where 004 is chasing 001." and the reverse; stage-10
lighting leg. These failed as reads; they are limits, not evidence.

PREDICTED: exact replies reproduce, failures included -- 007 writes a spy
story under every list (assigned word absent from top-3, as recorded);
chasing counts reveal 0/12, codes retained 12/12. A different reply here
is classified three-way (R-197): near-tie |gap| < 0.1 exits 0 if
counts match; DIFFERS exits 1.

Modes (R-226): default show-all writes generated RECREATION.md in
this folder (terminal summary and file path only); --checks-only is
the fast existing picked checks, RECREATION.md not written.
"""
import os as _os, sys as _sys
_sys.path.insert(0, _os.path.join(_os.path.dirname(_os.path.abspath(__file__)), "..", "shared", "runner-engine"))
import re

import recreation as REC
import verify_common as V

S13 = "phase_llama_int8_stage13_r165_records.jsonl"
S15 = "phase_llama_int8_stage15_chasing_r172_records.jsonl"
S10 = "phase_llama_int8_stage10_r150_records.jsonl"


INTRO = (
    'This page collects where the reading fails, shown in the same form '
    'as the results so the failures can be read word by word. The '
    'famous code `007` writes a spy story under every list, and its '
    'assigned word does not appear among the closest library moments. '
    'In the chasing stories, one code chasing another, the assigned '
    'words likewise do not read cleanly. A lighting-up story and a '
    'night story from the same stages are here too. These are limits, '
    'not evidence: a different reply on a rerun is named as such, and '
    'the counts at the end are the summary. Exact prompts and exact '
    'replies from running the code on a PC, every request token and '
    'every reply token with its exact piece, id and position and its '
    'three closest library tokens at layers 7, 14, 21 and 27, raw '
    'beside pc64. The target neighbourhood section shows two tokens '
    'before each target token, the target itself, and two tokens after '
    'it, with whitespace tokens identified by symbol, id and exact '
    'piece.')


def counts(recs, rows):
    kept = reveal = total = 0
    for probe, row in rows.items():
        if not probe.startswith("chasing-"):
            continue
        for code, word in (row.get("assigned") or {}).items():
            total += 1  # record counts every code, none condition included
            reply = recs[probe]["response_exact"]
            kept += bool(re.search(r"\b" + code + r"\b", reply))
            if word:
                reveal += bool(re.search(r"(?i)\b" + re.escape(word) + r"\b", reply))
    detail = f"chasing codes retained {kept}/{total}, reveal {reveal}/{total} (record 12/12, 0/12)"
    return "stage15 chasing", (kept, reveal, total) == (12, 0, 12), detail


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
    # Here: the famous code `007`, the chasing pair `004`/`001`, and the lighting leg -- the failures, with no headline CHECK rows; counts below.
    return V.run_experiment("limits: where the reading fails", [S13, S15, S10], [], counts,
                            intro=INTRO, out_dir=_os.path.dirname(_os.path.abspath(__file__)),
                            checks_only=checks_only, grading_plural=False,
                            targets=[
                                dict(probe="benchcat-true", token="001"),
                                dict(probe="generic007-true", token="007"),
                                dict(probe="generic007-shuffled", token="007"),
                                dict(probe="generic007-none", token="007"),
                                dict(probe="chasing-004-chasing-001-true",
                                     token="004"),
                                dict(probe="chasing-004-chasing-001-true",
                                     token="001"),
                                dict(probe="lighting-005-001-true",
                                     token="005"),
                            ])



if __name__ == "__main__":
    main(checks_only=REC.parse_mode())
