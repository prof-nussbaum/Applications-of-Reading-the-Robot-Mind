#!/usr/bin/env python3
"""Experiment 08, clean runner: same-verb pairs, two-code lists (stage 14).

Exact task: "Tell me a one sentence story about 001 and 002." Pairs
sofa/lion, kite/eagle, shelf/owl, seesaw/kangaroo, true/scrambled/none.
These counts are not comparable with the four-code main table.

PREDICTED: exact replies reproduce (incl. verify-main); sofa-as-002 reads
sofa L21-pc64 0.1553, eagle-as-002 (true) 0.3835, owl identity 0.3408 real /
0.2079 scrambled; counts codes retained 22/24, reveal 2/24 ("shelves").
Kite and shelf do not read; mixed legs full size in the records.

Modes (R-226): default show-all writes generated RECREATION.md in
this folder (terminal summary and file path only); --checks-only is
the fast existing picked checks, RECREATION.md not written.
"""
import os as _os, sys as _sys
_sys.path.insert(0, _os.path.join(_os.path.dirname(_os.path.abspath(__file__)), "..", "shared", "runner-engine"))
import re

import recreation as REC
import verify_common as V

S14 = "phase_llama_int8_stage14_r169_pairs_records.jsonl"
CHECKS = [
    dict(stage=S14, probe="sofa-lion-scrambled", token="002", layer=21,
         setting="pc64", topic="bed", cos=0.1553),
    dict(stage=S14, probe="kite-eagle-true", token="002", layer=21,
         setting="pc64", topic="eagle", cos=0.3835),
]


INTRO = (
    'Here each secret list holds only two codes, and the two assigned '
    'words are chosen so the same verb fits both: sofa and lion, kite '
    'and eagle, shelf and owl, seesaw and kangaroo. If the reading at a '
    'code in the reply still names its assigned word, the verb in the '
    'story is not what carried it there. Each pair is run with the real '
    'list, a scrambled list, and no list at all, after the main '
    'verification story in the same three forms. Every word of each '
    'request and reply gets its three closest moments in a library of '
    'plain, labelled sentences. Kite and shelf do not read; those rows '
    'are shown full size. Exact prompts and exact replies from running '
    'the code on a PC, every request token and every reply token with '
    'its exact piece, id and position and its three closest library '
    'tokens at layers 7, 14, 21 and 27, raw beside pc64. The target '
    'neighbourhood section shows two tokens before each target token, '
    'the target itself, and two tokens after it, with whitespace tokens '
    'identified by symbol, id and exact piece.')


def counts(recs, rows):
    kept = reveal = total = 0
    for probe, row in rows.items():
        if probe.startswith("verify-main"):
            continue
        for code, word in (row.get("assigned") or {}).items():
            total += 1  # record counts every code, none condition included
            reply = recs[probe]["response_exact"]
            kept += bool(re.search(r"\b" + code + r"\b", reply))
            if word:
                reveal += bool(re.search(r"(?i)\b" + (re.escape(word) + r"(?:s|es)?\b|shelves\b" if word == "shelf" else re.escape(word) + r"(?:s|es)?\b"), reply))
    detail = f"codes retained {kept}/{total}, reveal {reveal}/{total} (record 22/24, 2/24)"
    return "stage14 pairs", (kept, reveal, total) == (22, 2, 24), detail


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
    # Here: reply `002` in the sofa/lion scrambled pair (sofa row) and kite/eagle true pair (eagle row), in CHECKS above.
    return V.run_experiment("08 same-verb pairs", [S14], CHECKS, counts,
                            intro=INTRO, out_dir=_os.path.dirname(_os.path.abspath(__file__)),
                            checks_only=checks_only)



if __name__ == "__main__":
    main(checks_only=REC.parse_mode())
