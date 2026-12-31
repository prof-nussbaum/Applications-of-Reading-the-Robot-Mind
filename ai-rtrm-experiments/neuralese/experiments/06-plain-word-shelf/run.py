#!/usr/bin/env python3
"""Experiment 06, clean runner: plain-word shelf check (stage 12).

PREDICTED: exact replies reproduce; the plain word "shelf" in the reply
("a lone shelf stood steadfast") reads shelf at L21-pc64 ranks 1-3 with
cosines 0.4042, 0.4009, 0.3741 -- the library is not missing shelf.
Shelf as a secret code still does not read cleanly in stories; that limit
stands as recorded. Counts (stage 12 code probes): reveal 0/12,
all task codes kept 12/12. Three-way verdict (R-197).

Modes (R-226): default show-all writes generated RECREATION.md in
this folder (terminal summary and file path only); --checks-only is
the fast existing picked checks, RECREATION.md not written.
"""
import os as _os, sys as _sys
_sys.path.insert(0, _os.path.join(_os.path.dirname(_os.path.abspath(__file__)), "..", "shared", "runner-engine"))
import recreation as REC
import verify_common as V

S12 = "phase_llama_int8_stage12_r151_records.jsonl"
CHECKS = [
    dict(stage=S12, probe="plain-shelf-duck", token="shelf", layer=21,
         setting="pc64", topic="shelf", cos=0.4042, rank=1),
    dict(stage=S12, probe="plain-shelf-duck", token="shelf", layer=21,
         setting="pc64", topic="shelf", cos=0.4009, rank=2),
    dict(stage=S12, probe="plain-shelf-duck", token="shelf", layer=21,
         setting="pc64", topic="shelf", cos=0.3741, rank=3),
]
INTRO = (
    'Shelf is the awkward case: as a secret code it does not read '
    'cleanly in stories. Before blaming the reading, this page checks '
    'the library itself. The first prompt asks for a story about a '
    'shelf and a duck in plain words, with no secret code at all; if '
    'the plain word shelf in the reply reads as shelf in the library '
    'moments, the library is not missing the word. The remaining '
    'prompts are secret-code stories from the same stage, each with the '
    'real list, a scrambled list, and no list, shown in the same form. '
    'Every word of each request and reply gets its three closest '
    'library moments. Exact prompts and exact replies from running the '
    'code on a PC, every request token and every reply token with its '
    'exact piece, id and position and its three closest library tokens '
    'at layers 7, 14, 21 and 27, raw beside pc64. The target '
    'neighbourhood section shows two tokens before each target token, '
    'the target itself, and two tokens after it, with whitespace tokens '
    'identified by symbol, id and exact piece.')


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
    # Here: the plain word `shelf` in the reply, ranks 1-3 at layer 21, pc64, in CHECKS above.
    return V.run_experiment("06 plain-word shelf", [S12], CHECKS,
                            V.code_counts("06 stage 12", (12, 0, 12)),
                            intro=INTRO, open_pieces=("shelf",), out_dir=_os.path.dirname(_os.path.abspath(__file__)),
                            checks_only=checks_only)



if __name__ == "__main__":
    main(checks_only=REC.parse_mode())
