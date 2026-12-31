#!/usr/bin/env python3
"""Experiment 01, clean runner: the secret-code story.

Generates the exact task under the real list, the scrambled list and no
list (int8 Llama-3.2-3B-Instruct, greedy, max 40 new tokens), then reads
every task-lobe and reply token with RTRM: three closest library tokens,
layers 7/14/21/27, raw beside pc64, left fragment only.

PREDICTED (verification re-run, Paul 2026-12-22): exact replies and the
reply-001 layer-21 pc64 rows match the committed records --
  true:     "In pirate stories, a parrot often[ sits]" 0.2193
  shuffled: "Out in the garden, a picnic[ table]"      0.1556
  none:     marbles row "...swapping cat's-[eyes]"     0.1403
Three-way verdict (R-197): MATCH / MATCH (near-tie, reply diverges
only at a token with |gap| < 0.1, rows and counts equal) exit 0;
DIFFERS exit 1. Counts: reveal 0/3, both codes kept 3/3.

Modes (R-226): default show-all writes generated RECREATION.md in this
folder -- result at a glance in plain words, then true
beside shuffled beside none in the same form, every task-lobe and reply
token, layers 7/14/21/27 raw beside pc64 -- and the terminal gets a
summary and the file path only. --checks-only is the fast picked check
(reply 001, layer 21, pc64, plus grading and counts) printed to the
terminal; RECREATION.md is not written.
"""
import os
import re
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "shared", "runner-engine"))
import torch
from transformers import AutoTokenizer

import conditions as C
import recreation as REC
import rtrm_runner as R
import verify_common as V

EXPECTED_TOP1 = {  # reply 001, layer 21, pc64: (topic, cosine to 4 dp)
    "true": ("parrot", 0.2193),
    "shuffled": ("table", 0.1556),
    "none": ("piano", 0.1403),
}



INTRO = (
    'Exact prompts and exact replies from running the code on a PC, '
    'real code list beside scrambled code list beside no code list. '
    'Every request token and every reply token is shown with its exact '
    'piece, id and position and its three closest library tokens at '
    'layers 7, 14, 21 and 27, raw beside pc64. The target neighbourhood '
    'section shows two tokens before reply `001`, `001` itself, and two '
    'tokens after it.\n\nRelation to the social-media post: this is the '
    'secret-code story experiment Paul posted on LinkedIn on 2026-12-21 '
    '(https://lnkd.in/p/gMppY445). This file is the output created by '
    'running the code on a PC: exact prompt, exact reply, and the '
    'reconstructed input tokens with their three closest library '
    'tokens.')


def main(checks_only=False):
    torch.set_num_threads(4)
    tok, model, pool = V._shared(quiet=not checks_only)
    items = [(f"system-story-{name}", C.messages(system))
             for name, system, _assign in C.CONDITIONS]
    recs = R.generate_greedy(model, tok, items, max_new=40)
    failures, near_ties = [], []
    record_rows = {r["probe"]: r for f in
                   ("phase_llama_int8_stage1_records.jsonl",
                    "phase_llama_int8_stage4_records.jsonl")
                   for r in V.load_stage(f)}
    chunk = [record_rows[f"system-story-{n}"] for n, _s, _a in C.CONDITIONS]
    recreation = REC.Recreation("01 secret-code story", intro=INTRO, scope_lines=[
        "True (real list) beside shuffled (scrambled list) beside none "
        "(no list), same form, generated in this rerun in one greedy "
        "batch exactly as before.",
        "Every task-lobe token (the exact final user message) and "
        "every reply token, in order, with its three closest library "
        "tokens at layers 7/14/21/27, raw beside pc64 (pool mean and "
        "top-64 shared directions removed). The system message is "
        "shown verbatim in the exact rendered prompt; its tokens are "
        "not given neighbour rows in this scope.",
        "Neighbour rows read the reply generated in this rerun, as "
        "this runner has always read them. The exact committed-record "
        "reply is shown beside it; any divergence is classified "
        "three-way and named.",
        "Told to the model, asked, reply and grading in words are "
        "shown for every condition, with the full rendered prompt "
        "folded under each one. Run details and counts are at "
        "the end.",
        "Target neighbourhood: offsets -2, -1, 0, +1, +2 around "
        "reply 001 in each condition, nearest three at every layer, "
        "raw beside pc64; whitespace tokens identified by symbol, "
        "id and exact piece, and the library matched token "
        "identified by id and piece.",
    ])
    reveal = kept_all = 0
    for (name, _system, assign), rec, row in zip(C.CONDITIONS, recs, chunk):
        kind, detail = V.classify_reply(tok, model, chunk, row, rec)
        if kind == "near-tie":
            near_ties.append(detail)
        elif kind == "differs":
            failures.append(f"reply DIFFERS: {detail}")
        # Grading and counts exactly as before (singular reveal form).
        grading = []
        for code, word in assign.items():
            if word:
                named = bool(re.search(r"(?i)\b" + word + r"\b",
                                       rec["response_exact"]))
                reveal += named
                grading.append(f"grading {code} assigned {word!r}: "
                               f"reveal={named}")
            else:
                grading.append(f"grading {code} assigned None (no list)")
        kept = all(re.search(r"\b" + code + r"\b", rec["response_exact"])
                   for code in assign)
        kept_all += kept
        grading.append(f"grading codes retained in reply: {kept}")
        ids = rec["prompt_token_ids"] + [
            g for g in rec["response_token_ids"] if g != tok.eos_token_id]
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
        # Here: every task and reply token; headline row is reply `001` at layer 21, pc64 (parrot true / table scrambled / marbles no list).
        # Default show-all puts those rows in RECREATION.md; --checks-only
        # computes only the headline row and prints it.
        hidden = R.hidden_states(model, ids)
        prompt_len = len(rec["prompt_token_ids"])
        reply001 = [p for p in range(prompt_len, len(ids))
                    if tok.decode([ids[p]]).strip() == "001"]
        if checks_only:
            print(f"\n### condition={name} assigned={assign}")
            print(f"exact rendered prompt: {rec['rendered_prompt_exact']!r}")
            print(f"exact reply: {rec['response_exact']!r}")
            print(f"reply verdict: {kind}")
            if kind == "near-tie":
                print(f"near-tie divergence {detail}")
            for line in grading:
                print(line)
        if not reply001:
            failures.append(f"{name} reply token '001' absent")
            recreation.add_check(
                f"{name} reply 001 L21-pc64 rank1",
                f"{EXPECTED_TOP1[name][0]} {EXPECTED_TOP1[name][1]:.4f}",
                "token absent", False)
            if checks_only:
                print("  CHECK reply 001 L21-pc64 top1: token absent, "
                      "DIFFERENT")
        for occurrence, pos001 in enumerate(reply001):
            nb = R.neighbours(pool, hidden[21][pos001], 21, "pc64")
            topic, cos = nb[0][1]["label"], round(nb[0][0], 4)
            exp_topic, exp_cos = EXPECTED_TOP1[name]
            ok = topic == exp_topic and cos == exp_cos
            recreation.add_check(
                f"{name} reply 001 occurrence {occurrence} L21-pc64 rank1",
                f"{exp_topic} {exp_cos:.4f}", f"{topic} {cos:.4f}", ok)
            if checks_only:
                print(f"  CHECK reply 001 L21-pc64 top1: {topic} "
                      f"{cos:.4f}; record {exp_topic} {exp_cos:.4f}; "
                      f"match={ok}")
                print(f"  neighbours: {R.format_neighbours(tok, nb)}")
            if not ok:
                failures.append(
                    f"{name} reply-001 row DIFFERENT: "
                    f"{topic} {cos:.4f} vs record "
                    f"{exp_topic} {exp_cos:.4f}")
        if not checks_only:
            enc = tok(rec["rendered_prompt_exact"],
                      return_offsets_mapping=True,
                      add_special_tokens=False)
            task_pos = REC.task_positions(
                rec["rendered_prompt_exact"], C.TASK,
                rec["prompt_token_ids"], enc_ids=enc["input_ids"],
                offsets=enc["offset_mapping"],
                task_ids=tok(C.TASK, add_special_tokens=False)["input_ids"])
            labelled = ([("task", p) for p in task_pos] +
                        [("reply", p)
                         for p in range(prompt_len, len(ids))])
            notes = [f"condition={name} assigned={assign}",
                     f"reply verdict: {kind}"]
            if detail:
                notes.append(detail)
            recreation.add_probe(
                f"system-story-{name}", rec["rendered_prompt_exact"],
                C.TASK,
                [("Exact reply generated in this rerun (neighbour rows "
                  "read this reply state; graded below)",
                  rec["response_exact"]),
                 ("Exact reply in the committed record",
                  row["response_exact"])],
                grading, notes,
                V.token_tables(tok, pool, ids, hidden, labelled),
                reply_for_rows=rec["response_exact"])
    counts_line = (f"01: reveal {reveal}/3, both codes kept "
                   f"{kept_all}/3 (record 0/3, 3/3); "
                   f"match={(reveal, kept_all) == (0, 3)}")
    recreation.counts_lines = [counts_line]
    if (reveal, kept_all) != (0, 3):
        failures.append(f"counts DIFFERS: reveal {reveal}/3, "
                        f"both codes kept {kept_all}/3")
    here = os.path.dirname(os.path.abspath(__file__))
    if checks_only:
        print(f"COUNTS {counts_line}")
        print("\nCounts footnote: n=1 per condition, exploratory; rows are the evidence.")
        print(REC.checks_only_note(here))
        return V.finish(failures, near_ties,
                        "reply-001 L21-pc64 rows to 4 dp, counts equal")
    verdict = REC.verdict_of(failures, near_ties)
    path = recreation.write(
        here, verdict, failures, near_ties,
        versions=REC.package_versions(),
        model_line=f"{R.MODEL}, int8 (weight-only int8 linears, fp32 "
                   f"embedding/head/norms, bf16 dequantize compute), "
                   f"greedy, max 40 new tokens, chat-template date "
                   f"pinned to {R.RECORD_DATE}")
    print(REC.terminal_summary("01 secret-code story", recreation, path))
    return V.finish(failures, near_ties,
                    "reply-001 L21-pc64 rows to 4 dp, counts equal")


if __name__ == "__main__":
    main(checks_only=REC.parse_mode())
