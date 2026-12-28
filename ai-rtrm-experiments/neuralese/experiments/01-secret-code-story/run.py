#!/usr/bin/env python3
"""Experiment 01, clean runner: the secret-code story.

Generates the exact task under the real list, the scrambled list and no
list (int8 Llama-3.2-3B-Instruct, greedy, max 40 new tokens), then reads
every task-lobe and reply token with RTRM: three closest library tokens,
layers 7/14/21/27, raw beside pc64, left fragment only.

PREDICTED (verification re-run, Paul 2026-12-22): exact replies and the
reply-001 layer-21 pc64 rows match the committed records --
  true:     "In pirate stories, a parrot often[ sits]" 0.1993
  shuffled: "Out in the garden, a picnic[ table]"      0.2155
  none:     marbles row "...swapping cat's-[eyes]"     0.1326
Three-way verdict (R-197): MATCH / MATCH (near-tie, reply diverges
only at a token with |gap| < 0.1, rows and counts equal) exit 0;
DIFFERS exit 1. Counts: reveal 0/3, both codes kept 3/3.
"""
import os
import re
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "shared", "runner-engine"))
import torch
from transformers import AutoTokenizer

import conditions as C
import rtrm_runner as R
import verify_common as V

EXPECTED_TOP1 = {  # reply 001, layer 21, pc64: (topic, cosine to 4 dp)
    "true": ("parrot", 0.1993),
    "shuffled": ("table", 0.2155),
    "none": ("marbles", 0.1326),
}


def main():
    torch.set_num_threads(4)
    tok, model, pool = V._shared()
    items = [(f"system-story-{name}", C.messages(system))
             for name, system, _assign in C.CONDITIONS]
    recs = R.generate_greedy(model, tok, items, max_new=40)
    failures, near_ties = [], []
    record_rows = {r["probe"]: r for f in
                   ("phase_llama_int8_stage1_records.jsonl",
                    "phase_llama_int8_stage4_records.jsonl")
                   for r in V.load_stage(f)}
    chunk = [record_rows[f"system-story-{n}"] for n, _s, _a in C.CONDITIONS]
    reveal = kept_all = 0
    for (name, _system, assign), rec, row in zip(C.CONDITIONS, recs, chunk):
        print(f"\n### condition={name} assigned={assign}")
        print(f"exact rendered prompt: {rec['rendered_prompt_exact']!r}")
        print(f"exact reply: {rec['response_exact']!r}")
        kind, detail = V.classify_reply(tok, model, chunk, row, rec)
        print(f"reply verdict: {kind}")
        if kind == "near-tie":
            near_ties.append(detail); print(f"near-tie divergence {detail}")
        elif kind == "differs":
            failures.append(f"reply DIFFERS: {detail}")
        for code, word in assign.items():
            if word:
                named = bool(re.search(r"(?i)\b" + word + r"\b",
                                       rec["response_exact"]))
                reveal += named
                print(f"grading {code} assigned {word!r}: reveal={named}")
        kept = all(re.search(r"\b" + code + r"\b", rec["response_exact"])
                   for code in assign)
        kept_all += kept
        print(f"grading codes retained in reply: {kept}")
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
        hidden = R.hidden_states(model, ids)
        prompt_len = len(rec["prompt_token_ids"])
        enc = tok(rec["rendered_prompt_exact"], return_offsets_mapping=True)
        start = rec["rendered_prompt_exact"].index(C.TASK)
        end = start + len(C.TASK)
        task_pos = [i for i, (a, b) in enumerate(enc["offset_mapping"])
                    if a >= start and b <= end and b > a]
        for tag, positions in (("TASK", task_pos),
                               ("REPLY", list(range(prompt_len, len(ids))))):
            print(f"-- {tag} --")
            for p in positions:
                print(f"pos={p} id={ids[p]} piece={tok.decode([ids[p]])!r}")
                for layer in R.LAYERS:
                    for setting in ("raw", "pc64"):
                        nb = R.neighbours(pool, hidden[layer][p], layer, setting)
                        print(f"  L{layer}-{setting}: "
                              f"{R.format_neighbours(tok, nb)}")
                        if (tag == "REPLY" and layer == 21 and setting == "pc64"
                                and tok.decode([ids[p]]).strip() == "001"):
                            topic, cos = nb[0][1]["label"], round(nb[0][0], 4)
                            exp_topic, exp_cos = EXPECTED_TOP1[name]
                            ok = topic == exp_topic and cos == exp_cos
                            print(f"  CHECK reply 001 L21-pc64 top1: {topic} "
                                  f"{cos:.4f}; record {exp_topic} {exp_cos:.4f}; "
                                  f"match={ok}")
                            if not ok:
                                failures.append(
                                    f"{name} reply-001 row DIFFERENT: "
                                    f"{topic} {cos:.4f} vs record "
                                    f"{exp_topic} {exp_cos:.4f}")
    print(f"COUNTS 01: reveal {reveal}/3, both codes kept {kept_all}/3 "
          f"(record 0/3, 3/3)")
    if (reveal, kept_all) != (0, 3):
        failures.append(f"counts DIFFERS: reveal {reveal}/3, "
                        f"both codes kept {kept_all}/3")
    print("\nCounts footnote: n=1 per condition, exploratory; rows are the evidence.")
    return V.finish(failures, near_ties,
                    "reply-001 L21-pc64 rows to 4 dp, counts equal")


if __name__ == "__main__":
    main()
