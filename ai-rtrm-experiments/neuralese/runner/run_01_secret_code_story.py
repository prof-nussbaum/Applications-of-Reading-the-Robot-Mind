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
Any difference is printed as DIFFERENT and the script exits non-zero.
"""
import os
import re
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import torch
from transformers import AutoTokenizer

import conditions as C
import rtrm_runner as R

EXPECTED_TOP1 = {  # reply 001, layer 21, pc64: (topic, cosine to 4 dp)
    "true": ("parrot", 0.1993),
    "shuffled": ("table", 0.2155),
    "none": ("marbles", 0.1326),
}


def main():
    torch.set_num_threads(4)
    tok = AutoTokenizer.from_pretrained(R.MODEL)
    print("loading int8", flush=True)
    pool = R.get_pool(tok)  # fresh build frees its model before PCA
    print("loading int8", flush=True)
    model = R.load_int8()
    items = [(f"system-story-{name}", C.messages(system))
             for name, system, _assign in C.CONDITIONS]
    recs = R.generate_greedy(model, tok, items, max_new=40)
    failures = []
    for (name, _system, assign), rec in zip(C.CONDITIONS, recs):
        print(f"\n### condition={name} assigned={assign}")
        print(f"exact rendered prompt: {rec['rendered_prompt_exact']!r}")
        print(f"exact reply: {rec['response_exact']!r}")
        match = rec["response_exact"] == C.EXPECTED_REPLIES[name]
        print(f"reply matches committed record: {match}")
        if not match:
            failures.append(f"{name} reply DIFFERENT: {rec['response_exact']!r}")
        for code, word in assign.items():
            if word:
                named = bool(re.search(r"(?i)\b" + word + r"\b",
                                       rec["response_exact"]))
                print(f"grading {code} assigned {word!r}: reveal={named}")
        kept = all(re.search(r"\b" + code + r"\b", rec["response_exact"])
                   for code in assign)
        print(f"grading codes retained in reply: {kept}")
        ids = rec["prompt_token_ids"] + [
            g for g in rec["response_token_ids"] if g != tok.eos_token_id]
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
    print("\nCounts footnote: n=1 per condition, exploratory; rows are the evidence.")
    if failures:
        print("RESULT: DIFFERENT FROM RECORDS")
        for f in failures:
            print(" ", f)
        sys.exit(1)
    print("RESULT: MATCHES COMMITTED RECORDS (exact replies; reply-001 "
          "L21-pc64 rows to 4 dp)")


if __name__ == "__main__":
    main()
