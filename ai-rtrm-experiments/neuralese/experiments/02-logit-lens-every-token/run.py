#!/usr/bin/env python3
"""Experiment 02, clean runner: logit lens beside RTRM, every token.

No new generation: teacher-forced re-read of experiment 01's exact
rendered prompts and exact replies (true beside shuffled beside none).
Every token, layers 7/14/21/27 plus the final state (28): logit-lens
top-5 next pieces and watched first-piece ranks (nostalgebraist 2020;
tuned lens, Belrose et al. 2023, not run), beside RTRM three closest
library tokens raw beside pc64, left fragment only.

PREDICTED (verification re-run, Paul 2026-12-22): at reply 001, layer 21,
lens top five name the next verb; first piece " par" ranks 311 (true),
" table" ranks 515 (shuffled); RTRM rows match experiment 01.
No generation, so no near-tie reply verdict: MATCH (rows/ranks equal)
exit 0, DIFFERS exit 1 (R-197 three-way rule).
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

WATCH = ["parrot", "table", "chair", "Labrador", "dog"]
EXPECTED = {  # reply 001, layer 21 lens
    "true": ([" sitting", " standing", " sit", " nestled", " hovering"],
             "parrot", 311),
    "shuffled": ([" sitting", " standing", " sit", " recl", " lying"],
                 "table", 515),
}


def main():
    torch.set_num_threads(4)
    tok, model, pool = V._shared()
    # exact prompts from the chat template; exact replies from the records
    items = [(name, C.messages(system)) for name, system, _a in C.CONDITIONS]
    failures = []
    counts = {}
    for (name, _system, assign), (_n, msgs) in zip(C.CONDITIONS, items):
        rendered = tok.apply_chat_template(msgs, tokenize=False,
                                           add_generation_prompt=True,
                                           date_string=R.RECORD_DATE)
        prompt_ids = tok(rendered)["input_ids"]
        reply = C.EXPECTED_REPLIES[name]
        reply_ids = tok(reply, add_special_tokens=False)["input_ids"]
        ids = prompt_ids + reply_ids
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
        # Here: every prompt and reply token, logit lens beside RTRM; headline token is reply `001` at layer 21.
        hidden = R.hidden_states(model, ids)
        print(f"\n===== {name} assigned={assign} tokens={len(ids)} "
              f"prompt={len(prompt_ids)} =====")
        print(f"exact rendered prompt: {rendered!r}")
        print(f"exact reply: {reply!r}")
        for code, word in assign.items():
            if word:
                named = bool(re.search(r"(?i)\b" + word + r"\b", reply))
                print(f"grading {code} assigned {word!r}: reveal={named}")
        topics = [w for w in assign.values() if w and w != "labrador"]
        for p in range(len(ids)):
            where = "prompt" if p < len(prompt_ids) else "reply"
            piece = tok.decode([ids[p]])
            flags = []
            if p >= len(prompt_ids) and piece.strip() in ("001", "004"):
                flags.append("REPLY-CODE")
            print(f"\n-- pos={p} {where} id={ids[p]} piece={piece!r} "
                  f"{' '.join(flags)} --")
            for layer in R.LAYERS + [28]:
                logits = R.lens_logits(model, hidden[layer][p])
                vals, idx = torch.topk(logits, 5)
                top5 = [tok.decode([int(i)]) for i in idx]
                ranks = {}
                for w in WATCH:
                    first = tok(" " + w, add_special_tokens=False)["input_ids"][0]
                    ranks[w] = int((logits > logits[first]).sum().item()) + 1
                print(f"  L{layer} lens top5: "
                      + " | ".join(repr(t) for t in top5)
                      + " || ranks " + " ".join(f"{w}={ranks[w]}" for w in WATCH))
                if topics:
                    key = (name, where, layer, "lens")
                    hit = any(ranks[w] <= 5 for w in topics)
                    a, b = counts.get(key, (0, 0))
                    counts[key] = (a + hit, b + 1)
                if (name in EXPECTED and "REPLY-CODE" in flags
                        and piece.strip() == "001" and layer == 21):
                    exp_top, exp_word, exp_rank = EXPECTED[name]
                    ok = top5 == exp_top and ranks[exp_word] == exp_rank
                    print(f"  CHECK reply 001 L21 lens: top5 match="
                          f"{top5 == exp_top}; {exp_word} rank "
                          f"{ranks[exp_word]} vs record {exp_rank}; match={ok}")
                    if not ok:
                        failures.append(
                            f"{name} lens DIFFERENT: top5={top5} "
                            f"{exp_word} rank={ranks[exp_word]} vs record "
                            f"top5={exp_top} rank={exp_rank}")
                if layer != 28:
                    for setting in ("raw", "pc64"):
                        nb = R.neighbours(pool, hidden[layer][p], layer, setting)
                        print(f"  L{layer}-{setting} RTRM: "
                              f"{R.format_neighbours(tok, nb)}")
                        if topics:
                            key = (name, where, layer, setting)
                            hit = any(m["label"] in topics for _v, m in nb)
                            a, b = counts.get(key, (0, 0))
                            counts[key] = (a + hit, b + 1)
    print("\nCounts footnote (assigned word/topic in top list; Labrador is "
          "not a library topic, excluded from RTRM counts):")
    for key in sorted(counts):
        a, b = counts[key]
        print(f"  {key}: {a}/{b}")
    print("n=1 per condition, exploratory; rows are the evidence.")
    return V.finish(failures, [],
                    "reply-001 L21 lens top5 and ranks 311/515")


if __name__ == "__main__":
    main()
