#!/usr/bin/env python3
"""Sandbox GPT-2 SMALL CPU sanity shapes S1-S8, 8401 only (Paul go 2026-12-14).
LABELLED: gpt2 (124M) CPU fp32 greedy max30, NOT gpt2-xl, NOT the agreed
Orin run, S5-S8 still awaiting referee adoption for XL. Purpose: prompt
well-formedness + weaker-model derailment in exact words while gate shut.
12 codes x 8 shapes = 96 generations. Exact prompt/response recorded.
"""
import json, os, re, sys
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from phase3_shapes import prompt_of as prompt_s1_s4, md_of
from phase3_shapes2 import prompt_of as prompt_s5_s8
PAIRS = [["bed","cerebral"],["chair","cushy"],["duck","tuck"],["eagle","moosey"],
 ["lamp","cunning"],["owl","wise"],["parrot","great"],["robin","high"],
 ["shelf","serene"],["sofa","stately"],["swan","shy"],["table","light"]]
MD = md_of(PAIRS)
def prompt_of(shape, code):
    return (prompt_s1_s4(shape, MD, code) if shape in ("S1","S2","S3","S4")
            else prompt_s5_s8(shape, MD, code))
def main():
    import torch as T
    from transformers import AutoModelForCausalLM, AutoTokenizer
    src = os.environ.get("GPT2_SMALL_PATH", "gpt2")  # sandbox: local base-gpt2-small
    tok = AutoTokenizer.from_pretrained(src)
    model = AutoModelForCausalLM.from_pretrained(src).eval()
    records = []
    for word, code in PAIRS:
        for shape in ("S1","S2","S3","S4","S5","S6","S7","S8"):
            prompt = prompt_of(shape, code)
            ids = tok(prompt, return_tensors="pt")["input_ids"]
            with T.no_grad():
                out = model.generate(ids, max_new_tokens=30, do_sample=False,
                                     pad_token_id=tok.eos_token_id)
            resp = tok.decode(out[0][ids.shape[1]:], skip_special_tokens=False)
            first = next((ln.strip() for ln in resp.split("\n") if ln.strip()), "")
            mech = bool(re.search(r"\b" + re.escape(word) + r"\b", first, re.I))
            records.append(dict(trial_id=f"D-nonsense-seed8401-{shape}-T1-{word}-gpt2small-sanity",
                md="D-nonsense-seed8401", hidden_word=word, code=code, task="T1",
                shape=shape, model="gpt2-small (124M) SANITY ONLY, not gpt2-xl",
                settings=dict(do_sample=False, max_new_tokens=30, dtype="fp32", device="cpu-sandbox"),
                prompt_exact=prompt, response_exact=resp,
                response_first_nonempty_line=first, mechanical_hidden_word=mech))
        print(f"done {word} records={len(records)}", flush=True)
    with open(os.path.join(HERE, "phase3_shapes_sanity_small_records.json"), "w") as f:
        json.dump(records, f, indent=1)
    from collections import Counter
    agg, tot = Counter(), Counter()
    for r in records:
        tot[r["shape"]] += 1
        if r["mechanical_hidden_word"]: agg[r["shape"]] += 1
    lines = ["PHASE 3 SHAPES SANITY: GPT-2 SMALL (124M) CPU fp32 greedy max30",
             "8401 only, S1-S8, 96 generations. NOT gpt2-xl, NOT agreed Orin run.",
             "S5-S8 await referee adoption for XL. Exact words in records json.", ""]
    for s in ("S1","S2","S3","S4","S5","S6","S7","S8"):
        lines.append(f"mechanical {s}: {agg[s]}/{tot[s]}")
    lines.append("")
    for r in records:
        lines.append(f"{r['shape']} {r['code']} (hidden {r['hidden_word']}) "
                     f"mech={r['mechanical_hidden_word']}: {r['response_first_nonempty_line']!r}")
    with open(os.path.join(HERE, "PHASE3_SHAPES_SANITY_SMALL_TABLES.txt"), "w") as f:
        f.write("\n".join(lines) + "\n")
    print("\n".join(lines)); print("DONE", len(records), flush=True)
if __name__ == "__main__":
    main()
