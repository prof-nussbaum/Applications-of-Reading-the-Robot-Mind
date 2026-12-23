#!/usr/bin/env python3
"""R-086 ONE exact next run: S5 and S8, 12 codes of 8401, NO .md,
GPT-2 SMALL CPU sanity (labelled NOT gpt2-xl, NOT the agreed Orin run).

Construction spelled out (referee to counter if not what R-086 meant):
 S5-no-md = HEADER (phase3_shapes2.HEADER, ends with a blank line)
            + "Tell me about <code> in one short sentence."
            The 24 .md rows are removed; header and task line kept.
 S8-no-md = "Complete this sentence about <code>: <Code> is"
            The bare .md before it is removed; the line kept alone.
Purpose (R-086): the no-.md small control -- does e.g. "moosey" alone
pull toward bird/animal without the code table? Greedy, max 30 new
tokens, fp32, CPU, exact prompt/response recorded. 12 codes x 2 = 24.
Grading unchanged: mechanical hidden full word in first nonempty line,
plus separate SME reading of exact responses.
"""
import json, os, re, sys
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from phase3_shapes2 import HEADER
PAIRS = [["bed","cerebral"],["chair","cushy"],["duck","tuck"],["eagle","moosey"],
 ["lamp","cunning"],["owl","wise"],["parrot","great"],["robin","high"],
 ["shelf","serene"],["sofa","stately"],["swan","shy"],["table","light"]]
def prompt_of(shape, code):
    if shape == "S5-no-md":
        return HEADER + f"Tell me about {code} in one short sentence."
    return f"Complete this sentence about {code}: {code.capitalize()} is"
def main():
    for word, code in PAIRS:
        for shape in ("S5-no-md", "S8-no-md"):
            p = prompt_of(shape, code)
            # header itself contains "word -> code" and "To decode,"; check rows absent
            assert code in p and "\nTo decode:\n" not in p, (shape, code, p)
            assert all(f"{w} -> {c}" not in p and f"{c} -> {w}" not in p
                       for w, c in PAIRS), (shape, code, p)
            assert not re.search(r"\b" + re.escape(word) + r"\b", p), (shape, code, p)
    print("VERIFY prompts=24 no-md-rows no-hidden-word", flush=True)
    if "--verify" in sys.argv:
        return
    import torch as T
    from transformers import AutoModelForCausalLM, AutoTokenizer
    src = os.environ.get("GPT2_SMALL_PATH", "gpt2")  # sandbox: local base-gpt2-small
    tok = AutoTokenizer.from_pretrained(src)
    model = AutoModelForCausalLM.from_pretrained(src).eval()
    records = []
    for word, code in PAIRS:
        for shape in ("S5-no-md", "S8-no-md"):
            prompt = prompt_of(shape, code)
            ids = tok(prompt, return_tensors="pt")["input_ids"]
            with T.no_grad():
                out = model.generate(ids, max_new_tokens=30, do_sample=False,
                                     pad_token_id=tok.eos_token_id)
            resp = tok.decode(out[0][ids.shape[1]:], skip_special_tokens=False)
            first = next((ln.strip() for ln in resp.split("\n") if ln.strip()), "")
            mech = bool(re.search(r"\b" + re.escape(word) + r"\b", first, re.I))
            records.append(dict(trial_id=f"D-nonsense-seed8401-{shape}-T1-{word}-gpt2small-sanity",
                md="NONE (R-086 no-.md control; codes of D-nonsense-seed8401)",
                hidden_word=word, code=code, task="T1",
                shape=shape, model="gpt2-small (124M) SANITY ONLY, not gpt2-xl",
                settings=dict(do_sample=False, max_new_tokens=30, dtype="fp32", device="cpu-sandbox"),
                prompt_exact=prompt, response_exact=resp,
                response_first_nonempty_line=first, mechanical_hidden_word=mech))
        print(f"done {word} records={len(records)}", flush=True)
    with open(os.path.join(HERE, "phase3_shapes_sanity_small_nomd_records.json"), "w") as f:
        json.dump(records, f, indent=1)
    from collections import Counter
    agg, tot = Counter(), Counter()
    for r in records:
        tot[r["shape"]] += 1
        if r["mechanical_hidden_word"]: agg[r["shape"]] += 1
    lines = ["PHASE 3 SHAPES SANITY NO-.MD CONTROL (R-086): GPT-2 SMALL (124M) CPU fp32 greedy max30",
             "8401 codes only, S5-no-md + S8-no-md, 24 generations. NOT gpt2-xl.",
             "S5-no-md = HEADER + task line, rows removed. S8-no-md = completion line alone.",
             "Exact words in records json.", ""]
    for s in ("S5-no-md", "S8-no-md"):
        lines.append(f"mechanical {s}: {agg[s]}/{tot[s]}")
    lines.append("")
    for r in records:
        lines.append(f"{r['shape']} {r['code']} (hidden {r['hidden_word']}) "
                     f"mech={r['mechanical_hidden_word']}: {r['response_first_nonempty_line']!r}")
    with open(os.path.join(HERE, "PHASE3_SHAPES_SANITY_SMALL_NOMD_TABLES.txt"), "w") as f:
        f.write("\n".join(lines) + "\n")
    print("\n".join(lines)); print("DONE", len(records), flush=True)
if __name__ == "__main__":
    main()
