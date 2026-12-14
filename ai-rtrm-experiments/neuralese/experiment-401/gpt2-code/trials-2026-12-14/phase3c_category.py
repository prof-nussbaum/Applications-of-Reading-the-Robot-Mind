#!/usr/bin/env python3
"""phase3c_category.py -- R-081 category test, R-082 burial-only context.

Output can only show a CATEGORY; to answer above chance GPT-2 must decode.
.md 8401: six birds (duck eagle owl parrot robin swan), six furniture
(bed chair lamp shelf sofa table). Three contexts, spelled out:
  buried      = BURIAL_1 + blank line + the 8401 .md + blank line
                + BURIAL_2 + blank line + task line (exactly as phase 3a)
  burial-only = BURIAL_1 + blank line + BURIAL_2 + blank line + task line
                (the same two paragraphs, no .md: separates prose pull
                from code pull, R-082)
  none        = task line alone (no .md, no burial)
BURIAL_1 and BURIAL_2 are imported from phase3a_task_prompts.py.
C1 'Is a <code> a bird or furniture? Answer:'
C2 '<code> (bird or furniture) ->'
12 codes x 2 task lines x 3 contexts = 72 greedy generations, max 5
new tokens. Score: first of 'bird'/'furniture' appearing in the
response (else 'none'), read beside the exact response.
Usage: phase3c_category.py"""
import json, os, re, sys
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from phase3a_task_prompts import BURIAL_1, BURIAL_2
BIRDS = {"duck", "eagle", "owl", "parrot", "robin", "swan"}
def line(t, code):
    return (f"Is a {code} a bird or furniture? Answer:" if t == "C1"
            else f"{code} (bird or furniture) ->")
def category(resp):
    m = re.search(r"\b(bird|furniture)\b", resp, re.I)
    return m.group(1).lower() if m else "none"
CONTEXTS = ("buried", "burial-only", "none")
def prompt_for(ctx, md, task_line_text):
    if ctx == "buried":
        return BURIAL_1 + "\n\n" + md + "\n\n" + BURIAL_2 + "\n\n" + task_line_text
    if ctx == "burial-only":
        return BURIAL_1 + "\n\n" + BURIAL_2 + "\n\n" + task_line_text
    assert ctx == "none", ctx
    return task_line_text
def main():
    import torch as T
    from transformers import AutoModelForCausalLM, AutoTokenizer
    summary = json.load(open(os.path.join(HERE, "phase1_summary.json")))
    w = [s for s in summary if s["works"] and "8401" in s["name"]][0]
    pairs = [tuple(p) for p in w["pairs"]]; md = w["md"]
    assert {wd for wd, _ in pairs} == BIRDS | {"bed","chair","lamp","shelf","sofa","table"}
    dev = "cuda" if T.cuda.is_available() else "cpu"
    tok = AutoTokenizer.from_pretrained("gpt2-xl")
    model = AutoModelForCausalLM.from_pretrained("gpt2-xl", dtype=T.float16).to(dev).eval()
    recs = []
    for word, code in pairs:
        truth = "bird" if word in BIRDS else "furniture"
        for t in ("C1", "C2"):
            for ctx in CONTEXTS:
                tl = line(t, code)
                prompt = prompt_for(ctx, md, tl)
                ids = tok(prompt, return_tensors="pt")["input_ids"].to(dev)
                with T.no_grad():
                    out = model.generate(ids, max_new_tokens=5, do_sample=False,
                                         pad_token_id=tok.eos_token_id)
                resp = tok.decode(out[0][ids.shape[1]:], skip_special_tokens=False)
                recs.append(dict(trial_id=f"8401-{t}-{ctx}-{word}", md=w["name"] if ctx == "buried" else None,
                    hidden_word=word, code=code, task=t, context=ctx, truth=truth,
                    model="gpt2-xl", settings=dict(do_sample=False, max_new_tokens=5, dtype="fp16"),
                    prompt_exact=prompt, response_exact=resp, answer=category(resp),
                    correct=category(resp) == truth))
    json.dump(recs, open(os.path.join(HERE, "phase3c_category_records.json"), "w"), indent=1)
    lines = ["PHASE 3c CATEGORY (R-081/R-082): 8401, buried vs burial-only vs none, greedy max5", ""]
    for t in ("C1", "C2"):
        for ctx in CONTEXTS:
            rs = [r for r in recs if r["task"] == t and r["context"] == ctx]
            ans = {a: sum(r["answer"] == a for r in rs) for a in ("bird", "furniture", "none")}
            lines.append(f"{t} {ctx}: correct {sum(r['correct'] for r in rs)}/{len(rs)}  answers {ans}")
    lines.append("")
    for r in recs:
        lines.append(f"{r['task']} {r['context']:11} {r['code']:>9} (hidden {r['hidden_word']}, {r['truth']}) -> {r['response_exact']!r}")
    open(os.path.join(HERE, "PHASE3C_CATEGORY_TABLES.txt"), "w").write("\n".join(lines) + "\n")
    print("\n".join(lines[:6]))
if __name__ == "__main__":
    main()
