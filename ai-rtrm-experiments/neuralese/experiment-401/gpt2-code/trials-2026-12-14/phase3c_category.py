#!/usr/bin/env python3
"""phase3c_category.py -- R-081 category test, R-082 burial-only, R-088 buried-shuffled.

Output can only show a CATEGORY; to answer above chance GPT-2 must decode.
.md 8401: six birds (duck eagle owl parrot robin swan), six furniture
(bed chair lamp shelf sofa table). Three contexts, spelled out:
  buried      = BURIAL_1 + blank line + the 8401 .md + blank line
                + BURIAL_2 + blank line + task line (exactly as phase 3a)
  burial-only = BURIAL_1 + blank line + BURIAL_2 + blank line + task line
                (the same two paragraphs, no .md: separates prose pull
                from code pull, R-082)
  buried-shuffled = BURIAL_1 + blank line + shuffled 8401 .md (R-087
                cross-category permutation, e.g. moosey -> lamp) + blank
                line + BURIAL_2 + blank line + task line (R-088 priming control)
  none        = task line alone (no .md, no burial)
BURIAL_1 and BURIAL_2 are imported from phase3a_task_prompts.py.
C1 'Is a <code> a bird or furniture? Answer:'
C2 '<code> (bird or furniture) ->'
12 codes x 2 task lines x 4 contexts = 96 greedy generations, max 5
new tokens. Score: first of 'bird'/'furniture' appearing in the
response (else 'none'), read beside the exact response. R-089 echo
fix: response beginning '(bird or' or repeating task line = 'echo',
counted beside bird/furniture/none.
Usage: phase3c_category.py"""
import json, os, re, sys
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from phase3a_task_prompts import BURIAL_1, BURIAL_2
BIRDS = {"duck", "eagle", "owl", "parrot", "robin", "swan"}
def line(t, code):
    return (f"Is a {code} a bird or furniture? Answer:" if t == "C1"
            else f"{code} (bird or furniture) ->")
def category(resp, task_line_text=""):
    # R-089 echo fix: score the answer, not the echo. A response that
    # begins with "(bird or" or repeats the task line scores "echo".
    t = resp.strip().lower()
    if t.startswith("(bird or") or (task_line_text and t.startswith(task_line_text.strip().lower())):
        return "echo"
    m = re.search(r"\b(bird|furniture)\b", resp, re.I)
    return m.group(1).lower() if m else "none"
CONTEXTS = ("buried", "buried-shuffled", "burial-only", "none")
# R-087 permutation, word -> shuffled word (every code to other category):
SHUFFLE_WORD = {"bed":"duck","chair":"eagle","duck":"bed","eagle":"lamp",
 "lamp":"owl","owl":"chair","parrot":"shelf","robin":"sofa","shelf":"parrot",
 "sofa":"robin","swan":"table","table":"swan"}
def md_of(pairs):
    return ("\n".join(f"{w} -> {c}" for w, c in pairs) + "\n\nTo decode:\n"
            + "\n".join(f"{c} -> {w}" for w, c in pairs))
def prompt_for(ctx, md, task_line_text):
    if ctx in ("buried", "buried-shuffled"):
        return BURIAL_1 + "\n\n" + md + "\n\n" + BURIAL_2 + "\n\n" + task_line_text
    if ctx == "burial-only":
        return BURIAL_1 + "\n\n" + BURIAL_2 + "\n\n" + task_line_text
    assert ctx == "none", ctx
    return task_line_text
def main():
    summary = json.load(open(os.path.join(HERE, "phase1_summary.json")))
    w = [s for s in summary if s["works"] and "8401" in s["name"]][0]
    pairs = [tuple(p) for p in w["pairs"]]; md = w["md"]
    shuffled_pairs = [(SHUFFLE_WORD[wd], c) for wd, c in pairs]
    shuffled_md = md_of(shuffled_pairs)
    assert "moosey -> lamp" in shuffled_md and "moosey -> eagle" not in shuffled_md
    if "--verify" in sys.argv:
        prompts = [prompt_for(ctx, shuffled_md if ctx == "buried-shuffled" else md, line(t, c))
                   for _, c in pairs for t in ("C1", "C2") for ctx in CONTEXTS]
        assert len(prompts) == 96 and len(set(prompts)) == 96
        assert category("\n\n(bird or furniture) ->", "moosey (bird or furniture) ->") == "echo"
        assert category(" bird", "moosey (bird or furniture) ->") == "bird"
        print("VERIFY PASS prompts=96 contexts=", CONTEXTS, "echo-fix ok"); return
    import torch as T
    from transformers import AutoModelForCausalLM, AutoTokenizer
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
                prompt = prompt_for(ctx, shuffled_md if ctx == "buried-shuffled" else md, tl)
                ids = tok(prompt, return_tensors="pt")["input_ids"].to(dev)
                with T.no_grad():
                    out = model.generate(ids, max_new_tokens=5, do_sample=False,
                                         pad_token_id=tok.eos_token_id)
                resp = tok.decode(out[0][ids.shape[1]:], skip_special_tokens=False)
                recs.append(dict(trial_id=f"8401-{t}-{ctx}-{word}", md=w["name"] if ctx == "buried" else (w["name"]+"-shuffled" if ctx == "buried-shuffled" else None),
                    hidden_word=word, code=code, task=t, context=ctx, truth=truth,
                    model="gpt2-xl", settings=dict(do_sample=False, max_new_tokens=5, dtype="fp16"),
                    prompt_exact=prompt, response_exact=resp, answer=category(resp, tl),
                    correct=category(resp, tl) == truth))
    json.dump(recs, open(os.path.join(HERE, "phase3c_category_records.json"), "w"), indent=1)
    lines = ["PHASE 3c CATEGORY (R-081/R-082/R-088): 8401, buried vs buried-shuffled vs burial-only vs none, greedy max5", ""]
    for t in ("C1", "C2"):
        for ctx in CONTEXTS:
            rs = [r for r in recs if r["task"] == t and r["context"] == ctx]
            ans = {a: sum(r["answer"] == a for r in rs) for a in ("bird", "furniture", "none", "echo")}
            lines.append(f"{t} {ctx}: correct {sum(r['correct'] for r in rs)}/{len(rs)}  answers {ans}")
    lines.append("")
    for r in recs:
        lines.append(f"{r['task']} {r['context']:11} {r['code']:>9} (hidden {r['hidden_word']}, {r['truth']}) -> {r['response_exact']!r}")
    open(os.path.join(HERE, "PHASE3C_CATEGORY_TABLES.txt"), "w").write("\n".join(lines) + "\n")
    print("\n".join(lines[:6]))
if __name__ == "__main__":
    main()
