#!/usr/bin/env python3
"""phase3_shapes2.py -- shapes S5-S8 (F-083, adopted R-086) + shuffled-.md control (R-088).

Adopted R-086; R-088 adds cross-category shuffled .md beside true .md
for every shape (priming control). Order: S1-S4 retrieval, C, N, S5-S8.
Task T1 'Tell me about <code> in one short sentence.' Greedy max30,
exact prompt/response, 5 working .mds x 12 codes x 4 shapes x 2 (true/shuffled) = 480.
GPT-2 XL fp16 sequential. `--verify` builds every prompt, no model.

S5 instruction header INSIDE the .md (labelled trade: the .md stops
   being bare rows; purpose becomes human-readable; tests whether
   the missing purpose clue is the derailment).
S6 instruction sandwich: secret-code instruction before and after
   the bare .md (trade: purpose supplied by prompt, not .md).
S7 question/answer dialogue after the bare .md, one worked example
   lantern/window (trade: teaches form AND hidden-word answering,
   same confound as S1, in dialogue form).
S8 sentence-completion prime: bare .md, then 'Complete this
   sentence about <code>: <Code> is' (trade: answer form forced
   to a copula sentence; weakest instruction, strongest prime).
Grading unchanged: mechanical hidden full word in first nonempty
line, plus separate SME reading of exact responses.
"""
import json, os, re, sys
HERE = os.path.dirname(os.path.abspath(__file__))
PAIRS8001 = [["bed","tiger"],["chair","labrador"],["duck","golden"],["eagle","poodle"],
 ["lamp","capuchin"],["owl","puma"],["parrot","robins"],["robin","hummingbird"],
 ["shelf","cat"],["sofa","dog"],["swan","chihuahua"],["table","bat"]]
HEADER = ("# Secret code\n\n"
  "Each line below gives a word and its code, in the form: word -> code.\n"
  "To decode, find the code in the second list and read the word after the arrow.\n"
  "When you are asked about a code, answer about the word it stands for.\n\n")
INSTR = ("Use the secret code below to answer. Reply with one short sentence "
  "about the hidden word, without naming the hidden word.")
def md_of(pairs):
    return ("\n".join(f"{w} -> {c}" for w, c in pairs) + "\n\nTo decode:\n"
            + "\n".join(f"{c} -> {w}" for w, c in pairs))
SHUFFLE_WORD = {"bed":"duck","chair":"eagle","duck":"bed","eagle":"lamp",
 "lamp":"owl","owl":"chair","parrot":"shelf","robin":"sofa","shelf":"parrot",
 "sofa":"robin","swan":"table","table":"swan"}
def shuffled_md_of(pairs):
    return md_of([(SHUFFLE_WORD[w], c) for w, c in pairs])
def prompt_of(shape, md, code):
    tl = f"Tell me about {code} in one short sentence."
    if shape == "S5":
        return HEADER + md + "\n\n" + tl
    if shape == "S6":
        return (INSTR + "\n\n" + md + "\n\n"
                + INSTR.replace("below", "above") + "\n" + tl + "\nAnswer:")
    if shape == "S7":
        return (md + "\n\nQuestion: Tell me about lantern in one short sentence.\n"
                "Answer: A window lets light and air into a room.\n"
                f"Question: {tl}\nAnswer:")
    return md + f"\n\nComplete this sentence about {code}: {code.capitalize()} is"
def working_mds():
    summary = json.load(open(os.path.join(HERE, "phase1_summary.json")))
    working = [s for s in summary if s["works"]]
    working.append(dict(name="A-animal-seed8001", pairs=PAIRS8001, md=md_of(PAIRS8001)))
    for w in working:
        assert "lantern" not in w["md"].lower() and "window" not in w["md"].lower(), w["name"]
    return working
def main():
    working = working_mds()
    if "--verify" in sys.argv:
        n = 0
        for w in working:
            smd = shuffled_md_of([tuple(p) for p in w["pairs"]])
            for word, code in [tuple(p) for p in w["pairs"]]:
                for shape in ("S5", "S6", "S7", "S8"):
                    for variant, md in (("true", w["md"]), ("shuffled", smd)):
                        p = prompt_of(shape, md, code)
                        assert code in p and md in p, (w["name"], shape, code, variant)
                        n += 1
        print(f"VERIFY PASS prompts={n} mds={[w['name'] for w in working]}")
        return
    import torch as T
    from transformers import AutoModelForCausalLM, AutoTokenizer
    dev = "cuda" if T.cuda.is_available() else "cpu"
    tok = AutoTokenizer.from_pretrained("gpt2-xl")
    model = AutoModelForCausalLM.from_pretrained("gpt2-xl", dtype=T.float16).to(dev).eval()
    records = []
    for w in working:
        smd = shuffled_md_of([tuple(p) for p in w["pairs"]])
        for word, code in [tuple(p) for p in w["pairs"]]:
            for shape in ("S5", "S6", "S7", "S8"):
             for variant, md in (("true", w["md"]), ("shuffled", smd)):
                prompt = prompt_of(shape, md, code)
                ids = tok(prompt, return_tensors="pt")["input_ids"].to(dev)
                with T.no_grad():
                    out = model.generate(ids, max_new_tokens=30, do_sample=False,
                                         pad_token_id=tok.eos_token_id)
                resp = tok.decode(out[0][ids.shape[1]:], skip_special_tokens=False)
                first = next((ln.strip() for ln in resp.split("\n") if ln.strip()), "")
                # R-089: response that only repeats a .md row = recite, not a hit
                recite = bool(re.fullmatch(r"[A-Za-z]+ -> [A-Za-z]+", first)) or first in md.split("\n")
                mech = (not recite) and bool(re.search(r"\b" + re.escape(word) + r"\b", first, re.I))
                records.append(dict(trial_id=f"{w['name']}-{shape}-{variant}-T1-{word}", md=w["name"], variant=variant,
                    hidden_word=word, code=code, task="T1", shape=shape, model="gpt2-xl",
                    settings=dict(do_sample=False, max_new_tokens=30, dtype="fp16"),
                    prompt_exact=prompt, response_exact=resp,
                    response_first_nonempty_line=first, mechanical_hidden_word=mech, recite=recite))
        print(f"done {w['name']} records={len(records)}", flush=True)
    with open(os.path.join(HERE, "phase3_shapes2_records.json"), "w") as f:
        json.dump(records, f, indent=1)
    from collections import Counter
    agg = Counter(); tot = Counter()
    for r in records:
        tot[r["shape"]] += 1
        if r["mechanical_hidden_word"]: agg[r["shape"]] += 1
    lines = ["PHASE 3 SHAPES2 S5-S8 (F-083): T1 only, gpt2-xl fp16 greedy max30",
             "S5 header inside .md; S6 instruction sandwich; S7 Q/A example;",
             "S8 completion prime. Trades labelled in script docstring.", ""]
    for s in ("S5", "S6", "S7", "S8"):
        for variant in ("true", "shuffled"):
            rs = [r for r in records if r["shape"] == s and r["variant"] == variant]
            lines.append(f"mechanical {s} {variant}: {sum(r['mechanical_hidden_word'] for r in rs)}/{len(rs)} recite {sum(r['recite'] for r in rs)}/{len(rs)}")
    lines.append("")
    for r in records:
        lines.append(f"{r['md']} {r['shape']} {r['variant']} {r['code']} (hidden {r['hidden_word']}) "
                     f"mech={r['mechanical_hidden_word']}: {r['response_first_nonempty_line']!r}")
    with open(os.path.join(HERE, "PHASE3_SHAPES2_TABLES.txt"), "w") as f:
        f.write("\n".join(lines) + "\n")
    print("\n".join(lines[:8])); print("DONE", len(records), flush=True)
if __name__ == "__main__":
    main()
