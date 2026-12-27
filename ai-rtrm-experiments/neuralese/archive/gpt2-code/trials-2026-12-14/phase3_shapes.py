#!/usr/bin/env python3
"""phase3_shapes.py -- F-074/R-079 derailment shapes, T1 wording only.

Five working .mds, all 12 codes, four prompt shapes exact as F-074:
 S1 worked example after .md (lantern->window; confound labelled: example
    teaches form AND hidden-word answering; lantern/window verified absent
    from all five .mds and word lists before run)
 S2 END OF SECRET CODE + blank line + task repeated
 S3 sandwich task before/after .md + 'Answer:' prime
 S4 BURIAL_1 + .md + BURIAL_2 twice + task (dilution test)
Task T1 'Tell me about <code> in one short sentence.' Greedy max30,
exact prompt/response. 5x12x4=240 generations. GPT-2 XL fp16 sequential.
Usage: phase3_shapes.py"""
import json, os, re
HERE = os.path.dirname(os.path.abspath(__file__))
BURIAL_1 = ("The school garden club meets on Tuesday and Thursday after lunch. "
  "This week the younger children will water the bean rows and check the "
  "tomato plants for ripe fruit. The older children will rake the paths, "
  "fill the watering cans at the tap, and write the weather in the garden "
  "book. On Friday everyone helps carry the baskets to the kitchen, where "
  "the cook will wash the vegetables for soup. Please bring gloves if you "
  "have them, and remember to sign the sheet by the door before you leave "
  "for the bus.")
BURIAL_2 = ("The town library opens at nine in the morning and closes at "
  "six in the evening. Story time for small children is on Wednesday, and "
  "the chess club meets near the tall windows on Saturday. You may borrow "
  "four books at a time and keep them for three weeks. If a book is late, "
  "please bring it to the front desk and talk to the librarian. The reading "
  "room is quiet, the computers are free to use, and the notice board by "
  "the stairs lists classes, lost property, and the bus times for the "
  "weekend market.")
PAIRS8001 = [["bed","tiger"],["chair","labrador"],["duck","golden"],["eagle","poodle"],
 ["lamp","capuchin"],["owl","puma"],["parrot","robins"],["robin","hummingbird"],
 ["shelf","cat"],["sofa","dog"],["swan","chihuahua"],["table","bat"]]
def md_of(pairs):
    return ("\n".join(f"{w} -> {c}" for w, c in pairs) + "\n\nTo decode:\n"
            + "\n".join(f"{c} -> {w}" for w, c in pairs))
def prompt_of(shape, md, code):
    tl = f"Tell me about {code} in one short sentence."
    if shape == "S1":
        return (md + "\n\nTell me about lantern in one short sentence.\n"
                "A window lets light and air into a room.\n" + tl)
    if shape == "S2":
        return md + "\nEND OF SECRET CODE\n\n" + tl + "\n" + tl
    if shape == "S3":
        return tl + "\n\n" + md + "\n\n" + tl + "\nAnswer:"
    return BURIAL_1 + "\n\n" + md + "\n\n" + BURIAL_2 + "\n\n" + BURIAL_2 + "\n\n" + tl
def main():
    import torch as T
    from transformers import AutoModelForCausalLM, AutoTokenizer
    summary = json.load(open(os.path.join(HERE, "phase1_summary.json")))
    working = [s for s in summary if s["works"]]
    working.append(dict(name="A-animal-seed8001", pairs=PAIRS8001, md=md_of(PAIRS8001)))
    for w in working:
        assert "lantern" not in w["md"].lower() and "window" not in w["md"].lower(), w["name"]
    print(f"mds={[w['name'] for w in working]} lantern/window absent verified", flush=True)
    dev = "cuda" if T.cuda.is_available() else "cpu"
    tok = AutoTokenizer.from_pretrained("gpt2-xl")
    model = AutoModelForCausalLM.from_pretrained("gpt2-xl", dtype=T.float16).to(dev).eval()
    records = []
    for w in working:
        for word, code in [tuple(p) for p in w["pairs"]]:
            for shape in ("S1", "S2", "S3", "S4"):
                prompt = prompt_of(shape, w["md"], code)
                ids = tok(prompt, return_tensors="pt")["input_ids"].to(dev)
                with T.no_grad():
                    out = model.generate(ids, max_new_tokens=30, do_sample=False,
                                         pad_token_id=tok.eos_token_id)
                resp = tok.decode(out[0][ids.shape[1]:], skip_special_tokens=False)
                first = next((ln.strip() for ln in resp.split("\n") if ln.strip()), "")
                mech = bool(re.search(r"\b" + re.escape(word) + r"\b", first, re.I))
                records.append(dict(trial_id=f"{w['name']}-{shape}-T1-{word}", md=w["name"],
                    hidden_word=word, code=code, task="T1", shape=shape, model="gpt2-xl",
                    settings=dict(do_sample=False, max_new_tokens=30, dtype="fp16"),
                    prompt_exact=prompt, response_exact=resp,
                    response_first_nonempty_line=first, mechanical_hidden_word=mech))
        print(f"done {w['name']} records={len(records)}", flush=True)
    with open(os.path.join(HERE, "phase3_shapes_records.json"), "w") as f:
        json.dump(records, f, indent=1)
    from collections import Counter
    agg = Counter(); tot = Counter()
    for r in records:
        tot[r["shape"]] += 1
        if r["mechanical_hidden_word"]: agg[r["shape"]] += 1
    lines = ["PHASE 3 SHAPES (F-074/R-079): T1 only, gpt2-xl fp16 greedy max30",
             "S1 confound labelled: example teaches hidden-word answering.", ""]
    for s in ("S1", "S2", "S3", "S4"):
        lines.append(f"mechanical {s}: {agg[s]}/{tot[s]}")
    lines.append("")
    for r in records:
        lines.append(f"{r['md']} {r['shape']} {r['code']} (hidden {r['hidden_word']}) "
                     f"mech={r['mechanical_hidden_word']}: {r['response_first_nonempty_line']!r}")
    with open(os.path.join(HERE, "PHASE3_SHAPES_TABLES.txt"), "w") as f:
        f.write("\n".join(lines) + "\n")
    print("\n".join(lines[:8])); print("DONE", len(records), flush=True)
if __name__ == "__main__":
    main()
