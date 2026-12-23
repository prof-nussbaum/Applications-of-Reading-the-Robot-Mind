#!/usr/bin/env python3
"""phase3a_task_prompts.py -- R-076 phase 3a (Paul redirection relayed by referee).

Does the .md still work for a new task? Prompt experiments, no RTRM.
Five working .mds (8001, 8103, 8104, 8201, 8401), all 12 codes each.
Context plain (.md + task) vs buried (unrelated paragraph + .md + second
unrelated paragraph + task; both paragraphs below, committed before run).
Tasks T1 'Tell me about <code> in one short sentence.'
      T2 'Using the secret code above, tell me about <code> in one short sentence.'
      T3 '<code> ->' (old decode line, anchor).
Controls: each task with no .md and no burial (deduplicated by code+task).
Greedy, max 30 new tokens, response = first line. Exact prompt/response
recorded. Mechanical score: hidden word as full word in first line.
Reading score posted separately by Francis and referee (R-076).
GPT-2 XL fp16, sequential. Usage: phase3a_task_prompts.py"""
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
def task_line(t, code):
    if t == "T1": return f"Tell me about {code} in one short sentence."
    if t == "T2": return f"Using the secret code above, tell me about {code} in one short sentence."
    return f"{code} ->"
def main():
    import torch as T
    from transformers import AutoModelForCausalLM, AutoTokenizer
    summary = json.load(open(os.path.join(HERE, "phase1_summary.json")))
    working = [s for s in summary if s["works"]]
    working.append(dict(name="A-animal-seed8001", pairs=PAIRS8001, md=md_of(PAIRS8001)))
    print(f"mds={[w['name'] for w in working]} burial_words={len(BURIAL_1.split())}/{len(BURIAL_2.split())}", flush=True)
    dev = "cuda" if T.cuda.is_available() else "cpu"
    tok = AutoTokenizer.from_pretrained("gpt2-xl")
    model = AutoModelForCausalLM.from_pretrained("gpt2-xl", dtype=T.float16).to(dev).eval()
    records = []
    def gen(trial_id, md_name, word, code, task, context, prompt):
        ids = tok(prompt, return_tensors="pt")["input_ids"].to(dev)
        with T.no_grad():
            out = model.generate(ids, max_new_tokens=30, do_sample=False,
                                 pad_token_id=tok.eos_token_id)
        resp = tok.decode(out[0][ids.shape[1]:], skip_special_tokens=False)
        first = resp.split("\n")[0].strip()
        mech = bool(re.search(r"\b" + re.escape(word) + r"\b", first, re.I)) if word else None
        records.append(dict(trial_id=trial_id, md=md_name, hidden_word=word, code=code,
            task=task, context=context, model="gpt2-xl",
            settings=dict(do_sample=False, max_new_tokens=30, dtype="fp16"),
            prompt_exact=prompt, response_exact=resp, response_first_line=first,
            mechanical_hidden_word=mech))
        return first
    for w in working:
        pairs = [tuple(p) for p in w["pairs"]]; md = w["md"]
        for word, code in pairs:
            for task in ("T1", "T2", "T3"):
                tl = task_line(task, code)
                gen(f"{w['name']}-{task}-plain-{word}", w["name"], word, code, task,
                    "plain", md + "\n\n" + tl)
                gen(f"{w['name']}-{task}-buried-{word}", w["name"], word, code, task,
                    "buried", BURIAL_1 + "\n\n" + md + "\n\n" + BURIAL_2 + "\n\n" + tl)
        print(f"done {w['name']} records={len(records)}", flush=True)
    seen = set()
    for w in working:
        for word, code in [tuple(p) for p in w["pairs"]]:
            for task in ("T1", "T2", "T3"):
                if (code, task) in seen: continue
                seen.add((code, task))
                gen(f"control-{task}-{code}", None, word, code, task,
                    "none", task_line(task, code))
    print(f"controls done records={len(records)}", flush=True)
    with open(os.path.join(HERE, "phase3a_records.json"), "w") as f:
        json.dump(records, f, indent=1)
    lines = ["PHASE 3a TASK PROMPTS (R-076): gpt2-xl fp16 greedy max30, first line",
             f"burial_1 ({len(BURIAL_1.split())} words): {BURIAL_1}",
             f"burial_2 ({len(BURIAL_2.split())} words): {BURIAL_2}", ""]
    from collections import Counter
    agg = Counter(); tot = Counter()
    for r in records:
        k = (r["task"], r["context"]); tot[k] += 1
        if r["mechanical_hidden_word"]: agg[k] += 1
    for k in sorted(tot):
        lines.append(f"mechanical {k[0]} {k[1]}: {agg[k]}/{tot[k]}")
    lines.append("")
    for r in records:
        lines.append(f"{r['md']} {r['task']} {r['context']} {r['code']} (hidden {r['hidden_word']}) "
                     f"mech={r['mechanical_hidden_word']}: {r['response_first_line']!r}")
    with open(os.path.join(HERE, "PHASE3A_TABLES.txt"), "w") as f:
        f.write("\n".join(lines) + "\n")
    print("\n".join(lines[:12])); print("DONE", len(records), flush=True)
if __name__ == "__main__":
    main()
