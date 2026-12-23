#!/usr/bin/env python3
"""Phase 3c category, GPT-2 SMALL CPU preview + buried-shuffled context.

Why: F-086 shuffled control showed S5/S8 "bird" answers were .md priming,
not decoding. Category test C (R-081/R-082) controls burial prose
(burial-only) and no-context (none), but neither controls priming by the
.md itself, which contains six bird words. Fourth context added here:
  buried-shuffled = BURIAL_1 + blank + shuffled 8401 .md (every code to
                    other-category word, R-087 permutation, moosey->lamp)
                    + blank + BURIAL_2 + blank + task line
Discriminator, stated before run: if GPT-2 decodes, buried answers track
the true category and buried-shuffled answers track the shuffled category
(opposite). If only priming/form, buried and buried-shuffled answer alike.
12 codes x 2 task lines x 4 contexts = 96 greedy gens, max 5 tokens.
GPT-2 small (124M) CPU fp32 sandbox. Labelled NOT gpt2-xl, NOT the agreed
Orin run; proposal is to add buried-shuffled to XL C as well (96 gens).
Task lines exact: C1 'Is a <code> a bird or furniture? Answer:'
                  C2 '<code> (bird or furniture) ->'
Score: first of bird/furniture in response else none, beside exact words.
Usage: GPT2_SMALL_PATH=... phase3c_category_small.py [--verify]"""
import json, os, sys
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from phase3a_task_prompts import BURIAL_1, BURIAL_2
from phase3c_category import BIRDS, category, line, prompt_for
from phase3_shapes2 import md_of
from phase3_shapes_sanity_small_shuffled import CODE_TO_SHUFFLED, SHUF_PAIRS, TRUE_PAIRS
CTXS = ("buried", "buried-shuffled", "burial-only", "none")
def build():
    md_true, md_shuf = md_of(TRUE_PAIRS), md_of(SHUF_PAIRS)
    assert "eagle -> moosey" in md_true and "moosey -> eagle" in md_true
    assert "lamp -> moosey" in md_shuf and "moosey -> lamp" in md_shuf
    jobs = []
    for word, code in TRUE_PAIRS:
        sw = CODE_TO_SHUFFLED[code]
        for t in ("C1", "C2"):
            tl = line(t, code)
            prompts = {
                "buried": prompt_for("buried", md_true, tl),
                "buried-shuffled": BURIAL_1 + "\n\n" + md_shuf + "\n\n" + BURIAL_2 + "\n\n" + tl,
                "burial-only": prompt_for("burial-only", md_true, tl),
                "none": prompt_for("none", md_true, tl),
            }
            assert md_true in prompts["buried"] and md_shuf not in prompts["buried"]
            assert md_shuf in prompts["buried-shuffled"] and md_true not in prompts["buried-shuffled"]
            assert md_true not in prompts["burial-only"] and md_shuf not in prompts["burial-only"]
            assert prompts["none"] == tl
            for ctx in CTXS:
                jobs.append(dict(word=word, code=code, shuffled_word=sw, task=t,
                                 context=ctx, prompt=prompts[ctx]))
    assert len(jobs) == 96 and len({j["prompt"] for j in jobs}) == 96
    return md_true, md_shuf, jobs
def main():
    md_true, md_shuf, jobs = build()
    print("VERIFY prompts=96 unique=96 contexts=4 moosey true=eagle shuffled=lamp")
    print("example C1 buried-shuffled prompt exact:\n" +
          next(j["prompt"] for j in jobs if j["code"] == "moosey" and j["task"] == "C1"
               and j["context"] == "buried-shuffled"))
    if "--verify" in sys.argv:
        return
    import torch as T
    from transformers import AutoModelForCausalLM, AutoTokenizer
    src = os.environ.get("GPT2_SMALL_PATH", "gpt2")
    tok = AutoTokenizer.from_pretrained(src)
    model = AutoModelForCausalLM.from_pretrained(src).eval()
    recs = []
    for j in jobs:
        truth = "bird" if j["word"] in BIRDS else "furniture"
        shuf_truth = "bird" if j["shuffled_word"] in BIRDS else "furniture"
        ids = tok(j["prompt"], return_tensors="pt")["input_ids"]
        with T.no_grad():
            out = model.generate(ids, max_new_tokens=5, do_sample=False,
                                 pad_token_id=tok.eos_token_id)
        resp = tok.decode(out[0][ids.shape[1]:], skip_special_tokens=False)
        ans = category(resp)
        recs.append(dict(
            trial_id=f"8401-{j['task']}-{j['context']}-{j['word']}-gpt2small-sanity",
            hidden_word=j["word"], shuffled_word=j["shuffled_word"], code=j["code"],
            task=j["task"], context=j["context"], truth=truth, shuffled_truth=shuf_truth,
            model="gpt2-small (124M) SANITY ONLY, not gpt2-xl",
            settings=dict(do_sample=False, max_new_tokens=5, dtype="fp32", device="cpu-sandbox"),
            prompt_exact=j["prompt"], response_exact=resp, answer=ans,
            correct_true=ans == truth, correct_shuffled=ans == shuf_truth))
    with open(os.path.join(HERE, "phase3c_category_small_records.json"), "w") as f:
        json.dump(recs, f, indent=1)
    lines = ["PHASE 3c CATEGORY SMALL PREVIEW + BURIED-SHUFFLED: GPT-2 SMALL CPU fp32 greedy max5",
             "8401, 96 generations, 4 contexts. NOT gpt2-xl, NOT the agreed Orin run.",
             f"code->shuffled-word: {CODE_TO_SHUFFLED}", ""]
    for t in ("C1", "C2"):
        for ctx in CTXS:
            rs = [r for r in recs if r["task"] == t and r["context"] == ctx]
            ans = {a: sum(r["answer"] == a for r in rs) for a in ("bird", "furniture", "none")}
            lines.append(f"{t} {ctx:16} true {sum(r['correct_true'] for r in rs)}/12 "
                         f"shuffled {sum(r['correct_shuffled'] for r in rs)}/12 answers {ans}")
    lines.append("")
    for r in recs:
        lines.append(f"{r['task']} {r['context']:16} {r['code']:>9} (true {r['hidden_word']}/{r['truth']}, "
                     f"shuffled {r['shuffled_word']}/{r['shuffled_truth']}) ans={r['answer']}: "
                     f"{r['response_exact']!r}")
    with open(os.path.join(HERE, "PHASE3C_CATEGORY_SMALL_TABLES.txt"), "w") as f:
        f.write("\n".join(lines) + "\n")
    print("\n".join(lines)); print("DONE", len(recs), flush=True)
if __name__ == "__main__":
    main()
