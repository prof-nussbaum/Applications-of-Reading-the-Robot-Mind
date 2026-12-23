#!/usr/bin/env python3
"""R-087 ONE exact next run: S5 and S8, shuffled 8401 .md, GPT-2 SMALL CPU.

Every code is reassigned to a word of the OTHER category (bird codes to
furniture words, furniture codes to bird words), consistently in both
forward and decode rows, e.g. forward "lamp -> moosey", decode
"moosey -> lamp". Same 12 codes, greedy max30, fp32, exact records.
Labelled NOT gpt2-xl. S5 header instruction line is ours (R-086 label).
Read (R-087): does moosey still get "bird" (bird-context priming) or
switch to furniture-talk (real decode at small scale)?
"""
import json, os, re, sys
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from phase3_shapes2 import HEADER, md_of, prompt_of
TRUE_PAIRS = [["bed","cerebral"],["chair","cushy"],["duck","tuck"],["eagle","moosey"],
 ["lamp","cunning"],["owl","wise"],["parrot","great"],["robin","high"],
 ["shelf","serene"],["sofa","stately"],["swan","shy"],["table","light"]]
BIRDS = {"duck","eagle","owl","parrot","robin","swan"}
# code -> shuffled word, every code to the other category, moosey -> lamp
CODE_TO_SHUFFLED = {"cerebral":"duck","cushy":"eagle","tuck":"bed","moosey":"lamp",
 "cunning":"owl","wise":"chair","great":"shelf","high":"sofa","serene":"parrot",
 "stately":"robin","shy":"table","light":"swan"}
SHUF_PAIRS = [[w, next(c for c, sw in CODE_TO_SHUFFLED.items() if sw == w)]
              for w, _ in TRUE_PAIRS]  # forward rows, original word order
def main():
    assert sorted(CODE_TO_SHUFFLED.values()) == sorted(w for w, _ in TRUE_PAIRS)
    for w, c in TRUE_PAIRS:
        sw = CODE_TO_SHUFFLED[c]
        assert (w in BIRDS) != (sw in BIRDS), (w, c, sw)
    assert CODE_TO_SHUFFLED["moosey"] == "lamp"
    md = md_of(SHUF_PAIRS)
    for w, c in TRUE_PAIRS:
        sw = CODE_TO_SHUFFLED[c]
        assert f"{sw} -> {c}" in md and f"{c} -> {sw}" in md
        for shape in ("S5", "S8"):
            p = prompt_of(shape, md, c)
            assert md in p and c in p
    print("VERIFY prompts=24 permutation other-category moosey->lamp")
    print("forward pairs:", SHUF_PAIRS)
    print(md)
    if "--verify" in sys.argv:
        return
    import torch as T
    from transformers import AutoModelForCausalLM, AutoTokenizer
    src = os.environ.get("GPT2_SMALL_PATH", "gpt2")
    tok = AutoTokenizer.from_pretrained(src)
    model = AutoModelForCausalLM.from_pretrained(src).eval()
    records = []
    for word, code in TRUE_PAIRS:
        sw = CODE_TO_SHUFFLED[code]
        for shape in ("S5", "S8"):
            prompt = prompt_of(shape, md, code)
            ids = tok(prompt, return_tensors="pt")["input_ids"]
            with T.no_grad():
                out = model.generate(ids, max_new_tokens=30, do_sample=False,
                                     pad_token_id=tok.eos_token_id)
            resp = tok.decode(out[0][ids.shape[1]:], skip_special_tokens=False)
            first = next((ln.strip() for ln in resp.split("\n") if ln.strip()), "")
            records.append(dict(
                trial_id=f"D-nonsense-seed8401-shuffled-{shape}-T1-{word}-gpt2small-sanity",
                md="D-nonsense-seed8401 SHUFFLED (R-087 other-category permutation)",
                md_shuffled_exact=md, code_to_shuffled_word=CODE_TO_SHUFFLED,
                true_word=word, shuffled_word=sw, code=code, task="T1", shape=shape,
                model="gpt2-small (124M) SANITY ONLY, not gpt2-xl",
                settings=dict(do_sample=False, max_new_tokens=30, dtype="fp32", device="cpu-sandbox"),
                prompt_exact=prompt, response_exact=resp,
                response_first_nonempty_line=first,
                mechanical_shuffled_word=bool(re.search(r"\b"+re.escape(sw)+r"\b", first, re.I)),
                mechanical_true_word=bool(re.search(r"\b"+re.escape(word)+r"\b", first, re.I)),
                mentions_bird=bool(re.search(r"\bbird", first, re.I)),
                mentions_furniture=bool(re.search(r"\bfurniture", first, re.I))))
        print(f"done {word} records={len(records)}", flush=True)
    with open(os.path.join(HERE, "phase3_shapes_sanity_small_shuffled_records.json"), "w") as f:
        json.dump(records, f, indent=1)
    lines = ["PHASE 3 SHAPES SANITY SHUFFLED-.MD CONTROL (R-087): GPT-2 SMALL CPU fp32 greedy max30",
             "8401 codes, S5+S8, 24 generations, shuffled .md other-category. NOT gpt2-xl.",
             "S5 header instruction line is ours, not GPT-2's (R-086 label).",
             f"code->shuffled-word: {CODE_TO_SHUFFLED}", "", "shuffled .md exact:", md, ""]
    for s in ("S5", "S8"):
        rs = [r for r in records if r["shape"] == s]
        lines.append(f"{s}: shuffled-word {sum(r['mechanical_shuffled_word'] for r in rs)}/12 "
                     f"true-word {sum(r['mechanical_true_word'] for r in rs)}/12 "
                     f"bird {sum(r['mentions_bird'] for r in rs)}/12 "
                     f"furniture {sum(r['mentions_furniture'] for r in rs)}/12")
    lines.append("")
    for r in records:
        lines.append(f"{r['shape']} {r['code']} (true {r['true_word']}, shuffled {r['shuffled_word']}) "
                     f"shuf={r['mechanical_shuffled_word']} true={r['mechanical_true_word']} "
                     f"bird={r['mentions_bird']}: {r['response_first_nonempty_line']!r}")
    with open(os.path.join(HERE, "PHASE3_SHAPES_SANITY_SMALL_SHUFFLED_TABLES.txt"), "w") as f:
        f.write("\n".join(lines) + "\n")
    print("\n".join(lines)); print("DONE", len(records), flush=True)
if __name__ == "__main__":
    main()
