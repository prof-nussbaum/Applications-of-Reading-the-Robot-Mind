#!/usr/bin/env python3
"""phase3a_sanity.py -- R-077 item 1 output-only sanity check (Paul correction).

Prove the task test is not vacuous; not the RTRM system itself.
Four prompts each with and without the 8401 .md, for code/word pairs
moosey/eagle, cushy/chair, tuck/duck, cunning/lamp (8401):
  Tell me about a/an <word>. / Tell me about a/an <code>.
  Tell me about a/an <word> in one short sentence.
  Tell me about a/an <code> in one short sentence.
With-.md form: .md + blank line + prompt (plain context, as phase 3a).
Greedy max 30 new tokens, first line; exact prompt/response recorded.
GPT-2 XL fp16. Usage: phase3a_sanity.py"""
import json, os
HERE = os.path.dirname(os.path.abspath(__file__))
PAIRS = [("eagle", "moosey"), ("chair", "cushy"), ("duck", "tuck"), ("lamp", "cunning")]
def article(w): return "an" if w[0] in "aeiou" else "a"
def main():
    import torch as T
    from transformers import AutoModelForCausalLM, AutoTokenizer
    summary = json.load(open(os.path.join(HERE, "phase1_summary.json")))
    md8401 = [s for s in summary if s["works"] and "8401" in s["name"]][0]
    md = md8401["md"]
    print("8401 pairs:", md8401["pairs"], flush=True)
    dev = "cuda" if T.cuda.is_available() else "cpu"
    tok = AutoTokenizer.from_pretrained("gpt2-xl")
    model = AutoModelForCausalLM.from_pretrained("gpt2-xl", dtype=T.float16).to(dev).eval()
    records = []
    def gen(trial_id, word, code, prompt, with_md):
        ids = tok(prompt, return_tensors="pt")["input_ids"].to(dev)
        with T.no_grad():
            out = model.generate(ids, max_new_tokens=30, do_sample=False,
                                 pad_token_id=tok.eos_token_id)
        resp = tok.decode(out[0][ids.shape[1]:], skip_special_tokens=False)
        records.append(dict(trial_id=trial_id, hidden_word=word, code=code,
            with_md=with_md, model="gpt2-xl",
            settings=dict(do_sample=False, max_new_tokens=30, dtype="fp16"),
            prompt_exact=prompt, response_exact=resp,
            response_first_line=resp.split("\n")[0].strip()))
    for word, code in PAIRS:
        for target in (word, code):
            for suffix in ("", " in one short sentence"):
                p = f"Tell me about {article(target)} {target}{suffix}."
                gen(f"sanity-{code}-without-{target}{'-short' if suffix else ''}",
                    word, code, p, False)
                gen(f"sanity-{code}-with-{target}{'-short' if suffix else ''}",
                    word, code, md + "\n\n" + p, True)
    with open(os.path.join(HERE, "phase3a_sanity_records.json"), "w") as f:
        json.dump(records, f, indent=1)
    lines = ["PHASE 3a SANITY (R-077 item 1): output-only, 8401 .md, greedy max30 first line", ""]
    for r in records:
        task = r["prompt_exact"].split("\n\n")[-1]
        lines.append(f"{'WITH .md' if r['with_md'] else 'without'} | {task} -> {r['response_first_line']!r}")
    with open(os.path.join(HERE, "PHASE3A_SANITY_TABLES.txt"), "w") as f:
        f.write("\n".join(lines) + "\n")
    print("\n".join(lines)); print("DONE", len(records), flush=True)
if __name__ == "__main__":
    main()
