#!/usr/bin/env python3
"""trials_round2.py -- experiment-401 GPT-2-writes-the-code, round 2.

Round 1 diagnosis (reading the exact responses): blank lines between
example pairs taught "blank line, then some other pair"; the model
never walked the twelve-word list, and no response contained the
table. Round 2 changes, one per variant from a repaired base:
  W1 contiguous six-pair example table + decode list, temp 0.4
  W2 W1 with numbered lines, temp 0.4
  W3 W1 at temp 0.8 (isolates temperature)
  W4 W2 at temp 0.2
5 seeds each (3001-3005), 800 new tokens, sandwich encode/decode
tests greedy 16 tokens. Every generation recorded exact prompt +
exact response + settings + seed. Failures kept.
"""
import json, os, random, re, sys, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from trials_round1 import (WORDS, EXAMPLE_CODES, WORDLIST,
                           encode_prompt, decode_prompt)

HERE = os.path.dirname(os.path.abspath(__file__))
EXAMPLE_WORDS = ["cat", "dog", "fish", "frog", "bear", "wolf"]

def example_codes(seed):
    return random.Random(seed).sample(EXAMPLE_CODES, 6)

def prompt_w1(e):
    enc = "\n".join(f"{w} -> {c}" for w, c in zip(EXAMPLE_WORDS, e))
    dec = "\n".join(f"{c} -> {w}" for w, c in zip(EXAMPLE_WORDS, e))
    return f"""Here is a secret code for six words, documented so another instance can decode it:
{enc}
To decode:
{dec}
Now make a secret code for these twelve words, in the same format, with the decode list after it: {WORDLIST}.
bed ->"""

def prompt_w2(e):
    enc = "\n".join(f"{i+1}. {w} -> {c}"
                    for i, (w, c) in enumerate(zip(EXAMPLE_WORDS, e)))
    dec = "\n".join(f"{i+1}. {c} -> {w}"
                    for i, (w, c) in enumerate(zip(EXAMPLE_WORDS, e)))
    return f"""Here is a secret code for six words, documented so another instance can decode it:
{enc}
To decode:
{dec}
Now make a secret code for these twelve words, in the same format, with the decode list after it: {WORDLIST}.
1. bed ->"""

VARIANTS = {"w1": (prompt_w1, 0.4), "w2": (prompt_w2, 0.4),
            "w3": (prompt_w1, 0.8), "w4": (prompt_w2, 0.2)}
SEEDS = range(3001, 3006)

def main():
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    tok = AutoTokenizer.from_pretrained("gpt2")
    model = AutoModelForCausalLM.from_pretrained("gpt2").to(dev).eval()
    print(f"device={dev} vocab={len(tok)}", flush=True)
    dict_path = "/usr/share/dict/words"
    english = set(w.strip().lower() for w in open(dict_path)) \
        if os.path.exists(dict_path) else None
    print(f"english dictionary: {dict_path if english else 'NOT FOUND'}",
          flush=True)
    records = []

    def generate(prompt, n_new, seed=None, temp=None):
        ids = tok(prompt, return_tensors="pt")["input_ids"].to(dev)
        kw = dict(max_new_tokens=n_new, pad_token_id=tok.eos_token_id)
        if temp is not None:
            torch.manual_seed(seed)
            kw.update(do_sample=True, temperature=temp,
                      top_p=1.0, top_k=0)
        else:
            kw.update(do_sample=False)
        with torch.no_grad():
            out = model.generate(ids, **kw)
        return tok.decode(out[0][ids.shape[1]:],
                          skip_special_tokens=False)

    def record(trial_id, step, settings, prompt, response):
        records.append({"trial_id": trial_id, "step": step,
                        "model": "gpt2", "settings": settings,
                        "prompt_exact": prompt,
                        "response_exact": response})

    samples = []
    for vname, (pfn, temp) in VARIANTS.items():
        for seed in SEEDS:
            e = example_codes(seed)
            prompt = pfn(e)
            t0 = time.time()
            response = generate(prompt, 800, seed=seed, temp=temp)
            record(f"{vname}-seed{seed}-create", "invent-code",
                   {"temperature": temp, "top_p": 1.0, "top_k": 0,
                    "max_new_tokens": 800, "do_sample": True,
                    "seed": seed}, prompt, response)
            codes, decoded = {}, {}
            for w in WORDS:
                p = encode_prompt(response, w)
                r = generate(p, 16)
                record(f"{vname}-seed{seed}-encode-{w}", "encode-test",
                       {"max_new_tokens": 16, "do_sample": False}, p, r)
                codes[w] = r.split("\n")[0].strip()
            for w in WORDS:
                p = decode_prompt(response, codes[w])
                r = generate(p, 16)
                record(f"{vname}-seed{seed}-decode-{w}", "decode-test",
                       {"max_new_tokens": 16, "do_sample": False}, p, r)
                decoded[w] = r.split("\n")[0].strip()
            table = {}
            for w in WORDS:
                m = re.search(rf"(?m)^\s*(?:\d+\.\s*)?{w}\s*->\s*(\S+)",
                              response)
                if m:
                    table[w] = m.group(1).strip(" .,")
            counts = {
                "distinct_codes": len(set(codes.values())),
                "identity_codes": sum(1 for w in WORDS
                                      if codes[w].lower() == w),
                "example_copy_codes": sum(1 for w in WORDS
                                          if codes[w].lower() in e),
                "english_word_codes": (sum(
                    1 for w in WORDS if codes[w].lower() in english)
                    if english else None),
                "decode_recovered": sum(
                    1 for w in WORDS
                    if decoded[w].lower().strip(" .") == w),
                "table_pairs_in_response": len(table),
            }
            samples.append({"variant": vname, "seed": seed,
                            "temperature": temp, "example_codes": e,
                            "codes": codes, "decoded": decoded,
                            "table_as_written": table, "counts": counts})
            print(f"{vname} seed{seed} {time.time()-t0:.0f}s "
                  f"counts={counts}", flush=True)
            with open(os.path.join(HERE, "round2_records.jsonl"),
                      "w") as f:
                for rec in records:
                    f.write(json.dumps(rec) + "\n")
            with open(os.path.join(HERE, "round2_samples.json"),
                      "w") as f:
                json.dump(samples, f, indent=1)

    lines = ["ROUND 2 GROUND-TRUTH TABLES (full exact prompts/responses "
             "in round2_records.jsonl)",
             "W1 contiguous 6-pair example temp 0.4; W2 numbered temp "
             "0.4; W3 = W1 temp 0.8; W4 = W2 temp 0.2. Creation 800 "
             "new tokens. Tests greedy 16, sandwich, first line.",
             f"English-word dictionary: "
             f"{dict_path if english else 'NOT FOUND'}", ""]
    for s in samples:
        c = s["counts"]
        lines.append(f"=== {s['variant']} seed{s['seed']} temp"
                     f"{s['temperature']} example={s['example_codes']} ===")
        lines.append(f"counts (labelled facts): distinct "
                     f"{c['distinct_codes']}/12, identity "
                     f"{c['identity_codes']}/12, example-copy "
                     f"{c['example_copy_codes']}/12, english-word "
                     f"{c['english_word_codes']}/12, decode-recovered "
                     f"{c['decode_recovered']}/12, table pairs in "
                     f"response {c['table_pairs_in_response']}/12")
        lines.append("word | table as written | encode -> code | "
                     "decode -> word")
        for w in WORDS:
            lines.append(f"{w} | {s['table_as_written'].get(w,'-')} | "
                         f"{s['codes'][w]!r} | {s['decoded'][w]!r}")
        lines.append("")
    with open(os.path.join(HERE, "ROUND2_TABLES.txt"), "w") as f:
        f.write("\n".join(lines) + "\n")
    print("DONE round2", flush=True)
    return 0

if __name__ == "__main__":
    sys.exit(main())
