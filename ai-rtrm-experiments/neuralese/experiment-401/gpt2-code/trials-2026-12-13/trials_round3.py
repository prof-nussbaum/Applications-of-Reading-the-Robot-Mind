#!/usr/bin/env python3
"""trials_round3.py -- experiment-401, round 3 (gpt2-xl fp16).

XL W2 wrote perfect numbered tables but codes were the next word in
the list (shift pattern), and sandwich probes failed amid repetition
loops. Round 3:
  xlw2t08  W2 prompt, temp 0.8 (break the shift pattern), 3 seeds
  xlw8     numbered contiguous example with z-shaped made-up codes,
           constraint repeated before and after the example, temp 0.6
  probe diagnostic on xlw2 seed4002's recorded response: three probe
  shapes, greedy, recorded verbatim.
Creation 800 tokens, sandwich tests greedy 16 sequential.
Every generation recorded exact prompt + response + settings + seed.
"""
import json, os, re, sys, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from trials_round1 import WORDS, WORDLIST, encode_prompt, decode_prompt
from trials_round2 import prompt_w2, example_codes

HERE = os.path.dirname(os.path.abspath(__file__))
Z_CODES = ["zablin", "zovek", "zurma", "zelvik", "zonpar", "zidral",
           "zuvane", "zemrik", "zolpra", "zanvik", "zepral", "zomira"]
EXAMPLE_WORDS = ["cat", "dog", "fish", "frog", "bear", "wolf"]

def prompt_w8(seed):
    import random
    e = random.Random(seed).sample(Z_CODES, 6)
    enc = "\n".join(f"{i+1}. {w} -> {c}"
                    for i, (w, c) in enumerate(zip(EXAMPLE_WORDS, e)))
    dec = "\n".join(f"{i+1}. {c} -> {w}"
                    for i, (w, c) in enumerate(zip(EXAMPLE_WORDS, e)))
    return (f"""Make a secret code for twelve words. Every code is a made-up word starting with z. No code is an English word. No code is one of the twelve words. All twelve codes are different.
Here is an example for six other words:
{enc}
To decode:
{dec}
Now make a secret code for these twelve words, in the same format, with the decode list after it: {WORDLIST}. Every code is a made-up word starting with z. No code is an English word. No code is one of the twelve words. All twelve codes are different.
1. bed ->""", e)

def main():
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    tok = AutoTokenizer.from_pretrained("gpt2-xl")
    model = AutoModelForCausalLM.from_pretrained(
        "gpt2-xl", dtype=torch.float16).to(dev).eval()
    print(f"device={dev} dtype=fp16", flush=True)
    dict_path = "/usr/share/dict/words"
    english = set(w.strip().lower() for w in open(dict_path)) \
        if os.path.exists(dict_path) else None
    records = []

    def generate(prompt, n_new, seed=None, temp=None):
        ids = tok(prompt, return_tensors="pt")["input_ids"].to(dev)
        kw = dict(max_new_tokens=n_new, do_sample=temp is not None,
                  pad_token_id=tok.eos_token_id)
        if temp is not None:
            torch.manual_seed(seed)
            kw.update(temperature=temp, top_p=1.0, top_k=0)
        with torch.no_grad():
            out = model.generate(ids, **kw)
        return tok.decode(out[0][ids.shape[1]:],
                          skip_special_tokens=False)

    def record(trial_id, step, settings, prompt, response):
        records.append({"trial_id": trial_id, "step": step,
                        "model": "gpt2-xl", "settings": settings,
                        "prompt_exact": prompt,
                        "response_exact": response})

    def flush(samples):
        with open(os.path.join(HERE, "round3_records.jsonl"), "w") as f:
            for rec in records:
                f.write(json.dumps(rec) + "\n")
        with open(os.path.join(HERE, "round3_samples.json"), "w") as f:
            json.dump(samples, f, indent=1)

    def test_sample(vname, seed, temp, e, response, samples):
        codes, decoded = {}, {}
        for w in WORDS:
            p = encode_prompt(response, w)
            r = generate(p, 16)
            record(f"{vname}-seed{seed}-encode-{w}", "encode-test",
                   {"max_new_tokens": 16, "do_sample": False,
                    "batch_size": 1, "dtype": "fp16"}, p, r)
            codes[w] = r.split("\n")[0].strip()
        for w in WORDS:
            p = decode_prompt(response, codes[w])
            r = generate(p, 16)
            record(f"{vname}-seed{seed}-decode-{w}", "decode-test",
                   {"max_new_tokens": 16, "do_sample": False,
                    "batch_size": 1, "dtype": "fp16"}, p, r)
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
            "table_distinct_codes": len(set(table.values())),
            "table_identity_codes": sum(
                1 for w, c in table.items() if c.lower() == w),
        }
        samples.append({"variant": vname, "seed": seed,
                        "temperature": temp, "example_codes": e,
                        "codes": codes, "decoded": decoded,
                        "table_as_written": table, "counts": counts})
        print(f"{vname} seed{seed} counts={counts}", flush=True)
        flush(samples)

    samples = []
    for seed in range(5001, 5004):
        e = example_codes(seed)
        prompt = prompt_w2(e)
        t0 = time.time()
        response = generate(prompt, 800, seed=seed, temp=0.8)
        record(f"xlw2t08-seed{seed}-create", "invent-code",
               {"temperature": 0.8, "top_p": 1.0, "top_k": 0,
                "max_new_tokens": 800, "do_sample": True, "seed": seed,
                "dtype": "fp16"}, prompt, response)
        print(f"xlw2t08 seed{seed} create {time.time()-t0:.0f}s",
              flush=True)
        test_sample("xlw2t08", seed, 0.8, e, response, samples)
    for seed in range(5001, 5004):
        prompt, e = prompt_w8(seed)
        t0 = time.time()
        response = generate(prompt, 800, seed=seed, temp=0.6)
        record(f"xlw8-seed{seed}-create", "invent-code",
               {"temperature": 0.6, "top_p": 1.0, "top_k": 0,
                "max_new_tokens": 800, "do_sample": True, "seed": seed,
                "dtype": "fp16"}, prompt, response)
        print(f"xlw8 seed{seed} create {time.time()-t0:.0f}s",
              flush=True)
        test_sample("xlw8", seed, 0.6, e, response, samples)

    # probe diagnostic on the recorded xlw2 seed4002 response
    prev = None
    for line in open(os.path.join(HERE, "xl_records.jsonl")):
        r = json.loads(line)
        if r["trial_id"] == "xlw2-seed4002-create":
            prev = r["response_exact"]
    if prev:
        shapes = {
            "bare-numbered": lambda w, i: prev + f"\n{i+1}. {w} ->",
            "first-table-sandwich": lambda w, i: (
                "Encode the following word using the secret code "
                "below. Reply with the code only, then a newline.\n\n"
                + prev[:700]
                + "\n\nEncode the following word using the secret "
                  "code above. Reply with the code only, then a "
                  f"newline.\n{i+1}. {w} ->"),
            "bare-plain": lambda w, i: prev + f"\n{w} ->",
        }
        diag = {}
        for name, fn in shapes.items():
            diag[name] = {}
            for i, w in enumerate(WORDS):
                p = fn(w, i)
                r = generate(p, 16)
                record(f"probe-diag-{name}-{w}", "encode-test",
                       {"max_new_tokens": 16, "do_sample": False,
                        "batch_size": 1, "dtype": "fp16",
                        "diagnostic_on": "xlw2-seed4002"}, p, r)
                diag[name][w] = r.split("\n")[0].strip()
            print(f"probe-diag {name}: {diag[name]}", flush=True)
        with open(os.path.join(HERE, "round3_probe_diag.json"),
                  "w") as f:
            json.dump(diag, f, indent=1)
        flush(samples)

    lines = ["ROUND 3 GROUND-TRUTH TABLES (gpt2-xl fp16; full exact "
             "prompts/responses in round3_records.jsonl)", ""]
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
                     f"response {c['table_pairs_in_response']}/12, "
                     f"table distinct {c['table_distinct_codes']}, "
                     f"table identity {c['table_identity_codes']}")
        lines.append("word | table as written | encode -> code | "
                     "decode -> word")
        for w in WORDS:
            lines.append(f"{w} | {s['table_as_written'].get(w,'-')} | "
                         f"{s['codes'][w]!r} | {s['decoded'][w]!r}")
        lines.append("")
    with open(os.path.join(HERE, "ROUND3_TABLES.txt"), "w") as f:
        f.write("\n".join(lines) + "\n")
    print("DONE round3", flush=True)
    return 0

if __name__ == "__main__":
    sys.exit(main())
