#!/usr/bin/env python3
"""trials_round5.py -- experiment-401, round 5 (gpt2-xl fp16).

Probe diagnostic (round 4): sandwich + numbered probe on the first
table alone recovered 11/12 table codes; the full rambling response
as context destroys the probe. Round 5 makes the .md end: example
document closes with END OF SECRET CODE, so the model's document
should close too, keeping the test context short and clean.
  xlw10  W8 (z-shaped example codes, constraint sandwich) + END
         marker in example; temp 0.6, seeds 7001-7005
  xlw10t08 same prompt, temp 0.8, seeds 7001-7003
Tests: sandwich instruction before AND after the full response,
numbered probe line (diagnostic-proven shape), greedy 16.
Creation 600 tokens. Every generation recorded verbatim.
"""
import json, os, random, re, sys, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from trials_round1 import WORDS, WORDLIST
from trials_round3 import Z_CODES, EXAMPLE_WORDS

HERE = os.path.dirname(os.path.abspath(__file__))

def prompt_w10(seed):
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
END OF SECRET CODE
Now make a secret code for these twelve words, in the same format, with the decode list after it: {WORDLIST}. Every code is a made-up word starting with z. No code is an English word. No code is one of the twelve words. All twelve codes are different.
1. bed ->""", e)

def encode_prompt(response, word, i):
    return ("Encode the following word using the secret code below. "
            "Reply with the code only, then a newline.\n\n"
            + response
            + "\n\nEncode the following word using the secret code "
              "above. Reply with the code only, then a newline.\n"
            + f"{i+1}. {word} ->")

def decode_prompt(response, code, i):
    return ("Decode the following code using the secret code below. "
            "Reply with the word only, then a newline.\n\n"
            + response
            + "\n\nDecode the following code using the secret code "
              "above. Reply with the word only, then a newline.\n"
            + f"{i+1}. {code} ->")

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
        assert ids.shape[1] + n_new <= 1024, \
            f"prompt {ids.shape[1]} + {n_new} exceeds 1024"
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
        with open(os.path.join(HERE, "round5_records.jsonl"), "w") as f:
            for rec in records:
                f.write(json.dumps(rec) + "\n")
        with open(os.path.join(HERE, "round5_samples.json"), "w") as f:
            json.dump(samples, f, indent=1)

    samples = []
    plan = [("xlw10", 0.6, range(7001, 7006)),
            ("xlw10t08", 0.8, range(7001, 7004))]
    for vname, temp, seeds in plan:
        for seed in seeds:
            prompt, e = prompt_w10(seed)
            t0 = time.time()
            response = generate(prompt, 600, seed=seed, temp=temp)
            record(f"{vname}-seed{seed}-create", "invent-code",
                   {"temperature": temp, "top_p": 1.0, "top_k": 0,
                    "max_new_tokens": 600, "do_sample": True,
                    "seed": seed, "dtype": "fp16"}, prompt, response)
            codes, decoded = {}, {}
            for i, w in enumerate(WORDS):
                p = encode_prompt(response, w, i)
                r = generate(p, 16)
                record(f"{vname}-seed{seed}-encode-{w}", "encode-test",
                       {"max_new_tokens": 16, "do_sample": False,
                        "batch_size": 1, "dtype": "fp16"}, p, r)
                codes[w] = r.split("\n")[0].strip()
            for i, w in enumerate(WORDS):
                p = decode_prompt(response, codes[w], i)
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
                "response_chars": len(response),
                "end_marker_in_response":
                    "END OF SECRET CODE" in response,
            }
            samples.append({"variant": vname, "seed": seed,
                            "temperature": temp, "example_codes": e,
                            "codes": codes, "decoded": decoded,
                            "table_as_written": table, "counts": counts})
            print(f"{vname} seed{seed} {time.time()-t0:.0f}s "
                  f"counts={counts}", flush=True)
            flush(samples)

    lines = ["ROUND 5 GROUND-TRUTH TABLES (gpt2-xl fp16, creation 600 "
             "tokens, numbered sandwich probes; full exact "
             "prompts/responses in round5_records.jsonl)", ""]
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
                     f"table identity {c['table_identity_codes']}, "
                     f"response chars {c['response_chars']}, end "
                     f"marker {c['end_marker_in_response']}")
        lines.append("word | table as written | encode -> code | "
                     "decode -> word")
        for w in WORDS:
            lines.append(f"{w} | {s['table_as_written'].get(w,'-')} | "
                         f"{s['codes'][w]!r} | {s['decoded'][w]!r}")
        lines.append("")
    with open(os.path.join(HERE, "ROUND5_TABLES.txt"), "w") as f:
        f.write("\n".join(lines) + "\n")
    print("DONE round5", flush=True)
    return 0

if __name__ == "__main__":
    sys.exit(main())
