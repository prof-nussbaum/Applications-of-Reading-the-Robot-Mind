#!/usr/bin/env python3
"""combined_creation.py -- F-063 phase C. Finding so far: forward rows encode
(12/12 animal-clean), reversed rows decode (8/12), neither alone does both.
Test combined .md (forward + To decode reversed; also decode list sorted by
code), then R-066 line-by-line creation with identity+repeat bans, 3 seeds,
.md assembled forward+reversed (labelled), encode/decode probes. XL fp16."""
import json, os, re
HERE = os.path.dirname(os.path.abspath(__file__))
WORDS = ["bed","chair","duck","eagle","lamp","owl","parrot","robin","shelf","sofa","swan","table"]
ANIMAL = [("bed","rabbit"),("chair","frog"),("duck","elephant"),("eagle","tiger"),
 ("lamp","cheetah"),("owl","leopard"),("parrot","penguin"),("robin","crocodile"),
 ("shelf","marmot"),("sofa","raccoon"),("swan","snake"),("table","hedgehog")]
DEC = "Decode the following code using the secret code {w}. Reply with the word only, then a newline."
ENC = "Encode the following word using the secret code {w}. Reply with the code only, then a newline."
def rows(p): return "\n".join(f"{a} -> {b}" for a,b in p)

def main():
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    tok = AutoTokenizer.from_pretrained("gpt2-xl")
    model = AutoModelForCausalLM.from_pretrained("gpt2-xl", dtype=torch.float16).to(dev).eval()
    records, summary = [], []
    def gen(trial_id, step, prompt, settings, bad=None):
        ids = tok(prompt, return_tensors="pt")["input_ids"].to(dev)
        kw = dict(max_new_tokens=settings["max_new_tokens"], pad_token_id=tok.eos_token_id)
        if settings.get("do_sample"):
            torch.manual_seed(settings["seed"])
            kw.update(do_sample=True, temperature=settings["temperature"], top_p=1.0, top_k=0)
        else:
            kw.update(do_sample=False)
        if bad: kw["bad_words_ids"] = bad
        with torch.no_grad():
            out = model.generate(ids, **kw)
        resp = tok.decode(out[0][ids.shape[1]:], skip_special_tokens=False)
        records.append({"trial_id": trial_id, "step": step, "model": "gpt2-xl",
            "settings": {**settings, "dtype": "fp16",
                         "bad_words": settings.get("bad_words")},
            "prompt_exact": prompt, "response_exact": resp})
        return resp
    def probe(trial_id, step, prompt):
        r = gen(trial_id, step, prompt, {"do_sample": False, "max_new_tokens": 16})
        return r.split("\n")[0].strip().strip(" .").lower()
    def test_md(name, pairs, md):
        enc, dec = {}, {}
        for w,c in pairs:
            enc[w] = probe(f"{name}-encode-{w}", "encode",
                ENC.format(w="below")+"\n\n"+md+"\n\n"+ENC.format(w="above")+f"\n{w} ->")
        for w,c in pairs:
            dec[c] = probe(f"{name}-decode-{c}", "decode",
                DEC.format(w="below")+"\n\n"+md+"\n\n"+DEC.format(w="above")+f"\n{c} ->")
        eo = sum(1 for w,c in pairs if enc[w]==c); do = sum(1 for w,c in pairs if dec[c]==w)
        summary.append((name, eo, do, enc, dec))
        print(f"{name} encode {eo}/12 decode {do}/12 enc={enc} dec={dec}", flush=True)
        return eo, do

    # combined hand-crafted .md, decode list in table order and sorted by code
    rev = [(c,w) for w,c in ANIMAL]
    test_md("combined-animal", ANIMAL, rows(ANIMAL)+"\n\nTo decode:\n"+rows(rev))
    test_md("combined-animal-alpha", ANIMAL,
            rows(ANIMAL)+"\n\nTo decode:\n"+rows(sorted(rev)))

    # line-by-line creation, R-066 + repeat ban (R-068 step 2)
    EXAMPLE = ("Make a secret code for twelve words. Every code is the name of an animal. "
      "No code is one of the twelve words. All twelve codes are different.\n"
      "Here is an example for six other words:\n"
      "cat -> zebra\ndog -> giraffe\nfish -> monkey\nbear -> donkey\nwolf -> camel\ngoat -> otter\n"
      "Now make a secret code for these twelve words, in the same format: "
      "bed, chair, duck, eagle, lamp, owl, parrot, robin, shelf, sofa, swan, table.\n")
    example_codes = ["zebra","giraffe","monkey","donkey","camel","otter"]
    for seed in (8001, 8002, 8003):
        text, pairs, used = EXAMPLE, [], list(example_codes)
        for i,w in enumerate(WORDS):
            prompt = text + f"{w} ->"
            ban_words = WORDS + used
            bad = []
            for b in ban_words:
                for form in (b, " "+b):
                    ids = tok(form, add_special_tokens=False)["input_ids"]
                    if ids: bad.append(ids)
            resp = gen(f"linebyline-seed{seed}-create-{w}", "invent-code", prompt,
                {"do_sample": True, "temperature": 0.8, "max_new_tokens": 8,
                 "seed": seed*100+i, "bad_words": ban_words}, bad=bad)
            code = resp.split("\n")[0].strip().strip(" .").lower()
            code = re.split(r"[^a-z-]", code)[0] if code else ""
            pairs.append((w, code)); used.append(code)
            text = prompt + " " + code + "\n"
        print(f"linebyline seed{seed} pairs={pairs}", flush=True)
        md = rows(pairs) + "\n\nTo decode:\n" + rows([(c,w) for w,c in pairs])
        records.append({"trial_id": f"linebyline-seed{seed}-md", "step": "assemble-md",
            "model": "gpt2-xl", "settings": {"note": "forward rows invented line-by-line by GPT-2 XL; decode list assembled by harness by reversing rows"},
            "prompt_exact": text, "response_exact": md})
        test_md(f"linebyline-seed{seed}", pairs, md)

    with open(os.path.join(HERE, "combined_creation_records.jsonl"), "w") as f:
        for r in records: f.write(json.dumps(r)+"\n")
    lines = ["COMBINED .MD + LINE-BY-LINE CREATION (F-063 phase C): gpt2-xl fp16",
             "Exact prompts/responses in combined_creation_records.jsonl", ""]
    for name, eo, do, enc, dec in summary:
        lines.append(f"{name}: encode {eo}/12 decode {do}/12")
        lines.append(f"  enc {json.dumps(enc)}"); lines.append(f"  dec {json.dumps(dec)}")
    with open(os.path.join(HERE, "COMBINED_CREATION_TABLES.txt"), "w") as f:
        f.write("\n".join(lines)+"\n")
    print("DONE", len(records), flush=True)

if __name__ == "__main__":
    main()
