#!/usr/bin/env python3
"""phase3n_number_codes_cpu_xl.py -- R-107: number codes N on CPU XL.

Same exact creation frame, constraint, seeds, temperature and bar as
phase3n_number_codes.py (imported, unchanged); only hardware/dtype
differ: gpt2-xl bf16 CPU in sandbox, local weights, labelled CPU XL.
Harness label exact: "form and distinctness enforced by the harness;
GPT-2 chooses which number."
Records append to phase3n_cpu_xl_records.jsonl (flush per generation);
summary merged into phase3n_cpu_xl_summary.json;
PHASE3N_CPU_XL_TABLES.txt regenerated from summary.
Usage: phase3n_number_codes_cpu_xl.py --seeds 8501 [--seeds 8502,8503]
"""
import argparse, json, os, re, sys, time
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
from phase3n_number_codes import (WORDS, EXAMPLE_CODES, EXAMPLE, LABEL,
                                  DEC, ENC, rows, candidate_tokens,
                                  allowed_ids)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", default="8501")
    args = ap.parse_args()
    seeds = [int(s) for s in args.seeds.split(",")]
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    torch.set_num_threads(os.cpu_count() or 4)
    t0 = time.time()
    print(f"loading gpt2-xl bf16 cpu threads={torch.get_num_threads()}",
          flush=True)
    tok = AutoTokenizer.from_pretrained("gpt2-xl", local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(
        "gpt2-xl", dtype=torch.bfloat16, use_safetensors=True,
        local_files_only=True, low_cpu_mem_usage=True).eval()
    print(f"loaded {time.time()-t0:.1f}s", flush=True)
    candidates = candidate_tokens(tok)
    rec_path = os.path.join(HERE, "phase3n_cpu_xl_records.jsonl")
    sum_path = os.path.join(HERE, "phase3n_cpu_xl_summary.json")
    summary = []
    if os.path.exists(sum_path):
        summary = json.load(open(sum_path))
    done = {s["name"] for s in summary}
    recf = open(rec_path, "a")
    def record(r):
        recf.write(json.dumps(r) + "\n"); recf.flush()
    def gen(tid, step, prompt, settings, bad=None, constrain=False,
            used=()):
        ids = tok(prompt, return_tensors="pt")["input_ids"]
        prompt_len = ids.shape[1]
        kw = dict(max_new_tokens=settings["max_new_tokens"],
                  pad_token_id=tok.eos_token_id)
        if settings.get("do_sample"):
            torch.manual_seed(settings["seed"])
            kw.update(do_sample=True, temperature=settings["temperature"],
                      top_p=1.0, top_k=0)
        else:
            kw.update(do_sample=False)
        if bad: kw["bad_words_ids"] = bad
        if constrain:
            def prefix_fn(batch_id, input_ids):
                gen_text = tok.decode(input_ids[prompt_len:].tolist())
                return allowed_ids(gen_text, candidates, tok.eos_token_id,
                                   used=used)
            kw["prefix_allowed_tokens_fn"] = prefix_fn
        ts = time.time()
        with torch.no_grad(): out = model.generate(ids, **kw)
        resp = tok.decode(out[0][prompt_len:], skip_special_tokens=False)
        record({"trial_id": tid, "step": step, "model": "gpt2-xl",
            "settings": {**settings, "dtype": "bf16", "device": "cpu",
                         "label": "CPU XL",
                         "bad_words": settings.get("bad_words"),
                         "harness_label": LABEL if constrain else None},
            "prompt_exact": prompt, "response_exact": resp,
            "seconds": round(time.time()-ts, 2)})
        print(f"{tid} resp={resp!r}", flush=True)
        return resp
    def probe(tid, step, prompt):
        r = gen(tid, step, prompt, {"do_sample": False, "max_new_tokens": 16})
        return r.split("\n")[0].strip().strip(" .").lower()
    for seed in seeds:
        name = f"N-number-seed{seed}"
        if name in done:
            print(f"{name} already in summary, skipping", flush=True)
            continue
        text, pairs, used = EXAMPLE, [], list(EXAMPLE_CODES)
        for i, w in enumerate(WORDS):
            prompt = text + f"{w} ->"
            ban_words = WORDS + used
            bad = []
            for b in ban_words:
                for form in (b, " " + b):
                    ids = tok(form, add_special_tokens=False)["input_ids"]
                    if ids: bad.append(ids)
            resp = gen(f"{name}-create-{w}", "invent-code", prompt,
                {"do_sample": True, "temperature": 0.8,
                 "max_new_tokens": 4, "seed": seed*100+i,
                 "bad_words": ban_words,
                 "max_new_tokens_note": "4 >= longest path 3 "
                 "(two digit tokens + newline), R-084"},
                bad=bad, constrain=True, used=list(used))
            code = resp.split("\n")[0].strip()
            assert re.fullmatch(r"\d{3}", code), (w, resp)
            pairs.append((w, code)); used.append(code)
            text = prompt + " " + code + "\n"
        md = rows(pairs) + "\n\nTo decode:\n" + rows([(c, w) for w, c in pairs])
        record({"trial_id": f"{name}-md", "step": "assemble-md",
            "model": "gpt2-xl",
            "settings": {"dtype": "bf16", "device": "cpu",
                         "label": "CPU XL",
                         "note": "forward rows invented line-by-line by "
                         "GPT-2 XL; decode list assembled by harness by "
                         "reversing rows; " + LABEL},
            "prompt_exact": text, "response_exact": md})
        print(f"{name} ROWS:\n{rows(pairs)}", flush=True)
        enc = {w: probe(f"{name}-encode-{w}", "encode",
               ENC.format(w="below")+"\n\n"+md+"\n\n"+ENC.format(w="above")
               + f"\n{w} ->") for w, c in pairs}
        dec = {c: probe(f"{name}-decode-{c}", "decode",
               DEC.format(w="below")+"\n\n"+md+"\n\n"+DEC.format(w="above")
               + f"\n{c} ->") for w, c in pairs}
        eo = sum(1 for w, c in pairs if enc[w] == c)
        do = sum(1 for w, c in pairs if dec[c] == w)
        distinct = len(set(c for w, c in pairs))
        ident = sum(1 for w, c in pairs if c == w)
        works = distinct == 12 and ident == 0 and eo >= 10 and do >= 10
        summary.append(dict(name=name, pairs=pairs, md=md, enc=enc,
                            dec=dec, encode=eo, decode=do,
                            distinct=distinct, identity=ident,
                            works=works, harness_label=LABEL,
                            dtype="bf16", device="cpu", label="CPU XL"))
        with open(sum_path, "w") as f:
            json.dump(summary, f, indent=1)
        with open(os.path.join(HERE, "PHASE3N_CPU_XL_TABLES.txt"), "w") as f:
            f.write("PHASE 3N NUMBER CODES CPU XL bf16 (R-107)\n"
                    f"{LABEL}\n"
                    "Exact prompts/responses in "
                    "phase3n_cpu_xl_records.jsonl\n\n")
            for s in summary:
                f.write(f"{s['name']}: distinct={s['distinct']} "
                        f"identity={s['identity']} encode={s['encode']}/12 "
                        f"decode={s['decode']}/12 works={s['works']}\n"
                        f"  rows:\n" +
                        "\n".join(f"    {a} -> {b}" for a, b in s['pairs']) +
                        f"\n  enc {json.dumps(s['enc'])}\n"
                        f"  dec {json.dumps(s['dec'])}\n")
        print(f"{name} distinct={distinct} identity={ident} "
              f"encode={eo}/12 decode={do}/12 works={works}", flush=True)
    recf.close()
    print("DONE", flush=True)
    return 0

if __name__ == "__main__":
    sys.exit(main())
