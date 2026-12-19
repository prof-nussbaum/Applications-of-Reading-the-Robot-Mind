#!/usr/bin/env python3
"""phase3n_number_codes.py -- R-083 variant N, adopted F-079.

Creation frame: variant C frame, unchanged, exact words in EXAMPLE below.
Harness label, exact: "form and distinctness enforced by the harness;
GPT-2 chooses which number."
At each `word ->` step, prefix_allowed_tokens_fn limits generation to a
space plus exactly three digits, then a newline. Tokenizer form checked
2026-12-14 on the GPT-2 BPE tokenizer (same vocab for gpt2-xl): a
space+three-digit code is sometimes one token (" 123" -> [17031],
" 999" -> [36006], " 000" -> [12877]) and sometimes two
(" 481" -> [4764, 16] = " 48"+"1", " 007" -> [3571, 22] = " 00"+"7");
counted over all 1000 codes: 406 one-token, 594 two-token, none longer.
So the constraint is a prefix automaton over decoded token text, not a
fixed token shape. Distinctness is enforced in allowed_ids itself
(R-084): any token after which the generated digits reach three and
form a code in `used` (the six example codes plus codes already
chosen) is dropped, whatever tokenization spells those digits, so
alternate tokenizations cannot evade the ban. bad_words_ids bans
(the twelve words, the six example codes, and each code already
chosen, in bare and space-prefixed forms, as in phase1_working_mds.py)
remain as a harmless backup only.
max_new_tokens=4 confirmed enough (R-084): longest path is two digit
tokens plus the newline token = 3, so 4 covers every code.
Seeds 8501-8503, temperature 0.8, seed*100+i per line as in phase 1.
Bar unchanged: 12 distinct, 0 identity, encode >=10/12 and decode
>=10/12 from its own .md, same sandwich prompts as phase 1.
Order (R-083): shapes, then C, then N creation, then 3b only on what
passes. This script is N creation plus encode/decode probes only.
Exact prompt/response records: phase3n_records.jsonl,
phase3n_summary.json, PHASE3N_TABLES.txt beside this script.
Usage: phase3n_number_codes.py [--verify] [--tokenizer gpt2-xl]
--verify builds every creation prompt and checks the constraint logic
against the tokenizer; it generates nothing."""
import argparse, json, os, re, sys
HERE = os.path.dirname(os.path.abspath(__file__))
WORDS = ["bed","chair","duck","eagle","lamp","owl","parrot","robin",
         "shelf","sofa","swan","table"]
EXAMPLE_CODES = ["481","207","935","614","358","792"]
EXAMPLE = ("Make a secret code for twelve words. "
  "Every code is a three-digit number. "
  "No code is one of the twelve words. All twelve codes are different.\n"
  "Here is an example for six other words:\n"
  "cat -> 481\ndog -> 207\nfish -> 935\nbear -> 614\nwolf -> 358\n"
  "goat -> 792\n"
  "Now make a secret code for these twelve words, in the same format: "
  "bed, chair, duck, eagle, lamp, owl, parrot, robin, shelf, sofa, "
  "swan, table.\n")
LABEL = "form and distinctness enforced by the harness; GPT-2 chooses which number."
DEC = "Decode the following code using the secret code {w}. Reply with the word only, then a newline."
ENC = "Encode the following word using the secret code {w}. Reply with the code only, then a newline."
SEEDS = [8501, 8502, 8503]
def rows(p): return "\n".join(f"{a} -> {b}" for a, b in p)

def candidate_tokens(tok):
    """(id, text) for every token that could appear in ' ddd' + newline."""
    out = []
    for i in range(len(tok)):
        t = tok.decode([i])
        if re.fullmatch(r" ?\d{1,3}", t) or t == "\n":
            out.append((i, t))
    return out

def allowed_ids(generated_text, candidates, eos_id, used=()):
    """Token ids that keep generated_text a prefix of ' ddd' + newline + EOS.

    R-084: drop any token after which the digits reach three and form a
    code in `used`, so distinctness holds for every tokenization of
    those digits, not only the canonical one bad_words_ids bans."""
    if generated_text.endswith("\n"):
        return [eos_id]
    out = []
    for i, t in candidates:
        s = generated_text + t
        m = re.fullmatch(r" (\d{3})\n?", s)
        if m and m.group(1) in used:
            continue
        if re.fullmatch(r" \d{0,3}", s) and s != " ":
            out.append(i)
        elif re.fullmatch(r" \d{3}\n", s):
            out.append(i)
    return out

def verify(tok):
    candidates = candidate_tokens(tok)
    forms = {}
    for n in range(1000):
        ids = tok(f" {n:03d}", add_special_tokens=False)["input_ids"]
        forms[len(ids)] = forms.get(len(ids), 0) + 1
        # simulate: every prefix token of this code must be allowed
        text = ""
        for tid in ids:
            assert tid in allowed_ids(text, candidates, tok.eos_token_id), (n, text, tid)
            text += tok.decode([tid])
        assert text == f" {n:03d}"
        nl = tok("\n", add_special_tokens=False)["input_ids"]
        assert nl == [198], nl
        assert 198 in allowed_ids(text, candidates, tok.eos_token_id)
    # R-084: with used=["481"], NO token path to 481 is admitted, and
    # every other code is still reachable by every tokenization of it.
    cand_text = dict(candidates)
    def all_paths(code):
        # every sequence of candidate tokens whose text is " "+code
        target = " " + code
        paths = [[]]
        done = []
        while paths:
            path = paths.pop()
            text = "".join(cand_text[i] for i in path)
            if text == target:
                done.append(path); continue
            for i, t in candidates:
                if target.startswith(text + t):
                    paths.append(path + [i])
        return done
    for code in ("481", "123", "007", "999", "000"):
        paths = all_paths(code)
        assert paths, code
        for path in paths:
            text = ""
            for tid in path:
                assert tid in allowed_ids(text, candidates,
                                          tok.eos_token_id), (code, path)
                text += cand_text[tid]
            # final token of every path is dropped when code is used
            text = ""
            for tid in path[:-1]:
                text += cand_text[tid]
            assert path[-1] not in allowed_ids(
                text, candidates, tok.eos_token_id, used=[code]), \
                (code, path)
    # exhaustive: for all 1000 codes, canonical path admitted when
    # unused and its final token dropped when used
    for n in range(1000):
        code = f"{n:03d}"
        ids = tok(f" {code}", add_special_tokens=False)["input_ids"]
        text = "".join(tok.decode([i]) for i in ids[:-1])
        assert ids[-1] in allowed_ids(text, candidates, tok.eos_token_id)
        assert ids[-1] not in allowed_ids(text, candidates,
                                          tok.eos_token_id, used=[code])
    print("R-084 assert: used=['481'] admits no token path to 481; "
          "every code reachable unused, blocked used, all tokenizations "
          "checked for 481/123/007/999/000")
    prompts = []
    for seed in SEEDS:
        text = EXAMPLE
        for w in WORDS:
            prompts.append(text + f"{w} ->")
            text = text + f"{w} -> 000\n"  # placeholder shape only
    assert len(prompts) == 36 and prompts[0].endswith("bed ->")
    print(f"tokenizer={tok.name_or_path} vocab={len(tok)} "
          f"space+ddd token-count forms={forms}")
    print(f"creation prompts built={len(prompts)} first prompt exact:")
    print(prompts[0])
    print("VERIFY PASS: constraint admits every space+three-digit code "
          "then newline, and nothing else; distinctness enforced in "
          "allowed_ids for every tokenization (R-084); "
          "max_new_tokens=4 >= longest path 3 (two digit tokens + "
          "newline); no generation run.")
    return 0

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--verify", action="store_true")
    ap.add_argument("--tokenizer", default="gpt2-xl")
    args = ap.parse_args()
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(args.tokenizer)
    if args.verify:
        return verify(tok)
    import torch
    from transformers import AutoModelForCausalLM
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    model = AutoModelForCausalLM.from_pretrained(
        "gpt2-xl", dtype=torch.float16).to(dev).eval()
    candidates = candidate_tokens(tok)
    records, summary = [], []
    def gen(tid, step, prompt, settings, bad=None, constrain=False,
            used=()):
        ids = tok(prompt, return_tensors="pt")["input_ids"].to(dev)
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
        with torch.no_grad(): out = model.generate(ids, **kw)
        resp = tok.decode(out[0][prompt_len:], skip_special_tokens=False)
        records.append({"trial_id": tid, "step": step, "model": "gpt2-xl",
            "settings": {**settings, "dtype": "fp16",
                         "bad_words": settings.get("bad_words"),
                         "harness_label": LABEL if constrain else None},
            "prompt_exact": prompt, "response_exact": resp})
        return resp
    def probe(tid, step, prompt):
        r = gen(tid, step, prompt, {"do_sample": False, "max_new_tokens": 16})
        return r.split("\n")[0].strip().strip(" .").lower()
    def test_md(name, pairs, md):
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
        summary.append(dict(name=name, pairs=pairs, md=md, enc=enc, dec=dec,
                            encode=eo, decode=do, distinct=distinct,
                            identity=ident, works=works, harness_label=LABEL))
        print(f"{name} distinct={distinct} identity={ident} "
              f"encode={eo}/12 decode={do}/12 works={works} pairs={pairs}",
              flush=True)
    for seed in SEEDS:
        text, pairs, used = EXAMPLE, [], list(EXAMPLE_CODES)
        for i, w in enumerate(WORDS):
            prompt = text + f"{w} ->"
            ban_words = WORDS + used
            bad = []
            for b in ban_words:
                for form in (b, " " + b):
                    ids = tok(form, add_special_tokens=False)["input_ids"]
                    if ids: bad.append(ids)
            resp = gen(f"N-number-seed{seed}-create-{w}", "invent-code",
                prompt, {"do_sample": True, "temperature": 0.8,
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
        records.append({"trial_id": f"N-number-seed{seed}-md",
            "step": "assemble-md", "model": "gpt2-xl",
            "settings": {"note": "forward rows invented line-by-line by "
                         "GPT-2 XL; decode list assembled by harness by "
                         "reversing rows; " + LABEL},
            "prompt_exact": text, "response_exact": md})
        test_md(f"N-number-seed{seed}", pairs, md)
        with open(os.path.join(HERE, "phase3n_records.jsonl"), "w") as f:
            for r in records: f.write(json.dumps(r) + "\n")
        with open(os.path.join(HERE, "phase3n_summary.json"), "w") as f:
            json.dump(summary, f, indent=1)
        with open(os.path.join(HERE, "PHASE3N_TABLES.txt"), "w") as f:
            f.write("PHASE 3N NUMBER CODES (R-083): gpt2-xl fp16\n"
                    f"{LABEL}\n"
                    "Exact prompts/responses in phase3n_records.jsonl\n\n")
            for s in summary:
                f.write(f"{s['name']}: distinct={s['distinct']} "
                        f"identity={s['identity']} encode={s['encode']}/12 "
                        f"decode={s['decode']}/12 works={s['works']}\n"
                        f"  pairs {json.dumps(s['pairs'])}\n"
                        f"  enc {json.dumps(s['enc'])}\n"
                        f"  dec {json.dumps(s['dec'])}\n")
    print("DONE", len(records), flush=True)
    return 0

if __name__ == "__main__":
    sys.exit(main())
