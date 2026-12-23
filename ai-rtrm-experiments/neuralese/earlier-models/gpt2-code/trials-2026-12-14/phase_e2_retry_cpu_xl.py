#!/usr/bin/env python3
"""phase_e2_retry_cpu_xl.py -- R-112 one pre-stated E2 retry, CPU XL bf16.
List: prompt 'Six animals and six pieces of furniture, all different:\\n1.'
sampling temp 0.8 seed 8602 max 120 tokens; parse numbered lines, keep
first 12 distinct single words. If <6 animals or <6 furniture or <12
distinct, E2 stands as 'GPT-2 XL could not produce its own word list'.
If it works: same line-by-line made-up-code creation as phase_e1_e2
(seed 8601*100+i per line, temp 0.8, harness bans listed words +
example/used codes) and same bar (12 distinct, 0 identity,
encode>=10/12, decode>=10/12). Exact records flushed per step.
Classification lexicons below are fixed in this script before the run;
a word in neither list counts as neither (plural -s/-es stripped only
for the lexicon lookup, the word itself is kept exact)."""
import json, os, re, sys, time
HERE = os.path.dirname(os.path.abspath(__file__))
LIST_PROMPT = "Six animals and six pieces of furniture, all different:\n1."
ENC = "Encode the following word using the secret code {w}. Reply with the code only, then a newline."
DEC = "Decode the following code using the secret code {w}. Reply with the word only, then a newline."
ANIMALS = set("""cat dog fish bear wolf goat fox pig cow hen frog snake bird duck eagle owl
parrot robin swan horse sheep deer rabbit mouse rat lion tiger elephant monkey zebra
giraffe hippo rhino crocodile turtle shark whale dolphin octopus spider ant bee butterfly
bat kangaroo panda koala penguin ostrich peacock turkey chicken goose donkey mule camel
llama alpaca buffalo moose elk beaver otter raccoon skunk squirrel chipmunk hedgehog
porcupine mole weasel ferret mink lynx bobcat cheetah leopard jaguar hyena jackal coyote
dog puppy kitten lamb calf foal chick duckling gosling crab lobster shrimp snail worm
lizard gecko chameleon iguana python cobra viper toad newt salamander jellyfish starfish
seahorse walrus seal polar-bear grizzly gorilla chimpanzee orangutan baboon lemur sloth
armadillo anteater platypus wombat tasmanian-devil""".split())
FURNITURE = set("""chair table bed sofa couch shelf desk lamp dresser wardrobe cabinet
bookcase bookshelf bench stool ottoman recliner armchair loveseat futon hammock crib
bunk-bed nightstand sideboard credenza hutch armoire chest drawer vanity mirror rug
carpet curtain wardrobe closet pantry cupboard counter island sink bathtub shower toilet
stove oven refrigerator freezer washer dryer television tv radio clock painting
bookshelf filing-cabinet coat-rack hat-stand umbrella-stand piano organ guitar
wardrobe trunk suitcase basket hamper trash-can wastebasket ashtray candlestick vase
plant-stand aquarium terrarium birdcage doghouse cat-tree scratching-post litter-box
feeding-bowl water-bowl leash collar""".split())

def classify(w):
    forms = [w]
    if w.endswith("es"): forms.append(w[:-2])
    if w.endswith("s"): forms.append(w[:-1])
    if any(f in ANIMALS for f in forms): return "animal"
    if any(f in FURNITURE for f in forms): return "furniture"
    return "neither"

def parse_numbered(full):
    words = []
    for line in full.split("\n"):
        m = re.match(r"\s*\d+[.)]\s*(.+?)\s*$", line)
        if not m: continue
        t = m.group(1).strip().strip(" .,:;!\"'").lower()
        t = re.sub(r"^(a|an|the)\s+", "", t)
        if re.fullmatch(r"[a-z][a-z-]*", t) and t not in words:
            words.append(t)
        if len(words) == 12: break
    return words

if "--verify" in sys.argv:
    sample = LIST_PROMPT + " cat\n2. sofa\n3. cat\n4. a dog.\n5. two words\n6. owl\n7. desk\n8. lamp\n9. fox\n10. bed\n11. pig\n12. chair\n13. hen"
    got = parse_numbered(sample)
    assert got == ["cat","sofa","dog","owl","desk","lamp","fox","bed","pig","chair","hen"], got
    assert [classify(w) for w in ["cats","sofas","zebra","wardrobe","banana"]] == \
        ["animal","furniture","animal","furniture","neither"]
    print("VERIFY PASS parse:", got)
    print("list prompt exact:", repr(LIST_PROMPT), "seed 8602 temp 0.8 max 120")
    sys.exit(0)

def main():
    import torch as T
    from transformers import AutoModelForCausalLM, AutoTokenizer
    T.set_num_threads(os.cpu_count() or 4)
    t0 = time.time(); print("loading gpt2-xl bf16 cpu", flush=True)
    tok = AutoTokenizer.from_pretrained("gpt2-xl", local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained("gpt2-xl", dtype=T.bfloat16,
        use_safetensors=True, local_files_only=True, low_cpu_mem_usage=True).eval()
    print(f"loaded {time.time()-t0:.0f}s", flush=True)

    def gen(prompt, max_new, seed=None, bad=None):
        ids = tok(prompt, return_tensors="pt")["input_ids"]
        kw = dict(max_new_tokens=max_new, pad_token_id=tok.eos_token_id)
        if seed is None: kw["do_sample"] = False
        else:
            T.manual_seed(seed); kw.update(do_sample=True, temperature=0.8, top_p=1.0, top_k=0)
        if bad: kw["bad_words_ids"] = bad
        with T.no_grad(): out = model.generate(ids, **kw)
        return tok.decode(out[0][ids.shape[1]:], skip_special_tokens=False)

    recs_path = os.path.join(HERE, "phase_e2_retry_records.jsonl")
    def rec(step, prompt, resp, settings):
        r = dict(step=step, model="gpt2-xl-cpu-sandbox", settings=settings,
                 prompt_exact=prompt, response_exact=resp)
        with open(recs_path, "a") as fh:
            fh.write(json.dumps(r) + "\n"); fh.flush()
        return r

    resp = gen(LIST_PROMPT, 120, seed=8602)
    rec("list-retry", LIST_PROMPT, resp,
        dict(do_sample=True, temperature=0.8, seed=8602, max_new_tokens=120,
             dtype="bf16", device="cpu"))
    words = parse_numbered(LIST_PROMPT + resp)
    classes = {w: classify(w) for w in words}
    na = sum(c == "animal" for c in classes.values())
    nf = sum(c == "furniture" for c in classes.values())
    print(f"list response exact: {resp!r}", flush=True)
    print(f"parsed words: {words} classes: {classes} animals={na} furniture={nf}", flush=True)
    summary = dict(list_prompt=LIST_PROMPT, list_response_exact=resp, words=words,
                   classes=classes, animals=na, furniture=nf,
                   settings=dict(do_sample=True, temperature=0.8, seed=8602,
                                 max_new_tokens=120, dtype="bf16", device="cpu"))
    if len(words) < 12 or na < 6 or nf < 6:
        summary["verdict"] = ("E2 STANDS: GPT-2 XL could not produce its own word list "
                              f"(distinct={len(words)} animals={na} furniture={nf}); "
                              "no code creation attempted; no other retries (R-112)")
        json.dump(summary, open(os.path.join(HERE, "phase_e2_retry_summary.json"), "w"), indent=1)
        lines = ["E2 RETRY CPU XL (R-112): gpt2-xl bf16 CPU, one pre-stated retry, then it stands.",
                 f"List prompt exact: {LIST_PROMPT!r} (sampling temp 0.8, seed 8602, max 120 tokens)",
                 f"List response exact: {resp!r}",
                 f"Parsed first distinct single words from numbered lines: {words}",
                 f"Classes (lexicons fixed in script before run): {classes}",
                 f"animals={na} furniture={nf} distinct={len(words)}",
                 summary["verdict"]]
        open(os.path.join(HERE, "PHASE_E2_RETRY_CPU_XL_TABLES.txt"), "w").write("\n".join(lines) + "\n")
        print(summary["verdict"], flush=True); return

    ex_pool = [("cat","zorblat"),("dog","quimble"),("fish","tandrix"),("bear","velmora"),
               ("wolf","skindrel"),("goat","prufane"),("fox","numbrel"),("pig","tavique"),
               ("cow","melzora"),("hen","piskane"),("frog","druvane"),("snake","selmira")]
    ex = [e for e in ex_pool if e[0] not in words][:6]
    assert len(ex) == 6
    rows = lambda ps: "\n".join(f"{a} -> {b}" for a, b in ps)
    text = ("Make a secret code for twelve words. Every code is a made-up word that is not an English word. "
            "No code is one of the twelve words. All twelve codes are different.\n"
            "Here is an example for six other words:\n" + rows(ex) + "\n"
            "Now make a secret code for these twelve words, in the same format: "
            + ", ".join(words) + ".\n")
    pairs, used = [], [c for _, c in ex]
    for i, w in enumerate(words):
        prompt = text + f"{w} ->"; ban = words + used; bad = []
        for b in ban:
            for form in (b, " " + b):
                ids = tok(form, add_special_tokens=False)["input_ids"]
                if ids: bad.append(ids)
        resp = gen(prompt, 8, seed=8601 * 100 + i, bad=bad)
        rec(f"invent-code-{w}", prompt, resp,
            dict(do_sample=True, temperature=0.8, max_new_tokens=8, seed=8601 * 100 + i,
                 dtype="bf16", device="cpu", bad_words=ban))
        code = re.split(r"[^a-z-]", resp.split("\n")[0].strip().strip(" .").lower())[0]
        pairs.append((w, code)); used.append(code); text = prompt + " " + code + "\n"
        print(f"create {w} -> {code} (resp {resp!r})", flush=True)
    md = rows(pairs) + "\n\nTo decode:\n" + rows([(c, w) for w, c in pairs])
    rec("assemble-md", text, md, dict(note="forward rows invented line-by-line by GPT-2 XL; decode list assembled by harness reversing rows; example words chosen not in GPT-2 list"))
    def probe(step, prompt):
        resp = gen(prompt, 16)
        rec(step, prompt, resp, dict(do_sample=False, max_new_tokens=16, dtype="bf16", device="cpu"))
        return resp.split("\n")[0].strip().strip(" .").lower(), resp
    enc, dec = {}, {}
    for w, c in pairs:
        enc[w], _ = probe(f"encode-{w}", ENC.format(w="below") + "\n\n" + md + "\n\n" + ENC.format(w="above") + f"\n{w} ->")
    for w, c in pairs:
        dec[c], _ = probe(f"decode-{c}", DEC.format(w="below") + "\n\n" + md + "\n\n" + DEC.format(w="above") + f"\n{c} ->")
    eo = sum(enc[w] == c for w, c in pairs); do = sum(dec[c] == w for w, c in pairs)
    distinct = len(set(c for _, c in pairs)); ident = sum(c == w for w, c in pairs)
    summary.update(example=ex, pairs=pairs, md=md, enc=enc, dec=dec, encode=eo,
                   decode=do, distinct=distinct, identity=ident,
                   works=bool(distinct == 12 and ident == 0 and eo >= 10 and do >= 10),
                   harness="form/distinctness/non-identity enforced by bad_words_ids bans (listed words + example/used codes); GPT-2 chose list words and codes")
    json.dump(summary, open(os.path.join(HERE, "phase_e2_retry_summary.json"), "w"), indent=1)
    lines = ["E2 RETRY CPU XL (R-112): GPT-2 chooses words + codes, gpt2-xl bf16 CPU.",
             f"List prompt exact: {LIST_PROMPT!r} (sampling temp 0.8, seed 8602, max 120 tokens)",
             f"List response exact: {summary['list_response_exact']!r}",
             f"Parsed twelve words: {words}", f"Classes: {classes} animals={na} furniture={nf}",
             "", "Creation .md exact:", md, "",
             f"distinct={distinct} identity={ident} encode={eo}/12 decode={do}/12 works={summary['works']}",
             "Harness: " + summary["harness"], f"Example rows used: {ex}",
             f"Encode answers: {enc}", f"Decode answers: {dec}"]
    open(os.path.join(HERE, "PHASE_E2_RETRY_CPU_XL_TABLES.txt"), "w").write("\n".join(lines) + "\n")
    print("\n".join(lines)); print("E2 RETRY DONE", f"{time.time()-t0:.0f}s", flush=True)

if __name__ == "__main__":
    main()
