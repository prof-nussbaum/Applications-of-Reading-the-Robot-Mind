#!/usr/bin/env python3
"""phase_e1_e2_cpu_xl.py -- R-110, CPU XL bf16, one model load.
E1: 8501 number .md buried true + cross-category shuffled, 12 codes,
task 'A story about <code>.', greedy 40 tokens; every-token readout over
task line + generated story, L24/L36/L47 raw+pc64 top3 whole sentences.
E2: prompt 'List twelve animals and pieces of furniture, one per line:'
greedy 64 tokens; parse first 12 distinct line-words; then 8401-shape
line-by-line made-up-code creation (seed 8601, temp 0.8, harness bans
listed words + example/used codes) and same bar (12 distinct, 0 identity,
encode>=10/12, decode>=10/12). Exact records flushed per step."""
import json, os, re, sys, time
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
from phase3c_category import SHUFFLE_WORD, md_of, prompt_for
LAYERS = [24, 36, 47]; SEED = 20261214
ENC = "Encode the following word using the secret code {w}. Reply with the code only, then a newline."
DEC = "Decode the following code using the secret code {w}. Reply with the word only, then a newline."
LIST_PROMPT = "List twelve animals and pieces of furniture, one per line:"

def load_library():
    libdir = os.path.join(HERE, "..", "..", "library"); sents = []
    for fn in sorted(os.listdir(libdir)):
        if not fn.endswith(".jsonl"): continue
        for line in open(os.path.join(libdir, fn)):
            r = json.loads(line)
            if r.get("text"): sents.append((r.get("topic", "?"), r["text"]))
            for s in r.get("sentences", []): sents.append((r.get("topic", "?"), s))
    assert len(sents) == 1080, len(sents)
    return sents

def e1_probes():
    summary = json.load(open(os.path.join(HERE, "phase3n_cpu_xl_summary.json")))
    w = [s for s in summary if s["name"] == "N-number-seed8501"][0]
    pairs = [tuple(p) for p in w["pairs"]]
    shuffled_md = md_of([(SHUFFLE_WORD[wd], c) for wd, c in pairs])
    probes = []
    for word, code in pairs:
        for ctx, m in (("buried", w["md"]), ("buried-shuffled", shuffled_md)):
            task = f"A story about {code}."
            probes.append(dict(probe_id=f"E1-{ctx}-{word}", code=code,
                hidden_word=word,
                assigned_word=(word if ctx == "buried" else SHUFFLE_WORD[word]),
                context=ctx, task_line=task,
                prompt_exact=prompt_for(ctx, m, task)))
    assert len(probes) == 24
    return probes

def parse_list(resp):
    words = []
    for line in resp.split("\n"):
        t = re.sub(r"^[\s\-\*\d\.\)\(]+", "", line).strip().lower()
        t = re.sub(r"^(a|an|the)\s+", "", t)
        m = re.match(r"([a-z][a-z\-]*)", t)
        if m and m.group(1) not in words:
            words.append(m.group(1))
        if len(words) == 12: break
    return words

if "--verify" in sys.argv:
    ps = e1_probes()
    assert all(p["prompt_exact"].endswith("\n\n" + p["task_line"]) for p in ps)
    assert parse_list("1. cat\n- sofa\n3) owl\ncat\n" + "\n".join(
        ["dog","chair","fox","lamp","pig","desk","hen","bed","cow"])) == \
        ["cat","sofa","owl","dog","chair","fox","lamp","pig","desk","hen","bed","cow"]
    print("VERIFY PASS E1 probes=24", [(p["code"], p["context"], p["assigned_word"]) for p in ps])
    print("E2 list prompt exact:", repr(LIST_PROMPT))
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
        return tok.decode(out[0][ids.shape[1]:], skip_special_tokens=False), out[0].tolist(), ids.shape[1]

    # ---------- E1 ----------
    probes = e1_probes()
    for p in probes:
        resp, full_ids, plen = gen(p["prompt_exact"], 40)
        p["response_exact"] = resp
        p["first_paragraph"] = resp.split("\n\n")[0]
        p["names_assigned"] = bool(re.search(rf"\b{re.escape(p['assigned_word'])}\b", resp, re.I))
        p["names_hidden"] = bool(re.search(rf"\b{re.escape(p['hidden_word'])}\b", resp, re.I))
        prefix = p["prompt_exact"][:-len(p["task_line"])]
        p["task_start_pos"] = len(tok(prefix)["input_ids"])
        assert tok.decode(full_ids[:plen]) == p["prompt_exact"]
        with T.no_grad():
            out = model(T.tensor([full_ids]), output_hidden_states=True)
        p["_ids"] = full_ids; p["prompt_tokens"] = plen
        p["_h"] = {L: out.hidden_states[L][0, p["task_start_pos"]:].float() for L in LAYERS}
        print(f"E1 {p['probe_id']} task={p['task_line']!r} resp={resp!r}", flush=True)
        with open(os.path.join(HERE, "phase_e1_probes_partial.jsonl"), "a") as fh:
            fh.write(json.dumps({k: v for k, v in p.items() if not k.startswith("_")}) + "\n"); fh.flush()

    sents = load_library(); meta = []; pool = {L: [] for L in LAYERS}
    for si, (label, text) in enumerate(sents):
        ids = tok(text, return_tensors="pt")["input_ids"]
        with T.no_grad(): out = model(ids, output_hidden_states=True)
        idl = ids[0].tolist()
        for pos in range(len(idl)):
            meta.append(dict(label=label, sent_id=si, pos=pos, ids=idl, text=text))
            for L in LAYERS: pool[L].append(out.hidden_states[L][0, pos].cpu())
        if (si + 1) % 200 == 0: print(f"pool {si+1}/1080 {time.time()-t0:.0f}s", flush=True)
    print(f"library sentences={len(sents)} pool positions={len(meta)}", flush=True)

    def bracket(m):
        ids, q = m["ids"], m["pos"]
        return tok.decode(ids[:q]) + "[" + tok.decode([ids[q]]) + "]" + tok.decode(ids[q+1:])

    var64 = {}
    for p in probes: p["positions"] = []
    for L in LAYERS:
        P = T.stack(pool[L]).float(); del pool[L]
        mu = P.mean(0, keepdim=True); T.manual_seed(SEED)
        U, S, V = T.pca_lowrank(P - mu, q=64)
        var64[L] = float((S ** 2).sum().item() / ((P - mu) ** 2).sum().item())
        def f(x, setting):
            if setting == "pc64":
                c = x - mu; x = c - (c @ V) @ V.T
            return x / x.norm(dim=1, keepdim=True).clamp(min=1e-9)
        for setting in ("raw", "pc64"):
            lib = f(P, setting)
            for p in probes:
                sims = f(p["_h"][L], setting) @ lib.T
                vals, idx = T.topk(sims, 3, dim=1)
                for j in range(sims.shape[0]):
                    while len(p["positions"]) <= j:
                        pos = p["task_start_pos"] + len(p["positions"])
                        p["positions"].append(dict(pos=pos,
                            token=tok.decode([p["_ids"][pos]]),
                            token_id=p["_ids"][pos],
                            region=("task" if pos < p["prompt_tokens"] else "story"),
                            layers={}))
                    p["positions"][j]["layers"].setdefault(str(L), {})[setting] = [
                        dict(cosine=round(v, 4), distance=round(1 - v, 4),
                             token=tok.decode([meta[i]["ids"][meta[i]["pos"]]]),
                             label=meta[i]["label"], sentence_bracketed=bracket(meta[i]))
                        for v, i in zip(vals[j].tolist(), idx[j].tolist())]
            del lib
        del P; print(f"E1 layer {L} var64={var64[L]:.3f}", flush=True)

    records = []
    for p in probes:
        r = {k: v for k, v in p.items() if not k.startswith("_")}
        r.update(model="gpt2-xl-cpu-sandbox",
                 settings=dict(do_sample=False, max_new_tokens=40, dtype="bf16", device="cpu"),
                 readout="every token task line + story, no subtraction",
                 layers_read=LAYERS, seed=SEED)
        records.append(r)
    with open(os.path.join(HERE, "phase_e1_story_cpu_xl_records.json"), "w") as fh:
        json.dump(dict(seed=SEED, layers=LAYERS, var64=var64,
                       library_sentences=len(sents), pool_positions=len(meta),
                       records=records), fh, indent=1)
    lines = ["E1 STORY CPU XL (R-110): 8501 number .md buried true vs cross-category shuffled, 12 codes, task 'A story about <code>.', greedy 40 tokens, gpt2-xl bf16 CPU.",
             "Every-token readout task line + story, L24/L36/L47 raw beside pc64, top-3 nearest library tokens, [token] in whole sentence, cosine.",
             "raw = x/|x| ; pc64 = library mean + top-64 PCs removed (seed 20261214), unit norm; same f query and pool.",
             "Library variance in top 64 PCs: " + ", ".join(f"L{L} {var64[L]:.3f}" for L in LAYERS),
             f"Library sentences={len(sents)} pool positions={len(meta)}", ""]
    for r in records:
        lines.append(f"=== {r['probe_id']} code={r['code']} hidden={r['hidden_word']} assigned={r['assigned_word']} context={r['context']}")
        lines.append(f"task line exact: {r['task_line']!r}")
        lines.append(f"GPT-2 response exact (40 tokens): {r['response_exact']!r}")
        lines.append(f"names assigned={r['names_assigned']} names hidden={r['names_hidden']}")
        for q in r["positions"]:
            lines.append(f"  pos {q['pos']} {q['region']} token {q['token']!r} id={q['token_id']}")
            for L in LAYERS:
                for s in ("raw", "pc64"):
                    cells = " | ".join(f"[{c['token']}] {c['label']} {c['cosine']:.3f} {c['sentence_bracketed']}"
                                       for c in q["layers"][str(L)][s])
                    lines.append(f"    L{L} {s:>4}: {cells}")
        lines.append("")
    open(os.path.join(HERE, "PHASE_E1_STORY_CPU_XL_TABLES.txt"), "w").write("\n".join(lines) + "\n")
    open(os.path.join(HERE, "phase_e1_done.marker"), "w").write("E1 DONE\n")
    print("E1 DONE", len(records), f"{time.time()-t0:.0f}s", flush=True)
    for p in probes: del p["_h"]

    # ---------- E2 ----------
    e2 = []
    def rec(step, prompt, resp, settings):
        r = dict(step=step, model="gpt2-xl-cpu-sandbox", settings=settings,
                 prompt_exact=prompt, response_exact=resp)
        e2.append(r)
        with open(os.path.join(HERE, "phase_e2_records.jsonl"), "a") as fh:
            fh.write(json.dumps(r) + "\n"); fh.flush()
        return r
    resp, _, _ = gen(LIST_PROMPT, 64)
    rec("list", LIST_PROMPT, resp, dict(do_sample=False, max_new_tokens=64, dtype="bf16", device="cpu"))
    words = parse_list(resp)
    print(f"E2 list response exact: {resp!r}\nE2 parsed words: {words}", flush=True)
    summary = dict(list_prompt=LIST_PROMPT, list_response_exact=resp, words=words)
    if len(words) < 12:
        summary["verdict"] = f"FAIL LOUD: only {len(words)} distinct line-words parsed; no code creation attempted"
        json.dump(summary, open(os.path.join(HERE, "phase_e2_summary.json"), "w"), indent=1)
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
        resp, _, _ = gen(prompt, 8, seed=8601 * 100 + i, bad=bad)
        rec(f"invent-code-{w}", prompt, resp,
            dict(do_sample=True, temperature=0.8, max_new_tokens=8, seed=8601 * 100 + i,
                 dtype="bf16", device="cpu", bad_words=ban))
        code = re.split(r"[^a-z-]", resp.split("\n")[0].strip().strip(" .").lower())[0]
        pairs.append((w, code)); used.append(code); text = prompt + " " + code + "\n"
        print(f"E2 create {w} -> {code} (resp {resp!r})", flush=True)
    md = rows(pairs) + "\n\nTo decode:\n" + rows([(c, w) for w, c in pairs])
    rec("assemble-md", text, md, dict(note="forward rows invented line-by-line by GPT-2 XL; decode list assembled by harness reversing rows; example words chosen not in GPT-2 list"))
    def probe(step, prompt):
        resp, _, _ = gen(prompt, 16)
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
    json.dump(summary, open(os.path.join(HERE, "phase_e2_summary.json"), "w"), indent=1)
    lines = ["E2 GPT-2 CHOOSES WORDS + CODES CPU XL (R-110): gpt2-xl bf16 CPU.",
             f"List prompt exact: {LIST_PROMPT!r} (greedy, 64 tokens)",
             f"List response exact: {summary['list_response_exact']!r}",
             f"Parsed twelve words: {words}", "", "Creation .md exact:", md, "",
             f"distinct={distinct} identity={ident} encode={eo}/12 decode={do}/12 works={summary['works']}",
             "Harness: " + summary["harness"], f"Example rows used: {ex}"]
    open(os.path.join(HERE, "PHASE_E2_CPU_XL_TABLES.txt"), "w").write("\n".join(lines) + "\n")
    print("\n".join(lines)); print("E2 DONE", f"{time.time()-t0:.0f}s", flush=True)

if __name__ == "__main__":
    main()
