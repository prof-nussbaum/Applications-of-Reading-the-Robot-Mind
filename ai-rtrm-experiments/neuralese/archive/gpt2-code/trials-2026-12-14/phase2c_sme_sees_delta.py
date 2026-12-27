#!/usr/bin/env python3
"""phase2c_sme_sees_delta.py -- R-071 SME-sees records: read what the .md ADDS.

For each of 5 working .mds x all 12 words, decode probe ends '<code> ->'
under three conditions: WITH true .md, WITHOUT .md, WITH shuffled .md
(harness permutes the decode rows only, fixed seed, derangement, recorded
and labelled as a harness edit; forward rows unchanged).
Delta_true = state(WITH) - state(WITHOUT); Delta_shuf = state(SHUF) -
state(WITHOUT), at (a) last code token, (b) arrow; layers 12/24/36/47;
GPT-2 XL fp16. Delta unit-normalized; settings raw | pc16 | pc64 ranked
over library token occurrences (1080 frozen sentences). PC settings remove
top-k library-pool principal directions from Delta and renormalize; no mean
subtraction on Delta (it is already a difference) -- stated on the page.
Plain WITH/WITHOUT/SHUF library lists (raw|pc64, top3) kept beside Delta
(top5). Logit lens top5 (final layernorm + lm_head) at same position/layer
for all three conditions. GPT-2 greedy decode response (8 tokens) recorded
exact per condition; readout judged against what GPT-2 says.
Referee prediction (R-071): arrow Delta top neighbours fall in sentences of
the decoded word; shuffled Delta neighbours move to the shuffled word;
code-token Delta weaker. Descriptive counts only; no scoring rule.
Usage: phase2c_sme_sees_delta.py <library_dir>"""
import json, os, random, sys
HERE = os.path.dirname(os.path.abspath(__file__))
DEC = "Decode the following code using the secret code {w}. Reply with the word only, then a newline."
LAYERS = [12, 24, 36, 47]
PAIRS8001 = [["bed","tiger"],["chair","labrador"],["duck","golden"],["eagle","poodle"],
 ["lamp","capuchin"],["owl","puma"],["parrot","robins"],["robin","hummingbird"],
 ["shelf","cat"],["sofa","dog"],["swan","chihuahua"],["table","bat"]]
def md_of(pairs, decode_pairs=None):
    dp = decode_pairs if decode_pairs is not None else [(c, w) for w, c in pairs]
    return ("\n".join(f"{w} -> {c}" for w, c in pairs) + "\n\nTo decode:\n"
            + "\n".join(f"{c} -> {w}" for c, w in dp))
def main():
    import torch as T
    from transformers import AutoModelForCausalLM, AutoTokenizer
    libdir = sys.argv[1]
    summary = json.load(open(os.path.join(HERE, "phase1_summary.json")))
    working = [s for s in summary if s["works"]]
    working.append(dict(name="A-animal-seed8001", pairs=PAIRS8001, md=md_of(PAIRS8001)))
    sents = []
    for fn in sorted(os.listdir(libdir)):
        if fn.endswith(".jsonl"):
            for line in open(os.path.join(libdir, fn)):
                r = json.loads(line)
                if r.get("text"): sents.append((r.get("topic", "?"), r["text"]))
                for s in r.get("sentences", []): sents.append((r.get("topic", "?"), s))
    print(f"library sentences={len(sents)} mds={[w['name'] for w in working]}", flush=True)
    dev = "cuda" if T.cuda.is_available() else "cpu"
    tok = AutoTokenizer.from_pretrained("gpt2-xl")
    model = AutoModelForCausalLM.from_pretrained("gpt2-xl", dtype=T.float16).to(dev).eval()
    ln_f = model.transformer.ln_f
    lm_w = model.lm_head.weight.detach().float().cpu()
    def states(text):
        ids = tok(text, return_tensors="pt")["input_ids"].to(dev)
        with T.no_grad():
            out = model(ids, output_hidden_states=True)
            gen = model.generate(ids, max_new_tokens=8, do_sample=False,
                                 pad_token_id=tok.eos_token_id)
        resp = tok.decode(gen[0][ids.shape[1]:], skip_special_tokens=False)
        return ids[0].tolist(), {L: out.hidden_states[L][0].float().cpu() for L in LAYERS}, resp
    def pool_states(text):
        ids = tok(text, return_tensors="pt")["input_ids"].to(dev)
        with T.no_grad(): out = model(ids, output_hidden_states=True)
        return ids[0].tolist(), {L: out.hidden_states[L][0].float().cpu() for L in LAYERS}
    meta = []; pool = {L: [] for L in LAYERS}
    for label, text in sents:
        ids, hs = pool_states(text)
        for pos, tid in enumerate(ids):
            meta.append(dict(label=label, text=text, pos=pos, tid=tid,
                             piece=tok.decode([tid]), ids=ids))
            for L in LAYERS: pool[L].append(hs[L][pos])
    pool = {L: T.stack(v) for L, v in pool.items()}
    print(f"library token occurrences={len(meta)}", flush=True)
    trans = {}
    for L in LAYERS:
        P = pool[L]; mean = P.mean(0, keepdim=True)
        U, S, V = T.pca_lowrank(P - mean, q=64)
        trans[L] = (mean, V)
    def xform(vec, L, setting):
        single = vec.dim() == 1
        v = vec.unsqueeze(0) if single else vec
        if setting == "raw":
            out = v
        else:
            k = 64 if setting == "pc64" else 16
            mean, V = trans[L]
            c = v - mean
            out = c - (c @ V[:, :k]) @ V[:, :k].T
        out = out / out.norm(dim=1, keepdim=True).clamp(min=1e-9)
        return out[0] if single else out
    def xform_delta(d, L, setting):
        if setting == "raw":
            out = d
        else:
            k = 64 if setting == "pc64" else 16
            mean, V = trans[L]
            out = d - (d @ V[:, :k]) @ V[:, :k].T
        return out / out.norm().clamp(min=1e-9)
    lib_x = {(L, s): xform(pool[L], L, s) for L in LAYERS for s in ("raw", "pc64", "pc16")}
    def bracket(m):
        ids = m["ids"]; p = m["pos"]
        return tok.decode(ids[:p]) + "[" + tok.decode([ids[p]]) + "]" + tok.decode(ids[p+1:])
    def top_list(q, L, setting, n):
        sims = lib_x[(L, setting)] @ q
        top = T.topk(sims, n)
        return [dict(cosine=sim, piece=meta[i]["piece"], label=meta[i]["label"],
                     position=meta[i]["pos"], text=meta[i]["text"],
                     bracketed=bracket(meta[i]))
                for sim, i in zip(top.values.tolist(), top.indices.tolist())]
    def lens(hvec):
        with T.no_grad():
            h = ln_f(hvec.to(dev).to(T.float16).unsqueeze(0))[0].float().cpu()
        logits = lm_w @ h
        top = T.topk(logits, 5)
        return [dict(token=tok.decode([i]), token_id=i, logit=v)
                for v, i in zip(top.values.tolist(), top.indices.tolist())]
    lines = ["SME-SEES DELTA RECORDS (R-071): GPT-2 XL fp16, layers [12,24,36,47].",
      "Delta = state(WITH .md) - state(WITHOUT .md); Delta_shuf = state(shuffled .md) - state(WITHOUT).",
      "Shuffled .md: harness permutes decode rows only (fixed seed, derangement), forward rows unchanged.",
      "Positions: (a) last code token, (b) arrow. Library pool only: "
      f"{len(sents)} frozen sentences, {len(meta)} token occurrences.",
      "Delta settings raw|pc16|pc64: unit-normalized; pc removes top-k library PC directions",
      "from Delta, renormalized, NO mean subtraction on Delta. Plain lists raw|pc64 top3.",
      "Logit lens top5 = final layernorm + lm_head at same position/layer (approximation below L47).",
      "Greedy decode response 8 tokens exact per condition. Descriptive counts only; no scoring rule.", ""]
    records = []
    counts = {}
    def bump(key, hit):
        a, b = counts.get(key, (0, 0)); counts[key] = (a + (1 if hit else 0), b + 1)
    for mi, w in enumerate(working):
        pairs = [tuple(p) for p in w["pairs"]]; md = w["md"]
        words = [p[0] for p in pairs]
        rng = random.Random(20261214 + mi)
        while True:
            perm = words[:]; rng.shuffle(perm)
            if all(perm[i] != words[i] for i in range(12)): break
        shuf_map = {pairs[i][1]: perm[i] for i in range(12)}  # code -> shuffled word
        md_shuf = md_of(pairs, [(pairs[i][1], perm[i]) for i in range(12)])
        lines.append(f"######## {w['name']} ########")
        lines.append(f"pairs word->code: {pairs}")
        lines.append(f"shuffle seed={20261214+mi} code->shuffled-word: {shuf_map}")
        lines.append(f"md_exact: {md!r}")
        lines.append(f"md_shuffled_exact: {md_shuf!r}")
        lines.append("prompt template WITH/SHUF: " + repr(DEC.format(w="below") + "\n\n<md>\n\n"
                     + DEC.format(w="above") + "\n<code> ->"))
        lines.append("prompt template WITHOUT: " + repr(DEC.format(w="below") + "\n<code> ->"))
        lines.append("")
        for qw, code in pairs:
            assigned_shuf = shuf_map[code]
            conds = {}
            for cond, mdtxt in [("WITH", md), ("WITHOUT", None), ("SHUF", md_shuf)]:
                prompt = (DEC.format(w="below") + "\n\n" + mdtxt + "\n\n"
                          + DEC.format(w="above") + f"\n{code} ->") if mdtxt else \
                         (DEC.format(w="below") + f"\n{code} ->")
                ids, hs, resp = states(prompt)
                arrow = len(ids) - 1
                nl = max(i for i in range(arrow) if ids[i] == 198)
                code_pos = list(range(nl + 1, arrow))
                conds[cond] = dict(prompt=prompt, ids=ids, hs=hs, resp=resp,
                                   arrow=arrow, code_pos=code_pos)
            rec = dict(md=w["name"], word=qw, code=code, shuffled_word=assigned_shuf,
                       shuffle_seed=20261214 + mi, md_exact=md, md_shuffled_exact=md_shuf,
                       conditions={}, positions={})
            lines.append(f"=== {w['name']} word={qw} code={code} shuffled-word={assigned_shuf} ===")
            for cond in ("WITH", "WITHOUT", "SHUF"):
                c = conds[cond]
                first = c["resp"].split("\n")[0].strip()
                lines.append(f"decode {cond}: response_exact={c['resp']!r} first_line={first!r}")
                rec["conditions"][cond] = dict(prompt_exact=c["prompt"], token_ids=c["ids"],
                    code_positions=c["code_pos"], arrow_position=c["arrow"],
                    decode_response_exact=c["resp"])
                bump(f"decode-says-true {cond}", first.lower().strip(" .") == qw)
                if cond == "SHUF":
                    bump("decode-says-shuffled SHUF", first.lower().strip(" .") == assigned_shuf)
            for pname, poskey in [("code-token", "code_pos"), ("arrow", "arrow")]:
                pos = {cond: (conds[cond]["code_pos"][-1] if pname == "code-token"
                              else conds[cond]["arrow"]) for cond in conds}
                rec["positions"][pname] = {}
                for L in LAYERS:
                    lines.append(f"--- position {pname} layer {L} "
                                 f"(WITH pos={pos['WITH']} token={conds['WITH']['ids'][pos['WITH']]} "
                                 f"{tok.decode([conds['WITH']['ids'][pos['WITH']]])!r}) ---")
                    entry = {}
                    for cond in ("WITH", "WITHOUT", "SHUF"):
                        ll = lens(conds[cond]["hs"][L][pos[cond]])
                        entry[f"lens-{cond}"] = ll
                        lines.append(f"  lens {cond}: " + ", ".join(
                            f"{x['token']!r} {x['logit']:.2f}" for x in ll))
                    for dname, cond, assigned in [("delta-true", "WITH", qw),
                                                  ("delta-shuf", "SHUF", assigned_shuf)]:
                        d = conds[cond]["hs"][L][pos[cond]] - conds["WITHOUT"]["hs"][L][pos["WITHOUT"]]
                        entry[dname + "-norm"] = float(d.norm())
                        lines.append(f"  {dname} norm={float(d.norm()):.3f} assigned={assigned}")
                        for setting in ("raw", "pc16", "pc64"):
                            lst = top_list(xform_delta(d, L, setting), L, setting, 5)
                            entry[f"{dname}-{setting}"] = lst
                            bump(f"{dname} {pname} L{L} {setting} top1=assigned",
                                 lst[0]["label"] == assigned)
                            bump(f"{dname} {pname} L{L} {setting} top5-has-assigned",
                                 any(x["label"] == assigned for x in lst))
                            lines.append(f"  -- {dname} {setting} top5 --")
                            for x in lst:
                                lines.append(f"    {x['cosine']:.4f} [{x['piece']}] label={x['label']} "
                                             f"pos={x['position']} text={x['bracketed']!r}")
                    for cond in ("WITH", "WITHOUT", "SHUF"):
                        for setting in ("raw", "pc64"):
                            lst = top_list(xform(conds[cond]["hs"][L][pos[cond]], L, setting),
                                           L, setting, 3)
                            entry[f"plain-{cond}-{setting}"] = lst
                            lines.append(f"  plain {cond} {setting} top3: " + "; ".join(
                                f"{x['cosine']:.3f} [{x['piece']}] {x['label']}" for x in lst))
                    rec["positions"][pname][str(L)] = entry
            lines.append(""); records.append(rec)
            print(w["name"], qw, "done", flush=True)
    lines.append("######## DESCRIPTIVE COUNTS (facts, not a scoring rule) ########")
    for k in sorted(counts):
        a, b = counts[k]; lines.append(f"{k}: {a}/{b}")
    open(os.path.join(HERE, "SME_SEES_DELTA_TABLES.txt"), "w").write("\n".join(lines) + "\n")
    with open(os.path.join(HERE, "sme_sees_delta_records.json"), "w") as f:
        json.dump(dict(counts={k: list(v) for k, v in counts.items()}, records=records), f, indent=1)
    for k in sorted(counts):
        a, b = counts[k]; print(k, f"{a}/{b}", flush=True)
    print("DONE records=", len(records), flush=True)
if __name__ == "__main__": main()
