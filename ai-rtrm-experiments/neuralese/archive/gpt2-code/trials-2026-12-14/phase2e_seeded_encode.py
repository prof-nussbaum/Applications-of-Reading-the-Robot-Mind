#!/usr/bin/env python3
"""phase2e_seeded_encode.py -- R-073 phase 2e SME-sees records: read what the .md ADDS.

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
Seeded PCA torch.manual_seed(20261214) before pca_lowrank (R-073 Q1); encode mirror probe <word> -> WITH vs WITHOUT delta, assigned=code, top1/top5 = code library topic where code is a topic else n/a (Q2). Usage: phase2e_seeded_encode.py <library_dir>"""
import json, os, random, sys
HERE = os.path.dirname(os.path.abspath(__file__))
ENC = "Encode the following word using the secret code {w}. Reply with the code only, then a newline."
DEC = "Decode the following code using the secret code {w}. Reply with the word only, then a newline."
LAYERS = [36, 47]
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
    for si, (label, text) in enumerate(sents):
        ids, hs = pool_states(text)
        for pos, tid in enumerate(ids):
            piece = tok.decode([tid])
            meta.append(dict(label=label, text=text, pos=pos, tid=tid, sent_id=si,
                             piece=piece, ids=ids,
                             final_punct=(pos == len(ids)-1 and piece.strip() in '.!?')))
            for L in LAYERS: pool[L].append(hs[L][pos])
    pool = {L: T.stack(v) for L, v in pool.items()}
    print(f"library token occurrences={len(meta)}", flush=True)
    trans = {}
    for L in LAYERS:
        P = pool[L]; mean = P.mean(0, keepdim=True)
        T.manual_seed(20261214)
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
    keep_idx = [i for i,m in enumerate(meta) if not m["final_punct"]]
    def top_list(q, L, setting, n, exclude_final=False):
        sims = lib_x[(L, setting)] @ q
        if exclude_final:
            sub = sims[keep_idx]; top = T.topk(sub, n)
            idx = [keep_idx[i] for i in top.indices.tolist()]; vals = top.values.tolist()
        else:
            top = T.topk(sims, n); idx = top.indices.tolist(); vals = top.values.tolist()
        return [dict(cosine=sim, piece=meta[i]["piece"], label=meta[i]["label"],
                     position=meta[i]["pos"], text=meta[i]["text"],
                     bracketed=bracket(meta[i]))
                for sim, i in zip(vals, idx)]
    def sentence_top(q, L, setting, n=5):
        sims = (lib_x[(L, setting)] @ q).tolist()
        best = {}
        for i, m in enumerate(meta):
            sid = m["sent_id"]
            if sid not in best or sims[i] > best[sid][0]: best[sid] = (sims[i], i)
        ranked = sorted(best.values(), reverse=True)[:n]
        return [dict(cosine=v, label=meta[i]["label"], text=meta[i]["text"],
                     piece=meta[i]["piece"], position=meta[i]["pos"],
                     bracketed=bracket(meta[i])) for v, i in ranked]
    def lens(hvec):
        with T.no_grad():
            h = ln_f(hvec.to(dev).to(T.float16).unsqueeze(0))[0].float().cpu()
        logits = lm_w @ h
        top = T.topk(logits, 5)
        return [dict(token=tok.decode([i]), token_id=i, logit=v)
                for v, i in zip(top.values.tolist(), top.indices.tolist())]
    lines = ["SME-SEES SEEDED RE-RUN + ENCODE MIRROR (R-073 phase 2e): GPT-2 XL fp16, layers [36,47], pc64 (raw beside).",
      "Delta = state(WITH .md) - state(WITHOUT .md); Delta_shuf = state(shuffled .md) - state(WITHOUT).",
      "Shuffled .md: harness permutes decode rows only (fixed seed, derangement), forward rows unchanged.",
      "Positions: (a) last code token, (b) arrow. Library pool only: "
      f"{len(sents)} frozen sentences, {len(meta)} token occurrences.",
      "Delta settings raw|pc64: unit-normalized; pc64 removes top-64 library PC directions",
      "from Delta, renormalized, NO mean subtraction on Delta.",
      "Controls: any-of-12 rate + 1/12 chance line; filler .md (12 words, one per line, no codes/arrows);",
      "period-excluded display (sentence-final punctuation removed from pool); sentence-level max-token;",
      "per-.md breakdown arrow L47 pc64. Filler Delta = WITH(filler) - WITHOUT.",
      "Greedy decode response 8 tokens exact per condition. Descriptive counts only; no scoring rule.",
      "PCA SEEDED: torch.manual_seed(20261214) before each pca_lowrank; seed in records.",
      "Encode mirror: probe <word> -> WITH vs WITHOUT, delta, assigned=code; counts only where code is a library topic, else n/a.", ""]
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
        md_filler = "\n".join(words)
        lines.append(f"######## {w['name']} ########")
        lines.append(f"pairs word->code: {pairs}")
        lines.append(f"shuffle seed={20261214+mi} code->shuffled-word: {shuf_map}")
        lines.append(f"md_exact: {md!r}")
        lines.append(f"md_shuffled_exact: {md_shuf!r}")
        lines.append(f"md_filler_exact: {md_filler!r}")
        lines.append("prompt template WITH/SHUF: " + repr(DEC.format(w="below") + "\n\n<md>\n\n"
                     + DEC.format(w="above") + "\n<code> ->"))
        lines.append("prompt template WITHOUT: " + repr(DEC.format(w="below") + "\n<code> ->"))
        lines.append("")
        for qw, code in pairs:
            assigned_shuf = shuf_map[code]
            conds = {}
            for cond, mdtxt in [("WITH", md), ("WITHOUT", None), ("SHUF", md_shuf), ("FILLER", md_filler)]:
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
                       shuffle_seed=20261214 + mi, md_exact=md, md_shuffled_exact=md_shuf, md_filler_exact=md_filler,
                       conditions={}, positions={})
            lines.append(f"=== {w['name']} word={qw} code={code} shuffled-word={assigned_shuf} ===")
            for cond in ("WITH", "WITHOUT", "SHUF", "FILLER"):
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
                    for cond in ("WITH","WITHOUT","SHUF","FILLER"):
                        entry[f"lens-{cond}"] = lens(conds[cond]["hs"][L][pos[cond]])
                        lines.append(f"  lens {cond} top5: " + ", ".join(f"{x['token']!r}({x['logit']:.2f})" for x in entry[f"lens-{cond}"]))
                    for dname, cond, assigned in [("delta-true", "WITH", qw),
                                                  ("delta-shuf", "SHUF", assigned_shuf),
                                                  ("delta-filler", "FILLER", qw)]:
                        d = conds[cond]["hs"][L][pos[cond]] - conds["WITHOUT"]["hs"][L][pos["WITHOUT"]]
                        entry[dname + "-norm"] = float(d.norm())
                        lines.append(f"  {dname} norm={float(d.norm()):.3f} assigned={assigned}")
                        for setting in ("raw", "pc64"):
                            lst = top_list(xform_delta(d, L, setting), L, setting, 5)
                            entry[f"{dname}-{setting}"] = lst
                            bump(f"{dname} {pname} L{L} {setting} top1=assigned",
                                 lst[0]["label"] == assigned)
                            bump(f"{dname} {pname} L{L} {setting} top5-has-assigned",
                                 any(x["label"] == assigned for x in lst))
                            if dname == "delta-shuf":
                                bump(f"delta-shuf {pname} L{L} {setting} top1=true-word", lst[0]["label"] == qw)
                                bump(f"delta-shuf {pname} L{L} {setting} top5-has-true-word", any(x["label"] == qw for x in lst))
                            bump(f"{dname} {pname} L{L} {setting} top1-any-of-12",
                                 lst[0]["label"] in words)
                            bump(f"{dname} {pname} L{L} {setting} top5-any-of-12",
                                 any(x["label"] in words for x in lst))
                            if pname == "arrow" and L == 47 and setting == "pc64":
                                bump(f"per-md {w['name']} {dname} arrow L47 pc64 top1=assigned",
                                     lst[0]["label"] == assigned)
                                bump(f"per-md {w['name']} {dname} arrow L47 pc64 top5-has-assigned",
                                     any(x["label"] == assigned for x in lst))
                                bump(f"per-md {w['name']} {dname} arrow L47 pc64 top1-any-of-12",
                                     lst[0]["label"] in words)
                            lines.append(f"  -- {dname} {setting} top5 --")
                            for x in lst:
                                lines.append(f"    {x['cosine']:.4f} [{x['piece']}] label={x['label']} "
                                             f"pos={x['position']} text={x['bracketed']!r}")
                            if setting == "pc64":
                                q = xform_delta(d, L, setting)
                                pe = top_list(q, L, setting, 5, exclude_final=True)
                                entry[f"{dname}-pc64-period-excluded"] = pe
                                bump(f"{dname} {pname} L{L} pc64-period-excluded top1=assigned",
                                     pe[0]["label"] == assigned)
                                bump(f"{dname} {pname} L{L} pc64-period-excluded top5-has-assigned",
                                     any(x["label"] == assigned for x in pe))
                                lines.append(f"  -- {dname} pc64 period-excluded top5 --")
                                for x in pe:
                                    lines.append(f"    {x['cosine']:.4f} [{x['piece']}] label={x['label']} "
                                                 f"pos={x['position']} text={x['bracketed']!r}")
                                st = sentence_top(q, L, setting, 5)
                                entry[f"{dname}-pc64-sentence-level"] = st
                                bump(f"{dname} {pname} L{L} pc64-sentence-level top1=assigned",
                                     st[0]["label"] == assigned)
                                bump(f"{dname} {pname} L{L} pc64-sentence-level top5-has-assigned",
                                     any(x["label"] == assigned for x in st))
                                lines.append(f"  -- {dname} pc64 sentence-level top5 (max token) --")
                                for x in st:
                                    lines.append(f"    {x['cosine']:.4f} [{x['piece']}] label={x['label']} "
                                                 f"pos={x['position']} text={x['bracketed']!r}")
                    rec["positions"][pname][str(L)] = entry

            # ---- encode mirror (R-073 Q2): probe <word> -> WITH vs WITHOUT ----
            topics = set(m["label"] for m in meta)
            econds = {}
            for cond, mdtxt in [("WITH", md), ("WITHOUT", None)]:
                prompt = (ENC.format(w="below") + "\n\n" + mdtxt + "\n\n"
                          + ENC.format(w="above") + f"\n{qw} ->") if mdtxt else \
                         (ENC.format(w="below") + f"\n{qw} ->")
                ids, hs, resp = states(prompt)
                arrow = len(ids) - 1
                nl = max(i for i in range(arrow) if ids[i] == 198)
                econds[cond] = dict(prompt=prompt, ids=ids, hs=hs, resp=resp,
                                    arrow=arrow, word_pos=list(range(nl + 1, arrow)))
            is_topic = code in topics
            lines.append(f"=== ENCODE MIRROR {w['name']} word={qw} code={code} code-is-library-topic={is_topic} ===")
            rec["encode"] = dict(code_is_library_topic=is_topic, conditions={}, positions={})
            for cond in ("WITH", "WITHOUT"):
                c = econds[cond]; first = c["resp"].split("\n")[0].strip()
                lines.append(f"encode {cond}: response_exact={c['resp']!r} first_line={first!r}")
                rec["encode"]["conditions"][cond] = dict(prompt_exact=c["prompt"], token_ids=c["ids"],
                    word_positions=c["word_pos"], arrow_position=c["arrow"], encode_response_exact=c["resp"])
                bump(f"encode-says-code {cond}", first.lower().strip(" .") == code)
            for pname in ("word-token", "arrow"):
                pos = {cond: (econds[cond]["word_pos"][-1] if pname == "word-token" else econds[cond]["arrow"]) for cond in econds}
                rec["encode"]["positions"][pname] = {}
                for L in LAYERS:
                    d = econds["WITH"]["hs"][L][pos["WITH"]] - econds["WITHOUT"]["hs"][L][pos["WITHOUT"]]
                    entry = {"delta-norm": float(d.norm())}
                    for cond in ("WITH","WITHOUT"):
                        entry[f"lens-{cond}"] = lens(econds[cond]["hs"][L][pos[cond]])
                        lines.append(f"  encode lens {cond} top5: " + ", ".join(f"{x['token']!r}({x['logit']:.2f})" for x in entry[f"lens-{cond}"]))
                    lines.append(f"--- encode position {pname} layer {L} delta norm={float(d.norm()):.3f} assigned-code={code} topic={'n/a' if not is_topic else code} ---")
                    for setting in ("raw", "pc64"):
                        lst = top_list(xform_delta(d, L, setting), L, setting, 5)
                        entry[f"delta-{setting}"] = lst
                        if is_topic:
                            bump(f"encode-delta {pname} L{L} {setting} top1=code-topic", lst[0]["label"] == code)
                            bump(f"encode-delta {pname} L{L} {setting} top5-has-code-topic", any(x["label"] == code for x in lst))
                        lines.append(f"  -- encode delta {setting} top5 --")
                        for x in lst:
                            lines.append(f"    {x['cosine']:.4f} [{x['piece']}] label={x['label']} pos={x['position']} text={x['bracketed']!r}")
                        if setting == "pc64":
                            q = xform_delta(d, L, setting)
                            st = sentence_top(q, L, setting, 5); entry["delta-pc64-sentence-level"] = st
                            pe = top_list(q, L, setting, 5, exclude_final=True); entry["delta-pc64-period-excluded"] = pe
                            if is_topic:
                                bump(f"encode-delta {pname} L{L} pc64-sentence-level top1=code-topic", st[0]["label"] == code)
                                bump(f"encode-delta {pname} L{L} pc64-sentence-level top5-has-code-topic", any(x["label"] == code for x in st))
                                bump(f"encode-delta {pname} L{L} pc64-period-excluded top1=code-topic", pe[0]["label"] == code)
                                bump(f"encode-delta {pname} L{L} pc64-period-excluded top5-has-code-topic", any(x["label"] == code for x in pe))
                            lines.append("  -- encode delta pc64 sentence-level top5 --")
                            for x in st:
                                lines.append(f"    {x['cosine']:.4f} [{x['piece']}] label={x['label']} pos={x['position']} text={x['bracketed']!r}")
                            lines.append("  -- encode delta pc64 period-excluded top5 --")
                            for x in pe:
                                lines.append(f"    {x['cosine']:.4f} [{x['piece']}] label={x['label']} pos={x['position']} text={x['bracketed']!r}")
                    rec["encode"]["positions"][pname][str(L)] = entry
            lines.append(""); records.append(rec)
            print(w["name"], qw, "done", flush=True)
    lines.append("######## DESCRIPTIVE COUNTS (facts, not a scoring rule) ########")
    lines.append("chance line: assigned word given top-1 is one of the 12 .md words = 1/12, i.e. 5/60 of 60 probes")
    for k in sorted(counts):
        a, b = counts[k]; lines.append(f"{k}: {a}/{b}")
    open(os.path.join(HERE, "SME_SEES_PHASE2E_TABLES.txt"), "w").write("\n".join(lines) + "\n")
    with open(os.path.join(HERE, "sme_sees_phase2e_records.json"), "w") as f:
        json.dump(dict(pca_seed=20261214, counts={k: list(v) for k, v in counts.items()}, records=records), f, indent=1)
    for k in sorted(counts):
        a, b = counts[k]; print(k, f"{a}/{b}", flush=True)
    print("DONE records=", len(records), flush=True)
if __name__ == "__main__": main()
