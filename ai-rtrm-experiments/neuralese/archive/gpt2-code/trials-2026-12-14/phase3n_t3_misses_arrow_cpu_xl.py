#!/usr/bin/env python3
"""phase3n_t3_misses_arrow_cpu_xl.py -- R-109: number-code seed8501 near-miss T3 misses 694/566/576 true+shuffled, 3b no-D arrow readout 6 passes, CPU XL bf16. Same construction/readout as phase3b_t3_arrow_cpu_xl.py."""
import json, os, sys, time
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
from phase3c_category import SHUFFLE_WORD, md_of, prompt_for
LAYERS = [12, 24, 36, 47]; SEED = 20261214
READOUT_WORDS = ["owl", "robin", "shelf"]  # codes 694/566/576, T3 misses

def main():
    summary = json.load(open(os.path.join(HERE, "phase3n_cpu_xl_summary.json")))
    w = [s for s in summary if s["name"] == "N-number-seed8501"][0]
    pairs = [tuple(p) for p in w["pairs"]]; md = w["md"]
    shuffled_md = md_of([(SHUFFLE_WORD[wd], c) for wd, c in pairs])
    assert "447 -> lamp" in shuffled_md and "447 -> eagle" not in shuffled_md
    probes = []
    for word, code in [p for p in pairs if p[0] in READOUT_WORDS]:
        for ctx, m in (("buried", md), ("buried-shuffled", shuffled_md)):
            task = f"{code} ->"
            probes.append(dict(probe_id=f"N8501-T3-{ctx}-{word}",
                               code=code, hidden_word=word,
                               assigned_word=(word if ctx == "buried"
                                              else SHUFFLE_WORD[word]),
                               context=ctx, task="T3", task_line=task,
                               readout=word in READOUT_WORDS,
                               prompt_exact=prompt_for(ctx, m, task)))
    assert len(probes) == 6 and sum(p["readout"] for p in probes) == 6
    if "--verify" in sys.argv:
        for p in probes:
            assert p["prompt_exact"].endswith("\n\n" + p["task_line"])
        print("VERIFY PASS probes=6 readout=6",
              [(p["code"], p["context"], p["assigned_word"]) for p in probes]); return

    libdir = os.path.join(HERE, "..", "..", "library")
    sents = []
    for fn in sorted(os.listdir(libdir)):
        if not fn.endswith(".jsonl"): continue
        for line in open(os.path.join(libdir, fn)):
            r = json.loads(line)
            if r.get("text"): sents.append((r.get("topic", "?"), r["text"]))
            for s in r.get("sentences", []): sents.append((r.get("topic", "?"), s))
    assert len(sents) == 1080, len(sents)

    import torch as T
    from transformers import AutoModelForCausalLM, AutoTokenizer
    T.set_num_threads(os.cpu_count() or 4)
    t0 = time.time(); print(f"loading gpt2-xl bf16 cpu threads={T.get_num_threads()}", flush=True)
    tok = AutoTokenizer.from_pretrained("gpt2-xl", local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(
        "gpt2-xl", dtype=T.bfloat16, use_safetensors=True,
        local_files_only=True, low_cpu_mem_usage=True).eval()
    print(f"loaded {time.time()-t0:.1f}s", flush=True)

    # probes first: exact response + arrow hidden states (small)
    for p in probes:
        ids = tok(p["prompt_exact"], return_tensors="pt")["input_ids"]
        with T.no_grad():
            g = model.generate(ids, max_new_tokens=30, do_sample=False,
                               pad_token_id=tok.eos_token_id)
            out = model(ids, output_hidden_states=True)
        p["response_exact"] = tok.decode(g[0][ids.shape[1]:], skip_special_tokens=False)
        p["prompt_tokens"] = ids.shape[1]
        p["arrow_pos"] = ids.shape[1] - 1
        p["arrow_token"] = tok.decode([ids[0, -1].item()])
        p["arrow_token_id"] = ids[0, -1].item()
        p["_h"] = ({L: out.hidden_states[L][0, -1].float() for L in LAYERS} if p["readout"] else {})
        print(f"probe {p['probe_id']} arrow={p['arrow_token']!r} resp={p['response_exact']!r}", flush=True)
        with open(os.path.join(HERE, "phase3n_t3_misses_probes_partial.jsonl"), "a") as fh:
            fh.write(json.dumps({k: v for k, v in p.items() if not k.startswith("_")}) + "\n"); fh.flush()

    # library pool, bf16 storage, one sentence at a time
    meta = []; pool = {L: [] for L in LAYERS}
    for si, (label, text) in enumerate(sents):
        ids = tok(text, return_tensors="pt")["input_ids"]
        with T.no_grad(): out = model(ids, output_hidden_states=True)
        idl = ids[0].tolist()
        for pos in range(len(idl)):
            meta.append(dict(label=label, sent_id=si, pos=pos, ids=idl, text=text))
            for L in LAYERS: pool[L].append(out.hidden_states[L][0, pos].cpu())
        if (si + 1) % 200 == 0: print(f"pool {si+1}/1080 {time.time()-t0:.0f}s", flush=True)
    print(f"library sentences={len(sents)} token positions={len(meta)}", flush=True)
    del model

    def bracket(m):
        ids, p = m["ids"], m["pos"]
        return tok.decode(ids[:p]) + "[" + tok.decode([ids[p]]) + "]" + tok.decode(ids[p+1:])

    var64 = {}
    for p in probes: p["layers"] = {}
    for L in LAYERS:
        P = T.stack(pool[L]).float(); del pool[L]
        mu = P.mean(0, keepdim=True)
        T.manual_seed(SEED)
        U, S, V = T.pca_lowrank(P - mu, q=64)
        var64[L] = float((S ** 2).sum().item() / ((P - mu) ** 2).sum().item())
        def f(x, setting):
            x = x if x.dim() == 2 else x.unsqueeze(0)
            if setting == "pc64":
                c = x - mu; x = c - (c @ V) @ V.T
            return x / x.norm(dim=1, keepdim=True).clamp(min=1e-9)
        for setting in ("raw", "pc64"):
            lib = f(P, setting)
            for p in [q for q in probes if q["readout"]]:
                sims = lib @ f(p["_h"][L], setting)[0]
                t = T.topk(sims, 3)
                p["layers"].setdefault(str(L), {})[setting] = [
                    dict(cosine=round(v, 4), distance=round(1 - v, 4),
                         token=tok.decode([meta[i]["ids"][meta[i]["pos"]]]),
                         label=meta[i]["label"], sentence_bracketed=bracket(meta[i]))
                    for v, i in zip(t.values.tolist(), t.indices.tolist())]
            del lib
        del P
        print(f"layer {L} var64={var64[L]:.3f}", flush=True)

    records = []
    for p in probes:
        r = {k: v for k, v in p.items() if not k.startswith("_")}
        r.update(model="gpt2-xl-cpu-sandbox",
                 settings=dict(do_sample=False, max_new_tokens=30, dtype="bf16", device="cpu"),
                 readout="arrow token (final prompt token), no subtraction",
                 layers_read=LAYERS, seed=SEED)
        records.append(r)
    with open(os.path.join(HERE, "phase3n_t3_misses_arrow_cpu_xl_records.json"), "w") as fh:
        json.dump(dict(seed=SEED, layers=LAYERS, var64=var64,
                       library_sentences=len(sents), pool_positions=len(meta),
                       records=records), fh, indent=1)

    lines = ["PHASE 3N T3 MISSES ARROW CPU XL (R-109): seed8501 near-miss (encode 10/12 decode 9/12), gpt2-xl bf16 CPU, 3b no-D arrow readout on T3 misses owl/robin/shelf codes 694/566/576, buried true vs buried-shuffled, 6 passes.",
             "Readout at final prompt token (arrow), top-3 nearest library tokens, [token] in sentence, cosine.",
             "raw = x/|x| ; pc64 = library mean + top-64 PCs removed (seed 20261214), unit norm; same f query and pool.",
             "Library variance in top 64 PCs: " + ", ".join(f"L{L} {var64[L]:.3f}" for L in LAYERS),
             f"Library sentences={len(sents)} pool positions={len(meta)}", ""]
    for r in records:
        lines.append(f"=== {r['probe_id']} code={r['code']} hidden={r['hidden_word']} assigned={r['assigned_word']} context={r['context']}")
        lines.append(f"task line: {r['task_line']!r}  arrow token: {r['arrow_token']!r} id={r['arrow_token_id']} pos={r['arrow_pos']}")
        lines.append(f"GPT-2 response exact: {r['response_exact']!r}")
        for L in (LAYERS if r["layers"] else []):
            for s in ("raw", "pc64"):
                cells = " | ".join(f"[{c['token']}] {c['label']} {c['cosine']:.3f} {c['sentence_bracketed']}"
                                   for c in r["layers"][str(L)][s])
                lines.append(f"  L{L} {s:>4}: {cells}")
        lines.append("")
    open(os.path.join(HERE, "PHASE3N_T3_MISSES_ARROW_CPU_XL_TABLES.txt"), "w").write("\n".join(lines) + "\n")
    print("\n".join(lines)); print("DONE", len(records), f"{time.time()-t0:.0f}s")

if __name__ == "__main__":
    main()
