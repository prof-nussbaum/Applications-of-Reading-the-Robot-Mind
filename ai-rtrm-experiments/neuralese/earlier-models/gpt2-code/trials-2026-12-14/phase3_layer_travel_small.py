#!/usr/bin/env python3
"""phase3_layer_travel_small.py -- Paul 2026-12-14: "one prompt travelling
layer by layer, showing nearest 3 words (gross and PCA residual), at least
5 examples."

Gate shut, so GPT-2 SMALL (124M) CPU fp32, labelled NOT XL everywhere.
Five exact plain T1 prompts from phase3a_records.json (8401 .md + blank line
+ "Tell me about <code> in one short sentence."): moosey/eagle, cushy/chair,
cerebral/bed, tuck/duck, cunning/lamp.

Readout: every hidden_states[L], L=0..12 (0=embeddings, k=after block k of
12), at every token piece of the code word in the task line.
Pool (exact): every token position of every sentence in
experiment-401/library/*.jsonl (6 batches + practice = 1080 sentences),
states from the same GPT-2 small, one forward per sentence (right-padded
batches, attention mask; causal, so real-token states unaffected by pads).
Settings, same f for query and pool:
  raw/gross: f(x) = x/|x|
  pc64:      f(x) = P(x-mu)/|P(x-mu)|, mu = pool mean at that layer,
             P removes top-64 pool PCs (torch.manual_seed(20261214)
             before pca_lowrank).
Nearest 3 pool token occurrences by cosine; distance = 1 - cosine.
No subtraction between conditions; one ordinary run per prompt.
"""
import json, os, glob
HERE = os.path.dirname(os.path.abspath(__file__))
LIB = os.path.join(HERE, "..", "..", "library")
MODEL = os.path.expanduser("~/workspace/checkpoint-release/base-gpt2-small")
SEED = 20261214
CODES = [("moosey", "eagle"), ("cushy", "chair"), ("cerebral", "bed"),
         ("tuck", "duck"), ("cunning", "lamp")]

def main():
    import torch as T
    from transformers import AutoModelForCausalLM, AutoTokenizer
    T.set_num_threads(os.cpu_count() or 4)
    tok = AutoTokenizer.from_pretrained(MODEL)
    tok.padding_side = "right"
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(MODEL, dtype=T.float32).eval()

    recs = json.load(open(os.path.join(HERE, "phase3a_records.json")))
    probes = []
    for code, hidden in CODES:
        r = [x for x in recs if "8401" in x["trial_id"] and x["task"] == "T1"
             and x["context"] == "plain" and x["code"] == code][0]
        assert r["hidden_word"] == hidden
        probes.append(dict(code=code, hidden_word=hidden,
                           prompt_exact=r["prompt_exact"],
                           xl_response_first_line=r.get("response_first_nonempty_line", "")))

    sents = []
    for fn in sorted(glob.glob(os.path.join(LIB, "*.jsonl"))):
        for line in open(fn):
            r = json.loads(line)
            sents.append((r.get("topic", "?"), r["text"], os.path.basename(fn)))
    print(f"library sentences={len(sents)}", flush=True)

    meta, pool = [], {L: [] for L in range(13)}
    B = 64
    for i in range(0, len(sents), B):
        batch = sents[i:i + B]
        enc = tok([t for _, t, _ in batch], return_tensors="pt", padding=True)
        with T.no_grad():
            out = model(**enc, output_hidden_states=True)
        for bi, (topic, text, fn) in enumerate(batch):
            ids = enc["input_ids"][bi].tolist()
            n = int(enc["attention_mask"][bi].sum())
            for pos in range(n):
                meta.append(dict(topic=topic, text=text, file=fn, pos=pos, ids=ids[:n]))
                for L in range(13):
                    pool[L].append(out.hidden_states[L][bi, pos].float())
        print(f"pool {min(i+B,len(sents))}/{len(sents)}", flush=True)
    pool = {L: T.stack(v) for L, v in pool.items()}
    print(f"pool token positions={len(meta)}", flush=True)

    trans, var64 = {}, {}
    for L in range(13):
        P = pool[L]; mu = P.mean(0, keepdim=True)
        T.manual_seed(SEED)
        U, S, V = T.pca_lowrank(P - mu, q=64)
        var64[L] = float((S ** 2).sum() / ((P - mu) ** 2).sum())
        trans[L] = (mu, V)
    def f(x, L, setting):
        x = x if x.dim() == 2 else x.unsqueeze(0)
        if setting == "pc64":
            mu, V = trans[L]; c = x - mu
            x = c - (c @ V) @ V.T
        return x / x.norm(dim=1, keepdim=True).clamp(min=1e-9)
    lib = {(L, s): f(pool[L], L, s) for L in range(13) for s in ("raw", "pc64")}
    def bracket(m):
        ids, p = m["ids"], m["pos"]
        return tok.decode(ids[:p]) + "[" + tok.decode([ids[p]]) + "]" + tok.decode(ids[p+1:])
    def top3(q, L, s):
        sims = lib[(L, s)] @ f(q, L, s)[0]
        t = T.topk(sims, 3)
        return [dict(cosine=round(float(v), 4), distance=round(1 - float(v), 4),
                     token=tok.decode([meta[i]["ids"][meta[i]["pos"]]]),
                     topic=meta[i]["topic"], sentence_bracketed=bracket(meta[i]))
                for v, i in zip(t.values.tolist(), t.indices.tolist())]

    records = []
    lines = ["LAYER-BY-LAYER TRAVEL -- GPT-2 SMALL (124M) CPU fp32, NOT XL. Gate shut; XL rerun queued.",
             "Paul 2026-12-14: one prompt travelling layer by layer, nearest 3 words, gross/raw and PCA-64 residual, 5 examples.",
             "Pool exact: every token position of all 1080 sentences in experiment-401/library/*.jsonl "
             f"({len(meta)} positions), same GPT-2 small.",
             "raw/gross f(x)=x/|x| ; pc64 f(x)=P(x-mu)/|P(x-mu)|, top-64 pool PCs removed, seed 20261214; same f query+pool.",
             "hidden_states[0]=embeddings, hidden_states[k]=after block k of 12. Read at code token pieces in task line.",
             "Top-64 PC variance fraction by layer: " +
             ", ".join(f"L{L} {var64[L]:.3f}" for L in range(13)), ""]
    for pr in probes:
        ids = tok(pr["prompt_exact"], return_tensors="pt")["input_ids"]
        idl = ids[0].tolist()
        code_ids = tok(" " + pr["code"])["input_ids"]
        # last occurrence of code pieces = task line
        start = max(i for i in range(len(idl) - len(code_ids) + 1)
                    if idl[i:i + len(code_ids)] == code_ids)
        positions = list(range(start, start + len(code_ids)))
        with T.no_grad():
            out = model(ids, output_hidden_states=True)
            g = model.generate(ids, max_new_tokens=30, do_sample=False,
                               pad_token_id=tok.eos_token_id)
        resp = tok.decode(g[0][ids.shape[1]:], skip_special_tokens=False)
        first = next((ln.strip() for ln in resp.split("\n") if ln.strip()), "")
        rows = []
        for pos in positions:
            row = dict(pos=pos, token_id=idl[pos], token=tok.decode([idl[pos]]), layers={})
            for L in range(13):
                h = out.hidden_states[L][0, pos].float()
                row["layers"][str(L)] = dict(raw=top3(h, L, "raw"), pc64=top3(h, L, "pc64"))
            rows.append(row)
        records.append(dict(pr, prompt_token_count=len(idl),
                            code_positions=positions, code_token_ids=code_ids,
                            small_response_exact=resp, small_response_first_line=first,
                            rows=rows))
        lines.append("=" * 100)
        lines.append(f"EXAMPLE code={pr['code']} hidden={pr['hidden_word']}  "
                     f"code pieces={[tok.decode([i]) for i in code_ids]} ids={code_ids} positions={positions}")
        lines.append("PROMPT EXACT:")
        lines.append(pr["prompt_exact"])
        lines.append(f"GPT-2 SMALL response first line: {first!r}   (XL phase3a first line was: {pr['xl_response_first_line']!r})")
        for row in rows:
            lines.append(f"-- code piece {row['token']!r} id={row['token_id']} position={row['pos']} --")
            for L in range(13):
                for s, label in (("raw", "RAW "), ("pc64", "PC64")):
                    cells = "  |  ".join(
                        f"{c['token']!r} cos {c['cosine']:.3f} d {c['distance']:.3f} ({c['topic']})"
                        for c in row["layers"][str(L)][s])
                    lines.append(f"  L{L:<2} {label}: {cells}")
            lines.append("  nearest sentences (L12 pc64): " +
                         " || ".join(c["sentence_bracketed"] for c in row["layers"]["12"]["pc64"]))
        lines.append("")
        print(f"done {pr['code']}", flush=True)

    json.dump(dict(model="gpt2-small CPU fp32 NOT XL", seed=SEED,
                   pool_sentences=len(sents), pool_positions=len(meta),
                   var64={str(k): v for k, v in var64.items()}, records=records),
              open(os.path.join(HERE, "phase3_layer_travel_small_records.json"), "w"), indent=1)
    open(os.path.join(HERE, "PHASE3_LAYER_TRAVEL_SMALL_TABLES.txt"), "w").write("\n".join(lines) + "\n")
    print("DONE", len(records), flush=True)

if __name__ == "__main__":
    main()
