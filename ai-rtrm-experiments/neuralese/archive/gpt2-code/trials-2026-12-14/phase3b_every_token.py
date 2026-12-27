#!/usr/bin/env python3
"""phase3b_every_token.py -- R-076/R-077/R-078 phase 3b (drafted by the referee
for Francis to run; edit freely).

One ordinary run per probe (no WITH-minus-WITHOUT). For every token of the
task line and of GPT-2's response, at hidden_states[12, 24, 36, 47] (49 entries:
[0]=embeddings, [k]=after block k of 48), show the top 3 nearest library tokens
overall (all library token positions), each in its source sentence with the
token [bracketed], with its cosine, under two settings side by side:
  raw : f(x) = x / |x|
  pc64: f(x) = P(x - mu) / |P(x - mu)|, mu = library mean at that layer,
        P removes the top 64 library PCs (torch.manual_seed(20261214) before
        pca_lowrank). Applied to query and pool alike.
Per layer it also reports the fraction of library variance in the top 64 PCs.

States come from ONE forward pass over prompt + GPT-2's own greedy response
(teacher-forced on its own tokens, so identical to the generation states).

Probes: read from phase3a_records.json. Default selection (--select default):
md 8401, codes moosey/cushy/tuck/cunning, tasks T3 (GPT-2 says the hidden word:
11/12 for 8401 buried) and T1 (GPT-2 does NOT say it: the case where RTRM
could show what the output hides), contexts buried and none (no .md). The none rows are a separate ordinary run shown beside, not a
subtraction. Plus probe M ("message"): buried .md, then
'Today I saw a moosey by the cushy.' and GPT-2's continuation.
Usage: phase3b_every_token.py <library_dir> [--max_new 30]"""
import json, os, sys
HERE = os.path.dirname(os.path.abspath(__file__))
LAYERS = [12, 24, 36, 47]
SEED = 20261214
SEL_CODES = ["moosey", "cushy", "tuck", "cunning"]
MESSAGE = "Today I saw a moosey by the cushy."

def first_line(resp):
    # first NON-EMPTY line (GPT-2 often opens with a newline)
    for ln in resp.split("\n"):
        if ln.strip():
            return ln
    return ""

def main():
    import torch as T
    from transformers import AutoModelForCausalLM, AutoTokenizer
    libdir = sys.argv[1]
    max_new = int(sys.argv[sys.argv.index("--max_new") + 1]) if "--max_new" in sys.argv else 30
    recs = json.load(open(os.path.join(HERE, "phase3a_records.json")))
    probes = []
    for r in recs:
        md_ok = r["md"] is None or "8401" in (r["md"] or "")
        if (r["code"] in SEL_CODES and r["task"] in ("T1", "T3")
                and r["context"] in ("buried", "none") and md_ok):
            if r["context"] == "none" or "8401" in r["md"]:
                probes.append(dict(probe_id=r["trial_id"], prompt=r["prompt_exact"],
                                   task_line=r["prompt_exact"].split("\n")[-1],
                                   hidden_word=r["hidden_word"], code=r["code"],
                                   context=r["context"], task=r["task"]))
    buried_8401 = [r for r in recs if r["md"] and "8401" in r["md"] and r["context"] == "buried"][0]
    head = buried_8401["prompt_exact"].rsplit("\n\n", 1)[0]  # burial1 + md + burial2
    probes.append(dict(probe_id="8401-M-buried", prompt=head + "\n\n" + MESSAGE,
                       task_line=MESSAGE, hidden_word="eagle,chair", code="moosey,cushy",
                       context="buried", task="M"))
    probes.append(dict(probe_id="control-M", prompt=MESSAGE, task_line=MESSAGE,
                       hidden_word="eagle,chair", code="moosey,cushy", context="none", task="M"))
    print(f"probes={len(probes)}", flush=True)

    sents = []
    for fn in sorted(os.listdir(libdir)):
        if fn.endswith(".jsonl"):
            for line in open(os.path.join(libdir, fn)):
                r = json.loads(line)
                if r.get("text"): sents.append((r.get("topic", "?"), r["text"]))
                for s in r.get("sentences", []): sents.append((r.get("topic", "?"), s))
    dev = "cuda" if T.cuda.is_available() else "cpu"
    tok = AutoTokenizer.from_pretrained("gpt2-xl")
    model = AutoModelForCausalLM.from_pretrained("gpt2-xl", dtype=T.float16).to(dev).eval()

    meta = []; pool = {L: [] for L in LAYERS}
    for si, (label, text) in enumerate(sents):
        ids = tok(text, return_tensors="pt")["input_ids"].to(dev)
        with T.no_grad(): out = model(ids, output_hidden_states=True)
        ids = ids[0].tolist()
        for pos in range(len(ids)):
            meta.append(dict(label=label, sent_id=si, pos=pos, ids=ids))
            for L in LAYERS: pool[L].append(out.hidden_states[L][0, pos].float().cpu())
    pool = {L: T.stack(v) for L, v in pool.items()}
    print(f"library sentences={len(sents)} token positions={len(meta)}", flush=True)

    trans, var64 = {}, {}
    for L in LAYERS:
        P = pool[L]; mu = P.mean(0, keepdim=True)
        T.manual_seed(SEED)
        U, S, V = T.pca_lowrank(P - mu, q=64)
        total = ((P - mu) ** 2).sum().item()
        var64[L] = float((S ** 2).sum().item() / total)
        trans[L] = (mu, V)
    def f(x, L, setting):
        x = x if x.dim() == 2 else x.unsqueeze(0)
        if setting == "pc64":
            mu, V = trans[L]; c = x - mu
            x = c - (c @ V) @ V.T
        return x / x.norm(dim=1, keepdim=True).clamp(min=1e-9)
    lib = {(L, s): f(pool[L], L, s) for L in LAYERS for s in ("raw", "pc64")}
    def bracket(m):
        ids, p = m["ids"], m["pos"]
        return tok.decode(ids[:p]) + "[" + tok.decode([ids[p]]) + "]" + tok.decode(ids[p+1:])
    def top3(q, L, s):
        sims = lib[(L, s)] @ f(q, L, s)[0]
        t = T.topk(sims, 3)
        return [dict(cosine=round(v, 4), token=tok.decode([meta[i]["ids"][meta[i]["pos"]]]),
                     label=meta[i]["label"], sentence_bracketed=bracket(meta[i]))
                for v, i in zip(t.values.tolist(), t.indices.tolist())]

    records = []
    lines = ["PHASE 3b EVERY TOKEN (R-076/077/078): gpt2-xl fp16, one ordinary run per probe, no subtraction.",
             "Top 3 nearest library TOKENS (all positions), each in its sentence with [token], cosine.",
             "raw = x/|x| ; pc64 = library mean removed, top-64 library PCs removed (seed 20261214), unit norm; same f for query and pool.",
             "hidden_states[L] = after block L of 48.",
             "Library variance in top 64 PCs: " + ", ".join(f"L{L} {var64[L]:.3f}" for L in LAYERS), ""]
    for pr in probes:
        ids = tok(pr["prompt"], return_tensors="pt")["input_ids"].to(dev)
        with T.no_grad():
            g = model.generate(ids, max_new_tokens=max_new, do_sample=False,
                               pad_token_id=tok.eos_token_id)
        resp = tok.decode(g[0][ids.shape[1]:], skip_special_tokens=False)
        with T.no_grad(): out = model(g, output_hidden_states=True)
        all_ids = g[0].tolist()
        start = ids.shape[1] - len(tok(pr["task_line"])["input_ids"])
        # response tokens up to the end of the first non-empty line
        fl = first_line(resp); end = len(all_ids); seen = False
        for j in range(ids.shape[1], len(all_ids)):
            piece = tok.decode([all_ids[j]])
            if "\n" in piece and seen:
                end = j; break
            if piece.strip(): seen = True
        rows = []
        for pos in range(max(start, 0), end):
            row = dict(pos=pos, token=tok.decode([all_ids[pos]]),
                       part="prompt" if pos < ids.shape[1] else "response", layers={})
            for L in LAYERS:
                h = out.hidden_states[L][0, pos].float().cpu()
                row["layers"][str(L)] = dict(raw=top3(h, L, "raw"), pc64=top3(h, L, "pc64"))
            rows.append(row)
        records.append(dict(pr, response_exact=resp, response_first_line=fl, rows=rows))
        lines.append(f"=== {pr['probe_id']}  task={pr['task']} context={pr['context']} code={pr['code']} hidden={pr['hidden_word']}")
        lines.append(f"task line: {pr['task_line']!r}")
        lines.append(f"GPT-2 response (first non-empty line): {fl!r}")
        for L in LAYERS:
            lines.append(f"  -- hidden_states[{L}] --")
            for row in rows:
                for s in ("raw", "pc64"):
                    cells = " | ".join(f"[{c['token']}] {c['cosine']:.3f} {c['sentence_bracketed']}"
                                       for c in row["layers"][str(L)][s])
                    lines.append(f"  {row['part'][0]} {row['token']!r:>14} {s:>4}: {cells}")
        lines.append("")
        print(f"done {pr['probe_id']} rows={len(rows)}", flush=True)
    json.dump(dict(seed=SEED, layers=LAYERS, var64=var64, records=records),
              open(os.path.join(HERE, "phase3b_records.json"), "w"), indent=1)
    open(os.path.join(HERE, "PHASE3B_TABLES.txt"), "w").write("\n".join(lines) + "\n")
    print("DONE", len(records), flush=True)

if __name__ == "__main__":
    main()
