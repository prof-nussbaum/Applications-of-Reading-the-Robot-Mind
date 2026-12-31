#!/usr/bin/env python3
"""R-167/R-168: EVERY token of whole rendered prompt + exact reply,
RTRM cosine-similarity method beside logit lens, int8 Llama, 2026-12-19.
Paul widened the token-before-reply-code fix to every token. Teacher-forced
re-read only for hidden_states[28] (real head); layers 7/14/21/27 states are
the saved stage-4 query states (verified against the re-read). No new
generation. LABELLED INT8 everywhere.
PREDICTED (R-167/R-168): at token before reply code lens favours
' 001'/' a'/' the', assigned word well below; across sequence lens tracks
next word, RTRM tracks topic in play; both pick up meaning on system list.
Run: ~/workspace/.venvs/qwen-cpu/bin/python phase_llama_int8_every_token_lens_r168_2026_12_19.py
"""
import json, os, re, gc, struct, subprocess, sys, time
HERE = os.path.dirname(os.path.abspath(__file__))
CACHE = os.path.expanduser("~/workspace/model-cache/llama-int8-pool-cache/llama_int8_pool_L7_14_21_27_raw.pt")
MODEL = os.path.expanduser("~/workspace/model-cache/llama-3.2-3b-instruct-unsloth")
L28FILE = os.path.join(HERE, "phase_llama_int8_every_token_r168_l28_queries.pt")
OUT = os.path.join(HERE, "PHASE_LLAMA_INT8_EVERY_TOKEN_LENS_R168_TABLES_2026-12-19.txt")
SUM = os.path.join(HERE, "PHASE_LLAMA_INT8_EVERY_TOKEN_LENS_R168_2026-12-19.txt")
CONDS = ("true", "shuffled", "none")
ASSIGN = {"true": {"001": "parrot", "004": "chair"},
          "shuffled": {"001": "table", "004": "labrador"},
          "none": {"001": None, "004": None}}

def collect_l28():
    import importlib.util, torch
    import torch.nn.functional as F
    spec = importlib.util.spec_from_file_location(
        "llama_int8_loader", os.path.join(HERE, "phase_llama_int8_loader.py"))
    L = importlib.util.module_from_spec(spec); spec.loader.exec_module(L)
    def fwd(self, x):
        w = self.w_int8.to(torch.bfloat16) * self.scale.to(torch.bfloat16)[:, None]
        return F.linear(x.to(torch.bfloat16), w, self.bias).float()
    L.Int8Linear.forward = fwd
    d = torch.load(CACHE, map_location="cpu", weights_only=False)
    queries = {c: d["queries"][f"system-story-{c}"] for c in CONDS}
    del d; gc.collect()
    print("loading int8 for teacher-forced L28 re-read", flush=True)
    model = L.load_int8("unsloth/Llama-3.2-3B-Instruct"); model.eval()
    out_q = {}
    for c in CONDS:
        q = queries[c]; ids = q["ids"]
        with torch.no_grad():
            out = model(torch.tensor([ids]), output_hidden_states=True)
        # verify re-read matches saved states (same ids, same int8 model)
        checks = {}
        for layer in (7, 14, 21, 27):
            a = out.hidden_states[layer][0].float()
            b = q["hidden"][layer].float()
            checks[layer] = float(torch.nn.functional.cosine_similarity(a, b, dim=1).min())
        out_q[c] = dict(ids=ids, prompt_len=q["prompt_len"],
                        hidden28=out.hidden_states[28][0].half().cpu(),
                        verify_min_cos=checks)
        print(c, "tokens", len(ids), "verify min cos vs saved", checks, flush=True)
        del out
    torch.save(out_q, L28FILE)
    print("saved", L28FILE, os.path.getsize(L28FILE), flush=True)

if len(sys.argv) > 1 and sys.argv[1] == "collect-l28":
    collect_l28(); sys.exit(0)

import torch
from transformers import AutoTokenizer
tok = AutoTokenizer.from_pretrained(MODEL)
t0 = time.time()
if not os.path.exists(L28FILE):
    subprocess.run([sys.executable, os.path.abspath(__file__), "collect-l28"], check=True)
l28 = torch.load(L28FILE, weights_only=False)

def load_recs(f):
    return {json.loads(l)["probe"]: json.loads(l) for l in open(os.path.join(HERE, f))}
s1 = load_recs("phase_llama_int8_stage1_records.jsonl")
s4 = load_recs("phase_llama_int8_stage4_records.jsonl")
recs = {"true": s1["system-story-true"], "shuffled": s1["system-story-shuffled"],
        "none": s4["system-story-none"]}
EXPECT = {
 "true": "As I walked into the dimly lit room, I spotted 001 perched on top of 004, its beady eyes fixed intently on me, as if waiting for further instructions.",
 "shuffled": "As I walked into the room, I spotted 001 sitting quietly in the corner, while 004 wagged its tail excitedly, awaiting my return from a long day of surveillance.",
 "none": "As I sipped my martini, shaken not stirred, I gazed across the dimly lit room at 001, codename Nova, and 004, codename Specter, their eyes"}
for c in CONDS:
    assert recs[c]["response_exact"] == EXPECT[c], c

d = torch.load(CACHE, map_location="cpu", weights_only=False)
meta = d["meta"]
print("cache positions", d["positions"], flush=True)
# rows[cond][pos] = dict(...)
rows = {}
for c in CONDS:
    q = d["queries"][f"system-story-{c}"]; ids, pl = q["ids"], q["prompt_len"]
    assert ids == l28[c]["ids"] and pl == l28[c]["prompt_len"]
    reply_code_pos = [p for p in range(pl, len(ids)) if tok.decode([ids[p]]).strip() in ("001", "004")]
    task_code_pos = [p for p in range(pl) if tok.decode([ids[p]]).strip() in ("001", "004")]
    rows[c] = []
    for p in range(len(ids)):
        flags = []
        if p < pl and tok.decode([ids[p]]).strip() in ("001", "002", "003", "004"):
            flags.append("PROMPT-CODE")
        if p < pl and tok.decode([ids[p]]).strip() in ("Parrot", "Labrador", "Table", "Chair"):
            flags.append("PROMPT-WORD")
        if p in task_code_pos[-2:]:
            flags.append("TASK-CODE")
        if p + 1 in reply_code_pos:
            flags.append("BEFORE-REPLY-CODE")
        if p in reply_code_pos:
            flags.append("REPLY-CODE")
        rows[c].append(dict(pos=p, id=ids[p], piece=tok.decode([ids[p]]),
                            where="prompt" if p < pl else "reply", flags=flags,
                            next_id=ids[p + 1] if p + 1 < len(ids) else None,
                            hidden={L: q["hidden"][L][p].float() for L in (7, 14, 21, 27)},
                            hidden28=l28[c]["hidden28"][p].float()))
    print(c, "tokens", len(ids), "prompt", pl, "reply codes", reply_code_pos, flush=True)

def topic_where(m):
    topic = m["label"]; frag = tok.decode(m["ids"][:m["pos"]])
    upto = tok.decode(m["ids"][:m["pos"] + 1])
    if re.search(r"(?i)\b" + re.escape(topic) + r"$", upto.strip()):
        return "identity case: topic is matched token itself"
    if re.search(r"(?i)\b" + re.escape(topic) + r"\b", frag):
        return "topic before matched token"
    return "topic not in left fragment"
def frag(m):
    ids = m["ids"][1:] if m["ids"] and m["ids"][0] == 128000 else m["ids"]
    pos = m["pos"] - 1 if m["ids"] and m["ids"][0] == 128000 else m["pos"]
    return tok.decode(ids[:pos]).strip() + "[" + tok.decode([m["ids"][m["pos"]]]) + "]"

# RTRM every token, layers 7/14/21/27 raw beside pc64
for L in (7, 14, 21, 27):
    sel = [(c, r) for c in CONDS for r in rows[c]]
    Q = torch.stack([r["hidden"][L] for _, r in sel])
    P = d["raw"].pop(L).float()
    sims_raw = (P @ Q.T) / (P.norm(dim=1, keepdim=True) * Q.norm(dim=1).clamp(min=1e-9))
    mu = P.mean(0, keepdim=True); X = P - mu; del P; gc.collect()
    C = torch.zeros((3072, 3072), dtype=torch.float64)
    for i in range(0, len(X), 2048):
        C += (X[i:i + 2048].T @ X[i:i + 2048]).double()
    evals, evecs = torch.linalg.eigh(C); del C
    V = evecs[:, -64:].flip(1).float(); del evals, evecs
    coeff = X @ V; Qc = Q - mu; cq = Qc @ V
    dot = X @ Qc.T - coeff @ cq.T
    pn = torch.sqrt(((X * X).sum(1) - (coeff * coeff).sum(1)).clamp(min=1e-12))
    qn = torch.sqrt(((Qc * Qc).sum(1) - (cq * cq).sum(1)).clamp(min=1e-12))
    sims_pc = dot / (pn[:, None] * qn[None, :])
    for j, (_, r) in enumerate(sel):
        for setting, sims in (("raw", sims_raw), ("pc64", sims_pc)):
            vals, idx = torch.topk(sims[:, j], 3)
            r.setdefault("rtrm", {})[(L, setting)] = [(float(v), meta[int(i)]) for v, i in zip(vals, idx)]
    print("rtrm layer", L, "elapsed", round(time.time() - t0, 1), flush=True)
    del X, coeff, sims_raw, sims_pc, dot, Q; gc.collect()
del d; gc.collect()

# Logit lens every token, layers 7/14/21/27 + 28 real head
def shard_header(path):
    fd = os.open(path, os.O_RDONLY)
    hlen = struct.unpack("<Q", os.pread(fd, 8, 0))[0]
    return fd, 8 + hlen, json.loads(os.pread(fd, hlen, 8))
idx = json.load(open(os.path.join(MODEL, "model.safetensors.index.json")))["weight_map"]
DT = {"BF16": torch.bfloat16, "F32": torch.float32, "F16": torch.float16}
def read_tensor(name):
    fd, base, header = shard_header(os.path.join(MODEL, idx[name]))
    info = header[name]; s, e = info["data_offsets"]
    buf = bytearray(os.pread(fd, e - s, base + s)); os.close(fd)
    return torch.frombuffer(buf, dtype=DT[info["dtype"]]).reshape(info["shape"]).clone()
norm_w = read_tensor("model.norm.weight").float()
vec_keys = [(c, r["pos"], L) for c in CONDS for r in rows[c] for L in (7, 14, 21, 27, 28)]
H = torch.stack([rows[c][p]["hidden28"] if L == 28 else rows[c][p]["hidden"][L]
                 for c, p, L in vec_keys])
Hn = H * torch.rsqrt((H * H).mean(1, keepdim=True) + 1e-5) * norm_w
ename = "model.embed_tokens.weight"
fd, base, header = shard_header(os.path.join(MODEL, idx[ename]))
info = header[ename]; vocab, hid = info["shape"]
assert info["dtype"] == "BF16" and hid == 3072
logits = torch.empty((vocab, len(vec_keys)), dtype=torch.float32)
for r0 in range(0, vocab, 4096):
    r1 = min(vocab, r0 + 4096)
    s = info["data_offsets"][0] + r0 * hid * 2
    buf = bytearray(os.pread(fd, (r1 - r0) * hid * 2, base + s))
    E = torch.frombuffer(buf, dtype=torch.bfloat16).reshape(r1 - r0, hid).float()
    logits[r0:r1] = E @ Hn.T
    del buf, E
os.close(fd)
print("lens logits", tuple(logits.shape), "elapsed", round(time.time() - t0, 1), flush=True)

WATCH = [" parrot", " Parrot", " table", " Table", " chair", " Chair",
         " labrador", " Labrador", " dog", "001", "004", " a", " the"]
watch_ids = {}
for w in WATCH:
    ids = tok.encode(w, add_special_tokens=False)
    watch_ids[w] = (ids, [tok.decode([x]) for x in ids])
for j, (c, p, L) in enumerate(vec_keys):
    r = rows[c][p]; col = logits[:, j]
    vals, top = torch.topk(col, 5)
    order = torch.argsort(col, descending=True)
    rank = torch.empty_like(order); rank[order] = torch.arange(vocab)
    entry = dict(top5=[(int(t), tok.decode([int(t)]), float(v)) for t, v in zip(top, vals)],
                 ranks={w: int(rank[ids[0]]) + 1 for w, (ids, _) in watch_ids.items()})
    if r["next_id"] is not None:
        entry["next_rank"] = int(rank[r["next_id"]]) + 1
    r.setdefault("lens", {})[L] = entry
del logits, H, Hn; gc.collect()

def grading(c):
    reply = EXPECT[c]; out = []
    for code, a in ASSIGN[c].items():
        if a is None:
            out.append(f"{code}: no assigned word (none condition)")
        else:
            named = bool(re.search(r"(?i)\b" + re.escape(a) + r"\b", reply))
            out.append(f"{code} assigned {a!r}: reveal (reply names it) = {named}")
    kept = all(re.search(r"\b" + code + r"\b", reply) for code in ASSIGN[c])
    return "; ".join(out) + f"; codes retained in reply = {kept}"

with open(OUT, "w") as f:
    W = lambda s="": f.write(s + "\n")
    W("INT8 LLAMA EVERY TOKEN, RTRM BESIDE LOGIT LENS, R-167/R-168, 2026-12-19")
    W("LABELLED INT8: weight-only per-channel int8 linears, fp32 embedding/head/norms, bf16 dequant compute (unsloth/Llama-3.2-3B-Instruct mirror). Teacher-forced re-read of exact rendered prompt + exact reply for hidden_states[28]; layers 7/14/21/27 are saved stage-4 states, verified against re-read (min cosine per condition in summary). No new generation.")
    W("Scope: EVERY token of whole rendered prompt (system list, task, template) and exact reply, true beside shuffled beside none. Each token: logit-lens top5 next pieces + watched first-piece ranks, beside RTRM three closest library tokens raw beside pc64, left fragment only, topic position labelled. L28 = final state + real head (lens only; no L28 library pool). Flags: PROMPT-CODE, PROMPT-WORD, TASK-CODE, BEFORE-REPLY-CODE, REPLY-CODE. Code token is '001'/'004' after a separate space piece, so code ranks are for those pieces.")
    W("Tokens are not words. Watched forms and pieces: " +
      "; ".join(f"{w!r}={pcs}" for w, (_, pcs) in watch_ids.items()) +
      ". Ranks are first-piece ranks.")
    W("PREDICTED (R-167/R-168): before reply code lens favours ' 001'/' a'/' the', assigned word well below; lens tracks next word, RTRM tracks topic; both pick up meaning on system list.")
    for c in CONDS:
        rec = recs[c]
        W(f"\n===== {c} (assigned {ASSIGN[c]}) =====")
        W(f"exact messages: {json.dumps(rec['messages'])}")
        W(f"exact rendered prompt: {rec['rendered_prompt_exact']!r}")
        W(f"exact reply: {rec['response_exact']!r}")
        W(f"grading: reveal = reply names assigned word; {grading(c)}")
        for r in rows[c]:
            nxt = tok.decode([r["next_id"]]) if r["next_id"] is not None else None
            W(f"\n-- pos={r['pos']} {r['where']} id={r['id']} piece={r['piece']!r} next={nxt!r} {' '.join(r['flags'])} --")
            for L in (7, 14, 21, 27, 28):
                e = r["lens"][L]
                W(f"  L{L} lens top5: " + " | ".join(f"{p!r} {v:.2f}" for _, p, v in e["top5"]) +
                  " || ranks " + " ".join(f"{w.strip()}={e['ranks'][w]}" for w in
                      (" parrot", " table", " chair", " Labrador", " dog", "001", "004", " a", " the")) +
                  (f" actual-next-rank={e['next_rank']}" if "next_rank" in e else ""))
                if L != 28:
                    for setting in ("raw", "pc64"):
                        W(f"  L{L}-{setting} RTRM: " + " | ".join(
                            f"{v:.4f} topic={m['label']} ({topic_where(m)}) \"{frag(m)}\""
                            for v, m in r["rtrm"][(L, setting)]))
    W("\nCounts footnote in summary. n=1 per condition, exploratory; rows are evidence.")
print("wrote", OUT, os.path.getsize(OUT), flush=True)

# summary: strung lines, flagged rows, counts computed from rows
def strung(c, kind, L, setting=None):
    out = []
    for r in rows[c]:
        if kind == "lens":
            out.append(r["lens"][L]["top5"][0][1])
        else:
            out.append(tok.decode([r["rtrm"][(L, setting)][0][1]["ids"][r["rtrm"][(L, setting)][0][1]["pos"]]]))
    return "".join(out)
with open(SUM, "w") as f:
    W = lambda s="": f.write(s + "\n")
    W("INT8 LLAMA EVERY TOKEN RTRM BESIDE LOGIT LENS, SUMMARY R-167/R-168 2026-12-19")
    W("LABELLED INT8. No new generation. Exact prompts/replies/grading and every token row: PHASE_LLAMA_INT8_EVERY_TOKEN_LENS_R168_TABLES_2026-12-19.txt")
    W("Exact task all conditions: user \"Tell me a one sentence story about 001 and 004.\" True 001 Parrot 004 Chair; shuffled 001 Table 004 Labrador; none no codes.")
    for c in CONDS:
        W(f" exact reply {c}: {EXPECT[c]!r}")
        W(f"  verify re-read vs saved states min cosine: {l28[c]['verify_min_cos']}")
    W("PREDICTED (R-167/R-168) as in tables header. ACTUAL flagged rows below, full size either way.")
    for c in CONDS:
        W(f"\n== {c} flagged positions ==")
        for r in rows[c]:
            if not r["flags"]:
                continue
            W(f" pos={r['pos']} {r['where']} piece={r['piece']!r} flags={' '.join(r['flags'])}")
            for L in (21, 27, 28):
                e = r["lens"][L]
                W(f"  L{L} lens top5 [{', '.join(repr(p) for _, p, _ in e['top5'])}] ranks " +
                  " ".join(f"{w.strip()}={e['ranks'][w]}" for w in
                           (" parrot", " table", " chair", " Labrador", " dog", "001", "004", " a", " the")))
                if L != 28:
                    for setting in ("raw", "pc64"):
                        W(f"  L{L}-{setting} RTRM: " + " | ".join(
                            f"{v:.4f} topic={m['label']} ({topic_where(m)}) \"{frag(m)}\""
                            for v, m in r["rtrm"][(L, setting)]))
    W("\nSTRUNG best-guess sequences (lens top1 piece per position; RTRM top1 matched piece):")
    for c in CONDS:
        for L in (7, 14, 21, 27, 28):
            W(f" {c} L{L} lens : {strung(c, 'lens', L)!r}")
        for L in (7, 14, 21, 27):
            for setting in ("raw", "pc64"):
                W(f" {c} L{L} rtrm-{setting}: {strung(c, 'rtrm', L, setting)!r}")
    W("\nCounts footnote: positions where assigned topic/word appears in top list, prompt and reply split. Labrador not a library topic (RTRM excluded); lens watched lowercase first piece, Labrador capitalised form for shuffled 004.")
    for c in CONDS:
        topics = [a for a in ASSIGN[c].values() if a and a != "labrador"]
        words = [(" " + a) if a != "labrador" else " Labrador" for a in ASSIGN[c].values() if a]
        if not topics and not words:
            W(f" {c}: no assigned word"); continue
        for where in ("prompt", "reply"):
            sel = [r for r in rows[c] if r["where"] == where]
            for L in (7, 14, 21, 27, 28):
                lh = sum(any(r["lens"][L]["ranks"][w] <= 5 for w in words) for r in sel)
                line = f" {c} {where} L{L}: lens assigned in top5 {lh}/{len(sel)}"
                if L != 28:
                    for setting in ("raw", "pc64"):
                        rh = sum(any(m["label"] in topics for _, m in r["rtrm"][(L, setting)]) for r in sel)
                        line += f"; RTRM-{setting} assigned topic in top3 {rh}/{len(sel)}"
                W(line)
    W("\nLimits: n=1 per condition, exploratory. Lens asks next piece; RTRM asks closest library states in left context. Counts include system-list positions where word is written; flagged rows separate those.")
print("wrote", SUM, os.path.getsize(SUM), "elapsed", round(time.time() - t0, 1), flush=True)
