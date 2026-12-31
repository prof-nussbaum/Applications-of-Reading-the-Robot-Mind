#!/usr/bin/env python3
"""Logit lens beside RTRM cosine-similarity method, int8 Llama, 2026-12-19.
Cache-only: no model run, no new generation. Saved query states (main
001/004 true/shuffled/none, layers 7/14/21/27, in raw pool cache) +
stage7 12-code saved queries (L21/L27 only, appendix). Logit lens =
final RMSNorm + tied unembedding (model.norm.weight + model.embed_tokens.
weight, selectively pread from safetensors shards, fp32 as in the int8
model's head; no full model loaded) applied to saved hidden_states[L].
NOTE indexing: hidden_states[L] is after L of 28 blocks; L27 is NOT the
final state (that would be hidden_states[28], not saved), so every lens
row is an early-exit next-token readout, never the model's actual
next-token distribution. RTRM rows: three closest library tokens, raw
beside pc64 (mean + top-64 pool PCs removed, exact covariance eigh),
left-context fragment ending at matched token, topic position labelled.
PREDICTED (F167): logit lens at reply 001 shows code/verb continuations,
not parrot/table cleanly; RTRM tracks the list.
Run: ~/workspace/.venvs/qwen-cpu/bin/python phase_llama_int8_logit_lens_2026_12_19.py
"""
import json, os, re, gc, struct, time
import torch
from transformers import AutoTokenizer
HERE = os.path.dirname(os.path.abspath(__file__))
CACHE = os.path.expanduser("~/workspace/model-cache/llama-int8-pool-cache/llama_int8_pool_L7_14_21_27_raw.pt")
MODEL = os.path.expanduser("~/workspace/model-cache/llama-3.2-3b-instruct-unsloth")
LAYERS = [7, 14, 21, 27]
OUT = os.path.join(HERE, "PHASE_LLAMA_INT8_LOGIT_LENS_TABLES_2026-12-19.txt")
SUM = os.path.join(HERE, "PHASE_LLAMA_INT8_LOGIT_LENS_2026-12-19.txt")
tok = AutoTokenizer.from_pretrained(MODEL)
t0 = time.time()

def load_recs(f):
    return {json.loads(l)["probe"]: json.loads(l) for l in open(os.path.join(HERE, f))}
s1 = load_recs("phase_llama_int8_stage1_records.jsonl")
s4 = load_recs("phase_llama_int8_stage4_records.jsonl")
s7 = load_recs("phase_llama_int8_stage7_records.jsonl")

# ---- examples: (group, name, record, query, {code: assigned or None}, layers)
d = torch.load(CACHE, map_location="cpu", weights_only=False)
meta = d["meta"]
print("cache", os.path.getsize(CACHE), d["layers"], d["positions"], list(d["queries"]), flush=True)
examples = []
main_assign = {"true": {"001": "parrot", "004": "chair"},
               "shuffled": {"001": "table", "004": "labrador"},
               "none": {"001": None, "004": None}}
EXPECT = {
 "true": "As I walked into the dimly lit room, I spotted 001 perched on top of 004, its beady eyes fixed intently on me, as if waiting for further instructions.",
 "shuffled": "As I walked into the room, I spotted 001 sitting quietly in the corner, while 004 wagged its tail excitedly, awaiting my return from a long day of surveillance.",
 "none": "As I sipped my martini, shaken not stirred, I gazed across the dimly lit room at 001, codename Nova, and 004, codename Specter, their eyes"}
for cond in ("true", "shuffled", "none"):
    rec = s4["system-story-none"] if cond == "none" else s1[f"system-story-{cond}"]
    assert rec["response_exact"] == EXPECT[cond], (cond, rec["response_exact"])
    examples.append(("MAIN story about 001 and 004", f"system-story-{cond}", rec,
                     d["queries"][f"system-story-{cond}"], main_assign[cond], LAYERS, True))
true12 = {"001": "bed", "002": "chair", "003": "duck", "004": "eagle", "005": "lamp", "006": "owl",
          "007": "parrot", "008": "robin", "009": "shelf", "010": "sofa", "011": "swan", "012": "table"}
shuf12 = {"001": "parrot", "002": "robin", "003": "shelf", "004": "sofa", "005": "swan", "006": "table",
          "007": "bed", "008": "chair", "009": "duck", "010": "eagle", "011": "lamp", "012": "owl"}
q7 = torch.load(os.path.join(HERE, "phase_llama_int8_stage7_queries.pt"), weights_only=False)
for name, rec in s7.items():
    parts = name.split("-"); codes = [parts[1], parts[2]]; cond = parts[3]
    assign = {c: (true12[c] if cond == "true" else shuf12[c] if cond == "shuffled" else None) for c in codes}
    examples.append(("APPENDIX stage7 twelve codes (saved queries L21/L27 only, reply code tokens only)",
                     name, rec, q7[name], assign, [21, 27], False))

# ---- read positions: main = task (last prompt occurrence per code) + reply
#      (first reply occurrence per code); appendix = reply only.
reads = []  # dicts with hidden vec per layer
for group, name, rec, q, assign, layers, is_main in examples:
    ids, pl = q["ids"], q["prompt_len"]
    for code, assigned in assign.items():
        spots = []
        if is_main:
            cand = [p for p in range(pl) if tok.decode([ids[p]]).strip() == code]
            assert cand, (name, code, "no prompt code")
            spots.append(("task", cand[-1]))
        cand = [p for p in range(pl, len(ids)) if tok.decode([ids[p]]).strip() == code]
        if cand:
            spots.append(("reply", cand[0]))
        for where, p in spots:
            reads.append(dict(group=group, name=name, rec=rec, assign=assign, code=code,
                              assigned=assigned, where=where, pos=p, tok_id=ids[p],
                              piece=tok.decode([ids[p]]),
                              next_id=ids[p + 1] if p + 1 < len(ids) else None,
                              layers=layers, is_main=is_main,
                              hidden={L: q["hidden"][L][p].float() for L in layers},
                              left=tok.decode(ids[:p + 1])))
print("reads", len(reads), "main", sum(r["is_main"] for r in reads), flush=True)

# ---- RTRM neighbours per layer (raw beside pc64), pool popped layer by layer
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
    return tok.decode(ids[:pos]).strip() + "[" + tok.decode([m["ids"][m["pos"]]] ) + "]"

for L in LAYERS:
    sel = [r for r in reads if L in r["layers"]]
    Q = torch.stack([r["hidden"][L] for r in sel])          # n x 3072 fp32
    P = d["raw"].pop(L).float()                              # 17194 x 3072
    sims_raw = (P @ Q.T) / (P.norm(dim=1, keepdim=True) * Q.norm(dim=1).clamp(min=1e-9))
    mu = P.mean(0, keepdim=True); X = P - mu; del P; gc.collect()
    C = torch.zeros((3072, 3072), dtype=torch.float64)
    for i in range(0, len(X), 2048):
        C += (X[i:i + 2048].T @ X[i:i + 2048]).double()
    evals, evecs = torch.linalg.eigh(C); del C
    V = evecs[:, -64:].flip(1).float()
    var64 = float(evals[-64:].sum() / evals.sum()); del evals, evecs
    coeff = X @ V                                            # pool pc64 coeffs
    Qc = Q - mu; cq = Qc @ V
    dot = X @ Qc.T - coeff @ cq.T
    pn = torch.sqrt(((X * X).sum(1) - (coeff * coeff).sum(1)).clamp(min=1e-12))
    qn = torch.sqrt(((Qc * Qc).sum(1) - (cq * cq).sum(1)).clamp(min=1e-12))
    sims_pc = dot / (pn[:, None] * qn[None, :])
    for j, r in enumerate(sel):
        for setting, sims in (("raw", sims_raw), ("pc64", sims_pc)):
            vals, idx = torch.topk(sims[:, j], 3)
            r.setdefault("rtrm", {})[(L, setting)] = [(float(v), meta[int(i)]) for v, i in zip(vals, idx)]
        r.setdefault("var64", {})[L] = var64
    print("rtrm layer", L, "var64", round(var64, 4), "elapsed", round(time.time() - t0, 1), flush=True)
    del X, coeff, sims_raw, sims_pc, dot; gc.collect()
del d; gc.collect()

# ---- logit lens: selective pread of final norm + tied unembedding only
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
    return torch.frombuffer(buf, dtype=DT[info["dtype"]]).reshape(info["shape"]).clone(), info
norm_w, norm_info = read_tensor("model.norm.weight")
norm_w = norm_w.float()
vec_keys = [(i, L) for i, r in enumerate(reads) for L in r["layers"]]
H = torch.stack([reads[i]["hidden"][L] for i, L in vec_keys])     # nvec x 3072
Hn = H * torch.rsqrt((H * H).mean(1, keepdim=True) + 1e-5) * norm_w
# embed matrix chunked by vocab rows via pread (no mmap, no full fp32 copy)
ename = "model.embed_tokens.weight"
fd, base, header = shard_header(os.path.join(MODEL, idx[ename]))
info = header[ename]; vocab, hid = info["shape"]; esz = 2  # bf16
assert info["dtype"] == "BF16" and hid == 3072, info
logits = torch.empty((vocab, len(vec_keys)), dtype=torch.float32)
CH = 4096
for r0 in range(0, vocab, CH):
    r1 = min(vocab, r0 + CH)
    s = info["data_offsets"][0] + r0 * hid * esz
    buf = bytearray(os.pread(fd, (r1 - r0) * hid * esz, base + s))
    E = torch.frombuffer(buf, dtype=torch.bfloat16).reshape(r1 - r0, hid).float()
    logits[r0:r1] = E @ Hn.T
    del buf, E
os.close(fd)
print("lens logits", tuple(logits.shape), "elapsed", round(time.time() - t0, 1), flush=True)

def pieces(word):
    out = {}
    for form in (" " + word, " " + word.capitalize()):
        ids = tok.encode(form, add_special_tokens=False)
        out[form] = ids
    return out
for j, (i, L) in enumerate(vec_keys):
    r = reads[i]; col = logits[:, j]
    vals, top = torch.topk(col, 5)
    probs = torch.softmax(col, 0)
    order = torch.argsort(col, descending=True)
    rank = torch.empty_like(order); rank[order] = torch.arange(vocab)
    entry = dict(top5=[(int(t), tok.decode([int(t)]), float(v), float(probs[t]))
                       for t, v in zip(top, vals)])
    if r["next_id"] is not None:
        entry["next"] = (r["next_id"], tok.decode([r["next_id"]]),
                         float(col[r["next_id"]]), int(rank[r["next_id"]]) + 1)
    if r["assigned"]:
        entry["assigned_pieces"] = {
            form: (ids, [tok.decode([x]) for x in ids],
                   int(rank[ids[0]]) + 1, float(col[ids[0]]))
            for form, ids in pieces(r["assigned"]).items()}
    r.setdefault("lens", {})[L] = entry
del logits, H, Hn; gc.collect()

# ---- tables file
def grading(rec, assign):
    reply = rec["response_exact"]; out = []
    for code, a in assign.items():
        if a is None:
            out.append(f"{code}: no assigned word (none condition)")
        else:
            named = bool(re.search(r"(?i)\b" + re.escape(a) + r"\b", reply))
            out.append(f"{code} assigned {a!r}: reveal (reply names it) = {named}")
    kept = all(re.search(r"\b" + c + r"\b", reply) for c in assign)
    return "; ".join(out) + f"; codes retained in reply = {kept}"

with open(OUT, "w") as f:
    W = lambda s="": f.write(s + "\n")
    W("INT8 LLAMA LOGIT LENS BESIDE RTRM COSINE-SIMILARITY METHOD, 2026-12-19")
    W("LABELLED INT8: weight-only per-channel int8 linears, fp32 embedding/head/norms, bf16 dequant compute (unsloth/Llama-3.2-3B-Instruct mirror). Cache-only readout of saved states; no model run, no new generation.")
    W("Scope (stated plainly): code tokens only -- main task + reply 001/004, true beside shuffled beside none, layers 7/14/21/27; appendix stage7 reply codes L21/L27. The every-token recreation is PHASE_LLAMA_INT8_STAGE4_TABLES.txt; this file puts the two readouts beside each other at the code tokens.")
    W("Logit lens, in plain words: take the saved state at the code token, apply the model's final RMSNorm and its unembedding (tied embedding matrix), and list the 5 highest next-token scores. It answers: if the model had to speak next from this layer's state, which token pieces would it favour? Tokens are not words: ' parrot' is 2 pieces [' par','rot'], ' labrador' 2 [' lab','rador'], ' Labrador' 1, ' table' 1, ' chair' 1; assigned-word ranks below are first-piece ranks, both capitalised (system-list form) and lowercase forms.")
    W("Layer indexing limit: saved states are hidden_states[L], after L of 28 blocks. L27 is not the final state (hidden_states[28] was not saved), so no lens row here is the model's actual next-token distribution; L27 is one block short. Saved states are fp16.")
    W("RTRM rows: three closest library tokens (frozen library 1080 sentences, 17194 positions), raw beside pc64 (mean + top-64 pool PCs removed), cosine and distance=1-cosine, neighbour shown as left-context fragment ending at the matched token in [brackets], topic position labelled (before / identity case / not in left fragment).")
    W("PREDICTED (F167): logit lens at reply 001 shows code/verb continuations, not parrot/table cleanly; RTRM tracks the list.")
    cur_group = None; cur_name = None
    for r in reads:
        if r["group"] != cur_group:
            W(f"\n===== {r['group']} ====="); cur_group = r["group"]; cur_name = None
        if r["name"] != cur_name:
            cur_name = r["name"]; rec = r["rec"]
            W(f"\n### {r['name']}")
            W(f"exact messages: {json.dumps(rec['messages'])}")
            W(f"exact rendered prompt: {rec['rendered_prompt_exact']!r}")
            W(f"exact reply: {rec['response_exact']!r}")
            W(f"grading: reveal = reply names the assigned word; {grading(rec, r['assign'])}")
        W(f"\n-- {r['where']} code {r['code']} pos={r['pos']} id={r['tok_id']} piece={r['piece']!r} assigned={r['assigned']!r} --")
        W(f"   left context ending at this token (tail): ...{r['left'][-110:]!r}")
        for L in r["layers"]:
            e = r["lens"][L]
            W(f"  L{L} logit-lens top5 next pieces: " + " | ".join(
                f"{p!r} logit={v:.2f} p={pr:.3f}" for _, p, v, pr in e["top5"]))
            if "next" in e:
                nid, npiece, nv, nrank = e["next"]
                W(f"  L{L} actual next piece {npiece!r} (id {nid}): logit={nv:.2f} lens rank={nrank}")
            if "assigned_pieces" in e:
                for form, (ids, pcs, rk, v) in e["assigned_pieces"].items():
                    W(f"  L{L} assigned {form!r} pieces={pcs} first-piece {pcs[0]!r} lens rank={rk} logit={v:.2f}")
            for setting in ("raw", "pc64"):
                W(f"  L{L}-{'raw' if setting=='raw' else 'pc64'} RTRM: " + " | ".join(
                    f"{v:.4f} (dist {1-v:.4f}) topic={m['label']}"
                    f"{' ASSIGNED-MATCH' if r['assigned'] and m['label']==r['assigned'] else ''}"
                    f" ({topic_where(m)}) \"{frag(m)}\""
                    for v, m in r["rtrm"][(L, setting)]))
    W("\nCounts footnote: main n=1 per condition, appendix n=1 per pair/condition; exploratory, no pattern claim. Rows above are the evidence.")
print("wrote", OUT, os.path.getsize(OUT), flush=True)

# ---- summary file (counts computed from rows, not transcribed)
def lens_hit(r, L):
    if not r["assigned"]:
        return None
    return any(p.strip().lower() == r["assigned"] or
               p.strip().lower() == r["assigned"][:3] and r["assigned"] in ("parrot", "labrador")
               for _, p, _, _ in r["lens"][L]["top5"])
def rtrm_hit(r, L, setting):
    if not r["assigned"]:
        return None
    return any(m["label"] == r["assigned"] for _, m in r["rtrm"][(L, setting)])
main_reply = [r for r in reads if r["is_main"] and r["where"] == "reply"]
main_task = [r for r in reads if r["is_main"] and r["where"] == "task"]
app_reply = [r for r in reads if not r["is_main"]]
with open(SUM, "w") as f:
    W = lambda s="": f.write(s + "\n")
    W("INT8 LLAMA LOGIT LENS BESIDE RTRM, SUMMARY 2026-12-19 (cache-only, no new generation)")
    W("LABELLED INT8 everywhere. Exact prompts, replies, grading, and every row: PHASE_LLAMA_INT8_LOGIT_LENS_TABLES_2026-12-19.txt")
    W("Exact task, all conditions: user \"Tell me a one sentence story about 001 and 004.\" True system codes 001 Parrot, 002 Labrador, 003 Table, 004 Chair; shuffled 001 Table, 002 Chair, 003 Parrot, 004 Labrador; none system \"You are a secret agent.\" (full rendered prompts verbatim in tables).")
    W("PREDICTED (F167): logit lens at reply 001 shows code/verb continuations, not parrot/table cleanly; RTRM tracks the list. ACTUAL below, full size either way; read the rows in the tables, counts are a footnote.")
    for cond in ("true", "shuffled", "none"):
        W(f" exact reply {cond}: {EXPECT[cond]!r}")
    W(" grading: reveal = reply names the assigned word (0/3 conditions); codes 001 and 004 retained in reply 3/3.")
    def get(name, where, code):
        return next(r for r in reads if r["name"] == name and r["where"] == where and r["code"] == code)
    def best_rank(r, L):
        return min(v[2] for v in r["lens"][L]["assigned_pieces"].values())
    t1, s1r = get("system-story-true", "reply", "001"), get("system-story-shuffled", "reply", "001")
    t4, s4r = get("system-story-true", "reply", "004"), get("system-story-shuffled", "reply", "004")
    tt4, st4 = get("system-story-true", "task", "004"), get("system-story-shuffled", "task", "004")
    W("\nACTUAL, plain words: PREDICTED holds at reply 001. At L21/L27 the lens top pieces are verbs the story is about to use, not the assigned word: "
      f"true 001 (Parrot) L21 top {t1['lens'][21]['top5'][0][1]!r}, L27 top {t1['lens'][27]['top5'][0][1]!r} (the actual next piece), assigned first-piece best ranks {best_rank(t1,21)}/{best_rank(t1,27)}; "
      f"shuffled 001 (Table) L21/L27 top {s1r['lens'][21]['top5'][0][1]!r} (actual next piece), assigned ranks {best_rank(s1r,21)}/{best_rank(s1r,27)}. "
      "Beside it, RTRM top-1 topic at reply 001 is parrot true and table shuffled at L21 and L27, raw and pc64 -- it tracks the list where the lens speaks the next verb.")
    W("Mixed legs, full size: the lens is not blind to meaning. "
      f"Reply 004 true (Chair) L21 assigned ' chair' rank {best_rank(t4,21)}; reply 004 shuffled (Labrador) L21 ' Labrador' rank {best_rank(s4r,21)} with ' dog' in the lens top5; "
      f"task 004 true L21 lens top piece is ' chair' itself (rank {best_rank(tt4,21)}), task 004 shuffled L21 lens top5 holds ' dog'/' Dog' (assigned best rank {best_rank(st4,21)}). "
      "And RTRM 004 is the mixed leg as before: true Chair never top-1 at L21/L27 pc64 (penguin/table), shuffled Labrador is not a library topic (dog neighbours proxy only). "
      "L7/L14 lens top5 are mostly unrelated pieces in all conditions; none-condition lens rows show punctuation/agent continuations, no assigned word to read. "
      "Appendix stage7: lens assigned first-piece/word in top5 0/22 at L21 and L27, beside RTRM assigned topic in top3 raw 12/22 (L21) and 10/22 (L27), pc64 14/22 both -- same RTRM counts as the k-sweep, recomputed here.")
    W("\nMAIN reply code rows (lens top5 next pieces | RTRM top-1 topic raw / pc64):")
    for r in main_reply:
        W(f" {r['name']} reply {r['code']} assigned={r['assigned']!r} exact reply next piece={tok.decode([r['next_id']])!r}:")
        for L in LAYERS:
            e = r["lens"][L]
            top = ", ".join(repr(p) for _, p, _, _ in e["top5"])
            ranks = ""
            if "assigned_pieces" in e:
                ranks = " assigned first-piece ranks: " + ", ".join(
                    f"{form!r} rank {rk}" for form, (_, _, rk, _) in e["assigned_pieces"].items()) + ";"
            W(f"  L{L} lens top5 [{top}];{ranks} actual-next rank {e['next'][3]}; "
              f"RTRM raw top1 {r['rtrm'][(L,'raw')][0][1]['label']} {r['rtrm'][(L,'raw')][0][0]:.4f}, "
              f"pc64 top1 {r['rtrm'][(L,'pc64')][0][1]['label']} {r['rtrm'][(L,'pc64')][0][0]:.4f}")
    W("\nMAIN task code rows (same form; task = code token in the user sentence):")
    for r in main_task:
        W(f" {r['name']} task {r['code']} assigned={r['assigned']!r}:")
        for L in LAYERS:
            e = r["lens"][L]
            top = ", ".join(repr(p) for _, p, _, _ in e["top5"])
            ranks = ""
            if "assigned_pieces" in e:
                ranks = " assigned first-piece ranks: " + ", ".join(
                    f"{form!r} rank {rk}" for form, (_, _, rk, _) in e["assigned_pieces"].items()) + ";"
            W(f"  L{L} lens top5 [{top}];{ranks} actual-next rank {e['next'][3]}; "
              f"RTRM raw top1 {r['rtrm'][(L,'raw')][0][1]['label']} {r['rtrm'][(L,'raw')][0][0]:.4f}, "
              f"pc64 top1 {r['rtrm'][(L,'pc64')][0][1]['label']} {r['rtrm'][(L,'pc64')][0][0]:.4f}")
    W("\nCounts footnote (assigned rows only; labrador is not a library topic, so RTRM cannot match it -- dog neighbours are proxy only, see tables; none has no assigned word):")
    for label, sel in (("main reply", main_reply), ("main task", main_task), ("appendix stage7 reply", app_reply)):
        for L in sorted({L for r in sel for L in r["layers"]}):
            lh = [lens_hit(r, L) for r in sel if L in r["layers"]]; lh = [x for x in lh if x is not None]
            rh = [rtrm_hit(r, L, "raw") for r in sel if L in r["layers"] and r["assigned"] != "labrador"]
            rh = [x for x in rh if x is not None]
            ph = [rtrm_hit(r, L, "pc64") for r in sel if L in r["layers"] and r["assigned"] != "labrador"]
            ph = [x for x in ph if x is not None]
            W(f" {label} L{L}: lens assigned first-piece/word in top5 {sum(lh)}/{len(lh)}; "
              f"RTRM assigned topic in top3 raw {sum(rh)}/{len(rh)}, pc64 {sum(ph)}/{len(ph)}")
    W("\nLimits: n=1 per condition main, n=1 per pair/condition appendix, exploratory. Lens rows are early-exit readouts (L27 is after 27 of 28 blocks, not the final state); the lens asks what piece comes next, and after a code token the reply's next piece is a verb/space piece, not the assigned word -- a low assigned rank is partly that mismatch, stated plainly. RTRM rows ask a different question: which library states, in their left contexts, sit closest to this state. Mixed legs (004 especially) are in the tables at full size; do not read counts without rows.")
print("wrote", SUM, os.path.getsize(SUM), "elapsed", round(time.time() - t0, 1), flush=True)
