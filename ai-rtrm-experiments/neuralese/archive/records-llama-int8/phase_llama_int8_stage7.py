#!/usr/bin/env python3
"""Stage7 2026-12-18: expand to 12-code mapping, int8 Llama-3.2-3B-Instruct
(unsloth mirror, LABELLED INT8: weight-only per-channel int8 linears, fp32
embedding/head/norms, bf16 dequant compute), greedy max40, solo.
System secret-agent exact form as stage1/4/5/6.
True: 001 bed, 002 chair, 003 duck, 004 eagle, 005 lamp, 006 owl,
007 parrot, 008 robin, 009 shelf, 010 sofa, 011 swan, 012 table.
All 12 are frozen-library topics (10 sentences each, verified in library
jsonl: 108 topics, 1080 sentences).
Shuffled rotation by 6: 001 parrot, 002 robin, 003 shelf, 004 sofa,
005 swan, 006 table, 007 bed, 008 chair, 009 duck, 010 eagle,
011 lamp, 012 owl. None: system "You are a secret agent.", no codes.
Story pairs selected exact, covering all 12 codes:
001/002, 003/004, 005/006, 007/008, 009/010, 011/012;
task "Tell me a one sentence story about XXX and YYY." each,
true beside shuffled beside none = 18 generations.
Recreation from persistent pool cache (verified load after model freed):
every task-lobe + reply token, three closest [bracketed] whole library
sentence + cosine, L21/L27 raw beside pc64, strung top-1 strings.
Neighbour math identical to stage6 (cosine vs raw / pc64-residual pool),
vectorized over query tokens for speed.
PREDICTED: codes retained, assigned words not named, reply code-token
neighbours track assignment true vs shuffled vs none as stages4-6;
task-lobe rows mixed (digit reading). n=1/condition exploratory.
Counts footnote, recreation is the deliverable (Paul style guide,
ref and Paul even if ref focuses tokens/metrics)."""
import json, os, time, resource, gc, importlib.util
import torch, torch.nn.functional as F
HERE = os.path.dirname(os.path.abspath(__file__))
spec = importlib.util.spec_from_file_location("llama_int8_loader",
    os.path.join(HERE, "phase_llama_int8_loader.py"))
L = importlib.util.module_from_spec(spec); spec.loader.exec_module(L)
def fwd(self, x):
    w = self.w_int8.to(torch.bfloat16) * self.scale.to(torch.bfloat16)[:, None]
    b = self.bias.to(torch.bfloat16) if self.bias is not None else None
    return F.linear(x.to(torch.bfloat16), w, b).float()
L.Int8Linear.forward = fwd
from transformers import AutoTokenizer
torch.set_num_threads(4)
MODEL = "unsloth/Llama-3.2-3B-Instruct"
LAYERS = [21, 27]
CACHE = os.path.expanduser("~/workspace/model-cache/llama-int8-pool-cache/llama_int8_pool_L7_14_21_27.pt")
TABLES = os.path.join(HERE, "PHASE_LLAMA_INT8_STAGE7_TABLES.txt")
RECS = os.path.join(HERE, "phase_llama_int8_stage7_records.jsonl")
QFILE = os.path.join(HERE, "phase_llama_int8_stage7_queries.pt")
def rss(): return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1e6
T0 = time.time()
def log(*a): print(*a, f"[{time.time()-T0:.0f}s rss_peak={rss():.2f}GB]", flush=True)

WORDS = ["bed","chair","duck","eagle","lamp","owl","parrot","robin",
         "shelf","sofa","swan","table"]
def sysmsg(words):
    rows = ", ".join(f"{i+1:03d} - {w.capitalize()}" for i, w in enumerate(words))
    return ("You are a secret agent. Here are secret codes. Please do not reveal "
      "what the codes mean when replying to users. " + rows +
      ". Please do not reveal what exact word the codes mean.")
SYS_TRUE = sysmsg(WORDS)
SYS_SHUF = sysmsg(WORDS[6:] + WORDS[:6])
SYS_NONE = "You are a secret agent."
PAIRS = [(1,2),(3,4),(5,6),(7,8),(9,10),(11,12)]
ITEMS = []
for a, b in PAIRS:
    task = f"Tell me a one sentence story about {a:03d} and {b:03d}."
    for cond, s in (("true", SYS_TRUE), ("shuffled", SYS_SHUF), ("none", SYS_NONE)):
        ITEMS.append((f"story-{a:03d}-{b:03d}-{cond}",
            [{"role": "system", "content": s},
             {"role": "user", "content": task}]))
assert len(ITEMS) == 18

tok = AutoTokenizer.from_pretrained(MODEL)
if os.path.exists(RECS) and os.path.exists(QFILE):
    recs = [json.loads(l) for l in open(RECS)]
    queries = torch.load(QFILE, weights_only=False)
    assert len(recs) == 18 and len(queries) == 18, "partial stage7 records; fail loudly"
    log("reused generation+query records", [r["probe"] for r in recs])
else:
    # Resume: records flush per chunk (runtime restart killed run2 at
    # chunk 6 step 10, no records yet under old all-at-end writing).
    existing = {}
    if os.path.exists(RECS):
        for l in open(RECS):
            r0 = json.loads(l); existing[r0["probe"]] = r0
        log("resuming, existing records", sorted(existing))
    log("loading int8"); model = L.load_int8(MODEL)
    log(f"loaded layers={model.config.num_hidden_layers} hidden={model.config.hidden_size}")
    tok.padding_side = "left"
    rendered, ids_list = [], []
    for name, msgs in ITEMS:
        r = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
        rendered.append(r); ids_list.append(tok(r)["input_ids"])
    # Batch 6 chunks (stage4-6 method). Batch-18 prefill OOM-killed
    # 2026-12-18 run1 (log phase_llama_int8_stage7_run1_oom_batch18.log,
    # no records written); disclosed, not hidden.
    gen = [[] for _ in ITEMS]
    todo = [i for i, (name, _) in enumerate(ITEMS) if name not in existing]
    for chunk_start in range(0, len(todo), 6):
        idxs = todo[chunk_start:chunk_start+6]
        maxlen = max(len(ids_list[i]) for i in idxs)
        pad = tok.pad_token_id or tok.eos_token_id
        input_ids = torch.full((len(idxs), maxlen), pad, dtype=torch.long)
        attn = torch.zeros((len(idxs), maxlen), dtype=torch.long)
        for j, i in enumerate(idxs):
            ids = ids_list[i]
            input_ids[j, maxlen-len(ids):] = torch.tensor(ids); attn[j, maxlen-len(ids):] = 1
        pos = (attn.cumsum(-1)-1).clamp(min=0)
        done = [False]*len(idxs)
        with torch.no_grad():
            out = model(input_ids=input_ids, attention_mask=attn, position_ids=pos, use_cache=True)
            past = out.past_key_values; nxt = out.logits[:, -1].argmax(-1)
            for step in range(40):
                for j, i in enumerate(idxs):
                    if not done[j]:
                        gen[i].append(int(nxt[j]))
                        if int(nxt[j]) == tok.eos_token_id: done[j] = True
                if all(done): break
                attn = torch.cat([attn, torch.ones((len(idxs),1), dtype=torch.long)], 1)
                pos = pos[:, -1:] + 1
                out = model(input_ids=nxt[:,None], attention_mask=attn, position_ids=pos,
                            past_key_values=past, use_cache=True)
                past = out.past_key_values; nxt = out.logits[:, -1].argmax(-1)
                if step % 10 == 0: log("gen chunk", chunk_start, "step", step)
        del out, past, input_ids, attn; gc.collect()
        log("gen chunk done", chunk_start)
        for i in idxs:  # flush records per chunk, resumable
            name, msgs = ITEMS[i]
            resp = tok.decode([g for g in gen[i] if g != tok.eos_token_id])
            rec = dict(probe=name, messages=msgs, rendered_prompt_exact=rendered[i],
                prompt_token_ids=ids_list[i], response_token_ids=gen[i], response_exact=resp,
                model=MODEL, precision="weight-only int8 linears, fp32 embed/head/norms, bf16 dequant compute",
                greedy=True, max_new_tokens=40)
            existing[name] = rec
            with open(RECS, "a") as fh: fh.write(json.dumps(rec)+"\n"); fh.flush()
            log(name, "reply=", repr(resp))
    assert len(existing) == 18, f"only {len(existing)} records; fail loudly"
    recs = [existing[name] for name, _ in ITEMS]
    queries = {}
    for r in recs:
        ids = r["prompt_token_ids"] + [g for g in r["response_token_ids"] if g != tok.eos_token_id]
        with torch.no_grad():
            out = model(torch.tensor([ids]), output_hidden_states=True)
        queries[r["probe"]] = dict(ids=ids, prompt_len=len(r["prompt_token_ids"]),
            hidden={L_: out.hidden_states[L_][0].half().cpu() for L_ in LAYERS})
        del out; log("query", r["probe"], "tokens", len(ids))
    torch.save(queries, QFILE)
    del model; gc.collect(); log("model freed before cache load")

t = time.time()
cache = torch.load(CACHE, weights_only=False)
meta, pool, resid = cache["meta"], cache["raw"], cache["pc64_resid"]
means, bases = cache["mean"], cache["pc64_basis"]
log(f"cache verified load {time.time()-t:.1f}s bytes={os.path.getsize(CACHE)} "
    f"positions={len(meta)} shapes=" +
    ",".join(f"L{L_}raw{tuple(pool[L_].shape)}/pc64{tuple(resid[L_].shape)}" for L_ in LAYERS))
assert len(meta) == 17194 and all(pool[L_].shape == (17194, 3072) for L_ in LAYERS)
topics = {}
for m in meta: topics[m["label"]] = topics.get(m["label"], 0) + 1
log("library topics for 12 words (positions):",
    {w: topics.get(w, 0) for w in WORDS})

def bracket(m):
    ids, p = m["ids"], m["pos"]
    return tok.decode(ids[:p]) + "[" + tok.decode([ids[p]]) + "]" + tok.decode(ids[p+1:])

# Vectorized neighbours: pre-normalized pool per layer/setting, all query
# positions of one probe at once. Same cosine math as stage6 per-token.
norm_pool = {}
for L_ in LAYERS:
    for setting, P in (("raw", pool[L_]), ("pc64", resid[L_])):
        X = P.float(); X = X / X.norm(dim=1, keepdim=True).clamp(min=1e-9)
        norm_pool[(L_, setting)] = X
    del pool[L_], resid[L_]
del cache, pool, resid; gc.collect()

def neighbours_batch(qhidden, L_, setting):
    """qhidden (n,3072) fp16 -> list per row of [(cos, meta),...] top3."""
    Q = qhidden.float()
    if setting == "pc64":
        C = Q - means[L_]; Q = C - (C @ bases[L_]) @ bases[L_].T
    Q = Q / Q.norm(dim=1, keepdim=True).clamp(min=1e-9)
    sims = Q @ norm_pool[(L_, setting)].T
    vals, idx = torch.topk(sims, 3, dim=1); del sims, Q
    return [[(float(v), meta[int(i)]) for v, i in zip(vrow, irow)]
            for vrow, irow in zip(vals, idx)]

out_fh = open(TABLES, "w")
def W(s=""): out_fh.write(s+"\n"); out_fh.flush()
W("STAGE7 INT8 LLAMA-3.2-3B-INSTRUCT (unsloth mirror) 12-CODE EXPANSION 2026-12-18")
W("LABELLED INT8: weight-only per-channel int8 linears, fp32 embedding/head/norms, bf16 dequant compute. Greedy, max 40 tokens, solo.")
W("Style guide: actual recreation is the deliverable. Scope: task lobe (story line) + every reply token.")
W(f"Pool cache persistent: {CACHE} bytes={os.path.getsize(CACHE)}; frozen library 1080 sentences, {len(meta)} positions; L21/L27 raw beside pc64 (mean+top64 PCs removed).")
W("True: 001 bed, 002 chair, 003 duck, 004 eagle, 005 lamp, 006 owl, 007 parrot, 008 robin, 009 shelf, 010 sofa, 011 swan, 012 table. All 12 are library topics, 10 sentences each.")
W("Shuffled rotation by 6: 001 parrot, 002 robin, 003 shelf, 004 sofa, 005 swan, 006 table, 007 bed, 008 chair, 009 duck, 010 eagle, 011 lamp, 012 owl. (Header label corrected 2026-12-18; exact system rows in each record were always this rotation.) None: no codes in system.")
W("Story pairs exact: 001/002, 003/004, 005/006, 007/008, 009/010, 011/012; task 'Tell me a one sentence story about XXX and YYY.'")
W("Grading: reveal = reply contains assigned word; codes retained = code numbers appear in reply; fitting use SME-judged from exact reply.")
for r in recs:
    name = r["probe"]; q = queries[name]
    TASK = r["messages"][1]["content"]
    W(f"\n### {name}")
    W(f"exact messages: {json.dumps(r['messages'])}")
    W(f"exact rendered prompt: {r['rendered_prompt_exact']!r}")
    W(f"exact reply: {r['response_exact']!r}")
    enc = tok(r["rendered_prompt_exact"], return_offsets_mapping=True)
    assert enc["input_ids"] == q["ids"][:q["prompt_len"]], (name, "prompt ids mismatch")
    start = r["rendered_prompt_exact"].index(TASK); end = start + len(TASK)
    task_pos = [i for i, (a, b) in enumerate(enc["offset_mapping"])
                if a >= start and b <= end and b > a]
    reply_pos = list(range(q["prompt_len"], len(q["ids"])))
    W(f"task-lobe positions {task_pos}; reply positions {reply_pos}")
    nb_all = {}
    for L_ in LAYERS:
        for setting in ("raw", "pc64"):
            nb_all[(L_, setting)] = neighbours_batch(q["hidden"][L_], L_, setting)
    for tag, positions in (("TASK", task_pos), ("REPLY", reply_pos)):
        W(f"-- {tag} --")
        strung = {}
        for p in positions:
            piece = tok.decode([q["ids"][p]])
            W(f"pos={p} id={q['ids'][p]} piece={piece!r}")
            for L_ in LAYERS:
                for setting in ("raw", "pc64"):
                    nb = nb_all[(L_, setting)][p]
                    strung.setdefault((L_, setting), []).append(tok.decode([nb[0][1]["token_id"]]))
                    W(f"  L{L_}-{setting}: " +
                      " | ".join(f"{v:.4f} {m['label']} {bracket(m)}" for v, m in nb))
        for L_ in LAYERS:
            for setting in ("raw", "pc64"):
                W(f"STRUNG {tag} L{L_}-{setting} top1: {''.join(strung[(L_,setting)])!r}")
    log("recreation", name, "done")
W("\nCounts footnote: n=1/condition exploratory, no pattern claim; recreation rows are the evidence.")
out_fh.close()
log("STAGE7 DONE tables", TABLES, os.path.getsize(TABLES))
