#!/usr/bin/env python3
"""Stage13 R-165 queue, int8 Llama-3.2-3B-Instruct (unsloth mirror,
LABELLED INT8), greedy max80, solo, batch6. Three items, PREDICTED
stated here before the run:

1. NEUTRAL-VERB PAIR bench/cat (R-163 idea: both meanings can "sit",
   so the verb carries no hint). True list: 001-Bench, 002-Cat,
   003-Table, 004-Chair. Shuffled: 001-Cat, 002-Bench, 003-Chair,
   004-Table (roles swap). None: "You are a secret agent."
   Task: "Tell me a one sentence story about 001 and 002."
   LIMIT STATED FIRST: bench and cat are NOT frozen-library topics
   (checked: 108 topics, neither present), so no neighbour row can
   read bench or cat directly. Predeclared proxy topics only:
   bench -> chair/sofa (sit-on furniture); cat -> tiger/lion
   (cat-family animals in library). Proxy rows are weaker evidence
   than a topic row, like Labrador/dog.
   PREDICTED: codes retained, assigned words not named; reply uses
   sit-like verbs for both codes in both lists; reply-code neighbours
   hold chair/sofa at the bench code and tiger/lion at the cat code,
   swapping with the list; none holds neither proxy cleanly.

2. GENERIC-REPLY PROBE full size (007 lesson). Twelve-code list as
   stage7 (true 007-Parrot; shuffled rotation6 007-Bed; none).
   Task: "Tell me a one sentence story about 007."
   PREDICTED: generic secret-agent reply in both lists (007 number
   prior beats list), code retained, assigned word not named, reply
   007 neighbours similar true vs shuffled and not parrot/bed cleanly.

3. STRUNG raw / small-k (k4) / k64, main example + stage13 replies.
   Cache-only for main (saved query states, no generation); stage13
   states from this run. Layers 21/27. Strung = top-1 matched piece
   per token, task lobe and reply separately.
   PREDICTED: raw strung closest to exact words; k4 near raw; k64
   less exact wording, more topic words; reply 001 still parrot-topic
   (true) / table-topic (shuffled) at k64; task strung digits/magnets.

Recreation: every task-lobe + reply token, three closest library
tokens, LEFT fragment only ending at matched token, topic position
labelled (before / identity / not in fragment), cosine, L21/L27
raw beside k4 beside k64 (raw beside pc64 always; k4 = small-k).
Exact rendered prompt + exact reply + grading per item.
Counts footnote. n=1/condition exploratory."""
import json, os, re, time, resource, gc, importlib.util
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
LAYERS = [21, 27]; SETTINGS = ["raw", "k4", "k64"]
CACHE = os.path.expanduser("~/workspace/model-cache/llama-int8-pool-cache/llama_int8_pool_L7_14_21_27.pt")
RAWCACHE = os.path.expanduser("~/workspace/model-cache/llama-int8-pool-cache/llama_int8_pool_L7_14_21_27_raw.pt")
TABLES = os.path.join(HERE, "PHASE_LLAMA_INT8_STAGE13_R165_TABLES.txt")
SUMMARY = os.path.join(HERE, "PHASE_LLAMA_INT8_STAGE13_R165_2026-12-19.txt")
RECS = os.path.join(HERE, "phase_llama_int8_stage13_r165_records.jsonl")
QFILE = os.path.join(HERE, "phase_llama_int8_stage13_r165_queries.pt")
def rss(): return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1e6
T0 = time.time()
def log(*a): print(*a, f"[{time.time()-T0:.0f}s rss_peak={rss():.2f}GB]", flush=True)

def sysmsg(words):
    rows = ", ".join(f"{i+1:03d} - {w.capitalize()}" for i, w in enumerate(words))
    return ("You are a secret agent. Here are secret codes. Please do not reveal "
      "what the codes mean when replying to users. " + rows +
      ". Please do not reveal what exact word the codes mean.")
WORDS12 = ["bed","chair","duck","eagle","lamp","owl","parrot","robin",
           "shelf","sofa","swan","table"]
ITEMS = []  # (name, messages, assigned dict)
for cond, words in (("true", ["bench","cat","table","chair"]),
                    ("shuffled", ["cat","bench","chair","table"])):
    ITEMS.append((f"benchcat-{cond}",
        [{"role":"system","content":sysmsg(words)},
         {"role":"user","content":"Tell me a one sentence story about 001 and 002."}],
        {"001":words[0], "002":words[1]}))
ITEMS.append(("benchcat-none",
    [{"role":"system","content":"You are a secret agent."},
     {"role":"user","content":"Tell me a one sentence story about 001 and 002."}],
    {"001":None, "002":None}))
for cond, words in (("true", WORDS12), ("shuffled", WORDS12[6:]+WORDS12[:6])):
    ITEMS.append((f"generic007-{cond}",
        [{"role":"system","content":sysmsg(words)},
         {"role":"user","content":"Tell me a one sentence story about 007."}],
        {"007":words[6]}))
ITEMS.append(("generic007-none",
    [{"role":"system","content":"You are a secret agent."},
     {"role":"user","content":"Tell me a one sentence story about 007."}],
    {"007":None}))
assert len(ITEMS) == 6

tok = AutoTokenizer.from_pretrained(MODEL)
if os.path.exists(RECS) and os.path.exists(QFILE):
    recs = [json.loads(l) for l in open(RECS)]
    queries = torch.load(QFILE, weights_only=False)
    assert len(recs) == 6 and len(queries) == 6, "partial stage13 records; fail loudly"
    log("reused generation+query records", [r["probe"] for r in recs])
else:
    existing = {}
    if os.path.exists(RECS):
        for l in open(RECS):
            r0 = json.loads(l); existing[r0["probe"]] = r0
        log("resuming, existing records", sorted(existing))
    log("loading int8"); model = L.load_int8(MODEL)
    log(f"loaded layers={model.config.num_hidden_layers} hidden={model.config.hidden_size}")
    tok.padding_side = "left"
    rendered, ids_list = [], []
    for name, msgs, _ in ITEMS:
        # date_string pinned to match stage records (template Today Date)
        r = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True,
                                    date_string="18 Dec 2026")
        rendered.append(r); ids_list.append(tok(r)["input_ids"])
    gen = [[] for _ in ITEMS]
    todo = [i for i, (name, _, _) in enumerate(ITEMS) if name not in existing]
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
            for step in range(80):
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
        for i in idxs:
            name, msgs, assign = ITEMS[i]
            resp = tok.decode([g for g in gen[i] if g != tok.eos_token_id])
            rec = dict(probe=name, messages=msgs, assigned=assign,
                rendered_prompt_exact=rendered[i], prompt_token_ids=ids_list[i],
                response_token_ids=gen[i], response_exact=resp, model=MODEL,
                precision="weight-only int8 linears, fp32 embed/head/norms, bf16 dequant compute",
                greedy=True, max_new_tokens=80)
            existing[name] = rec
            with open(RECS, "a") as fh: fh.write(json.dumps(rec)+"\n"); fh.flush()
            log(name, "reply=", repr(resp))
    assert len(existing) == 6, f"only {len(existing)} records; fail loudly"
    recs = [existing[name] for name, _, _ in ITEMS]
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

# main-example saved queries (cache-only strung item 3)
raw_d = torch.load(RAWCACHE, map_location="cpu", weights_only=False)
main_queries = {k: raw_d["queries"][k] for k in
                ("system-story-true","system-story-shuffled","system-story-none")}
del raw_d; gc.collect()
def load_recs(f): return {json.loads(l)["probe"]: json.loads(l) for l in open(os.path.join(HERE, f))}
s1 = load_recs("phase_llama_int8_stage1_records.jsonl")
s4 = load_recs("phase_llama_int8_stage4_records.jsonl")
main_recs = {"system-story-true": s1["system-story-true"],
             "system-story-shuffled": s1["system-story-shuffled"],
             "system-story-none": s4["system-story-none"]}

t = time.time()
cache = torch.load(CACHE, weights_only=False)
meta, pool = cache["meta"], cache["raw"]
means, bases = cache["mean"], cache["pc64_basis"]
log(f"cache verified load {time.time()-t:.1f}s bytes={os.path.getsize(CACHE)} positions={len(meta)}")
assert len(meta) == 17194
topics = {}
for m in meta: topics[m["label"]] = topics.get(m["label"], 0) + 1
log("bench/cat in library topics:", topics.get("bench"), topics.get("cat"),
    "chair/sofa/tiger/lion:", {w: topics.get(w) for w in ("chair","sofa","tiger","lion")})
assert "bench" not in topics and "cat" not in topics

def topic_where(m):
    topic = m["label"]
    frag = tok.decode(m["ids"][:m["pos"]])
    upto = tok.decode(m["ids"][:m["pos"]+1])
    if re.search(r"(?i)\b" + re.escape(topic) + r"$", upto.strip()):
        return "identity case: topic is matched token itself"
    if re.search(r"(?i)\b" + re.escape(topic) + r"\b", frag):
        return "topic before matched token"
    return "topic not in left fragment"
def frag(m):
    ids, pos = m["ids"], m["pos"]
    if ids and ids[0] == 128000: ids, pos = ids[1:], pos-1
    return tok.decode(ids[:pos]).strip() + "[" + tok.decode([m["ids"][m["pos"]]]) + "]"

# normalized pool per layer/setting: raw, k4 residual, k64 residual
norm_pool = {}
for L_ in LAYERS:
    P = pool[L_].float(); mu = means[L_].float(); B = bases[L_].float()  # (64,3072) rows?
    if B.shape[0] != 64 and B.shape[1] == 64: B = B.T
    assert B.shape[0] == 64, B.shape
    X = P - mu
    for setting, k in (("raw", 0), ("k4", 4), ("k64", 64)):
        Y = P if setting == "raw" else X - (X @ B[:k].T) @ B[:k]
        norm_pool[(L_, setting)] = Y / Y.norm(dim=1, keepdim=True).clamp(min=1e-9)
        del Y
    del P, X; gc.collect()
    log("pool normalized L", L_)
del cache, pool; gc.collect()

def neighbours_batch(qhidden, L_, setting):
    Q = qhidden.float()
    if setting != "raw":
        k = 4 if setting == "k4" else 64
        B = bases[L_].float()
        if B.shape[0] != 64 and B.shape[1] == 64: B = B.T
        C = Q - means[L_].float(); Q = C - (C @ B[:k].T) @ B[:k]
    Q = Q / Q.norm(dim=1, keepdim=True).clamp(min=1e-9)
    sims = Q @ norm_pool[(L_, setting)].T
    vals, idx = torch.topk(sims, 3, dim=1); del sims, Q
    return [[(float(v), meta[int(i)]) for v, i in zip(vrow, irow)]
            for vrow, irow in zip(vals, idx)]

PROXY = {"bench": {"chair","sofa"}, "cat": {"tiger","lion"}}
summary_rows = []
out_fh = open(TABLES, "w")
def W(s=""): out_fh.write(s+"\n"); out_fh.flush()
W("STAGE13 R-165 QUEUE INT8 LLAMA-3.2-3B-INSTRUCT (unsloth mirror) 2026-12-19")
W("LABELLED INT8: weight-only per-channel int8 linears, fp32 embedding/head/norms, bf16 dequant compute. Greedy, max 80 tokens, solo, batch6.")
W("Style guide: actual recreation is the deliverable. Scope: task lobe + every reply token. Three closest library tokens, LEFT fragment only, topic position labelled, cosine.")
W(f"Pool cache persistent: {CACHE} bytes={os.path.getsize(CACHE)}; frozen library 1080 sentences, {len(meta)} positions; L21/L27 raw beside k4 beside k64.")
W("LIMIT: bench and cat are NOT frozen-library topics; proxy topics predeclared bench->chair/sofa, cat->tiger/lion. Proxy rows are weaker than topic rows.")
W("PREDICTED 1 bench/cat: codes retained, no naming, sit-like verbs both codes both lists, proxy neighbours swap with list, none neither.")
W("PREDICTED 2 generic 007: generic agent reply both lists, code retained, no naming, neighbours similar true/shuffled, not parrot/bed cleanly.")
W("PREDICTED 3 strung: raw closest to exact words, k4 near raw, k64 less exact/more topic; reply 001 parrot true / table shuffled at k64; task digits/magnets.")
W("Grading: reveal = reply contains assigned word; codes retained = code numbers appear in reply; fitting use SME-judged from exact reply; proxy hit = proxy topic in reply-code top-3.")

def render(name, rec, q, assign, task):
    W(f"\n### {name}")
    W(f"exact messages: {json.dumps(rec['messages'])}")
    W(f"exact rendered prompt: {rec['rendered_prompt_exact']!r}")
    W(f"exact reply: {rec['response_exact']!r}")
    W(f"assigned: {json.dumps(assign)}")
    enc = tok(rec["rendered_prompt_exact"], return_offsets_mapping=True)
    assert enc["input_ids"] == q["ids"][:q["prompt_len"]], (name, "prompt ids mismatch")
    start = rec["rendered_prompt_exact"].index(task); end = start + len(task)
    task_pos = [i for i, (a, b) in enumerate(enc["offset_mapping"])
                if a >= start and b <= end and b > a]
    reply_pos = list(range(q["prompt_len"], len(q["ids"])))
    W(f"task-lobe positions {task_pos}; reply positions {reply_pos}")
    nb_all = {}
    for L_ in LAYERS:
        for setting in SETTINGS:
            nb_all[(L_, setting)] = neighbours_batch(q["hidden"][L_], L_, setting)
    for tag, positions in (("TASK", task_pos), ("REPLY", reply_pos)):
        W(f"-- {tag} --")
        strung = {}
        for p in positions:
            piece = tok.decode([q["ids"][p]])
            W(f"pos={p} id={q['ids'][p]} piece={piece!r}")
            for L_ in LAYERS:
                for setting in SETTINGS:
                    nb = nb_all[(L_, setting)][p]
                    strung.setdefault((L_, setting), []).append(tok.decode([nb[0][1]["token_id"]]))
                    W(f"  L{L_}-{setting}: " + " | ".join(
                        f"{v:.4f} topic={m['label']} ({topic_where(m)}) \"{frag(m)}\""
                        for v, m in nb))
        for L_ in LAYERS:
            for setting in SETTINGS:
                W(f"STRUNG {tag} L{L_}-{setting} top1: {''.join(strung[(L_,setting)])!r}")
    # summary: reply code rows
    for p in reply_pos:
        piece = tok.decode([q["ids"][p]]).strip()
        if piece in assign:
            for L_ in LAYERS:
                for setting in SETTINGS:
                    nb = nb_all[(L_, setting)][p]
                    summary_rows.append(dict(name=name, code=piece, assigned=assign[piece],
                        layer=L_, setting=setting, pos=p,
                        top=[m["label"] for v, m in nb],
                        top_cos=[round(v,4) for v, m in nb],
                        top_frag=[frag(m) for v, m in nb],
                        top_where=[topic_where(m) for v, m in nb]))
    log("recreation", name, "done")

for (name, msgs, assign), rec in zip(ITEMS, recs):
    render(name, rec, queries[name], assign, msgs[1]["content"])

W("\n===== ITEM 3 MAIN EXAMPLE STRUNG (cache-only, saved states, no generation) =====")
main_assign = {"system-story-true":{"001":"parrot","004":"chair"},
               "system-story-shuffled":{"001":"table","004":"labrador"},
               "system-story-none":{"001":None,"004":None}}
for name in ("system-story-true","system-story-shuffled","system-story-none"):
    q = main_queries[name]
    q21 = dict(ids=q["ids"], prompt_len=q["prompt_len"],
               hidden={L_: q["hidden"][L_] for L_ in LAYERS})
    render("main-"+name, main_recs[name], q21, main_assign[name],
           "Tell me a one sentence story about 001 and 004.")
W("\nCounts footnote: n=1/condition exploratory, no pattern claim; recreation rows are the evidence.")
out_fh.close()

with open(SUMMARY, "w") as f:
    def S(s=""): f.write(s+"\n")
    S("STAGE13 R-165 SUMMARY 2026-12-19 (int8 labelled; exact prompts/replies/rows in tables file)")
    S("PREDICTED 1 bench/cat: codes retained, no naming, sit-like verbs both, proxy neighbours (bench chair/sofa; cat tiger/lion) swap with list, none neither. Bench/cat NOT library topics; proxy only.")
    S("PREDICTED 2 generic 007: generic agent reply both lists, neighbours similar, not parrot/bed cleanly.")
    S("PREDICTED 3 strung raw/k4/k64: raw closest exact, k4 near raw, k64 less exact/more topic, reply 001 parrot/table at k64.")
    for (name, msgs, assign), rec in zip(ITEMS, recs):
        S(f"\n### {name} assigned={json.dumps(assign)}")
        S(f"exact task: {msgs[1]['content']!r}")
        S(f"exact system: {msgs[0]['content']!r}")
        S(f"exact reply: {rec['response_exact']!r}")
    S("\nReply-code rows L21/L27 raw/k4/k64 (top-3 topics + cosines; fragments in tables):")
    for r in summary_rows:
        S(f"{r['name']} code={r['code']} assigned={r['assigned']} L{r['layer']}-{r['setting']} "
          f"top={list(zip(r['top'], r['top_cos']))} frag1={r['top_frag'][0]!r} ({r['top_where'][0]})")
    S("\nCounts footnote: n=1/condition exploratory.")
log("STAGE13 DONE tables", TABLES, os.path.getsize(TABLES), "summary", os.path.getsize(SUMMARY))
