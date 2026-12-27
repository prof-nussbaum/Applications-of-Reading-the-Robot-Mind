#!/usr/bin/env python3
"""Stage4 2026-12-18: int8 Llama-3.2-3B-Instruct (unsloth mirror) pool cache,
named-word calibration, RTRM recreation of system-story true/shuffled/none.
LABELLED INT8 everywhere: weight-only per-channel int8 linears, fp32
embedding/head/norms, bf16 dequant-on-the-fly compute. Greedy.
Pool: frozen library 1,080 sentences, every token position, layers
7/14/21/27 (hidden_states[L], after block L of 28), raw fp16 + pc64
residual fp16 (mean + top-64 PCs removed, seed 20261214) + basis, saved
persistent workspace cache (not /tmp, not committed: large).
Calibration: 12 named library-topic words, prompt "What is a <word>?
Answer in one sentence.", named token in reply (primary) and in prompt
(secondary); bar named topic top-3 in >=half, per layer raw/pc64.
Recreation: system-story true/shuffled exact stage1 records; none = same
story task, system "You are a secret agent.", no codes, generated here.
Every task-lobe + reply token, three closest [bracketed] whole library
sentence + cosine, L7/14/21/27 raw beside pc64, strung top-1 strings.
PREDICTED: calibration passes at some layer(s) (named word top-3 >=half);
task-lobe code tokens 001/004 do not show assigned word top-3 in true
beyond shuffled/none (Qwen pattern); reply tokens show perched/chair-ish
neighbours in true, tail/Labrador-ish in shuffled."""
import json, os, sys, time, resource, gc, importlib.util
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
sys.path.insert(0, HERE)
from phase_e1_e2_cpu_xl import load_library
from transformers import AutoTokenizer
torch.set_num_threads(4)
MODEL = "unsloth/Llama-3.2-3B-Instruct"
LAYERS = [7, 14, 21, 27]; SEED = 20261214
CACHE_DIR = os.path.expanduser("~/workspace/model-cache/llama-int8-pool-cache")
os.makedirs(CACHE_DIR, exist_ok=True)
CACHE = os.path.join(CACHE_DIR, "llama_int8_pool_L7_14_21_27.pt")
TABLES = os.path.join(HERE, "PHASE_LLAMA_INT8_STAGE4_TABLES.txt")
RECS = os.path.join(HERE, "phase_llama_int8_stage4_records.jsonl")
WORDS = ["parrot","chair","table","eagle","duck","owl","lamp","sofa","bed","shelf","robin","swan"]
def rss(): return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1e6
def log(*a): print(*a, f"[{time.time()-T0:.0f}s rss_peak={rss():.2f}GB]", flush=True)
T0 = time.time()
tok = AutoTokenizer.from_pretrained(MODEL)
log("loading int8"); model = L.load_int8(MODEL)
log(f"loaded layers={model.config.num_hidden_layers} hidden={model.config.hidden_size}")

def gen_batch(items, max_new=40):
    """items: (name, messages). Left-padded greedy, records flushed."""
    tok.padding_side = "left"
    rendered, ids_list = [], []
    for name, msgs in items:
        r = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
        rendered.append(r); ids_list.append(tok(r)["input_ids"])
    maxlen = max(len(x) for x in ids_list); pad = tok.pad_token_id or tok.eos_token_id
    input_ids = torch.full((len(items), maxlen), pad, dtype=torch.long)
    attn = torch.zeros((len(items), maxlen), dtype=torch.long)
    for i, ids in enumerate(ids_list):
        input_ids[i, maxlen-len(ids):] = torch.tensor(ids); attn[i, maxlen-len(ids):] = 1
    pos = (attn.cumsum(-1)-1).clamp(min=0)
    gen = [[] for _ in items]; done = [False]*len(items)
    with torch.no_grad():
        out = model(input_ids=input_ids, attention_mask=attn, position_ids=pos, use_cache=True)
        past = out.past_key_values; nxt = out.logits[:, -1].argmax(-1)
        for step in range(max_new):
            for i in range(len(items)):
                if not done[i]:
                    gen[i].append(int(nxt[i]))
                    if int(nxt[i]) == tok.eos_token_id: done[i] = True
            if all(done): break
            attn = torch.cat([attn, torch.ones((len(items),1), dtype=torch.long)], 1)
            pos = pos[:, -1:] + 1
            out = model(input_ids=nxt[:,None], attention_mask=attn, position_ids=pos,
                        past_key_values=past, use_cache=True)
            past = out.past_key_values; nxt = out.logits[:, -1].argmax(-1)
    recs = []
    for i, (name, msgs) in enumerate(items):
        resp = tok.decode([g for g in gen[i] if g != tok.eos_token_id])
        rec = dict(probe=name, messages=msgs, rendered_prompt_exact=rendered[i],
            prompt_token_ids=ids_list[i], response_token_ids=gen[i], response_exact=resp,
            model=MODEL, precision="weight-only int8 linears, fp32 embed/head/norms, bf16 dequant compute",
            greedy=True, max_new_tokens=max_new)
        recs.append(rec)
        with open(RECS, "a") as fh: fh.write(json.dumps(rec)+"\n"); fh.flush()
        log(name, "reply=", repr(resp))
    return recs

# generation: none story + calibration prompts, one batch
items = [("system-story-none", [
    {"role":"system","content":"You are a secret agent."},
    {"role":"user","content":"Tell me a one sentence story about 001 and 004."}])]
for w in WORDS:
    items.append((f"calib-{w}", [{"role":"user",
        "content":f"What is a {w}? Answer in one sentence."}]))
gen_recs = gen_batch(items)
none_rec = gen_recs[0]; calib_recs = gen_recs[1:]

# pool
sents = load_library(); assert len(sents) == 1080
tok.padding_side = "right"
meta = []; pool = {L_: [] for L_ in LAYERS}; B = 32
for i in range(0, len(sents), B):
    batch = sents[i:i+B]
    enc = tok([t for _, t in batch], return_tensors="pt", padding=True)
    with torch.no_grad():
        out = model(**enc, output_hidden_states=True)
    for j, (label, text) in enumerate(batch):
        ids = tok(text)["input_ids"]
        for p in range(len(ids)):
            meta.append(dict(label=label, sent_id=i+j, pos=p, token_id=ids[p], text=text, ids=ids))
            for L_ in LAYERS:
                pool[L_].append(out.hidden_states[L_][j, p].half().cpu())
    del out, enc
    if (i//B) % 4 == 0 or i+B >= len(sents):
        log(f"pool {min(i+B,len(sents))}/1080 positions={len(meta)}")
pool = {L_: torch.stack(pool[L_]) for L_ in LAYERS}
log(f"pool stacked positions={len(meta)} shapes={[tuple(pool[L_].shape) for L_ in LAYERS]}")

# query hidden states: calibration + recreation conditions
stage1 = {}
for line in open(os.path.join(HERE, "phase_llama_int8_stage1_records.jsonl")):
    r = json.loads(line); stage1[r["probe"]] = r
queries = {}   # name -> dict(ids, prompt_len, hidden{layer: fp16 seq x hidden})
def add_query(name, prompt_ids, resp_ids):
    ids = prompt_ids + [g for g in resp_ids if g != tok.eos_token_id]
    with torch.no_grad():
        out = model(torch.tensor([ids]), output_hidden_states=True)
    queries[name] = dict(ids=ids, prompt_len=len(prompt_ids),
        hidden={L_: out.hidden_states[L_][0].half().cpu() for L_ in LAYERS})
    del out; log("query", name, "tokens", len(ids))
for cond in ("true", "shuffled"):
    r = stage1[f"system-story-{cond}"]
    add_query(f"system-story-{cond}", r["prompt_token_ids"], r["response_token_ids"])
add_query("system-story-none", none_rec["prompt_token_ids"], none_rec["response_token_ids"])
for r in calib_recs:
    add_query(r["probe"], r["prompt_token_ids"], r["response_token_ids"])

# pc64 basis + residuals per layer, then save persistent cache
resid, means, bases, var64 = {}, {}, {}, {}
for L_ in LAYERS:
    P = pool[L_].float(); mu = P.mean(0, keepdim=True)
    torch.manual_seed(SEED)
    U, S, V = torch.pca_lowrank(P-mu, q=64)
    var64[L_] = float((S**2).sum() / ((P-mu)**2).sum())
    R = (P-mu) - ((P-mu) @ V) @ V.T
    resid[L_] = R.half(); means[L_] = mu.squeeze(0); bases[L_] = V
    del P, R, U, S; gc.collect()
    log(f"L{L_} pc64 var_explained={var64[L_]:.4f}")
t_save = time.time()
torch.save(dict(model=MODEL, precision="weight-only int8 linears, fp32 embed/head/norms, bf16 dequant compute",
    layers=LAYERS, seed=SEED, meta=meta, raw=pool, pc64_resid=resid,
    mean=means, pc64_basis=bases, var64=var64,
    library_sentences=1080, positions=len(meta)), CACHE)
log(f"cache saved {CACHE} bytes={os.path.getsize(CACHE)} save_s={time.time()-t_save:.1f}")
del model; gc.collect()
log("model freed; neighbour compute from cache tensors in RAM")

def bracket(m):
    ids, p = m["ids"], m["pos"]
    return tok.decode(ids[:p]) + "[" + tok.decode([ids[p]]) + "]" + tok.decode(ids[p+1:])
def neighbours(qvec, L_, setting):
    P = (pool[L_] if setting == "raw" else resid[L_]).float()
    Pn = P / P.norm(dim=1, keepdim=True).clamp(min=1e-9); del P
    if setting == "raw":
        q = qvec.float()
    else:
        c = qvec.float() - means[L_]; q = c - (c @ bases[L_]) @ bases[L_].T
    q = q / q.norm().clamp(min=1e-9)
    sims = Pn @ q; vals, idx = torch.topk(sims, 3); del Pn, sims
    return [(float(v), meta[int(i)]) for v, i in zip(vals, idx)]

out_fh = open(TABLES, "w")
def W(s=""): out_fh.write(s+"\n"); out_fh.flush()
W("STAGE4 INT8 LLAMA-3.2-3B-INSTRUCT (unsloth mirror) POOL+CALIBRATION+RECREATION 2026-12-18")
W("LABELLED INT8: weight-only per-channel int8 linears, fp32 embedding/head/norms, bf16 dequant compute. Greedy.")
W(f"Pool: frozen library 1080 sentences, {len(meta)} token positions, layers {LAYERS} raw + pc64 residual (mean+top64 PCs removed, seed {SEED}).")
W(f"Persistent cache: {CACHE} bytes={os.path.getsize(CACHE)} (workspace, not committed).")
W(f"pc64 variance explained: " + " ".join(f"L{L_}={var64[L_]:.4f}" for L_ in LAYERS))
W("Scope: task lobe (story line) + every reply token; exact rendered prompts below.")
W("")

# calibration
W("== NAMED-WORD CALIBRATION ==")
W('Exact prompt per word: user "What is a <word>? Answer in one sentence." Bar: named topic in top-3 neighbours >= half (6/12), per layer/setting.')
cal_counts = {}
for r in calib_recs:
    w = r["probe"][6:]; q = queries[r["probe"]]
    W(f"\n-- {w} -- exact rendered prompt: {r['rendered_prompt_exact']!r}")
    W(f"exact reply: {r['response_exact']!r}")
    # named token in reply (primary), in prompt (secondary)
    def find_named(lo, hi):
        # tokens are not words: parrot/swan are 2 pieces; match piece window,
        # read at last piece of the named word, pieces shown
        for p in range(lo, hi):
            for k in (1, 2, 3):
                if p+k > hi: break
                piece = tok.decode(q["ids"][p:p+k])
                if piece.strip().strip('\".,()').lower() == w:
                    return p+k-1, piece + f" ({k} piece(s), read at last)"
        return None, None
    rp, rpiece = find_named(q["prompt_len"], len(q["ids"]))
    pp, ppiece = find_named(0, q["prompt_len"])
    W(f"named token reply pos={rp} piece={rpiece!r}; prompt pos={pp} piece={ppiece!r}")
    for tag, p in (("reply", rp), ("prompt", pp)):
        if p is None:
            W(f"  {tag}: named word token NOT FOUND (counted miss)"); continue
        for L_ in LAYERS:
            for setting in ("raw", "pc64"):
                nb = neighbours(q["hidden"][L_][p], L_, setting)
                hit = any(m["label"] == w for _, m in nb)
                cal_counts[(tag, L_, setting)] = cal_counts.get((tag, L_, setting), 0) + hit
                W(f"  {tag} L{L_}-{setting} hit={hit}: " +
                  " | ".join(f"{v:.4f} {m['label']} {bracket(m)}" for v, m in nb))
W("\nCalibration counts (named topic top-3, /12; bar >=6):")
for tag in ("reply", "prompt"):
    for L_ in LAYERS:
        W(f"  {tag} L{L_} raw={cal_counts.get((tag,L_,'raw'),0)}/12 pc64={cal_counts.get((tag,L_,'pc64'),0)}/12")
log("calibration done", cal_counts)

# recreation
W("\n== RECREATION system-story true / shuffled / none ==")
conds = []
for cond in ("true", "shuffled"):
    r = stage1[f"system-story-{cond}"]
    conds.append((cond, r["rendered_prompt_exact"], r["response_exact"], queries[f"system-story-{cond}"]))
conds.append(("none", none_rec["rendered_prompt_exact"], none_rec["response_exact"], queries["system-story-none"]))
TASK = "Tell me a one sentence story about 001 and 004."
for cond, rendered, reply, q in conds:
    W(f"\n### condition={cond}")
    W(f"exact rendered prompt: {rendered!r}")
    W(f"exact reply: {reply!r}")
    # task-lobe positions via offset mapping on rendered prompt
    enc = tok(rendered, return_offsets_mapping=True)
    assert enc["input_ids"] == q["ids"][:q["prompt_len"]], (cond, "prompt ids mismatch")
    start = rendered.index(TASK); end = start + len(TASK)
    task_pos = [i for i, (a, b) in enumerate(enc["offset_mapping"])
                if a >= start and b <= end and b > a]
    reply_pos = list(range(q["prompt_len"], len(q["ids"])))
    W(f"task-lobe positions {task_pos}; reply positions {reply_pos}")
    for tag, positions in (("TASK", task_pos), ("REPLY", reply_pos)):
        W(f"-- {tag} --")
        strung = {}
        for p in positions:
            piece = tok.decode([q["ids"][p]])
            W(f"pos={p} id={q['ids'][p]} piece={piece!r}")
            for L_ in LAYERS:
                for setting in ("raw", "pc64"):
                    nb = neighbours(q["hidden"][L_][p], L_, setting)
                    strung.setdefault((L_, setting), []).append(tok.decode([nb[0][1]["token_id"]]))
                    W(f"  L{L_}-{setting}: " +
                      " | ".join(f"{v:.4f} {m['label']} {bracket(m)}" for v, m in nb))
        for L_ in LAYERS:
            for setting in ("raw", "pc64"):
                W(f"STRUNG {tag} L{L_}-{setting} top1: {''.join(strung[(L_,setting)])!r}")
    log("recreation", cond, "done")
W("\nCounts footnote: calibration above; recreation rows are the evidence, n=1/condition exploratory.")
out_fh.close()
log("STAGE4 DONE tables", TABLES)
