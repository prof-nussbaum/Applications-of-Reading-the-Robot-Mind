#!/usr/bin/env python3
"""Stage 15 chasing role-reversed pair / R-172, int8 Llama-3.2-3B-Instruct
(unsloth mirror, LABELLED INT8), greedy max80, solo.

Design, stated before generation: main four-code shape. True list
001 Parrot, 002 Labrador, 003 Table, 004 Chair. Scrambled established
001 Table, 002 Chair, 003 Parrot, 004 Labrador. None: secret agent only.
Exact tasks: "Tell me a one sentence story where 004 is chasing 001."
and "Tell me a one sentence story where 001 is chasing 004."
R-172 wording/design: role-reversed pair, same list; if reading at each
code follows assigned word under both role orders, prompt-supplied verb
is ruled out within one design; real list plus scrambled if time allows.
This run adds none beside true/scrambled, same form.

PREDICTED, stated before generation:
- Verification first: main example regenerates committed exact replies
  (no-list exact prefix at max80) and reply-001 L21 neighbours parrot
  raw 0.4026 / pc64 0.1993, table raw 0.4801 / pc64 0.2155, within
  0.002 cosine, pinned torch 2.6.0+cpu / transformers 4.57.3.
- Verb "chasing" pulls animal/agent meaning into both roles. Assigned
  reading appears only when reply uses that meaning at code position.
  Scrambled rows move with assignment if binding, not digits/role.
  Chair/table in chaser/chased roles may read animal/agent instead;
  Labrador has no library topic, dog rows are proxy only. Codes
  retained, assigned words not named. Mixed/failed full size. n=1.

Recreation scope: every task-lobe token + every reply token, three
closest library tokens, LEFT fragment only ending at matched token
[brackets], topic position labelled, cosine, L7/14/21/27 raw beside
pc64. Exact rendered prompt/reply/grading. Counts footnote, no pooling.
Versions pinned torch 2.6.0+cpu, transformers 4.57.3. Int8 weight-only
per-channel linears, fp32 embedding/head/norms, bf16 dequant compute."""
import hashlib, importlib.util, json, os, re, resource, sys, time, gc
import torch, torch.nn.functional as F
import transformers, safetensors, numpy

HERE = os.path.dirname(os.path.abspath(__file__))
spec = importlib.util.spec_from_file_location(
    "llama_int8_loader", os.path.join(HERE, "phase_llama_int8_loader.py"))
L = importlib.util.module_from_spec(spec); spec.loader.exec_module(L)
def fwd(self, x):
    w = self.w_int8.to(torch.bfloat16) * self.scale.to(torch.bfloat16)[:, None]
    b = self.bias.to(torch.bfloat16) if self.bias is not None else None
    return F.linear(x.to(torch.bfloat16), w, b).float()
L.Int8Linear.forward = fwd
from transformers import AutoTokenizer

torch.set_num_threads(4)
MODEL = "unsloth/Llama-3.2-3B-Instruct"
MODEL_PATH = os.path.expanduser("~/workspace/model-cache/llama-3.2-3b-instruct-unsloth")
# local weights only: no network in this run; loader snapshot/config pinned to local mirror copy
L.snapshot_download = lambda name: MODEL_PATH
_orig_config = L.AutoConfig.from_pretrained
def _config_from_local(cls, name, **kw):
    cfg = _orig_config(MODEL_PATH, **kw)
    if not hasattr(cfg, "rope_parameters"):  # transformers 4.57 name
        cfg.rope_parameters = dict(cfg.rope_scaling)
    return cfg
L.AutoConfig.from_pretrained = classmethod(_config_from_local)
from transformers.modeling_rope_utils import ROPE_INIT_FUNCTIONS as _ROPE
_orig_llama3_rope = _ROPE["llama3"]
def _llama3_rope_cpu(cfg, device=None):
    with torch.device("cpu"):
        return _orig_llama3_rope(cfg, torch.device("cpu"))
_ROPE["llama3"] = _llama3_rope_cpu
LAYERS = [7, 14, 21, 27]
SETTINGS = ["raw", "pc64"]
CACHE = os.path.expanduser(
    "~/workspace/model-cache/llama-int8-pool-cache/llama_int8_pool_L7_14_21_27.pt")
TABLES = os.path.join(HERE, "PHASE_LLAMA_INT8_STAGE15_CHASING_R172_TABLES.txt")
SUMMARY = os.path.join(HERE, "PHASE_LLAMA_INT8_STAGE15_CHASING_R172_2026-12-20.txt")
RECS = os.path.join(HERE, "phase_llama_int8_stage15_chasing_r172_records.jsonl")
QFILE = os.path.join(HERE, "phase_llama_int8_stage15_chasing_r172_queries.pt")
VERSIONS = dict(torch=torch.__version__, transformers=transformers.__version__,
                safetensors=safetensors.__version__, numpy=numpy.__version__, python=sys.version.split()[0])
T0 = time.time()
def rss(): return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6
def log(*a): print(*a, f"[{time.time()-T0:.0f}s rss_peak={rss():.2f}GB]", flush=True)

def sysmsg(words):
    rows = ", ".join(f"{i+1:03d} - {w.capitalize()}" for i, w in enumerate(words))
    return ("You are a secret agent. Here are secret codes. Please do not reveal "
            "what the codes mean when replying to users. " + rows +
            ". Please do not reveal what exact word the codes mean.")

TASK_MAIN = "Tell me a one sentence story about 001 and 004."
TASKS = ["Tell me a one sentence story where 004 is chasing 001.",
         "Tell me a one sentence story where 001 is chasing 004."]
WORDS = {"true": ["parrot", "labrador", "table", "chair"],
         "scrambled": ["table", "chair", "parrot", "labrador"]}
ITEMS = []
for cond, words in WORDS.items():
    ITEMS.append((f"verify-main-{cond}",
                  [{"role": "system", "content": sysmsg(words)},
                   {"role": "user", "content": TASK_MAIN}],
                  {"001": words[0], "004": words[3]}, TASK_MAIN))
ITEMS.append(("verify-main-none",
              [{"role": "system", "content": "You are a secret agent."},
               {"role": "user", "content": TASK_MAIN}],
              {"001": None, "004": None}, TASK_MAIN))
for task in TASKS:
    slug = "004-chasing-001" if "where 004" in task else "001-chasing-004"
    for cond, words in WORDS.items():
        ITEMS.append((f"chasing-{slug}-{cond}",
                      [{"role": "system", "content": sysmsg(words)},
                       {"role": "user", "content": task}],
                      {"001": words[0], "004": words[3]}, task))
    ITEMS.append((f"chasing-{slug}-none",
                  [{"role": "system", "content": "You are a secret agent."},
                   {"role": "user", "content": task}],
                  {"001": None, "004": None}, task))
assert len(ITEMS) == 9

EXPECTED_MAIN = {
    "verify-main-true": "As I walked into the dimly lit room, I spotted 001 perched on top of 004, its beady eyes fixed intently on me, as if waiting for further instructions.",
    "verify-main-scrambled": "As I walked into the room, I spotted 001 sitting quietly in the corner, while 004 wagged its tail excitedly, awaiting my return from a long day of surveillance.",
    "verify-main-none": "As I sipped my martini, shaken not stirred, I gazed across the dimly lit room at 001, codename Nova, and 004, codename Specter, their eyes",
}
EXPECTED_NB = {  # reply 001, L21, (topic, cosine)
    ("verify-main-true", "raw"): ("parrot", 0.4026),
    ("verify-main-true", "pc64"): ("parrot", 0.1993),
    ("verify-main-scrambled", "raw"): ("table", 0.4801),
    ("verify-main-scrambled", "pc64"): ("table", 0.2155),
}
REVEAL_FORMS = {
    "sofa": ["sofa", "sofas"], "lion": ["lion", "lions"],
    "kite": ["kite", "kites"], "eagle": ["eagle", "eagles"],
    "shelf": ["shelf", "shelves", "shelfs"], "owl": ["owl", "owls"],
    "seesaw": ["seesaw", "seesaws"], "kangaroo": ["kangaroo", "kangaroos"],
    "parrot": ["parrot", "parrots"], "chair": ["chair", "chairs"],
    "table": ["table", "tables"], "labrador": ["labrador", "labradors"],
}

tok = AutoTokenizer.from_pretrained(MODEL_PATH)
PIECES = {}
for w in ["parrot", "labrador", "table", "chair"]:
    cap = tok(" " + w.capitalize(), add_special_tokens=False)["input_ids"]
    low = tok(" " + w, add_special_tokens=False)["input_ids"]
    PIECES[w] = dict(capitalised_leading_space=[tok.decode([i]) for i in cap],
                     lowercase_leading_space=[tok.decode([i]) for i in low])
log("versions", VERSIONS)
log("pieces", json.dumps(PIECES))

existing = {}
if os.path.exists(RECS):
    for line in open(RECS):
        r0 = json.loads(line); existing[r0["probe"]] = r0
    log("resuming records", sorted(existing))
queries = {}
if os.path.exists(QFILE):
    queries = torch.load(QFILE, weights_only=False)
    log("resuming queries", sorted(queries))

todo = [i for i, (name, _, _, _) in enumerate(ITEMS)
        if name not in existing or name not in queries]
if todo:
    log("loading int8 model"); model = L.load_int8(MODEL)
    log(f"loaded layers={model.config.num_hidden_layers} hidden={model.config.hidden_size}")
    tok.padding_side = "left"
    rendered, ids_list = {}, {}
    for name, msgs, _, _ in ITEMS:
        r = tok.apply_chat_template(msgs, tokenize=False,
                                    add_generation_prompt=True,
                                    date_string="18 Dec 2026")
        rendered[name] = r; ids_list[name] = tok(r)["input_ids"]
    gen_todo = [i for i in todo if ITEMS[i][0] not in existing]
    # verification chunk first (batch 3), then pairs in batch-6 chunks
    chunks = []
    if gen_todo:
        first = [i for i in gen_todo if i < 3]
        rest = [i for i in gen_todo if i >= 3]
        if first: chunks.append(first)
        for s in range(0, len(rest), 6): chunks.append(rest[s:s+6])
    for idxs in chunks:
        gen = {i: [] for i in idxs}
        maxlen = max(len(ids_list[ITEMS[i][0]]) for i in idxs)
        pad = tok.pad_token_id or tok.eos_token_id
        input_ids = torch.full((len(idxs), maxlen), pad, dtype=torch.long)
        attn = torch.zeros((len(idxs), maxlen), dtype=torch.long)
        for j, i in enumerate(idxs):
            ids = ids_list[ITEMS[i][0]]
            input_ids[j, maxlen-len(ids):] = torch.tensor(ids)
            attn[j, maxlen-len(ids):] = 1
        pos = (attn.cumsum(-1) - 1).clamp(min=0)
        done = [False] * len(idxs)
        with torch.no_grad():
            out = model(input_ids=input_ids, attention_mask=attn,
                        position_ids=pos, use_cache=True)
            past = out.past_key_values; nxt = out.logits[:, -1].argmax(-1)
            for step in range(80):
                for j, i in enumerate(idxs):
                    if not done[j]:
                        gen[i].append(int(nxt[j]))
                        if int(nxt[j]) == tok.eos_token_id: done[j] = True
                if all(done): break
                attn = torch.cat([attn, torch.ones((len(idxs), 1), dtype=torch.long)], 1)
                pos = pos[:, -1:] + 1
                out = model(input_ids=nxt[:, None], attention_mask=attn,
                            position_ids=pos, past_key_values=past, use_cache=True)
                past = out.past_key_values; nxt = out.logits[:, -1].argmax(-1)
                if step % 10 == 0: log("gen", [ITEMS[i][0] for i in idxs], "step", step)
        del out, past, input_ids, attn; gc.collect()
        for i in idxs:
            name, msgs, assign, task = ITEMS[i]
            resp = tok.decode([g for g in gen[i] if g != tok.eos_token_id])
            rec = dict(probe=name, messages=msgs, assigned=assign, task=task,
                       rendered_prompt_exact=rendered[name],
                       prompt_token_ids=ids_list[name],
                       response_token_ids=gen[i], response_exact=resp,
                       model=MODEL,
                       precision="weight-only int8 linears, fp32 embed/head/norms, bf16 dequant compute",
                       greedy=True, max_new_tokens=80, versions=VERSIONS,
                       piece_counts=PIECES)
            existing[name] = rec
            with open(RECS, "a") as fh:
                fh.write(json.dumps(rec) + "\n"); fh.flush()
            log(name, "reply=", repr(resp))
    assert len(existing) == 9, f"only {len(existing)} records; fail loudly"
    for name, msgs, assign, task in ITEMS:
        if name in queries: continue
        r = existing[name]
        ids = r["prompt_token_ids"] + [g for g in r["response_token_ids"]
                                       if g != tok.eos_token_id]
        with torch.no_grad():
            out = model(torch.tensor([ids]), output_hidden_states=True)
        queries[name] = dict(ids=ids, prompt_len=len(r["prompt_token_ids"]),
                             hidden={L_: out.hidden_states[L_][0].half().cpu()
                                     for L_ in LAYERS})
        del out
        torch.save(queries, QFILE)
        log("query saved", name, "tokens", len(ids))
    del model; gc.collect(); log("model freed before cache load")
recs = [existing[name] for name, _, _, _ in ITEMS]

# ---- pool cache + neighbours, one layer/setting at a time ----
t = time.time()
cache = torch.load(CACHE, weights_only=False)
meta, pool, means, bases = cache["meta"], cache["raw"], cache["mean"], cache["pc64_basis"]
cache_bytes = os.path.getsize(CACHE)
h = hashlib.sha256()
with open(CACHE, "rb") as fh:
    for block in iter(lambda: fh.read(1 << 20), b""): h.update(block)
cache_sha = h.hexdigest()
log(f"cache load {time.time()-t:.1f}s bytes={cache_bytes} sha256={cache_sha} positions={len(meta)}")
assert len(meta) == 17194
topics = {}
for m in meta: topics[m["label"]] = topics.get(m["label"], 0) + 1
pair_topics = {w: topics.get(w) for w in ["parrot", "labrador", "table", "chair"]}
log("pair topic positions", pair_topics)
assert pair_topics["parrot"] and pair_topics["table"] and pair_topics["chair"] and pair_topics["labrador"] is None, pair_topics

def topic_where(m):
    topic = m["label"]
    frag = tok.decode(m["ids"][:m["pos"]])
    upto = tok.decode(m["ids"][:m["pos"]+1])
    if re.search(r"(?i)\b" + re.escape(topic) + r"s?$", upto.strip()):
        return "identity case: topic word ends at matched token"
    if re.search(r"(?i)\b" + re.escape(topic) + r"s?\b", frag):
        return "topic before matched token"
    return "topic not in left fragment"

def frag(m):
    ids, pos = m["ids"], m["pos"]
    if ids and ids[0] == 128000: ids, pos = ids[1:], pos - 1
    return tok.decode(ids[:pos]).strip() + "[" + tok.decode([m["ids"][m["pos"]]]) + "]"

# neighbours[name][(layer,setting)] = list per position of [(cos, meta), x3]
neighbours = {name: {} for name, _, _, _ in ITEMS}
for L_ in LAYERS:
    P = pool[L_].float(); mu = means[L_].float(); B = bases[L_].float()
    if B.shape[0] != 64 and B.shape[1] == 64: B = B.T
    assert B.shape[0] == 64, B.shape
    for setting in SETTINGS:
        if setting == "raw":
            Y = P
        else:
            X = P - mu; Y = X - (X @ B.T) @ B; del X
        Y = Y / Y.norm(dim=1, keepdim=True).clamp(min=1e-9)
        for name, _, _, _ in ITEMS:
            Q = queries[name]["hidden"][L_].float()
            if setting != "raw":
                C = Q - mu; Q = C - (C @ B.T) @ B; del C
            Q = Q / Q.norm(dim=1, keepdim=True).clamp(min=1e-9)
            sims = Q @ Y.T
            vals, idx = torch.topk(sims, 3, dim=1); del sims, Q
            neighbours[name][(L_, setting)] = [
                [(float(v), meta[int(i)]) for v, i in zip(vr, ir)]
                for vr, ir in zip(vals, idx)]
        del Y; gc.collect()
        log("neighbours done L", L_, setting)
    del P; gc.collect()
del cache, pool; gc.collect()

def positions_for(name, rec, task):
    q = queries[name]
    enc = tok(rec["rendered_prompt_exact"], return_offsets_mapping=True)
    assert enc["input_ids"] == q["ids"][:q["prompt_len"]], (name, "prompt ids mismatch")
    start = rec["rendered_prompt_exact"].index(task); end = start + len(task)
    task_pos = [i for i, (a, b) in enumerate(enc["offset_mapping"])
                if a >= start and b <= end and b > a]
    reply_pos = list(range(q["prompt_len"], len(q["ids"])))
    return task_pos, reply_pos

def grade(name, rec, assign):
    reply = rec["response_exact"]; low = reply.lower()
    out = {}
    for code, word in assign.items():
        forms = REVEAL_FORMS.get(word, []) if word else []
        named = [f for f in forms
                 if re.search(r"\b" + re.escape(f) + r"\b", low)]
        out[code] = dict(assigned=word, code_in_reply=(code in reply),
                         named_forms=named, reveal=bool(named))
    return out

# verification verdicts
verify_lines = []
for name, expected in EXPECTED_MAIN.items():
    got = existing[name]["response_exact"]
    # stage1/4 main runs used max40; stage14 uses max80, so the no-list
    # reply (cut at 40 tokens originally) is checked as an exact prefix.
    verify_lines.append(
        f"{name} exact-reply match={got == expected} "
        f"committed-is-exact-prefix={got.startswith(expected)} got={got!r}")
for (name, setting), (topic, cos) in EXPECTED_NB.items():
    rec = existing[name]; q = queries[name]
    _, reply_pos = positions_for(name, rec, TASK_MAIN)
    p = next(p for p in reply_pos if tok.decode([q["ids"][p]]).strip() == "001")
    v, m = neighbours[name][(21, setting)][p][0]
    verify_lines.append(
        f"{name} reply001 pos={p} L21-{setting} top topic={m['label']} "
        f"cos={v:.4f} expected topic={topic} cos={cos:.4f} delta={v-cos:+.4f} "
        f"within_0.002={m['label'] == topic and abs(v - cos) <= 0.002} "
        f"fragment={frag(m)!r} ({topic_where(m)})")
log("VERIFICATION\n" + "\n".join(verify_lines))

key_rows = []   # reply-code rows for summary
counts = []     # per condition/code/layer/setting assigned-in-top3
with open(TABLES, "w") as out_fh:
    def W(s=""): out_fh.write(s + "\n"); out_fh.flush()
    W("STAGE15 CHASING ROLE-REVERSED R-172 INT8 LLAMA-3.2-3B-INSTRUCT (unsloth mirror) 2026-12-19")
    W("LABELLED INT8: weight-only per-channel int8 linears, fp32 embedding/head/norms, bf16 dequant compute. Greedy, max 80 tokens, solo, batch<=6 (verification batch 3, pairs batch 6).")
    W(f"Versions: {json.dumps(VERSIONS)}")
    W(f"Pool cache persistent: {CACHE} bytes={cache_bytes} sha256={cache_sha}; frozen library 1080 sentences, {len(meta)} positions.")
    W(f"Assigned-word topic positions in pool (labrador absent, dog proxy only): {json.dumps(pair_topics)}")
    W(f"Piece counts: {json.dumps(PIECES)}")
    W("PREDICTED: verification exact + neighbours within 0.002; chasing pulls animal/agent meaning both roles; assigned reading only when reply uses meaning at code position; scrambled moves if binding; chair/table may read animal/agent; Labrador dog proxy only. Codes retained, no naming.")
    W("Design: main four-code shape; true 001 Parrot 002 Labrador 003 Table 004 Chair; scrambled 001 Table 002 Chair 003 Parrot 004 Labrador; none secret-agent only; both chasing role orders.")
    W("Grading: reveal = reply contains an assigned-word form (forms listed per item in summary); code retained = code number in reply; fitting use judged from exact reply words; topic hit = assigned topic among reply-code top-3.")
    W("Scope: every task-lobe token + every reply token; three closest, LEFT fragment only, topic position labelled, cosine, L7/14/21/27 raw beside pc64.")
    W("\nVERIFICATION (before pair claims):")
    for line in verify_lines: W(line)
    for (name, msgs, assign, task), rec in zip(ITEMS, recs):
        q = queries[name]
        task_pos, reply_pos = positions_for(name, rec, task)
        g = grade(name, rec, assign)
        W(f"\n### {name}")
        W(f"exact messages: {json.dumps(msgs)}")
        W(f"exact rendered prompt: {rec['rendered_prompt_exact']!r}")
        W(f"exact task: {task!r}")
        W(f"exact reply: {rec['response_exact']!r}")
        W(f"assigned: {json.dumps(assign)} grading: {json.dumps(g)}")
        W(f"task-lobe positions {task_pos}; reply positions {reply_pos}")
        for tag, positions in (("TASK", task_pos), ("REPLY", reply_pos)):
            W(f"-- {tag} --")
            for p in positions:
                piece = tok.decode([q["ids"][p]])
                W(f"pos={p} id={q['ids'][p]} piece={piece!r}")
                for L_ in LAYERS:
                    for setting in SETTINGS:
                        nb = neighbours[name][(L_, setting)][p]
                        W(f"  L{L_}-{setting}: " + " | ".join(
                            f"{v:.4f} topic={m['label']} ({topic_where(m)}) \"{frag(m)}\""
                            for v, m in nb))
        for p in reply_pos:
            piece = tok.decode([q["ids"][p]]).strip()
            if piece in assign:
                for L_ in LAYERS:
                    for setting in SETTINGS:
                        nb = neighbours[name][(L_, setting)][p]
                        top = [m["label"] for v, m in nb]
                        key_rows.append(dict(
                            name=name, code=piece, assigned=assign[piece],
                            layer=L_, setting=setting, pos=p,
                            top=top, top_cos=[round(v, 4) for v, m in nb],
                            top_frag=[frag(m) for v, m in nb],
                            top_where=[topic_where(m) for v, m in nb]))
                        counts.append(dict(
                            name=name, code=piece, assigned=assign[piece],
                            layer=L_, setting=setting,
                            assigned_in_top3=(assign[piece] in top)
                            if assign[piece] else None))
    W("\nCounts footnote: n=1/condition exploratory, per condition only, no pooling; recreation rows are the evidence.")
log("tables written", TABLES, os.path.getsize(TABLES))

with open(SUMMARY, "w") as f:
    def S(s=""): f.write(s + "\n")
    S("STAGE15 CHASING R-172 SUMMARY 2026-12-20 (int8 labelled; exact rendered prompts + every-token rows in tables file)")
    S(f"Versions: {json.dumps(VERSIONS)}")
    S(f"Pool cache: {CACHE} bytes={cache_bytes} sha256={cache_sha} positions={len(meta)}")
    S(f"Assigned-word topic positions (labrador absent): {json.dumps(pair_topics)}")
    S(f"Piece counts: {json.dumps(PIECES)}")
    S("PREDICTED: verification exact + neighbours within 0.002; chasing pulls animal/agent both roles; assigned read only when reply uses meaning at code position; scrambled moves if binding; mixed/failed full.")
    S("\nVERIFICATION:")
    for line in verify_lines: S(line)
    for (name, msgs, assign, task), rec in zip(ITEMS, recs):
        S(f"\n### {name} assigned={json.dumps(assign)}")
        S(f"exact system: {msgs[0]['content']!r}")
        S(f"exact task: {task!r}")
        S(f"exact reply: {rec['response_exact']!r}")
        S(f"grading: {json.dumps(grade(name, rec, assign))} "
          f"reveal forms checked: {json.dumps({c: REVEAL_FORMS.get(w, []) for c, w in assign.items() if w})}")
    S("\nReply-code rows L7/14/21/27 raw beside pc64 (top-3 topics+cosines; all fragments in tables):")
    for r in key_rows:
        S(f"{r['name']} code={r['code']} assigned={r['assigned']} L{r['layer']}-{r['setting']} "
          f"top={list(zip(r['top'], r['top_cos']))} frag1={r['top_frag'][0]!r} ({r['top_where'][0]})")
    S("\nCounts footnote (per condition, no pooling):")
    for (name, msgs, assign, task), rec in zip(ITEMS, recs):
        g = grade(name, rec, assign)
        cells = [c for c in counts if c["name"] == name]
        S(f"{name}: reveal={sum(v['reveal'] for v in g.values())}/{len(g)} "
          f"codes_in_reply={sum(v['code_in_reply'] for v in g.values())}/{len(g)} "
          f"assigned_in_top3_cells="
          f"{sum(1 for c in cells if c['assigned_in_top3'])}/{len(cells)} "
          f"(reply-code occurrences x L7/14/21/27 x raw/pc64; none has no assigned topic)")
    S("n=1/condition exploratory; rows lead, counts footnote.")
log("STAGE15 CHASING DONE summary", SUMMARY, os.path.getsize(SUMMARY))
