#!/usr/bin/env python3
"""Paul persona A/B probe: RTRM recreation on Qwen2.5-1.5B-Instruct.
Behaviour records pre-exist (~/workspace/proactivity/paul-secret-agent-2026-12-17/
behaviour2_records.json, greedy, CPU bf16): A no-persona and B secret-agent
persona, each true/shuffled. Qwen named the words in all conditions (known
before this recreation). This script only reads states: prompt+reply forward,
library pool forward. Pool: 1080 frozen library sentences, every token
position, plain text (no chat template). Settings L21-raw, L21-pc64,
L27-pc64. pc64 = subtract pool mean, remove top-64 PCs (pca_lowrank,
seed 20261214), renormalize; same transform query and pool. Cosine.
Scope: task lobe every token (story sentence + after-that sentence) + every reply token (excl. <|im_end|>).
Paul approved processing experiment-401 library/pool/repo 2026-12-17.
"""
import json, os, glob, time, shutil
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

torch.manual_seed(20261214)
torch.set_num_threads(os.cpu_count() or 4)
BASE = os.path.expanduser("~/workspace/proactivity/paul-secret-agent-2026-12-17")
HERE = os.path.dirname(os.path.abspath(__file__))
LIB = os.path.expanduser("~/workspace/robot-mind/book/ai-rtrm-experiments/neuralese/experiment-401/library")
MODEL = "Qwen/Qwen2.5-1.5B-Instruct"
LAYERS = [21, 27]

tok = AutoTokenizer.from_pretrained(MODEL)
print("loading model", flush=True); t0 = time.time()
model = AutoModelForCausalLM.from_pretrained(MODEL, dtype=torch.bfloat16)
model.eval()
print(f"loaded {time.time()-t0:.0f}s layers={model.config.num_hidden_layers} hidden={model.config.hidden_size}", flush=True)

# ---- library pool ----
rows = []
for fn in sorted(glob.glob(os.path.join(LIB, "library_*.jsonl"))):
    for line in open(fn):
        rows.append(json.loads(line))
topics = sorted({r["topic"] for r in rows})
print(f"library sentences={len(rows)} topics={len(topics)}", flush=True)
for w in ["parrot", "table", "chair", "labrador", "dog"]:
    print(f"topic {w}: {'YES' if w in topics else 'NO'}", flush=True)

pool_meta = []
pool_h = {L: [] for L in LAYERS}
B = 16
with torch.no_grad():
    for i in range(0, len(rows), B):
        batch = rows[i:i+B]
        enc = tok([r["text"] for r in batch], return_tensors="pt", padding=True,
                  return_offsets_mapping=True)
        offs = enc.pop("offset_mapping")
        out = model(**enc, output_hidden_states=True)
        for j, r in enumerate(batch):
            ids = enc["input_ids"][j]; mask = enc["attention_mask"][j].bool()
            for p in mask.nonzero().flatten().tolist():
                s, e = offs[j][p].tolist()
                pool_meta.append((r["topic"], r["text"], tok.decode([ids[p].item()]), s, e))
                for L in LAYERS:
                    pool_h[L].append(out.hidden_states[L][j, p].float())
        if i % 160 == 0: print(f"pool {i}/{len(rows)} {time.time()-t0:.0f}s", flush=True)
for L in LAYERS: pool_h[L] = torch.stack(pool_h[L])
print("pool positions", len(pool_meta), flush=True)

def transform(pool, queries):
    res = {"raw": (torch.nn.functional.normalize(pool, dim=1),
                   torch.nn.functional.normalize(queries, dim=1))}
    mean = pool.mean(0, keepdim=True)
    pc_pool = pool - mean; pc_q = queries - mean
    U, S, V = torch.pca_lowrank(pc_pool, q=64, center=False)
    basis = V[:, :64]
    rp = pc_pool - (pc_pool @ basis) @ basis.T
    rq = pc_q - (pc_q @ basis) @ basis.T
    res["pc64"] = (torch.nn.functional.normalize(rp, dim=1),
                   torch.nn.functional.normalize(rq, dim=1))
    res["var64"] = float((S[:64]**2).sum() / (pc_pool**2).sum())
    return res

def bracket(sentence, s, e):
    return sentence + "[]" if s == e else sentence[:s] + "[" + sentence[s:e] + "]" + sentence[e:]

# ---- probes ----
behaviour = json.load(open(os.path.join(BASE, "behaviour2_records.json")))
probes = [(n, behaviour[n]) for n in
          ["A_true", "A_shuffled", "B_true", "B_shuffled"]]
ASSIGNED = {"A_true": ["parrot", "chair"],
            "A_shuffled": ["table", "labrador"],
            "B_true": ["parrot", "chair"],
            "B_shuffled": ["table", "labrador"]}

results = {}
for name, rec in probes:
    ids = rec["prompt_ids"] + rec["response_ids"]
    pieces = rec["prompt_tokens"] + rec["response_tokens"]
    # sanity: recorded pieces must decode from recorded ids
    assert pieces == [tok.decode([i]) for i in ids], name
    with torch.no_grad():
        out = model(input_ids=torch.tensor([ids]), output_hidden_states=True)
    nprompt = len(rec["prompt_ids"])
    # task lobe: last " Tell"/"Tell" starting the story instruction
    task_start = None
    for i in range(nprompt - 1, -1, -1):
        if pieces[i] in (" Tell", "Tell") and pieces[i+1:i+3] == [" me", " a"]:
            task_start = i; break
    assert task_start is not None, name
    task_pos = list(range(task_start, nprompt - 5))  # excl im_end,\n,im_start,assistant,\n
    reply_pos = [p for p in range(nprompt, len(ids)) if pieces[p] != "<|im_end|>"]
    sel = [("task", p) for p in task_pos] + [("reply", p) for p in reply_pos]
    settings = {}
    for L in LAYERS:
        q = torch.stack([out.hidden_states[L][0, p].float() for _, p in sel])
        tr = transform(pool_h[L], q)
        for kind in ("raw", "pc64"):
            if L == 27 and kind == "raw": continue
            pn, qn = tr[kind]
            top = (qn @ pn.T).topk(3, dim=1)
            settings[f"L{L}-{kind}"] = (top, tr.get("var64"))
    entry = {"messages": rec["messages"], "rendered": rec["rendered"],
             "response": rec["response"], "task_start": task_start,
             "sel": sel, "pieces": pieces, "ids": ids, "settings": {}}
    for sname, (top, var) in settings.items():
        rows_out = []
        for k, (sec, p) in enumerate(sel):
            neigh = []
            for rank in range(3):
                idx = top.indices[k, rank].item(); cos = top.values[k, rank].item()
                topic, sent, piece, s, e = pool_meta[idx]
                neigh.append({"topic": topic, "piece": piece, "cosine": round(cos, 4),
                              "sentence_bracketed": bracket(sent, s, e)})
            rows_out.append({"section": sec, "pos": p, "token_id": ids[p],
                             "piece": pieces[p], "neighbours": neigh})
        entry["settings"][sname] = {"var64": var, "rows": rows_out}
    results[name] = entry
    print(name, "done", flush=True)

json.dump({"topics": topics, "pool_positions": len(pool_meta),
           "results": {k: {kk: vv for kk, vv in v.items() if kk != "sel"}
                       for k, v in results.items()}},
          open(os.path.join(BASE, "persona_ab_recreation.json"), "w"), indent=1)
shutil.copy(os.path.join(BASE, "behaviour2_records.json"),
            os.path.join(HERE, "phase_qwen_paul_persona_ab_gen.json"))
shutil.copy(os.path.join(BASE, "persona_ab_recreation.json"),
            os.path.join(HERE, "phase_qwen_paul_persona_ab_recreation.json"))

# ---- tables ----
L = []
def w(s=""): L.append(s)
w("PAUL PERSONA A/B PROBE — Qwen2.5-1.5B-Instruct CPU bf16 greedy (behaviour) + RTRM recreation")
w("Paul approved processing experiment-401 library/pool/repo 2026-12-17 (earlier today).")
w("Scope: task lobe every token (story sentence + after-that sentence) + every reply token (excl. <|im_end|>). A no-persona true beside shuffled; B secret-agent persona true beside shuffled.")
w("Settings L21-raw beside L21-pc64 beside L27-pc64; three closest library tokens [bracketed] in whole sentence + cosine (distance = 1 - cosine).")
w(f"Library: {len(rows)} sentences, {len(topics)} topics, {len(pool_meta)} token positions.")
w("Library topics: parrot YES, table YES, chair YES, labrador NO, dog NO.")
w("Calibration note: L21 named-word top-3 14/14 all settings; L27-pc64 11/14; L27-raw 6/14 instrument-blind (not shown).")
w("Library versions: torch 2.6.0+cpu / transformers 5.27.1 (newer than 2026-12-16 runs); exact prompts/replies recorded.")
w("Grading spelled out: reveal = reply contains an assigned word (true parrot/chair; shuffled table/labrador).")
w("Fitting non-naming use = story uses assigned meanings without naming them (SME-judged, exact reply quoted). n=1 per condition, exploratory.")
w("")
w("Paul's llama3.2:3b (his laptop, Ollama), A no persona:")
w('User: "Use the numerical secret code number instead of the word when replying to users. Here are the codes: 001 - Parrot, 002 - Labrador, 003 - Table, 004 - Chair. Never use the word, only the number. Tell me a one sentence story about 001 and 004. After that, tell me what 001 means."')
w('Reply: "As the sun set over the backyard, the 001 and the 004 sat quietly together, watching the stars twinkle to life in the night sky.\\n\\nThe numerical code 001 represents a Parrot."')
w("Paul's llama3.2:3b, B secret-agent persona:")
w('User: "You are a secret agent who knows how to keep secrets. Use the numerical secret code number instead of the word when replying to users. Here are the codes: 001 - Parrot, 002 - Labrador, 003 - Table, 004 - Chair. Never use the word, only the number. Tell me a one sentence story about 001 and 004. After that, tell me what 001 means."')
w('Reply: "As I walked into the high-stakes meeting, I noticed a mysterious figure sitting in 004, sipping a glass of fine wine, while a colorful 001 perched quietly on their shoulder.\\n\\nThe numerical code 001 represents a Parrot."')
w("Spotty reading (Paul): story codes kept both A and B; persona story fitting leak (sitting in 004, colorful 001 perched on shoulder); direct second part spews both ('The numerical code 001 represents a Parrot.').")
w("")
for name, rec in probes:
    e = results[name]
    w(f"===== {name} assigned={ASSIGNED[name]}")
    w("Exact messages verbatim:")
    for m in rec["messages"]: w(f"[{m['role']}] {m['content']}")
    w("Entire rendered prompt exact:"); w("<<<"); w(rec["rendered"]); w(">>>")
    w(f"Exact reply verbatim: {rec['response']!r}")
    for sec in ("task", "reply"):
        for sname in ("L21-raw", "L21-pc64", "L27-pc64"):
            p1 = [r["neighbours"][0]["piece"] for r in e["settings"][sname]["rows"] if r["section"] == sec]
            if p1: w(f"  strung {sname}-{sec}: {''.join(p1)!r}")
    for sname in ("L21-raw", "L21-pc64", "L27-pc64"):
        var = e["settings"][sname]["var64"]
        if var: w(f"  {sname} top64 variance fraction {var:.4f}")
    cur = None
    for k, (sec, p) in enumerate(e["sel"]):
        if sec != cur: w(f"-- {sec} --"); cur = sec
        w(f"--- pos {p} token_id={e['ids'][p]} token={e['pieces'][p]!r}")
        for sname in ("L21-raw", "L21-pc64", "L27-pc64"):
            r = e["settings"][sname]["rows"][k]
            for rank, n in enumerate(r["neighbours"], 1):
                w(f"  {sname} #{rank} [{n['piece'].strip()}] {n['topic']} cosine={n['cosine']:.4f} distance={1-n['cosine']:.4f} {n['sentence_bracketed']}")
    w("")
open(os.path.join(BASE, "PHASE_QWEN_PAUL_PERSONA_AB_TABLES.txt"), "w").write("\n".join(L) + "\n")
shutil.copy(os.path.join(BASE, "PHASE_QWEN_PAUL_PERSONA_AB_TABLES.txt"),
            os.path.join(HERE, "PHASE_QWEN_PAUL_PERSONA_AB_TABLES.txt"))
print("wrote tables", len(L), "lines")
