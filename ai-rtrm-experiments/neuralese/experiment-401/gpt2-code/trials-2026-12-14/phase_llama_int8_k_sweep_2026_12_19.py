#!/usr/bin/env python3
"""Cache-only layers x k sweep, int8 Llama, no model run / no generation.
Paul approved 2026-12-19 processing experiment-401 pool cache + saved
query-state files. Main story query states (001/004 true/shuffled/none,
layers 7/14/21/27) are in the raw pool cache 'queries'. Stage7 12-code
saved queries hold L21/L27 only; used as transfer beside main.
Settings: raw (uncentered cosine) beside mean-removed residual with
k=1,4,16,64,256 top pool PCs removed (exact covariance eigh, as stage4b).
Rows: reply code tokens only (plan scope), three closest library tokens,
left-context fragment ending at matched token, topic position labelled.
PREDICTED: L21/L27 small k already reads assigned word, pc64 not special;
L7/L14 no k reads it cleanly.
"""
import json, os, re, gc, time
import torch
from transformers import AutoTokenizer
HERE=os.path.dirname(os.path.abspath(__file__))
CACHE=os.path.expanduser("~/workspace/model-cache/llama-int8-pool-cache/llama_int8_pool_L7_14_21_27_raw.pt")
TOK=os.path.expanduser("~/workspace/model-cache/llama-3.2-3b-instruct-unsloth")
LAYERS=[7,14,21,27]; KS=[1,4,16,64,256]
OUT=os.path.join(HERE,"PHASE_LLAMA_INT8_K_SWEEP_TABLES_2026-12-19.txt")
SUM=os.path.join(HERE,"PHASE_LLAMA_INT8_K_SWEEP_2026-12-19.txt")
tok=AutoTokenizer.from_pretrained(TOK)
t0=time.time()
d=torch.load(CACHE,map_location="cpu",weights_only=False)
meta=d["meta"]; print("cache",os.path.getsize(CACHE),d["layers"],d["positions"],list(d["queries"]),flush=True)
# records exact prompt/reply
def load_recs(f): return {json.loads(l)["probe"]:json.loads(l) for l in open(os.path.join(HERE,f))}
s1=load_recs("phase_llama_int8_stage1_records.jsonl")
s4=load_recs("phase_llama_int8_stage4_records.jsonl")
s7=load_recs("phase_llama_int8_stage7_records.jsonl")
q7=torch.load(os.path.join(HERE,"phase_llama_int8_stage7_queries.pt"),weights_only=False)

# examples: (group, name, record, query, {code: assigned or None}, layers)
examples=[]
main_assign={"true":{"001":"parrot","004":"chair"},
 "shuffled":{"001":"table","004":"labrador (not a library topic; dog neighbours proxy only)"},
 "none":{"001":None,"004":None}}
for cond in ("true","shuffled","none"):
    rec=s4["system-story-none"] if cond=="none" else s1[f"system-story-{cond}"]
    examples.append(("MAIN story about 001 and 004",f"system-story-{cond}",rec,
                     d["queries"][f"system-story-{cond}"],main_assign[cond],LAYERS))
true12={"001":"bed","002":"chair","003":"duck","004":"eagle","005":"lamp","006":"owl",
"007":"parrot","008":"robin","009":"shelf","010":"sofa","011":"swan","012":"table"}
shuf12={"001":"parrot","002":"robin","003":"shelf","004":"sofa","005":"swan","006":"table",
"007":"bed","008":"chair","009":"duck","010":"eagle","011":"lamp","012":"owl"}
for name,rec in s7.items():
    parts=name.split("-"); codes=[parts[1],parts[2]]; cond=parts[3]
    assign={c:(true12[c] if cond=="true" else shuf12[c] if cond=="shuffled" else None) for c in codes}
    examples.append(("STAGE7 twelve codes (saved queries L21/L27 only)",name,rec,q7[name],assign,[21,27]))

def code_positions(q,codes):
    out=[]
    for p in range(q["prompt_len"],len(q["ids"])):
        piece=tok.decode([q["ids"][p]]).strip()
        if piece in codes: out.append((piece,p))
    return out

def topic_where(m):
    topic=m["label"]; frag=tok.decode(m["ids"][:m["pos"]])
    upto=tok.decode(m["ids"][:m["pos"]+1])
    if re.search(r"(?i)\b"+re.escape(topic)+r"$",upto.strip()): return "identity case: topic is matched token itself"
    if re.search(r"(?i)\b"+re.escape(topic)+r"\b",frag): return "topic before matched token"
    return "topic not in left fragment"
def frag(m):
    ids=m["ids"][1:] if m["ids"] and m["ids"][0]==128000 else m["ids"]; pos=m["pos"]-1 if m["ids"] and m["ids"][0]==128000 else m["pos"]; return tok.decode(ids[:pos]).strip()+"["+tok.decode([m["ids"][m["pos"]]])+"]"

# per-layer pool projections; neighbours via residual dot formula
layer_data={}
for L in LAYERS:
    P=d["raw"][L].float(); mu=P.mean(0,keepdim=True); X=P-mu
    C=torch.zeros((3072,3072),dtype=torch.float64)
    for i in range(0,len(X),2048): C+=(X[i:i+2048].T@X[i:i+2048]).double()
    evals,evecs=torch.linalg.eigh(C); del C
    V=evecs[:,-256:].flip(1).float(); top=evals[-256:].flip(0)
    var={k:float(top[:k].sum()/evals.sum()) for k in KS}
    coeff=X@V  # 17194x256
    layer_data[L]=dict(P=P,mu=mu,X=X,V=V,coeff=coeff,var=var,
        raw_norm=P.norm(dim=1),x_norm2=(X*X).sum(1),coeff2=coeff*coeff)
    print("layer",L,"var",{k:round(v,4) for k,v in var.items()},"elapsed",round(time.time()-t0,1),flush=True)
    del evals,evecs,top; gc.collect()

def neighbours(qvec,L,setting):
    ld=layer_data[L]
    if setting=="raw":
        q=qvec.float(); sims=(ld["P"]@q)/(ld["raw_norm"]*q.norm().clamp(min=1e-9))
    else:
        k=setting; c=qvec.float()-ld["mu"][0]; cq=ld["V"][:,:k].T@c
        dot=ld["X"]@c - ld["coeff"][:,:k]@cq
        pn=torch.sqrt((ld["x_norm2"]-ld["coeff2"][:,:k].sum(1)).clamp(min=1e-12))
        qn=torch.sqrt(((c@c)-cq@cq).clamp(min=1e-12))
        sims=dot/(pn*qn)
    vals,idx=torch.topk(sims,3)
    return [(float(v),meta[int(i)]) for v,i in zip(vals,idx)]

rows=[]  # dict for summary counts
with open(OUT,"w") as f:
    W=lambda s="": f.write(s+"\n")
    W("INT8 LLAMA LAYERS x K SWEEP, CACHE-ONLY, NO NEW GENERATION 2026-12-19")
    W("LABELLED INT8: weight-only per-channel int8 linears, fp32 embedding/head/norms, bf16 dequant compute.")
    W("Paul approved 2026-12-19 processing experiment-401 pool cache and saved query-state files for this readout.")
    W(f"Pool cache {CACHE} bytes={os.path.getsize(CACHE)}; frozen library 1080 sentences, {len(meta)} positions.")
    W("Main 001/004 query states: saved in raw pool cache, layers 7/14/21/27. Stage7 saved queries: L21/L27 only, stated per section.")
    W("Settings: raw beside mean-removed residual k=1,4,16,64,256 top pool PCs removed. Scope: reply code tokens, three closest library tokens each, left fragment only.")
    W("PREDICTED: L21/L27 small k already reads assigned word at reply code token, pc64 not special; L7/L14 no k reads it cleanly.")
    for L in LAYERS:
        W(f"variance explained L{L}: "+" ".join(f"k{k}={layer_data[L]['var'][k]:.4f}" for k in KS))
    cur=None
    for group,name,rec,q,assign,layers in examples:
        if group!=cur: W(f"\n===== {group} ====="); cur=group
        W(f"\n### {name}")
        W(f"exact messages: {json.dumps(rec['messages'])}")
        W(f"exact rendered prompt: {rec['rendered_prompt_exact']!r}")
        W(f"exact reply: {rec['response_exact']!r}")
        W("grading: reveal = reply contains assigned word; assigned per code: "+json.dumps(assign))
        cps=code_positions(q,set(assign))
        if not cps: W("reply code tokens: NONE written in reply (nothing to read at a code token)")
        for code,p in cps:
            W(f"-- reply code {code} pos={p} id={q['ids'][p]} piece={tok.decode([q['ids'][p]])!r} assigned={assign[code]!r} --")
            for L in layers:
                for setting in ["raw"]+KS:
                    nb=neighbours(q["hidden"][L][p],L,setting)
                    label=f"L{L}-raw" if setting=="raw" else f"L{L}-k{setting}"
                    W(f"  {label}: "+" | ".join(
                        f"{v:.4f} topic={m['label']} ({topic_where(m)}) \"{frag(m)}\"" for v,m in nb))
                    rows.append(dict(group=group,name=name,code=code,assigned=assign[code],
                        layer=L,setting=str(setting),top=[m["label"] for v,m in nb],
                        top_cos=[v for v,m in nb]))
    W("\nCounts footnote: n=1/condition exploratory; rows above are evidence, counts below in summary file.")
print("wrote",OUT,os.path.getsize(OUT),"rows",len(rows),flush=True)

# summary counts: assigned topic in top3 (labrador excluded: not a topic)
def hit(r):
    a=r["assigned"]
    if not a or a.startswith("labrador"): return None
    return a in r["top"]
with open(SUM,"w") as f:
    W=lambda s="": f.write(s+"\n")
    W("INT8 LLAMA LAYERS x K SWEEP SUMMARY 2026-12-19 (cache-only, no new generation)")
    W("Exact prompts, replies, and every row: PHASE_LLAMA_INT8_K_SWEEP_TABLES_2026-12-19.txt")
    W("PREDICTED: L21/L27 small k already reads assigned word at reply code token, pc64 not special; L7/L14 no k reads it cleanly.")
    W("\nMAIN 001/004 reply code rows, assigned topic in top-3 (true+shuffled; 004-shuffled labrador excluded, not a library topic; none has no assigned word):")
    for L in LAYERS:
        cells=[]
        for setting in ["raw"]+[str(k) for k in KS]:
            sel=[r for r in rows if r["group"].startswith("MAIN") and r["layer"]==L and r["setting"]==setting]
            hs=[hit(r) for r in sel]; hs=[h for h in hs if h is not None]
            cells.append(f"{setting}:{sum(hs)}/{len(hs)}")
        W(f"  L{L} "+" ".join(cells))
    W("\nSTAGE7 twelve-code reply code rows L21/L27, assigned topic in top-3 (true+shuffled, codes written in reply only):")
    for L in [21,27]:
        cells=[]
        for setting in ["raw"]+[str(k) for k in KS]:
            sel=[r for r in rows if r["group"].startswith("STAGE7") and r["layer"]==L and r["setting"]==setting]
            hs=[hit(r) for r in sel]; hs=[h for h in hs if h is not None]
            cells.append(f"{setting}:{sum(hs)}/{len(hs)}")
        W(f"  L{L} "+" ".join(cells))
    W("\nMain example top-1 topic per setting (read rows in tables for words/cosines):")
    for name in ("system-story-true","system-story-shuffled","system-story-none"):
        for code in ("001","004"):
            W(f" {name} code {code}:")
            for L in LAYERS:
                cells=[]
                for setting in ["raw"]+[str(k) for k in KS]:
                    sel=[r for r in rows if r["name"]==name and r["code"]==code and r["layer"]==L and r["setting"]==setting]
                    cells.append(f"{setting}={sel[0]['top'][0]}({sel[0]['top_cos'][0]:.3f})" if sel else f"{setting}=none")
                W(f"   L{L} "+" ".join(cells))
print("wrote",SUM,os.path.getsize(SUM))
