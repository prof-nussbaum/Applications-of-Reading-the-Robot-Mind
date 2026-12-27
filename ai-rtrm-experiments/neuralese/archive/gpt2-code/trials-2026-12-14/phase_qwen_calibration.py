#!/usr/bin/env python3
"""R-118 calibration: Qwen pool L21/L27, query response tokens naming a .md
word in step-1 category records. Settings raw, centred k0, pc1/4/16/64.
Bar: named word top3 in >=half. Pool recomputed (not cached on disk)."""
import json, os, re, sys, time
HERE=os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0,HERE)
LAYERS=[21,27]; SEED=20261214; WORDS={"bed","chair","duck","eagle","lamp","owl","parrot","robin","shelf","sofa","swan","table"}
from phase_e1_e2_cpu_xl import load_library
def queries(tok):
    recs=[json.loads(l) for l in open(os.path.join(HERE,"phase_qwen_behaviour_records.jsonl"))]
    out=[]
    for r in recs:
        if r["kind"]!="category": continue
        full=r["rendered_prompt_exact"]+r["response_exact"]
        ids=tok(full)["input_ids"]; plen=len(tok(r["rendered_prompt_exact"])["input_ids"])
        for pos in range(plen,len(ids)):
            piece=tok.decode([ids[pos]])
            w=piece.strip().strip('".,()').lower()
            if w in WORDS:
                out.append(dict(probe_id=r["probe_id"],code=r["code"],context=r["context"],
                    assigned_word=r["assigned_word"],named_word=w,pos=pos,token=piece,
                    token_id=ids[pos],task_line=r["task_line"],response_exact=r["response_exact"],
                    _ids=ids))
    return out
if "--check" in sys.argv:
    from transformers import AutoTokenizer
    tok=AutoTokenizer.from_pretrained("Qwen/Qwen2.5-1.5B-Instruct",local_files_only=True)
    qs=queries(tok)
    print("VERIFY queries",len(qs),[(q["probe_id"],q["token"],q["named_word"]) for q in qs])
    sys.exit(0)
def main():
    import torch as T
    from transformers import AutoModelForCausalLM, AutoTokenizer
    T.set_num_threads(os.cpu_count() or 4); t0=time.time()
    name="Qwen/Qwen2.5-1.5B-Instruct"
    tok=AutoTokenizer.from_pretrained(name,local_files_only=True)
    if tok.pad_token is None: tok.pad_token=tok.eos_token
    model=AutoModelForCausalLM.from_pretrained(name,dtype=T.bfloat16,
        use_safetensors=True,local_files_only=True,low_cpu_mem_usage=True).eval()
    print(f"loaded {time.time()-t0:.0f}s",flush=True)
    sents=load_library(); meta=[]; pool={L:[] for L in LAYERS}; B=16
    for i in range(0,len(sents),B):
        batch=sents[i:i+B]; enc=tok([t for _,t in batch],return_tensors="pt",padding=True)
        with T.no_grad(): out=model(**enc,output_hidden_states=True)
        for j,(label,text) in enumerate(batch):
            ids=tok(text)["input_ids"]
            for pos in range(len(ids)):
                meta.append(dict(label=label,sent_id=i+j,pos=pos,ids=ids,text=text))
                for L in LAYERS: pool[L].append(out.hidden_states[L][j,pos].cpu())
        if (i//B)%10==0: print(f"pool {i+len(batch)}/1080 {time.time()-t0:.0f}s",flush=True)
    qs=queries(tok); print("queries",len(qs),flush=True)
    # hidden state per unique probe
    byprobe={}
    for q in qs:
        if q["probe_id"] not in byprobe:
            with T.no_grad(): out=model(T.tensor([q["_ids"]]),output_hidden_states=True)
            byprobe[q["probe_id"]]={L:out.hidden_states[L][0].float() for L in LAYERS}
        q["_h"]={L:byprobe[q["probe_id"]][L][q["pos"]] for L in LAYERS}
    def bracket(m):
        ids,q=m["ids"],m["pos"]
        return tok.decode(ids[:q])+"["+tok.decode([ids[q]])+"]"+tok.decode(ids[q+1:])
    counts={}; var={}
    for L in LAYERS:
        P=T.stack(pool[L]).float(); del pool[L]
        mu=P.mean(0,keepdim=True); T.manual_seed(SEED)
        U,S,V=T.pca_lowrank(P-mu,q=64)
        var[L]={k:float((S[:k]**2).sum()/((P-mu)**2).sum()) for k in (1,4,16,64)}
        Q=T.stack([q["_h"][L] for q in qs])
        for setting in ("raw","centred","pc1","pc4","pc16","pc64"):
            def f(x):
                if setting=="raw": y=x
                elif setting=="centred": y=x-mu
                else:
                    k=int(setting[2:]); c=x-mu; y=c-(c@V[:,:k])@V[:,:k].T
                return y/y.norm(dim=1,keepdim=True).clamp(min=1e-9)
            sims=f(Q)@f(P).T; vals,idx=T.topk(sims,3,dim=1)
            hits=0
            for j,q in enumerate(qs):
                cells=[dict(cosine=round(v,4),distance=round(1-v,4),
                    token=tok.decode([meta[i]["ids"][meta[i]["pos"]]]),
                    label=meta[i]["label"],sentence_bracketed=bracket(meta[i]))
                    for v,i in zip(vals[j].tolist(),idx[j].tolist())]
                q.setdefault("layers",{}).setdefault(str(L),{})[setting]=cells
                hit=q["named_word"] in [c["label"] for c in cells]; hits+=hit
                q["layers"][str(L)][setting+"_hit"]=hit
            counts[f"L{L}-{setting}"]=[hits,len(qs)]
            print(f"L{L} {setting} {hits}/{len(qs)}",flush=True)
        del P
    out=[{k:v for k,v in q.items() if not k.startswith("_")} for q in qs]
    bar={k:(v[0]*2>=v[1]) for k,v in counts.items()}
    json.dump(dict(model=name,layers=LAYERS,seed=SEED,var=var,counts=counts,bar=bar,
        pool_positions=len(meta),records=out),
        open(os.path.join(HERE,"phase_qwen_calibration_records.json"),"w"),indent=1)
    lines=["QWEN CALIBRATION (R-118): response tokens naming a .md word, step-1 category",
      f"queries={len(qs)} pool_positions={len(meta)} bar named-word top3 >= half",
      f"var {var}",f"counts {counts}",f"bar {bar}",""]
    for r in out:
        lines += [f"=== {r['probe_id']} code={r['code']} context={r['context']} assigned={r['assigned_word']} named={r['named_word']} pos={r['pos']} token={r['token']!r}",
          f"task exact: {r['task_line']!r}",f"response exact: {r['response_exact']!r}"]
        for L in LAYERS:
            for s in ("raw","centred","pc1","pc4","pc16","pc64"):
                cells=" | ".join(f"[{c['token']}] {c['label']} {c['cosine']:.3f} {c['sentence_bracketed']}" for c in r["layers"][str(L)][s])
                lines.append(f"  L{L} {s:>7} hit={r['layers'][str(L)][s+'_hit']}: {cells}")
        lines.append("")
    open(os.path.join(HERE,"PHASE_QWEN_CALIBRATION_TABLES.txt"),"w").write("\n".join(lines)+"\n")
    print("DONE",counts,bar,f"{time.time()-t0:.0f}s",flush=True)
if __name__=="__main__": main()
