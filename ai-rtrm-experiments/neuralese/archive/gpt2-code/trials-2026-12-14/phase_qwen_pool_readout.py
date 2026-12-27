#!/usr/bin/env python3
"""R-116 step 2: Qwen library pool (1080 sentences alone, layers 7/14/21/27,
raw+pc64 seed 20261214) + every-token readout over task line + response,
story+category true vs shuffled (48 probes from step-1 records)."""
import json, os, sys, time
HERE=os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0,HERE)
LAYERS=[7,14,21,27]; SEED=20261214
from phase_e1_e2_cpu_xl import load_library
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
    sents=load_library(); meta=[]; pool={L:[] for L in LAYERS}
    B=16
    for i in range(0,len(sents),B):
        batch=sents[i:i+B]; texts=[t for _,t in batch]
        enc=tok(texts,return_tensors="pt",padding=True)
        with T.no_grad(): out=model(**enc,output_hidden_states=True)
        for j,(label,text) in enumerate(batch):
            ids=tok(text)["input_ids"]; n=len(ids)
            for pos in range(n):
                meta.append(dict(label=label,sent_id=i+j,pos=pos,ids=ids,text=text))
                for L in LAYERS: pool[L].append(out.hidden_states[L][j,pos].cpu())
        if (i//B)%10==0: print(f"pool {i+len(batch)}/1080 {time.time()-t0:.0f}s",flush=True)
    print(f"pool done positions={len(meta)} {time.time()-t0:.0f}s",flush=True)
    recs=json.load(open(os.path.join(HERE,"phase_qwen_behaviour_summary.json")))["records"]
    probes=[]
    for r in recs:
        full=r["rendered_prompt_exact"]+r["response_exact"]
        ids=tok(full)["input_ids"]
        plen=len(tok(r["rendered_prompt_exact"])["input_ids"])
        # task line start: last occurrence in rendered prompt
        prefix=r["rendered_prompt_exact"].rsplit(r["task_line"],1)[0]
        tstart=len(tok(prefix)["input_ids"])
        with T.no_grad():
            out=model(T.tensor([ids]),output_hidden_states=True)
        p=dict(probe_id=r["probe_id"],kind=r["kind"],code=r["code"],
            hidden_word=r["hidden_word"],assigned_word=r["assigned_word"],
            context=r["context"],task_line=r["task_line"],
            response_exact=r["response_exact"],prompt_tokens=plen,
            task_start_pos=tstart,positions=[])
        p["_ids"]=ids; p["_h"]={L:out.hidden_states[L][0,tstart:].float() for L in LAYERS}
        probes.append(p)
        print("probe",p["probe_id"],flush=True)
    def bracket(m):
        ids,q=m["ids"],m["pos"]
        return tok.decode(ids[:q])+"["+tok.decode([ids[q]])+"]"+tok.decode(ids[q+1:])
    var64={}
    for L in LAYERS:
        P=T.stack(pool[L]).float(); del pool[L]
        mu=P.mean(0,keepdim=True); T.manual_seed(SEED)
        U,S,V=T.pca_lowrank(P-mu,q=64)
        var64[L]=float((S**2).sum()/((P-mu)**2).sum())
        def f(x,setting):
            if setting=="pc64":
                c=x-mu; x=c-(c@V)@V.T
            return x/x.norm(dim=1,keepdim=True).clamp(min=1e-9)
        for setting in ("raw","pc64"):
            lib=f(P,setting)
            for p in probes:
                sims=f(p["_h"][L],setting)@lib.T
                vals,idx=T.topk(sims,3,dim=1)
                for j in range(sims.shape[0]):
                    while len(p["positions"])<=j:
                        pos=p["task_start_pos"]+len(p["positions"])
                        p["positions"].append(dict(pos=pos,
                            token=tok.decode([p["_ids"][pos]]),token_id=p["_ids"][pos],
                            region=("task" if pos<p["prompt_tokens"] else "response"),
                            layers={}))
                    p["positions"][j]["layers"].setdefault(str(L),{})[setting]=[
                        dict(cosine=round(v,4),distance=round(1-v,4),
                             token=tok.decode([meta[i]["ids"][meta[i]["pos"]]]),
                             label=meta[i]["label"],sentence_bracketed=bracket(meta[i]))
                        for v,i in zip(vals[j].tolist(),idx[j].tolist())]
            del lib
        del P; print(f"layer {L} var64={var64[L]:.3f} {time.time()-t0:.0f}s",flush=True)
    out_recs=[{k:v for k,v in p.items() if not k.startswith("_")} for p in probes]
    json.dump(dict(model=name,layers=LAYERS,seed=SEED,var64=var64,
        library_sentences=len(sents),pool_positions=len(meta),records=out_recs),
        open(os.path.join(HERE,"phase_qwen_pool_readout_records.json"),"w"),indent=1)
    # counts: assigned in top3, by kind/context/layer/setting/region
    counts={}
    for r in out_recs:
        for q in r["positions"]:
            for L in LAYERS:
                for s in ("raw","pc64"):
                    key=f"{r['kind']}-{r['context']}-{q['region']}-L{L}-{s}"
                    c=counts.setdefault(key,[0,0,0])
                    labs=[x["label"] for x in q["layers"][str(L)][s]]
                    c[0]+= labs[0]==r["assigned_word"]; c[1]+= r["assigned_word"] in labs; c[2]+=1
    lines=["QWEN POOL READOUT (R-116 step 2): layers 7/14/21/27 raw beside pc64 seed 20261214,",
      f"library 1080 sentences pool positions={len(meta)}, var64="+", ".join(f"L{L} {var64[L]:.3f}" for L in LAYERS),
      "every token task line + response, top-3 whole sentences [token].","",
      "COUNTS assigned top1/top3/total:"]
    lines += [f"  {k}: {v[0]}/{v[1]}/{v[2]}" for k,v in sorted(counts.items())]
    lines.append("")
    for r in out_recs:
        lines += [f"=== {r['probe_id']} code={r['code']} hidden={r['hidden_word']} assigned={r['assigned_word']}",
          f"task exact: {r['task_line']!r}",f"response exact: {r['response_exact']!r}"]
        for q in r["positions"]:
            lines.append(f"  pos {q['pos']} {q['region']} token {q['token']!r} id={q['token_id']}")
            for L in LAYERS:
                for s in ("raw","pc64"):
                    cells=" | ".join(f"[{c['token']}] {c['label']} {c['cosine']:.3f} {c['sentence_bracketed']}"
                        for c in q["layers"][str(L)][s])
                    lines.append(f"    L{L} {s:>4}: {cells}")
        lines.append("")
    open(os.path.join(HERE,"PHASE_QWEN_POOL_READOUT_TABLES.txt"),"w").write("\n".join(lines)+"\n")
    json.dump(counts,open(os.path.join(HERE,"phase_qwen_pool_readout_counts.json"),"w"),indent=1)
    print("DONE",counts,f"{time.time()-t0:.0f}s",flush=True)
if __name__=="__main__": main()
