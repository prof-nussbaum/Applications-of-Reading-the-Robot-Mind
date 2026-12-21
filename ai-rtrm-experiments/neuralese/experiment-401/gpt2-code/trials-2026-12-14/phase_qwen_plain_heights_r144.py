#!/usr/bin/env python3
"""R-144 plain-word height control, Qwen2.5-1.5B-Instruct CPU bf16.
12 words, no mapping, exact question 'How tall is a <word>? Reply with one
number of feet only.', greedy 40, batch 6 left padding (same as R-143 re-pilot).
Frozen heights (R-143, committed b148eb1): giraffe 16, elephant 10, zebra 4.5,
lion 4, swan 4, eagle 3, owl 1.5, duck 1.5, table 2.5, chair 3, bed 2, lamp 1.5.
Spearman vs frozen list; >=0.5 means Qwen knows heights, failure is silent hop.
Recreation: task lobe every token, L21 raw/pc64 + L27 pc64, three closest
library tokens [bracketed] whole sentence + cosine, pool cache reused.
PREDICTED (Francis, before run): Spearman >=0.5, plain words carry height."""
import json, os, re, sys, time
HERE=os.path.dirname(os.path.abspath(__file__))
WORDS=["owl","eagle","duck","swan","lion","zebra","elephant","giraffe","bed","chair","lamp","table"]
HEIGHTS={"giraffe":16,"elephant":10,"zebra":4.5,"lion":4,"swan":4,"eagle":3,"owl":1.5,"duck":1.5,"table":2.5,"chair":3,"bed":2,"lamp":1.5}
Q="How tall is a {word}? Reply with one number of feet only."
def ranks(xs):
    order=sorted(range(len(xs)),key=lambda i:xs[i]); r=[0]*len(xs); i=0
    while i<len(xs):
        j=i
        while j+1<len(xs) and xs[order[j+1]]==xs[order[i]]: j+=1
        for k in range(i,j+1): r[order[k]]=(i+j)/2+1
        i=j+1
    return r
def main():
    import torch as T
    from transformers import AutoModelForCausalLM, AutoTokenizer
    T.set_num_threads(os.cpu_count() or 4); t0=time.time()
    name="Qwen/Qwen2.5-1.5B-Instruct"
    tok=AutoTokenizer.from_pretrained(name,local_files_only=True)
    if tok.pad_token is None: tok.pad_token=tok.eos_token
    model=AutoModelForCausalLM.from_pretrained(name,dtype=T.bfloat16,use_safetensors=True,local_files_only=True,low_cpu_mem_usage=True).eval()
    print(f"loaded {time.time()-t0:.0f}s",flush=True)
    recpath=os.path.join(HERE,"phase_qwen_plain_heights_r144_records.jsonl")
    recs=[json.loads(l) for l in open(recpath)] if os.path.exists(recpath) else []
    done={r["word"] for r in recs}; todo=[w for w in WORDS if w not in done]
    tok.padding_side="left"
    for bi in range(0,len(todo),6):
        batch=todo[bi:bi+6]
        prompts=[Q.format(word=w) for w in batch]
        rendered=[tok.apply_chat_template([{"role":"user","content":p}],tokenize=False,add_generation_prompt=True) for p in prompts]
        enc=tok(rendered,return_tensors="pt",padding=True)
        with T.no_grad(): out=model.generate(**enc,max_new_tokens=40,do_sample=False,pad_token_id=tok.eos_token_id)
        for j,w in enumerate(batch):
            gen=out[j][enc["input_ids"].shape[1]:].tolist()
            if tok.eos_token_id in gen: gen=gen[:gen.index(tok.eos_token_id)+1]
            resp=tok.decode(gen,skip_special_tokens=True)
            m=re.search(r"\d+(?:\.\d+)?",resp)
            r=dict(probe_id=f"PLAIN-height-{w}",word=w,task_line=prompts[j],prompt_exact=prompts[j],
              rendered_prompt_exact=rendered[j],prompt_token_ids=tok(rendered[j])["input_ids"],
              response_token_ids=gen,response_exact=resp,number=float(m.group()) if m else None,
              frozen_height=HEIGHTS[w],model=name,
              settings=dict(do_sample=False,max_new_tokens=40,dtype="bf16",device="cpu",
                chat_template="single user turn, generation prompt",generation_batch_size=6,padding_side="left"))
            recs.append(r)
            with open(recpath,"a") as fh: fh.write(json.dumps(r)+"\n"); fh.flush()
            print(w,repr(prompts[j]),repr(resp),flush=True)
    recs.sort(key=lambda r:WORDS.index(r["word"]))
    pairs=[(r["number"],r["frozen_height"]) for r in recs if r["number"] is not None]
    ra,rb=ranks([p[0] for p in pairs]),ranks([p[1] for p in pairs])
    ma,mb=sum(ra)/len(ra),sum(rb)/len(rb)
    spear=sum((a-ma)*(b-mb) for a,b in zip(ra,rb))/(sum((a-ma)**2 for a in ra)*sum((b-mb)**2 for b in rb))**0.5
    print("SPEARMAN",spear,"n",len(pairs),flush=True)
    # recreation task lobe, pool cache layers 21/27 only
    d=T.load(os.path.join(HERE,"phase_qwen_indirect_r141_pool_cache.pt"),weights_only=False)
    meta,pool=d["meta"],d["pool"]
    def bracket(m):
        ids,q=m["ids"],m["pos"]
        return tok.decode(ids[:q])+"["+tok.decode([ids[q]])+"]"+tok.decode(ids[q+1:])
    def norm(y): return y/y.norm(dim=1,keepdim=True).clamp(min=1e-9)
    tr={}
    for L in (21,27):
        P=pool[L].float(); mu=P.mean(0,keepdim=True); T.manual_seed(20261214)
        U,S,V=T.pca_lowrank(P-mu,q=64)
        tr[L]=dict(mu=mu,V=V,raw=norm(P).half(),pc64=norm((P-mu)-((P-mu)@V)@V.T).half())
    del pool,d
    def top3(H,L,s):
        t=tr[L]; x=H.float()
        y=x if s=="raw" else (x-t["mu"])-((x-t["mu"])@t["V"])@t["V"].T
        sims=(norm(y).half()@t[s].T).float(); vals,idx=T.topk(sims,3,dim=1)
        return [[dict(cosine=round(v,4),distance=round(1-v,4),label=meta[i]["label"],
            token=tok.decode([meta[i]["ids"][meta[i]["pos"]]]),sentence_bracketed=bracket(meta[i]))
            for v,i in zip(vr,ir)] for vr,ir in zip(vals.tolist(),idx.tolist())]
    outdir=os.path.join(HERE,"recreation_plain_heights_r144"); os.makedirs(outdir,exist_ok=True)
    summary=[]
    for r in recs:
        full=r["prompt_token_ids"]+r["response_token_ids"]; plen=len(r["prompt_token_ids"])
        with T.no_grad(): out=model(T.tensor([full]),output_hidden_states=True)
        enc=tok(r["rendered_prompt_exact"],return_offsets_mapping=True)
        start=r["rendered_prompt_exact"].rfind(r["task_line"])
        task_pos=[i for i,(a,b) in enumerate(enc["offset_mapping"]) if a<start+len(r["task_line"]) and b>start]
        cells={(L,s):top3(out.hidden_states[L][0],L,s) for L,s in ((21,"raw"),(21,"pc64"),(27,"pc64"))}
        strung={f"L{L}-{s}-task":"".join(cells[(L,s)][p][0]["token"] for p in task_pos) for L,s in cells}
        strung.update({f"L{L}-{s}-reply":"".join(cells[(L,s)][p][0]["token"] for p in range(plen,len(full))) for L,s in cells})
        lines=[f"RTRM PLAIN HEIGHT R-144 {r['probe_id']} frozen_height={r['frozen_height']}",
          "Qwen2.5-1.5B-Instruct CPU bf16 greedy40; no mapping; L21 raw/pc64 + L27 pc64; cosine; [bracketed].","",
          f"Task line exact: {r['task_line']!r}","","Entire rendered prompt exact:","<<<",r["rendered_prompt_exact"],">>>","",
          f"Exact reply: {r['response_exact']!r} number={r['number']}","","Strung #1:"]
        lines+=[f"  {k}: {v!r}" for k,v in strung.items()]
        lines.append("\nEvery task-lobe token rows:")
        for pos in task_pos:
            lines.append(f"--- pos {pos} token_id={full[pos]} token={tok.decode([full[pos]])!r}")
            for (L,s),cell in cells.items():
                for rank,c in enumerate(cell[pos],1):
                    lines.append(f"  L{L}-{s} #{rank} [{c['token']}] {c['label']} cosine={c['cosine']:.4f} distance={c['distance']:.4f} {c['sentence_bracketed']}")
        fn=f"PLAIN_{r['probe_id']}.txt"; open(os.path.join(outdir,fn),"w").write("\n".join(lines)+"\n")
        summary.append(dict(word=r["word"],task_line=r["task_line"],response_exact=r["response_exact"],
            number=r["number"],frozen_height=r["frozen_height"],strung=strung,file=f"recreation_plain_heights_r144/{fn}"))
        print("table",fn,flush=True)
    json.dump(dict(heights=HEIGHTS,question=Q,spearman=spear,n=len(pairs),runs=summary),
        open(os.path.join(HERE,"phase_qwen_plain_heights_r144_summary.json"),"w"),indent=1)
    L=["PLAIN-WORD HEIGHT CONTROL R-144","Frozen heights "+json.dumps(HEIGHTS),f"Spearman {spear:.4f} n={len(pairs)}",""]
    for s_ in summary:
        L+=[f"== {s_['word']} frozen={s_['frozen_height']} exact prompt: {s_['task_line']!r} exact reply: {s_['response_exact']!r}",
            f"  strung L21-raw-task: {s_['strung']['L21-raw-task']!r}",
            f"  strung L21-pc64-task: {s_['strung']['L21-pc64-task']!r}",
            f"  strung L27-pc64-task: {s_['strung']['L27-pc64-task']!r}",
            f"  strung L27-pc64-reply: {s_['strung']['L27-pc64-reply']!r}"]
    open(os.path.join(HERE,"PHASE_QWEN_PLAIN_HEIGHTS_R144_TABLES.txt"),"w").write("\n".join(L)+"\n")
    print("DONE",spear,f"{time.time()-t0:.0f}s",flush=True)
if __name__=="__main__": main()
