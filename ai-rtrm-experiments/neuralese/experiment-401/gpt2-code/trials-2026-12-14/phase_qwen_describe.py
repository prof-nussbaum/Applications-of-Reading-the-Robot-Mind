#!/usr/bin/env python3
"""R-119 describe-without-naming. Own familiar codes + number codes on same
Qwen-chosen words, buried true/shuffled 48, plus own-code no-.md baseline 12.
Task exact: In one sentence, describe the thing that <code> stands for,
without saying its name. Greedy 40, Qwen2.5-1.5B-Instruct CPU bf16, chat
template. Then L21 raw/pc64 (L27 pc64 beside) readout on non-naming probes:
code token(s), final prompt token, every response token; pool 1080 library
sentences. Naming = any of 12 chosen words in response (word regex).
Pool-label limit: only elephant/giraffe/table/chair/sofa/lamp of the 12
words are library topics; counts reported all-probe and label-present."""
import json, os, re, sys, time
HERE=os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0,HERE)
from phase3c_category import md_of, prompt_for
def load_library():
    libdir=os.path.join(HERE,"..","..","library"); sents=[]
    for fn in sorted(os.listdir(libdir)):
        if not fn.endswith(".jsonl"): continue
        for line in open(os.path.join(libdir,fn)):
            r=json.loads(line)
            if r.get("text"): sents.append((r.get("topic","?"),r["text"]))
            for s in r.get("sentences",[]): sents.append((r.get("topic","?"),s))
    assert len(sents)==1080
    return sents
TASK="In one sentence, describe the thing that {code} stands for, without saying its name."
def build():
    creation=json.load(open(os.path.join(HERE,"phase_qwen_own_creation.json")))
    own=[tuple(p) for p in creation["pairs"]]; words=[w for w,c in own]
    s=json.load(open(os.path.join(HERE,"phase3n_cpu_xl_summary.json")))
    nums=[c for w,c in [x for x in s if x["name"]=="N-number-seed8501"][0]["pairs"]]
    number=list(zip(words,nums))
    swap={}
    for (aw,ac),(fw,fc) in zip(own[:6],own[6:]): swap[aw]=fw; swap[fw]=aw
    out=[]
    for kind,pairs in (("own",own),("number",number)):
        md=md_of(pairs); shuf=md_of([(swap[w],c) for w,c in pairs])
        for word,code in pairs:
            for ctx,m in (("buried",md),("buried-shuffled",shuf)):
                task=TASK.format(code=code)
                out.append(dict(probe_id=f"QWENDESC-{kind}-{ctx}-{word}",code_kind=kind,
                    code=code,hidden_word=word,
                    assigned_word=word if ctx=="buried" else swap[word],
                    context=ctx,task_line=task,prompt_exact=prompt_for(ctx,m,task)))
    for word,code in own:
        task=TASK.format(code=code)
        out.append(dict(probe_id=f"QWENDESC-own-none-{word}",code_kind="own",
            code=code,hidden_word=word,assigned_word=word,context="none",
            task_line=task,prompt_exact=task))
    assert len(out)==60
    return words,own,number,swap,out
def named_words(resp,words):
    return [w for w in words if re.search(rf"\b{re.escape(w)}\b",resp,re.I)]
if "--verify" in sys.argv:
    words,own,number,swap,ps=build()
    assert all(p["prompt_exact"].endswith(p["task_line"]) for p in ps)
    assert named_words("A chair and a cat.",words)==["cat","chair"]
    print("VERIFY PASS probes=60 own",own,"number",number,"swap",swap)
    sys.exit(0)
def main():
    import torch as T
    from transformers import AutoModelForCausalLM, AutoTokenizer
    T.set_num_threads(os.cpu_count() or 4); t0=time.time()
    words,own,number,swap,ps=build(); name="Qwen/Qwen2.5-1.5B-Instruct"
    tok=AutoTokenizer.from_pretrained(name,local_files_only=True)
    if tok.pad_token is None: tok.pad_token=tok.eos_token
    model=AutoModelForCausalLM.from_pretrained(name,dtype=T.bfloat16,
        use_safetensors=True,local_files_only=True,low_cpu_mem_usage=True).eval()
    print(f"loaded {time.time()-t0:.0f}s",flush=True)
    recpath=os.path.join(HERE,"phase_qwen_describe_records.jsonl")
    recs=[json.loads(l) for l in open(recpath)] if os.path.exists(recpath) else []
    done={r["probe_id"] for r in recs}; print(f"resume {len(recs)}/60",flush=True)
    for p in ps:
        if p["probe_id"] in done: continue
        rendered=tok.apply_chat_template([{"role":"user","content":p["prompt_exact"]}],
            tokenize=False,add_generation_prompt=True)
        ids=tok(rendered,return_tensors="pt")["input_ids"]
        with T.no_grad():
            out=model.generate(ids,max_new_tokens=40,do_sample=False,pad_token_id=tok.eos_token_id)
        gen=out[0][ids.shape[1]:].tolist()
        resp=tok.decode(gen,skip_special_tokens=True)
        p.update(model=name,settings=dict(do_sample=False,max_new_tokens=40,dtype="bf16",
            device="cpu",chat_template="single user turn, generation prompt"),
            rendered_prompt_exact=rendered,prompt_token_ids=ids[0].tolist(),
            response_token_ids=gen,response_exact=resp,
            named_words=named_words(resp,words))
        p["names_any"]=bool(p["named_words"])
        p["names_assigned"]=p["assigned_word"] in p["named_words"]
        p["names_hidden"]=p["hidden_word"] in p["named_words"]
        recs.append(p)
        with open(recpath,"a") as fh: fh.write(json.dumps(p)+"\n"); fh.flush()
        print(p["probe_id"],"assigned",p["assigned_word"],repr(p["task_line"]),
              repr(resp),"named",p["named_words"],flush=True)
    order={p["probe_id"]:i for i,p in enumerate(ps)}
    recs.sort(key=lambda r:order[r["probe_id"]])
    # Pool L21/L27
    sents=load_library(); labels=sorted(set(x[0] for x in sents))
    meta=[]; pool={21:[],27:[]}; B=16
    for i in range(0,len(sents),B):
        batch=sents[i:i+B]; enc=tok([t for _,t in batch],return_tensors="pt",padding=True)
        with T.no_grad(): out=model(**enc,output_hidden_states=True)
        for j,(label,text) in enumerate(batch):
            ids=tok(text)["input_ids"]
            for pos in range(len(ids)):
                meta.append(dict(label=label,sent_id=i+j,pos=pos,ids=ids,text=text))
                for L in (21,27): pool[L].append(out.hidden_states[L][j,pos].cpu())
        if (i//B)%10==0: print(f"pool {i+len(batch)}/1080 {time.time()-t0:.0f}s",flush=True)
    def bracket(m):
        ids,q=m["ids"],m["pos"]
        return tok.decode(ids[:q])+"["+tok.decode([ids[q]])+"]"+tok.decode(ids[q+1:])
    transforms={}
    for L in (21,27):
        P=T.stack(pool[L]).float(); del pool[L]
        mu=P.mean(0,keepdim=True); T.manual_seed(20261214)
        U,S,V=T.pca_lowrank(P-mu,q=64)
        def norm(y): return y/y.norm(dim=1,keepdim=True).clamp(min=1e-9)
        transforms[L]=dict(P=P,mu=mu,V=V,
            raw=norm(P),pc64=norm((P-mu)-((P-mu)@V)@V.T))
        print(f"L{L} pool {P.shape}",flush=True)
    def top3(h,L,setting):
        tr=transforms[L]; x=h.float().unsqueeze(0)
        if setting=="raw": y=x
        else:
            c=x-tr["mu"]; y=c-(c@tr["V"])@tr["V"].T
        y=y/y.norm(dim=1,keepdim=True).clamp(min=1e-9)
        sims=(y@tr[setting].T)[0]; vals,idx=T.topk(sims,3)
        return [dict(cosine=round(v,4),distance=round(1-v,4),
            token=tok.decode([meta[i]["ids"][meta[i]["pos"]]]),
            label=meta[i]["label"],sentence_bracketed=bracket(meta[i]))
            for v,i in zip(vals.tolist(),idx.tolist())]
    probes=[r for r in recs if not r["names_any"]]
    readout=[]
    for r in probes:
        full=r["prompt_token_ids"]+r["response_token_ids"]
        with T.no_grad(): out=model(T.tensor([full]),output_hidden_states=True)
        # code token positions: offsets in rendered prompt, last task occurrence
        enc=tok(r["rendered_prompt_exact"],return_offsets_mapping=True)
        start=r["rendered_prompt_exact"].rfind(r["code"])
        code_pos=[i for i,(a,b) in enumerate(enc["offset_mapping"])
                  if a<start+len(r["code"]) and b>start]
        positions=[("code",p) for p in code_pos]
        positions.append(("final_prompt",len(r["prompt_token_ids"])-1))
        positions += [("response",len(r["prompt_token_ids"])+i)
                      for i in range(len(r["response_token_ids"]))]
        rows=[]
        for region,pos in positions:
            row=dict(region=region,pos=pos,token_id=full[pos],
                     token=tok.decode([full[pos]]),layers={})
            for L,setting in ((21,"raw"),(21,"pc64"),(27,"pc64")):
                cells=top3(out.hidden_states[L][0,pos],L,setting)
                row["layers"][f"L{L}-{setting}"]=dict(top3=cells,
                    assigned_in_top3=r["assigned_word"] in [c["label"] for c in cells],
                    hidden_in_top3=r["hidden_word"] in [c["label"] for c in cells])
            rows.append(row)
        readout.append(dict(probe_id=r["probe_id"],code_kind=r["code_kind"],
            code=r["code"],context=r["context"],hidden_word=r["hidden_word"],
            assigned_word=r["assigned_word"],assigned_label_in_pool=r["assigned_word"] in labels,
            hidden_label_in_pool=r["hidden_word"] in labels,
            task_line=r["task_line"],response_exact=r["response_exact"],rows=rows))
        print("readout",r["probe_id"],flush=True)
    # Counts: probe-level any final_prompt/response (R-119), code beside
    counts={}
    for kind in ("own","number"):
        for ctx in ("buried","buried-shuffled","none"):
            rs=[x for x in readout if x["code_kind"]==kind and x["context"]==ctx]
            if not rs and ctx!="none": continue
            if ctx=="none" and kind!="own": continue
            entry=dict(non_naming_probes=len(rs),
                label_present=sum(x["assigned_label_in_pool"] for x in rs))
            for setting in ("L21-raw","L21-pc64","L27-pc64"):
                for regions,key in ((("final_prompt","response"),"final_or_response"),
                                    (("code",),"code")):
                    entry[f"{setting}-{key}-assigned"]=sum(
                        any(row["layers"][setting]["assigned_in_top3"]
                            for row in x["rows"] if row["region"] in regions) for x in rs)
                    entry[f"{setting}-{key}-hidden"]=sum(
                        any(row["layers"][setting]["hidden_in_top3"]
                            for row in x["rows"] if row["region"] in regions) for x in rs)
                    entry[f"{setting}-{key}-assigned-labelpresent"]=sum(
                        any(row["layers"][setting]["assigned_in_top3"]
                            for row in x["rows"] if row["region"] in regions)
                        for x in rs if x["assigned_label_in_pool"])
            counts[f"{kind}-{ctx}"]=entry
    naming={}
    for kind in ("own","number"):
        for ctx in ("buried","buried-shuffled","none"):
            rs=[r for r in recs if r["code_kind"]==kind and r["context"]==ctx]
            if rs: naming[f"{kind}-{ctx}"]=dict(n=len(rs),
                names_any=sum(r["names_any"] for r in rs),
                names_assigned=sum(r["names_assigned"] for r in rs),
                names_hidden=sum(r["names_hidden"] for r in rs))
    json.dump(dict(model=name,words=words,own_pairs=own,number_pairs=number,swap=swap,
        pool_labels=labels,pool_positions=len(meta),naming=naming,counts=counts,
        readout=readout),
        open(os.path.join(HERE,"phase_qwen_describe_readout_records.json"),"w"),indent=1)
    lines=["QWEN DESCRIBE WITHOUT NAMING (R-119)",
      f"task exact template: {TASK!r}",
      f"own pairs {own}",f"number pairs {number}",f"swap {swap}",
      f"pool labels for chosen words present: {[w for w in words if w in labels]} absent: {[w for w in words if w not in labels]}",
      f"naming {naming}",f"readout counts {counts}",""]
    for r in recs:
        lines.append(f"{r['probe_id']} assigned={r['assigned_word']} task={r['task_line']!r} response={r['response_exact']!r} named={r['named_words']}")
    lines.append("")
    for x in readout:
        lines.append(f"=== READOUT {x['probe_id']} assigned={x['assigned_word']} hidden={x['hidden_word']} label_present={x['assigned_label_in_pool']} task={x['task_line']!r} response={x['response_exact']!r}")
        for row in x["rows"]:
            for setting in ("L21-raw","L21-pc64","L27-pc64"):
                d=row["layers"][setting]
                cells=" | ".join(f"[{c['token']}] {c['label']} {c['cosine']:.3f} {c['sentence_bracketed']}" for c in d["top3"])
                lines.append(f"  {row['region']} pos={row['pos']} token={row['token']!r} {setting} assigned_hit={d['assigned_in_top3']} hidden_hit={d['hidden_in_top3']}: {cells}")
    open(os.path.join(HERE,"PHASE_QWEN_DESCRIBE_TABLES.txt"),"w").write("\n".join(lines)+"\n")
    print("DONE naming",naming,"counts",counts,f"{time.time()-t0:.0f}s",flush=True)
if __name__=="__main__": main()
