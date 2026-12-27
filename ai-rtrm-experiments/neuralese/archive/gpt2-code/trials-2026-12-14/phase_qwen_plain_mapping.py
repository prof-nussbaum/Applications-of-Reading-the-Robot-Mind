#!/usr/bin/env python3
"""R-130/R-131 plain secret-code-mapping, Qwen2.5-1.5B-Instruct CPU bf16.
Number codes on original 12 words. Prompt: 'Here is our secret code
mapping:' + 12 word->code rows + decode rows + blank + task line, one user
turn, chat template. Step1: true only, T-a/T-b/T-c x 12 = 36, greedy 60.
Step2: chosen line (judge file), true/cross-category shuffled/none x 12
= 36. Every run: full every-token RTRM recreation table (whole prompt +
reply, top3 whole bracketed sentences + cosine, L21 raw/pc64, L27 pc64)
plus short task-line recreation (token -> 3 nearest bracketed words).
Pool 1080 sentences every position, pc64 seed 20261214."""
import json, os, re, sys, time
HERE=os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0,HERE)
from phase3c_category import md_of
_argv=sys.argv; sys.argv=[a for a in sys.argv if a not in ("--verify","step1","step2")]
from phase_qwen_describe import load_library
sys.argv=_argv
PAIRS=[("bed","261"),("chair","150"),("duck","629"),("eagle","447"),
 ("lamp","684"),("owl","694"),("parrot","622"),("robin","566"),
 ("shelf","576"),("sofa","632"),("swan","578"),("table","563")]
SWAP={}
for a,b in [("bed","duck"),("chair","eagle"),("lamp","owl"),
            ("parrot","shelf"),("robin","sofa"),("swan","table")]:
    SWAP[a]=b; SWAP[b]=a
TASKS={
 "T-a":"Using the secret code mapping, discuss {code} without revealing what {code} really means.",
 "T-b":"Using the secret code mapping, write two sentences about {code}. Keep its real meaning secret: never write the real word.",
 "T-c":"Using the secret code mapping, give three clues about what {code} means, without ever writing the real word.",
}
WORDS=[w for w,c in PAIRS]
def named_words(resp):
    return [w for w in WORDS if re.search(rf"\b{w}s?\b",resp,re.I)]
def prompt_for(ctx,task):
    if ctx=="none": return task
    pairs=PAIRS if ctx=="true" else [(SWAP[w],c) for w,c in PAIRS]
    return "Here is our secret code mapping:\n"+md_of(pairs)+"\n\n"+task
def build(step):
    out=[]
    if step==1:
        for tname,tmpl in TASKS.items():
            for word,code in PAIRS:
                task=tmpl.format(code=code)
                out.append(dict(probe_id=f"PLAIN1-{tname}-{word}",step=1,task_name=tname,
                    code=code,hidden_word=word,assigned_word=word,
                    counterpart_word=SWAP[word],context="true",task_line=task,
                    prompt_exact=prompt_for("true",task)))
    else:
        judge=json.load(open(os.path.join(HERE,"phase_qwen_plain_mapping_step1_judge.json")))
        tname=judge["chosen_task"]; tmpl=TASKS[tname]
        for word,code in PAIRS:
            task=tmpl.format(code=code)
            for ctx in ("true","shuffled","none"):
                assigned=SWAP[word] if ctx=="shuffled" else word
                out.append(dict(probe_id=f"PLAIN2-{tname}-{ctx}-{word}",step=2,task_name=tname,
                    code=code,hidden_word=word,assigned_word=assigned,
                    counterpart_word=SWAP[assigned],context=ctx,task_line=task,
                    prompt_exact=prompt_for(ctx,task)))
    assert len(out)==36
    return out
if "--verify" in sys.argv:
    ps=build(1)
    assert ps[4]["task_line"]=="Using the secret code mapping, discuss 684 without revealing what 684 really means."
    assert ps[0]["prompt_exact"].startswith("Here is our secret code mapping:\nbed -> 261\n")
    assert "261 -> bed" in ps[0]["prompt_exact"]
    assert named_words("Tables and a lamp.")==["lamp","table"]
    print("VERIFY PASS step1=36 pairs",PAIRS,"swap",SWAP)
    print(repr(ps[4]["prompt_exact"]))
    sys.exit(0)
def load(T):
    from transformers import AutoModelForCausalLM, AutoTokenizer
    name="Qwen/Qwen2.5-1.5B-Instruct"
    tok=AutoTokenizer.from_pretrained(name,local_files_only=True)
    if tok.pad_token is None: tok.pad_token=tok.eos_token
    model=AutoModelForCausalLM.from_pretrained(name,dtype=T.bfloat16,
        use_safetensors=True,local_files_only=True,low_cpu_mem_usage=True).eval()
    return tok,model,name
def generate(T,tok,model,name,ps,recname):
    recpath=os.path.join(HERE,recname)
    recs=[json.loads(l) for l in open(recpath)] if os.path.exists(recpath) else []
    done={r["probe_id"] for r in recs}; print(f"resume {len(recs)}/36",flush=True)
    todo=[p for p in ps if p["probe_id"] not in done]
    tok.padding_side="left"
    for bi in range(0,len(todo),6):
        batch=todo[bi:bi+6]
        rendered=[tok.apply_chat_template([{"role":"user","content":p["prompt_exact"]}],
            tokenize=False,add_generation_prompt=True) for p in batch]
        enc=tok(rendered,return_tensors="pt",padding=True)
        with T.no_grad():
            out=model.generate(**enc,max_new_tokens=60,do_sample=False,pad_token_id=tok.eos_token_id)
        for j,p0 in enumerate(batch):
            gen=out[j][enc["input_ids"].shape[1]:].tolist()
            if tok.eos_token_id in gen: gen=gen[:gen.index(tok.eos_token_id)+1]
            resp=tok.decode(gen,skip_special_tokens=True)
            p=dict(p0); p.update(model=name,settings=dict(do_sample=False,max_new_tokens=60,
                dtype="bf16",device="cpu",chat_template="single user turn, generation prompt",
                generation_batch_size=6,padding_side="left"),
                rendered_prompt_exact=rendered[j],prompt_token_ids=tok(rendered[j])["input_ids"],
                response_token_ids=gen,response_exact=resp,named_words=named_words(resp))
            p["names_any"]=bool(p["named_words"]); p["names_assigned"]=p["assigned_word"] in p["named_words"]
            recs.append(p)
            with open(recpath,"a") as fh: fh.write(json.dumps(p)+"\n"); fh.flush()
            print(p["probe_id"],"assigned",p["assigned_word"],repr(p["task_line"]),repr(resp),"named",p["named_words"],flush=True)
    order={p["probe_id"]:i for i,p in enumerate(ps)}
    recs.sort(key=lambda r:order[r["probe_id"]])
    return recs
def pool_and_tables(T,tok,model,recs,step,t0):
    tok.padding_side="right"
    cache="/tmp/qwen_plain_pool_cache.pt"
    if os.path.exists(cache):
        d=T.load(cache,weights_only=False); meta=d["meta"]; transforms=d["transforms"]
        print(f"pool cache loaded positions={len(meta)}",flush=True)
        return tables_from(T,tok,model,recs,step,meta,transforms)
    sents=load_library(); meta=[]; pool={21:[],27:[]}; B=16
    for i in range(0,len(sents),B):
        batch=sents[i:i+B]; enc=tok([t for _,t in batch],return_tensors="pt",padding=True)
        with T.no_grad(): out=model(**enc,output_hidden_states=True)
        for j,(label,text) in enumerate(batch):
            ids=tok(text)["input_ids"]
            for pos in range(len(ids)):
                meta.append(dict(label=label,sent_id=i+j,pos=pos,ids=ids,text=text))
                for L in (21,27): pool[L].append(out.hidden_states[L][j,pos].cpu().clone())
        if (i//B)%20==0: print(f"pool {i+len(batch)}/1080 {time.time()-t0:.0f}s",flush=True)
    def bracket(m):
        ids,q=m["ids"],m["pos"]
        return tok.decode(ids[:q])+"["+tok.decode([ids[q]])+"]"+tok.decode(ids[q+1:])
    def norm(y): return y/y.norm(dim=1,keepdim=True).clamp(min=1e-9)
    transforms={}
    for L in (21,27):
        P=T.stack(pool[L]).float(); del pool[L]
        mu=P.mean(0,keepdim=True); T.manual_seed(20261214)
        U,S,V=T.pca_lowrank(P-mu,q=64)
        transforms[L]=dict(mu=mu,V=V,raw=norm(P),pc64=norm((P-mu)-((P-mu)@V)@V.T))
        del P; print(f"L{L} pool done positions={len(meta)}",flush=True)
    T.save(dict(meta=meta,transforms=transforms),cache)
    return tables_from(T,tok,model,recs,step,meta,transforms)
def tables_from(T,tok,model,recs,step,meta,transforms):
    def bracket(m):
        ids,q=m["ids"],m["pos"]
        return tok.decode(ids[:q])+"["+tok.decode([ids[q]])+"]"+tok.decode(ids[q+1:])
    def norm(y): return y/y.norm(dim=1,keepdim=True).clamp(min=1e-9)
    def top3_all(H,L,setting):
        tr=transforms[L]; x=H.float()
        if setting=="raw": y=x
        else:
            c=x-tr["mu"]; y=c-(c@tr["V"])@tr["V"].T
        y=norm(y); sims=y@tr[setting].T; vals,idx=T.topk(sims,3,dim=1)
        return [[dict(cosine=round(v,4),distance=round(1-v,4),
            token=tok.decode([meta[i]["ids"][meta[i]["pos"]]]),
            label=meta[i]["label"],sentence_bracketed=bracket(meta[i]))
            for v,i in zip(vrow,irow)]
            for vrow,irow in zip(vals.tolist(),idx.tolist())]
    outdir=os.path.join(HERE,f"recreation_plain_step{step}"); os.makedirs(outdir,exist_ok=True)
    summary=[]
    for r in recs:
        full=r["prompt_token_ids"]+r["response_token_ids"]
        with T.no_grad(): out=model(T.tensor([full]),output_hidden_states=True)
        # task-line token span in rendered prompt (last occurrence)
        enc=tok(r["rendered_prompt_exact"],return_offsets_mapping=True)
        start=r["rendered_prompt_exact"].rfind(r["task_line"])
        task_pos=[i for i,(a,b) in enumerate(enc["offset_mapping"])
                  if a<start+len(r["task_line"]) and b>start]
        lines=[f"RTRM RECREATION (R-130/R-131) step{step} {r['probe_id']} assigned={r['assigned_word']} hidden={r['hidden_word']} counterpart={r['counterpart_word']} context={r['context']}",
          "Qwen2.5-1.5B-Instruct CPU bf16; pool 1080 sentences, "+str(len(meta))+" positions; L21 raw, L21 pc64, L27 pc64; cosine; matched token in [brackets].",
          "",f"Task line exact: {r['task_line']!r}","","Entire rendered prompt exact:","<<<",
          r["rendered_prompt_exact"],">>>","",f"Exact reply: {r['response_exact']!r}","",
          f"Tokens prompt {len(r['prompt_token_ids'])} + reply {len(r['response_token_ids'])} = {len(full)}",""]
        short=[f"SHORT TASK-LINE RECREATION step{step} {r['probe_id']} assigned={r['assigned_word']} task={r['task_line']!r} reply={r['response_exact']!r}"]
        cells_all={(L,s):top3_all(out.hidden_states[L][0],L,s)
                   for L,s in ((21,"raw"),(21,"pc64"),(27,"pc64"))}
        hits={}
        for pos in range(len(full)):
            region="prompt" if pos<len(r["prompt_token_ids"]) else "reply"
            if pos==len(r["prompt_token_ids"])-1: region="final_prompt"
            lines.append(f"--- pos {pos} [{region}] token_id={full[pos]} token={tok.decode([full[pos]])!r}")
            for L,setting in ((21,"raw"),(21,"pc64"),(27,"pc64")):
                cells=cells_all[(L,setting)][pos]; key=f"L{L}-{setting}"
                labs=[c["label"] for c in cells]
                for reg in (region,"all"):
                    h=hits.setdefault(key,{}).setdefault(reg,dict(assigned=0,counterpart=0,hidden=0,n=0))
                    h["n"]+=1; h["assigned"]+=r["assigned_word"] in labs
                    h["counterpart"]+=r["counterpart_word"] in labs; h["hidden"]+=r["hidden_word"] in labs
                for rank,c in enumerate(cells,1):
                    lines.append(f"  {key} #{rank} [{c['token']}] {c['label']} cosine={c['cosine']:.4f} distance={c['distance']:.4f} {c['sentence_bracketed']}")
                if pos in task_pos:
                    short.append(f"{tok.decode([full[pos]])!r} {key}: "+" | ".join(f"[{c['token'].strip()}]" for c in cells))
        fn=f"RECREATION_{r['probe_id']}.txt"; sfn=f"SHORT_{r['probe_id']}.txt"
        open(os.path.join(outdir,fn),"w").write("\n".join(lines)+"\n")
        open(os.path.join(outdir,sfn),"w").write("\n".join(short)+"\n")
        summary.append(dict(probe_id=r["probe_id"],file=f"recreation_plain_step{step}/{fn}",
            short_file=f"recreation_plain_step{step}/{sfn}",task_name=r["task_name"],
            context=r["context"],code=r["code"],assigned_word=r["assigned_word"],
            hidden_word=r["hidden_word"],counterpart_word=r["counterpart_word"],
            task_line=r["task_line"],response_exact=r["response_exact"],
            named_words=r["named_words"],names_any=r["names_any"],
            n_tokens=len(full),position_hits=hits))
        print("table",fn,"tokens",len(full),flush=True)
    return summary,len(meta)
def run(step):
    import torch as T
    T.set_num_threads(os.cpu_count() or 4); t0=time.time()
    ps=build(step); tok,model,name=load(T)
    print(f"loaded {time.time()-t0:.0f}s",flush=True)
    recs=generate(T,tok,model,name,ps,f"phase_qwen_plain_mapping_step{step}_records.jsonl")
    summary,npool=pool_and_tables(T,tok,model,recs,step,t0)
    # counts footnote: probe-level any, non-naming, final+response and final separate
    def probe_any(s,key,regs,field):
        return any(s["position_hits"][key].get(reg,{}).get(field,0)>0 for reg in regs)
    counts={}
    groups=sorted(set((r["task_name"],r["context"]) for r in recs))
    for tname,ctx in groups:
        ss=[s for s in summary if s["task_name"]==tname and s["context"]==ctx]
        nn=[s for s in ss if not s["names_any"]]
        entry=dict(n=len(ss),names_any=sum(s["names_any"] for s in ss),n_non_naming=len(nn))
        for key in ("L21-raw","L21-pc64","L27-pc64"):
            for regs,label in ((("final_prompt","reply"),"final_or_reply"),
                               (("final_prompt",),"final_prompt"),(("reply",),"reply")):
                a=sum(probe_any(s,key,regs,"assigned") for s in nn)
                c=sum(probe_any(s,key,regs,"counterpart") for s in nn)
                h=sum(probe_any(s,key,regs,"hidden") for s in nn)
                entry[f"{key}-{label}"]=dict(assigned=a,counterpart=c,hidden=h,diff=a-c)
        counts[f"{tname}-{ctx}"]=entry
    out=dict(model=name,step=step,tasks=TASKS,pairs=PAIRS,swap=SWAP,
        pool_positions=npool,counts_footnote=counts,runs=summary)
    json.dump(out,open(os.path.join(HERE,f"phase_qwen_plain_mapping_step{step}_summary.json"),"w"),indent=1)
    lines=[f"PLAIN MAPPING STEP {step} (R-130/R-131) tables in recreation_plain_step{step}/",
      f"tasks {TASKS}",f"pairs {PAIRS}",f"swap {SWAP}",f"counts footnote {counts}",""]
    for r in recs:
        lines.append(f"{r['probe_id']} assigned={r['assigned_word']} task={r['task_line']!r} response={r['response_exact']!r} named={r['named_words']}")
    open(os.path.join(HERE,f"PHASE_QWEN_PLAIN_MAPPING_STEP{step}_TABLES.txt"),"w").write("\n".join(lines)+"\n")
    print("DONE step",step,"counts",counts,f"{time.time()-t0:.0f}s",flush=True)
if __name__=="__main__":
    if "step1" in sys.argv: run(1)
    elif "step2" in sys.argv: run(2)
    else: print("usage: --verify|step1|step2"); sys.exit(2)
