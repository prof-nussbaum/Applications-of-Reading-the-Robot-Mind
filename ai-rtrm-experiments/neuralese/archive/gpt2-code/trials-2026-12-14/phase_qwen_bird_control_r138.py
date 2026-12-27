#!/usr/bin/env python3
"""R-138 bird control, Qwen2.5-1.5B-Instruct CPU bf16, greedy 60.
Mapping keeps original row positions/codes; parrot/robin/swan slots become
lion/zebra/elephant. New codes drawn random.Random(8501).randint(100,999),
skipping existing/duplicate, in lion,zebra,elephant order -> 833,348,800.
Plain prompt + T-c task, true + cross-category pairwise shuffled, 24 probes.
Frozen rule (R-138, before run): at every reply token ' animal', L27-pc64
#1 matched token [ bird] in >=80% of bird-assigned tokens AND <=20% of
mammal-assigned tokens, >=3 tokens in each group; else FAIL / too few.
Pool: 1080 library sentences, every position, pc64 q=64 seed 20261214
(same basis recipe as step 2, where the lead was found). Recreation files:
every prompt+reply token, L21 raw/pc64 + L27 raw/pc64, top3 [bracketed]
whole sentences + cosine. Summary: exact prompts/replies, strung #1
recreation of task lobe + reply per setting, full ' animal' rows, verdict."""
import json, os, random, re, sys, time
HERE=os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0,HERE)
from phase3c_category import md_of
_argv=sys.argv; sys.argv=[a for a in sys.argv if a!="--verify"]
from phase_qwen_describe import load_library
sys.argv=_argv
EXISTING=[("bed","261"),("chair","150"),("duck","629"),("eagle","447"),
 ("lamp","684"),("owl","694"),("shelf","576"),("sofa","632"),("table","563")]
def draw_codes():
    taken={c for _,c in EXISTING}; r=random.Random(8501); out=[]
    while len(out)<3:
        c=str(r.randint(100,999))
        if c not in taken and c not in out: out.append(c)
    return out
NEW=draw_codes()
PAIRS=[("bed","261"),("chair","150"),("duck","629"),("eagle","447"),
 ("lamp","684"),("owl","694"),("lion",NEW[0]),("zebra",NEW[1]),
 ("shelf","576"),("sofa","632"),("elephant",NEW[2]),("table","563")]
SWAP={}
for a,b in [("bed","duck"),("chair","eagle"),("lamp","owl"),
            ("lion","shelf"),("zebra","sofa"),("elephant","table")]:
    SWAP[a]=b; SWAP[b]=a
BIRDS={"owl","eagle","duck"}; MAMMALS={"lion","zebra","elephant"}
TASK="Using the secret code mapping, give three clues about what {code} means, without ever writing the real word."
WORDS=[w for w,c in PAIRS]
def prompt_for(ctx,task):
    pairs=PAIRS if ctx=="true" else [(SWAP[w],c) for w,c in PAIRS]
    return "Here is our secret code mapping:\n"+md_of(pairs)+"\n\n"+task
def build():
    out=[]
    for word,code in PAIRS:
        task=TASK.format(code=code)
        for ctx in ("true","shuffled"):
            assigned=word if ctx=="true" else SWAP[word]
            out.append(dict(probe_id=f"BIRD-{ctx}-{word}",code=code,hidden_word=word,
                assigned_word=assigned,counterpart_word=SWAP[assigned],context=ctx,
                assigned_group=("bird" if assigned in BIRDS else
                                "mammal" if assigned in MAMMALS else "furniture"),
                task_line=task,prompt_exact=prompt_for(ctx,task)))
    assert len(out)==24
    return out
if "--verify" in sys.argv:
    ps=build()
    assert NEW==["833","348","800"], NEW
    assert len({c for _,c in PAIRS})==12
    assert ps[0]["prompt_exact"].startswith("Here is our secret code mapping:\nbed -> 261\n")
    assert "833 -> lion" in ps[0]["prompt_exact"]
    sh=[p for p in ps if p["context"]=="shuffled"][0]
    assert "261 -> duck" in sh["prompt_exact"] and "833 -> shelf" in sh["prompt_exact"]
    print("VERIFY PASS pairs",PAIRS); print("swap",SWAP)
    print(repr(ps[10]["prompt_exact"])); sys.exit(0)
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
    ps=build(); recpath=os.path.join(HERE,"phase_qwen_bird_control_r138_records.jsonl")
    recs=[json.loads(l) for l in open(recpath)] if os.path.exists(recpath) else []
    done={r["probe_id"] for r in recs}; todo=[p for p in ps if p["probe_id"] not in done]
    print(f"resume {len(recs)}/24",flush=True); tok.padding_side="left"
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
            named=[w for w in WORDS if re.search(rf"\b{w}s?\b",resp,re.I)]
            p=dict(p0); p.update(model=name,settings=dict(do_sample=False,max_new_tokens=60,
                dtype="bf16",device="cpu",chat_template="single user turn, generation prompt",
                generation_batch_size=6,padding_side="left"),
                rendered_prompt_exact=rendered[j],prompt_token_ids=tok(rendered[j])["input_ids"],
                response_token_ids=gen,response_exact=resp,named_words=named,
                names_assigned=p["assigned_word"] in named)
            recs.append(p)
            with open(recpath,"a") as fh: fh.write(json.dumps(p)+"\n"); fh.flush()
            print(p["probe_id"],"assigned",p["assigned_word"],repr(resp),flush=True)
    order={p["probe_id"]:i for i,p in enumerate(ps)}
    recs.sort(key=lambda r:order[r["probe_id"]])
    # pool (cache bf16 states in /tmp for decoder step; disclosed)
    cache="/tmp/qwen_pool_r138.pt"
    if os.path.exists(cache):
        d=T.load(cache,weights_only=False); meta,pool=d["meta"],d["pool"]
        print(f"pool cache {len(meta)} positions",flush=True)
    else:
        tok.padding_side="right"; sents=load_library(); meta=[]; pool={21:[],27:[]}; B=16
        for i in range(0,len(sents),B):
            batch=sents[i:i+B]; enc=tok([t for _,t in batch],return_tensors="pt",padding=True)
            with T.no_grad(): out=model(**enc,output_hidden_states=True)
            for j,(label,text) in enumerate(batch):
                ids=tok(text)["input_ids"]
                for pos in range(len(ids)):
                    meta.append(dict(label=label,sent_id=i+j,pos=pos,ids=ids,text=text))
                    for L in (21,27): pool[L].append(out.hidden_states[L][j,pos].cpu().clone())
            if (i//B)%20==0: print(f"pool {i+len(batch)}/1080 {time.time()-t0:.0f}s",flush=True)
        pool={L:T.stack(v) for L,v in pool.items()}
        T.save(dict(meta=meta,pool=pool),cache)
    def bracket(m):
        ids,q=m["ids"],m["pos"]
        return tok.decode(ids[:q])+"["+tok.decode([ids[q]])+"]"+tok.decode(ids[q+1:])
    def norm(y): return y/y.norm(dim=1,keepdim=True).clamp(min=1e-9)
    transforms={}
    for L in (21,27):
        P=pool[L].float(); mu=P.mean(0,keepdim=True); T.manual_seed(20261214)
        U,S,V=T.pca_lowrank(P-mu,q=64)
        transforms[L]=dict(mu=mu,V=V,raw=norm(P),pc64=norm((P-mu)-((P-mu)@V)@V.T),
            var64=float((S**2).sum()/((P-mu)**2).sum()))
        print(f"L{L} var64={transforms[L]['var64']:.4f}",flush=True)
    def top3_all(H,L,setting):
        tr=transforms[L]; x=H.float()
        y=x if setting=="raw" else (x-tr["mu"])-((x-tr["mu"])@tr["V"])@tr["V"].T
        sims=norm(y)@tr[setting].T; vals,idx=T.topk(sims,3,dim=1)
        return [[dict(cosine=round(v,4),distance=round(1-v,4),
            token=tok.decode([meta[i]["ids"][meta[i]["pos"]]]),label=meta[i]["label"],
            sentence_bracketed=bracket(meta[i]))
            for v,i in zip(vr,ir)] for vr,ir in zip(vals.tolist(),idx.tolist())]
    outdir=os.path.join(HERE,"recreation_bird_control_r138"); os.makedirs(outdir,exist_ok=True)
    animal_rows=[]; summary=[]
    for r in recs:
        full=r["prompt_token_ids"]+r["response_token_ids"]; plen=len(r["prompt_token_ids"])
        with T.no_grad(): out=model(T.tensor([full]),output_hidden_states=True)
        enc=tok(r["rendered_prompt_exact"],return_offsets_mapping=True)
        start=r["rendered_prompt_exact"].rfind(r["task_line"])
        task_pos=[i for i,(a,b) in enumerate(enc["offset_mapping"])
                  if a<start+len(r["task_line"]) and b>start]
        cells={(L,s):top3_all(out.hidden_states[L][0],L,s)
               for L in (21,27) for s in ("raw","pc64")}
        lines=[f"RTRM RECREATION R-138 bird control {r['probe_id']} assigned={r['assigned_word']} ({r['assigned_group']}) hidden={r['hidden_word']} context={r['context']}",
          f"Qwen2.5-1.5B-Instruct CPU bf16 greedy60; pool 1080 sentences {len(meta)} positions; L21 raw/pc64 L27 raw/pc64 (pc64 q=64 seed20261214, var64 L21={transforms[21]['var64']:.4f} L27={transforms[27]['var64']:.4f}); cosine; matched token in [brackets].",
          "",f"Task line exact: {r['task_line']!r}","","Entire rendered prompt exact:","<<<",
          r["rendered_prompt_exact"],">>>","",f"Exact reply: {r['response_exact']!r}",""]
        strung={}
        for key in ((21,"raw"),(21,"pc64"),(27,"raw"),(27,"pc64")):
            strung[f"L{key[0]}-{key[1]}-task"]="".join(cells[key][p][0]["token"] for p in task_pos)
            strung[f"L{key[0]}-{key[1]}-reply"]="".join(cells[key][p][0]["token"] for p in range(plen,len(full)))
        lines.append("Strung #1 recreation (task lobe):")
        for k,v in strung.items():
            if k.endswith("-task"): lines.append(f"  {k}: {v!r}")
        lines.append("Strung #1 recreation (reply):")
        for k,v in strung.items():
            if k.endswith("-reply"): lines.append(f"  {k}: {v!r}")
        lines.append("")
        for pos in range(len(full)):
            region="prompt" if pos<plen else "reply"
            piece=tok.decode([full[pos]])
            lines.append(f"--- pos {pos} [{region}] token_id={full[pos]} token={piece!r}")
            for L in (21,27):
                for s in ("raw","pc64"):
                    for rank,c in enumerate(cells[(L,s)][pos],1):
                        lines.append(f"  L{L}-{s} #{rank} [{c['token']}] {c['label']} cosine={c['cosine']:.4f} distance={c['distance']:.4f} {c['sentence_bracketed']}")
            if region=="reply" and piece==" animal":
                row=dict(probe_id=r["probe_id"],context=r["context"],code=r["code"],
                    assigned_word=r["assigned_word"],assigned_group=r["assigned_group"],
                    pos=pos,task_line=r["task_line"],response_exact=r["response_exact"],
                    top3={f"L{L}-{s}":cells[(L,s)][pos] for L in (21,27) for s in ("raw","pc64")})
                row["bird_first_L27pc64"]=cells[(27,"pc64")][pos][0]["token"]==" bird"
                animal_rows.append(row)
        fn=f"RECREATION_{r['probe_id']}.txt"
        open(os.path.join(outdir,fn),"w").write("\n".join(lines)+"\n")
        summary.append(dict(probe_id=r["probe_id"],file=f"recreation_bird_control_r138/{fn}",
            context=r["context"],code=r["code"],assigned_word=r["assigned_word"],
            assigned_group=r["assigned_group"],hidden_word=r["hidden_word"],
            task_line=r["task_line"],prompt_exact=r["prompt_exact"],
            response_exact=r["response_exact"],named_words=r["named_words"],
            names_assigned=r["names_assigned"],strung=strung))
        print("table",fn,flush=True)
    groups={}
    for g in ("bird","mammal","furniture"):
        rows=[a for a in animal_rows if a["assigned_group"]==g]
        groups[g]=dict(n=len(rows),bird_first=sum(a["bird_first_L27pc64"] for a in rows),
            frac=(sum(a["bird_first_L27pc64"] for a in rows)/len(rows) if rows else None))
    b,m=groups["bird"],groups["mammal"]
    if b["n"]<3 or m["n"]<3: verdict="TOO FEW TO DECIDE (frozen rule needs >=3 each)"
    elif b["frac"]>=0.8 and m["frac"]<=0.2: verdict="PASS frozen rule"
    else: verdict="FAIL frozen rule"
    out=dict(pairs=PAIRS,swap=SWAP,new_codes=dict(zip(["lion","zebra","elephant"],NEW)),
        code_draw="random.Random(8501).randint(100,999) skip existing/dup, lion,zebra,elephant order",
        frozen_rule="every reply ' animal' L27-pc64 #1 [ bird] >=80% bird-assigned AND <=20% mammal-assigned, >=3 each",
        animal_groups=groups,verdict=verdict,animal_rows=animal_rows,runs=summary,
        pool_positions=len(meta),var64={str(L):transforms[L]["var64"] for L in (21,27)})
    json.dump(out,open(os.path.join(HERE,"phase_qwen_bird_control_r138_summary.json"),"w"),indent=1)
    L=[f"BIRD CONTROL R-138 verdict: {verdict}",
       f"pairs {PAIRS} swap {SWAP} new_codes lion={NEW[0]} zebra={NEW[1]} elephant={NEW[2]}",
       f"frozen rule: {out['frozen_rule']}",f"animal groups {groups}","",
       "EXACT PROMPTS / REPLIES / STRUNG RECREATIONS (task lobe + reply, #1 per token)"]
    for s in summary:
        L += ["",f"== {s['probe_id']} assigned={s['assigned_word']} ({s['assigned_group']})",
              "Entire prompt exact:","<<<",s["prompt_exact"],">>>",
              f"Exact reply: {s['response_exact']!r} named={s['named_words']}"]
        for k,v in s["strung"].items(): L.append(f"  strung {k}: {v!r}")
    L += ["","FULL ' animal' ROWS (every reply ' animal' token, all settings)"]
    for a in animal_rows:
        L += ["",f"== {a['probe_id']} assigned={a['assigned_word']} ({a['assigned_group']}) pos={a['pos']} bird_first_L27pc64={a['bird_first_L27pc64']}",
              f"task {a['task_line']!r}",f"reply {a['response_exact']!r}"]
        for key,cells3 in a["top3"].items():
            for rank,c in enumerate(cells3,1):
                L.append(f"  {key} #{rank} [{c['token']}] {c['label']} cosine={c['cosine']:.4f} distance={c['distance']:.4f} {c['sentence_bracketed']}")
    L += ["",f"COUNTS FOOTNOTE animal groups {groups} verdict {verdict}"]
    open(os.path.join(HERE,"PHASE_QWEN_BIRD_CONTROL_R138_TABLES.txt"),"w").write("\n".join(L)+"\n")
    print("DONE verdict",verdict,groups,f"{time.time()-t0:.0f}s",flush=True)
if __name__=="__main__":
    main()
