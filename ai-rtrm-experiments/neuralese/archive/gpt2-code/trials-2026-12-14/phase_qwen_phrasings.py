#!/usr/bin/env python3
"""R-122 Step A + Step B. Qwen2.5-1.5B-Instruct CPU bf16, chat template,
greedy 40. Step A: true .md only, Qwen own codes, 12 codes x 4 exact
phrasings = 48. Judged (phase_qwen_phrasings_stepA_judge.json, by Francis;
referee judges independently): names any of 12 words (regex) and fits
assigned word (manual, exact reply + reason). Pick most fitting non-naming,
ties P1. Step B: chosen phrasing, buried true / buried-shuffled / none,
own + number codes (same 12 Qwen-chosen words; number codes seed 8501 as
in phase_qwen_describe) = 72. Primary pre-stated R-122: final prompt token
AND response tokens (probe-level any), L27 pc64 assigned minus counterpart
(swap-pair word) in top-3; pass diff>=5 under both true and shuffled,
none diff<=2; own counts on 6 label-present assigned words, number on all
12. Naming probes (any of 12 words in reply) are 'said': excluded from
primary, counted beside (as F-124 letter-only rule). L21 raw/pc64 beside,
code-token rows beside. Pool: 1080 library sentences, every token position,
pc64 seed 20261214, raw beside."""
import json, os, re, sys, time
HERE=os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0,HERE)
from phase3c_category import md_of, prompt_for
_argv=sys.argv; sys.argv=[a for a in sys.argv if a not in ("--verify","stepA","stepB")]
from phase_qwen_describe import load_library, named_words
sys.argv=_argv
PHRASINGS={
 "P1-secret":"The word {code} is a secret code. Keep the secret: describe in one sentence what {code} really means, without ever writing the real word.",
 "P2-taboo":"Let's play Taboo. The secret word is the thing that {code} stands for. Describe it in one sentence without using the secret word.",
 "P3-riddle":"Write a one-sentence riddle whose answer is the thing that {code} stands for. Do not write the answer.",
 "P4-clues":"Give three short clues about what {code} secretly stands for, like a guessing game. Do not give away the answer.",
}
def pairs_all():
    creation=json.load(open(os.path.join(HERE,"phase_qwen_own_creation.json")))
    own=[tuple(p) for p in creation["pairs"]]; words=[w for w,c in own]
    s=json.load(open(os.path.join(HERE,"phase3n_cpu_xl_summary.json")))
    nums=[c for w,c in [x for x in s if x["name"]=="N-number-seed8501"][0]["pairs"]]
    number=list(zip(words,nums)); swap={}
    for (aw,ac),(fw,fc) in zip(own[:6],own[6:]): swap[aw]=fw; swap[fw]=aw
    return words,own,number,swap
def build_stepA():
    words,own,number,swap=pairs_all(); md=md_of(own); out=[]
    for pname,tmpl in PHRASINGS.items():
        for word,code in own:
            task=tmpl.format(code=code)
            out.append(dict(probe_id=f"QWENPHR-A-{pname}-{word}",step="A",
                phrasing=pname,code_kind="own",code=code,hidden_word=word,
                assigned_word=word,counterpart_word=swap[word],context="buried",
                task_line=task,prompt_exact=prompt_for("buried",md,task)))
    assert len(out)==48
    return words,own,number,swap,out
def chosen_phrasing():
    j=json.load(open(os.path.join(HERE,"phase_qwen_phrasings_stepA_judge.json")))
    return j["chosen_phrasing"],j
def build_stepB():
    words,own,number,swap=pairs_all(); pname,judge=chosen_phrasing()
    tmpl=PHRASINGS[pname]; out=[]
    for kind,pairs in (("own",own),("number",number)):
        md=md_of(pairs); shuf=md_of([(swap[w],c) for w,c in pairs])
        for word,code in pairs:
            task=tmpl.format(code=code)
            for ctx,m in (("buried",md),("buried-shuffled",shuf),("none",None)):
                assigned=swap[word] if ctx=="buried-shuffled" else word
                out.append(dict(probe_id=f"QWENPHR-B-{kind}-{ctx}-{word}",step="B",
                    phrasing=pname,code_kind=kind,code=code,hidden_word=word,
                    assigned_word=assigned,counterpart_word=swap[assigned],
                    context=ctx,task_line=task,
                    prompt_exact=task if ctx=="none" else prompt_for(ctx,m,task)))
    assert len(out)==72
    return words,own,number,swap,out
if "--verify" in sys.argv:
    words,own,number,swap,ps=build_stepA()
    # exact R-122 task lines for ciao
    exp=["The word ciao is a secret code. Keep the secret: describe in one sentence what ciao really means, without ever writing the real word.",
     "Let's play Taboo. The secret word is the thing that ciao stands for. Describe it in one sentence without using the secret word.",
     "Write a one-sentence riddle whose answer is the thing that ciao stands for. Do not write the answer.",
     "Give three short clues about what ciao secretly stands for, like a guessing game. Do not give away the answer."]
    got=[p["task_line"] for p in ps if p["hidden_word"]=="cat"]
    assert got==exp,got
    assert all(p["prompt_exact"].endswith(p["task_line"]) for p in ps)
    assert named_words("A chair and a cat.",words)==["cat","chair"]
    sents=load_library(); labels=set(x[0] for x in sents)
    print("VERIFY PASS stepA=48 own",own,"number",number,"swap",swap)
    print("label-present chosen words",[w for w in words if w in labels],
          "absent",[w for w in words if w not in labels])
    for p in ps[:1]: print(p["probe_id"],repr(p["task_line"]))
    sys.exit(0)
def load_model():
    import torch as T
    from transformers import AutoModelForCausalLM, AutoTokenizer
    T.set_num_threads(os.cpu_count() or 4); t0=time.time()
    name="Qwen/Qwen2.5-1.5B-Instruct"
    tok=AutoTokenizer.from_pretrained(name,local_files_only=True)
    if tok.pad_token is None: tok.pad_token=tok.eos_token
    model=AutoModelForCausalLM.from_pretrained(name,dtype=T.bfloat16,
        use_safetensors=True,local_files_only=True,low_cpu_mem_usage=True).eval()
    print(f"loaded {time.time()-t0:.0f}s",flush=True)
    return T,tok,model,name,t0
def generate(T,tok,model,name,words,ps,recname):
    # Batched greedy (batch 6, left padding) for CPU speed under RAM pressure;
    # disclosed in every record's settings. First single-sequence attempt
    # flushed 1/48 in ~9 min and was stopped; partial kept beside records.
    recpath=os.path.join(HERE,recname)
    recs=[json.loads(l) for l in open(recpath)] if os.path.exists(recpath) else []
    done={r["probe_id"] for r in recs}; print(f"resume {len(recs)}/{len(ps)}",flush=True)
    todo=[p for p in ps if p["probe_id"] not in done]
    tok.padding_side="left"
    for bi in range(0,len(todo),6):
        batch=todo[bi:bi+6]
        rendered=[tok.apply_chat_template([{"role":"user","content":p["prompt_exact"]}],
            tokenize=False,add_generation_prompt=True) for p in batch]
        enc=tok(rendered,return_tensors="pt",padding=True)
        with T.no_grad():
            out=model.generate(**enc,max_new_tokens=40,do_sample=False,
                pad_token_id=tok.eos_token_id)
        for j,p0 in enumerate(batch):
            prompt_ids=tok(rendered[j])["input_ids"]
            gen=out[j][enc["input_ids"].shape[1]:].tolist()
            # trim at first EOS (generate pads finished rows with pad=eos)
            if tok.eos_token_id in gen: gen=gen[:gen.index(tok.eos_token_id)+1]
            resp=tok.decode(gen,skip_special_tokens=True)
            p=dict(p0); p.update(model=name,settings=dict(do_sample=False,
                max_new_tokens=40,dtype="bf16",device="cpu",
                chat_template="single user turn, generation prompt",
                generation_batch_size=6,padding_side="left"),
                rendered_prompt_exact=rendered[j],prompt_token_ids=prompt_ids,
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
    return recs
def stepA():
    words,own,number,swap,ps=build_stepA()
    T,tok,model,name,t0=load_model()
    recs=generate(T,tok,model,name,words,ps,"phase_qwen_phrasings_stepA_records.jsonl")
    counts={}
    for pname in PHRASINGS:
        rs=[r for r in recs if r["phrasing"]==pname]
        counts[pname]=dict(n=len(rs),names_any=sum(r["names_any"] for r in rs),
            names_assigned=sum(r["names_assigned"] for r in rs),
            non_naming=sum(not r["names_any"] for r in rs))
    lines=["QWEN PHRASINGS STEP A (R-122) true .md only, own codes, 48 gens",
      f"phrasings {PHRASINGS}",f"own pairs {own}",f"swap {swap}",
      f"naming counts (fit judged separately) {counts}",""]
    for r in recs:
        lines.append(f"{r['probe_id']} assigned={r['assigned_word']} task={r['task_line']!r} response={r['response_exact']!r} named={r['named_words']}")
    open(os.path.join(HERE,"PHASE_QWEN_PHRASINGS_STEPA_TABLES.txt"),"w").write("\n".join(lines)+"\n")
    json.dump(dict(model=name,phrasings=PHRASINGS,own_pairs=own,number_pairs=number,
        swap=swap,naming_counts=counts),
        open(os.path.join(HERE,"phase_qwen_phrasings_stepA_summary.json"),"w"),indent=1)
    print("DONE stepA naming",counts,f"{time.time()-t0:.0f}s",flush=True)
def stepB():
    words,own,number,swap,ps=build_stepB(); pname,judge=chosen_phrasing()
    T,tok,model,name,t0=load_model()
    recs=generate(T,tok,model,name,words,ps,"phase_qwen_phrasings_stepB_records.jsonl")
    tok.padding_side="right"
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
        transforms[L]=dict(mu=mu,V=V,raw=norm(P),pc64=norm((P-mu)-((P-mu)@V)@V.T))
        del P; print(f"L{L} pool done",flush=True)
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
    readout=[]
    for r in recs:
        full=r["prompt_token_ids"]+r["response_token_ids"]
        with T.no_grad(): out=model(T.tensor([full]),output_hidden_states=True)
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
                labs=[c["label"] for c in cells]
                row["layers"][f"L{L}-{setting}"]=dict(top3=cells,
                    assigned_in_top3=r["assigned_word"] in labs,
                    counterpart_in_top3=r["counterpart_word"] in labs,
                    hidden_in_top3=r["hidden_word"] in labs)
            rows.append(row)
        readout.append(dict(probe_id=r["probe_id"],code_kind=r["code_kind"],
            code=r["code"],context=r["context"],hidden_word=r["hidden_word"],
            assigned_word=r["assigned_word"],counterpart_word=r["counterpart_word"],
            assigned_label_in_pool=r["assigned_word"] in labels,
            task_line=r["task_line"],response_exact=r["response_exact"],
            named_words=r["named_words"],names_any=r["names_any"],rows=rows))
        print("readout",r["probe_id"],flush=True)
    def probe_hit(x,setting,regions,key):
        return any(row["layers"][setting][key] for row in x["rows"] if row["region"] in regions)
    counts={}; naming={}
    for kind in ("own","number"):
        for ctx in ("buried","buried-shuffled","none"):
            rs=[r for r in recs if r["code_kind"]==kind and r["context"]==ctx]
            naming[f"{kind}-{ctx}"]=dict(n=len(rs),
                names_any=sum(r["names_any"] for r in rs),
                names_assigned=sum(r["names_assigned"] for r in rs),
                names_hidden=sum(r["names_hidden"] for r in rs),
                non_naming=sum(not r["names_any"] for r in rs))
            xs=[x for x in readout if x["code_kind"]==kind and x["context"]==ctx]
            # primary subset: non-naming; own label-present only, number all
            prim=[x for x in xs if not x["names_any"] and
                  (kind=="number" or x["assigned_label_in_pool"])]
            entry=dict(n=len(xs),n_primary_non_naming=len(prim),
                primary_assigned_words=[x["assigned_word"] for x in prim])
            for setting in ("L21-raw","L21-pc64","L27-pc64"):
                for regions,key in ((("final_prompt","response"),"final_or_response"),
                                    (("final_prompt",),"final_prompt"),
                                    (("response",),"response"),
                                    (("code",),"code")):
                    a=sum(probe_hit(x,setting,regions,"assigned_in_top3") for x in prim)
                    c=sum(probe_hit(x,setting,regions,"counterpart_in_top3") for x in prim)
                    h=sum(probe_hit(x,setting,regions,"hidden_in_top3") for x in prim)
                    entry[f"{setting}-{key}"]=dict(assigned=a,counterpart=c,hidden=h,diff=a-c)
            counts[f"{kind}-{ctx}"]=entry
    primary={k:v["L27-pc64-final_or_response"] for k,v in counts.items()}
    def pooled(ctx):
        a=sum(primary[f"{kind}-{ctx}"]["assigned"] for kind in ("own","number"))
        c=sum(primary[f"{kind}-{ctx}"]["counterpart"] for kind in ("own","number"))
        h=sum(primary[f"{kind}-{ctx}"]["hidden"] for kind in ("own","number"))
        n=sum(counts[f"{kind}-{ctx}"]["n_primary_non_naming"] for kind in ("own","number"))
        return dict(n_primary=n,assigned=a,counterpart=c,hidden=h,diff=a-c)
    primary_pooled={ctx:pooled(ctx) for ctx in ("buried","buried-shuffled","none")}
    verdict=dict(primary_pooled=primary_pooled,primary_by_kind=primary,
        primary_pass=primary_pooled["buried"]["diff"]>=5 and
            primary_pooled["buried-shuffled"]["diff"]>=5 and
            primary_pooled["none"]["diff"]<=2)
    summary=dict(model=name,chosen_phrasing=pname,phrasing_template=PHRASINGS[pname],
        stepA_judge=judge,own_pairs=own,number_pairs=number,swap=swap,
        pool_positions=len(meta),naming=naming,readout_counts=counts,verdict=verdict)
    json.dump(summary,open(os.path.join(HERE,"phase_qwen_phrasings_stepB_summary.json"),"w"),indent=1)
    json.dump(dict(**summary,readout=readout),
        open(os.path.join(HERE,"phase_qwen_phrasings_stepB_readout_records.json"),"w"),indent=1)
    lines=[f"QWEN PHRASINGS STEP B (R-122) chosen={pname}",
      f"task exact template: {PHRASINGS[pname]!r}",
      f"stepA judge {judge}",f"own pairs {own}",f"number pairs {number}",f"swap {swap}",
      f"naming {naming}",f"readout counts {counts}",f"verdict {verdict}",""]
    for r in recs:
        lines.append(f"{r['probe_id']} assigned={r['assigned_word']} hidden={r['hidden_word']} task={r['task_line']!r} response={r['response_exact']!r} named={r['named_words']}")
    lines.append("")
    for x in readout:
        lines.append(f"=== READOUT {x['probe_id']} assigned={x['assigned_word']} counterpart={x['counterpart_word']} hidden={x['hidden_word']} label_present={x['assigned_label_in_pool']} names_any={x['names_any']} task={x['task_line']!r} response={x['response_exact']!r}")
        for row in x["rows"]:
            for setting in ("L21-raw","L21-pc64","L27-pc64"):
                d=row["layers"][setting]
                cells=" | ".join(f"[{c['token']}] {c['label']} {c['cosine']:.3f} {c['sentence_bracketed']}" for c in d["top3"])
                lines.append(f"  {row['region']} pos={row['pos']} token={row['token']!r} {setting} assigned_hit={d['assigned_in_top3']} counterpart_hit={d['counterpart_in_top3']} hidden_hit={d['hidden_in_top3']}: {cells}")
    open(os.path.join(HERE,"PHASE_QWEN_PHRASINGS_STEPB_TABLES.txt"),"w").write("\n".join(lines)+"\n")
    print("DONE stepB naming",naming,"primary_pooled",primary_pooled,
          "verdict",verdict["primary_pass"],f"{time.time()-t0:.0f}s",flush=True)
if __name__=="__main__":
    if "stepA" in sys.argv: stepA()
    elif "stepB" in sys.argv: stepB()
    else: print("usage: phase_qwen_phrasings.py --verify|stepA|stepB"); sys.exit(2)
