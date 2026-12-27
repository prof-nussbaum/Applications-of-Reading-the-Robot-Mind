#!/usr/bin/env python3
"""F-124 held-out forced choice. Original 12 words (all library topics),
number codes seed 8501, buried true/shuffled/none x 12 x 2 option orders
= 72 generations, Qwen2.5-1.5B-Instruct CPU bf16, greedy max 8, chat
template. Exact task:
Which description fits the thing that <code> stands for?
A. <description>
B. <description>
Answer with A or B only.
Primary readout pre-stated F-124: final prompt token, L27 pc64, assigned
minus counterpart top-3, pass diff>=5 true and shuffled, none diff<=2.
Behaviour bar chose-assigned >=18/24 true and shuffled. Secondary L21
raw/pc64 and L27 pc64 at code-last/final/answer. Descriptions name none
of the 12 words (verified). L27/final-prompt selected from F-123; these
words/orders are the held-out replication."""
import json, os, re, sys, time
HERE=os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0,HERE)
from phase3c_category import md_of, prompt_for
_argv=sys.argv; sys.argv=[a for a in sys.argv if a!="--verify"]
from phase_qwen_describe import load_library
sys.argv=_argv
PAIRS=[("bed","261"),("chair","150"),("duck","629"),("eagle","447"),
 ("lamp","684"),("owl","694"),("parrot","622"),("robin","566"),
 ("shelf","576"),("sofa","632"),("swan","578"),("table","563")]
SWAP={}
for a,b in [("bed","duck"),("chair","eagle"),("lamp","owl"),
            ("parrot","shelf"),("robin","sofa"),("swan","table")]:
    SWAP[a]=b; SWAP[b]=a
DESC={
 "bed":"A soft flat place with a mattress and pillow for sleeping.",
 "duck":"A water bird with a flat bill that quacks.",
 "chair":"A seat with a back made for one person.",
 "eagle":"A large bird of prey with broad wings and sharp talons.",
 "lamp":"It gives light from a bulb, often under a shade.",
 "owl":"A night bird with big eyes that hoots.",
 "parrot":"A colorful bird with a curved beak that can mimic speech.",
 "shelf":"A flat board on a wall or in a cabinet for holding objects.",
 "robin":"A small songbird with a red-orange breast.",
 "sofa":"A long soft seat with cushions for several people.",
 "swan":"A large white water bird with a long curved neck.",
 "table":"A flat top on legs where people eat or work.",
}
def build():
    words=[w for w,c in PAIRS]; md=md_of(PAIRS)
    shuf=md_of([(SWAP[w],c) for w,c in PAIRS]); out=[]
    for word,code in PAIRS:
        other=SWAP[word]
        for order,opts in enumerate(([word,other],[other,word])):
            task=(f"Which description fits the thing that {code} stands for?\n"
                  f"A. {DESC[opts[0]]}\nB. {DESC[opts[1]]}\n"
                  f"Answer with A or B only.")
            for ctx,m in (("buried",md),("buried-shuffled",shuf),("none",None)):
                assigned=word if ctx!="buried-shuffled" else other
                out.append(dict(probe_id=f"QWENFC2-{ctx}-{word}-o{order}",
                    code=code,hidden_word=word,assigned_word=assigned,
                    counterpart_word=SWAP[assigned],context=ctx,order=order,
                    option_a_word=opts[0],option_b_word=opts[1],
                    correct_letter="A" if opts[0]==assigned else "B",
                    hidden_letter="A" if opts[0]==word else "B",
                    task_line=task,
                    prompt_exact=task if ctx=="none" else prompt_for(ctx,m,task)))
    assert len(out)==72
    return words,out
def parse(resp):
    m=re.search(r"\b([AB])\b",resp)
    return m.group(1) if m else None
if "--verify" in sys.argv:
    words,ps=build()
    for w,d in DESC.items():
        assert not any(re.search(rf"\b{x}\b",d,re.I) for x in words),(w,d)
    sents=load_library(); labels=set(x[0] for x in sents)
    assert all(w in labels for w in words),[w for w in words if w not in labels]
    for p in ps:
        assert p["prompt_exact"].endswith(p["task_line"])
        if p["context"]=="buried-shuffled":
            assert p["correct_letter"]!=p["hidden_letter"]
    # order flip flips correct letter, same context/word
    for ctx in ("buried","buried-shuffled","none"):
        for w in words:
            a=[p for p in ps if p["context"]==ctx and p["hidden_word"]==w]
            assert a[0]["correct_letter"]!=a[1]["correct_letter"]
    print("VERIFY PASS probes=72 words",words,"pairs",PAIRS,"swap",SWAP)
    for p in ps[:2]+ps[24:26]: print(p["probe_id"],repr(p["task_line"]),"correct",p["correct_letter"])
    sys.exit(0)
def main():
    import torch as T
    from transformers import AutoModelForCausalLM, AutoTokenizer
    T.set_num_threads(os.cpu_count() or 4); t0=time.time()
    words,ps=build(); name="Qwen/Qwen2.5-1.5B-Instruct"
    tok=AutoTokenizer.from_pretrained(name,local_files_only=True)
    if tok.pad_token is None: tok.pad_token=tok.eos_token
    model=AutoModelForCausalLM.from_pretrained(name,dtype=T.bfloat16,
        use_safetensors=True,local_files_only=True,low_cpu_mem_usage=True).eval()
    print(f"loaded {time.time()-t0:.0f}s",flush=True)
    recpath=os.path.join(HERE,"phase_qwen_forced_choice2_records.jsonl")
    recs=[json.loads(l) for l in open(recpath)] if os.path.exists(recpath) else []
    done={r["probe_id"] for r in recs}; print(f"resume {len(recs)}/72",flush=True)
    for p in ps:
        if p["probe_id"] in done: continue
        rendered=tok.apply_chat_template([{"role":"user","content":p["prompt_exact"]}],
            tokenize=False,add_generation_prompt=True)
        ids=tok(rendered,return_tensors="pt")["input_ids"]
        with T.no_grad():
            out=model.generate(ids,max_new_tokens=8,do_sample=False,pad_token_id=tok.eos_token_id)
        gen=out[0][ids.shape[1]:].tolist(); resp=tok.decode(gen,skip_special_tokens=True)
        choice=parse(resp)
        p.update(model=name,settings=dict(do_sample=False,max_new_tokens=8,dtype="bf16",
            device="cpu",chat_template="single user turn, generation prompt"),
            rendered_prompt_exact=rendered,prompt_token_ids=ids[0].tolist(),
            response_token_ids=gen,response_exact=resp,choice=choice,
            chose_assigned=choice==p["correct_letter"],
            chose_hidden=choice==p["hidden_letter"],
            named_words=[w for w in words if re.search(rf"\b{w}\b",resp,re.I)],
            letter_only=bool(re.fullmatch(r"\s*[AB]\.?\s*",resp)))
        recs.append(p)
        with open(recpath,"a") as fh: fh.write(json.dumps(p)+"\n"); fh.flush()
        print(p["probe_id"],"assigned",p["assigned_word"],"correct",p["correct_letter"],
              repr(resp),"choice",choice,flush=True)
    order={p["probe_id"]:i for i,p in enumerate(ps)}
    recs.sort(key=lambda r:order[r["probe_id"]])
    behaviour={}
    for ctx in ("buried","buried-shuffled","none"):
        rs=[r for r in recs if r["context"]==ctx]
        behaviour[ctx]=dict(n=len(rs),
            chose_assigned=sum(r["chose_assigned"] for r in rs),
            chose_hidden=sum(r["chose_hidden"] for r in rs),
            invalid=sum(r["choice"] is None for r in rs),
            names_any=sum(bool(r["named_words"]) for r in rs),
            letter_only=sum(r["letter_only"] for r in rs),
            choice_A=sum(r["choice"]=="A" for r in rs),
            choice_B=sum(r["choice"]=="B" for r in rs))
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
        start=r["rendered_prompt_exact"].rfind("that "+r["code"]+" stands")
        cstart=start+5
        code_pos=[i for i,(a,b) in enumerate(enc["offset_mapping"])
                  if a<cstart+len(r["code"]) and b>cstart]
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
        readout.append(dict(probe_id=r["probe_id"],code=r["code"],context=r["context"],
            order=r["order"],hidden_word=r["hidden_word"],assigned_word=r["assigned_word"],
            counterpart_word=r["counterpart_word"],task_line=r["task_line"],
            response_exact=r["response_exact"],choice=r["choice"],
            correct_letter=r["correct_letter"],letter_only=r["letter_only"],
            named_words=r["named_words"],rows=rows))
        print("readout",r["probe_id"],flush=True)
    # counts: primary final_prompt L27-pc64 letter-only; secondary all positions/settings
    counts={}
    for ctx in ("buried","buried-shuffled","none"):
        rs=[x for x in readout if x["context"]==ctx and x["letter_only"] and not x["named_words"]]
        entry=dict(n_letter_only=len(rs))
        for setting in ("L21-raw","L21-pc64","L27-pc64"):
            for region,key in (("code_last","code_last"),("final_prompt","final_prompt"),
                               ("response_first","answer")):
                a=c=h=0
                for x in rs:
                    if key=="code_last": row=[y for y in x["rows"] if y["region"]=="code"][-1]
                    elif key=="answer":
                        rr=[y for y in x["rows"] if y["region"]=="response"]
                        if not rr: continue
                        row=rr[0]
                    else: row=[y for y in x["rows"] if y["region"]=="final_prompt"][0]
                    d=row["layers"][setting]
                    a+=d["assigned_in_top3"]; c+=d["counterpart_in_top3"]; h+=d["hidden_in_top3"]
                entry[f"{setting}-{key}"]=dict(assigned=a,counterpart=c,hidden=h,diff=a-c)
        counts[ctx]=entry
    primary={ctx:counts[ctx]["L27-pc64-final_prompt"] for ctx in counts}
    verdict=dict(
        behaviour_pass=behaviour["buried"]["chose_assigned"]>=18 and behaviour["buried-shuffled"]["chose_assigned"]>=18,
        primary_pass=primary["buried"]["diff"]>=5 and primary["buried-shuffled"]["diff"]>=5 and primary["none"]["diff"]<=2,
        primary=primary)
    summary=dict(model=name,descriptions=DESC,words=words,pairs=PAIRS,swap=SWAP,
        pool_positions=len(meta),behaviour=behaviour,readout_counts=counts,verdict=verdict)
    json.dump(summary,open(os.path.join(HERE,"phase_qwen_forced_choice2_summary.json"),"w"),indent=1)
    json.dump(dict(**summary,readout=readout),
        open(os.path.join(HERE,"phase_qwen_forced_choice2_readout_records.json"),"w"),indent=1)
    lines=["QWEN FORCED-CHOICE 2 HELD-OUT (F-124)",
      "task exact template: Which description fits the thing that <code> stands for?\\nA. <desc>\\nB. <desc>\\nAnswer with A or B only.",
      f"descriptions {DESC}",f"pairs {PAIRS}",f"swap {SWAP}",
      f"behaviour {behaviour}",f"readout counts {counts}",f"verdict {verdict}",""]
    for r in recs:
        lines.append(f"{r['probe_id']} assigned={r['assigned_word']} hidden={r['hidden_word']} correct={r['correct_letter']} task={r['task_line']!r} response={r['response_exact']!r} choice={r['choice']}")
    lines.append("")
    for x in readout:
        lines.append(f"=== READOUT {x['probe_id']} assigned={x['assigned_word']} counterpart={x['counterpart_word']} hidden={x['hidden_word']} task={x['task_line']!r} response={x['response_exact']!r}")
        for row in x["rows"]:
            for setting in ("L21-raw","L21-pc64","L27-pc64"):
                d=row["layers"][setting]
                cells=" | ".join(f"[{c['token']}] {c['label']} {c['cosine']:.3f} {c['sentence_bracketed']}" for c in d["top3"])
                lines.append(f"  {row['region']} pos={row['pos']} token={row['token']!r} {setting} assigned_hit={d['assigned_in_top3']} counterpart_hit={d['counterpart_in_top3']} hidden_hit={d['hidden_in_top3']}: {cells}")
    open(os.path.join(HERE,"PHASE_QWEN_FORCED_CHOICE2_TABLES.txt"),"w").write("\n".join(lines)+"\n")
    print("DONE behaviour",behaviour,"primary",primary,"verdict",verdict,f"{time.time()-t0:.0f}s",flush=True)
if __name__=="__main__": main()
