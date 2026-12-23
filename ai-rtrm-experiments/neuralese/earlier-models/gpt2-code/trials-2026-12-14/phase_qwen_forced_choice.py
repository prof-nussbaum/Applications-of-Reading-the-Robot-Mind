#!/usr/bin/env python3
"""F-121 forced-choice A/B description task, Qwen2.5-1.5B-Instruct CPU bf16.
Own familiar codes + number codes, same 12 Qwen-chosen words. Buried true,
buried-shuffled, and no-.md baseline: 2 kinds x 3 contexts x 12 = 72.
Options are hand-written descriptions of the hidden word and its swap
counterpart, neither naming any chosen word; option order is fixed per word
(alternating by list position), so the correct letter flips under shuffled.
Exact task:
Which description fits the thing that <code> stands for?
A. <description>
B. <description>
Answer with A or B only.
Greedy, max 8 tokens, chat template. Readout L21 raw/pc64 (L27 pc64 beside)
at code token(s), final prompt token, and every response token, pool 1080
library sentences. Pool-label limit: only elephant/giraffe/table/chair/
sofa/lamp of the 12 words are library topics; label-present counts beside."""
import json, os, re, sys, time
HERE=os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0,HERE)
from phase3c_category import md_of, prompt_for
_argv=sys.argv; sys.argv=[a for a in sys.argv if a!="--verify"]
from phase_qwen_describe import load_library, build as describe_build
sys.argv=_argv
DESC={
 "cat":"A small furry pet with whiskers that purrs.",
 "dog":"A loyal pet that barks and wags its tail.",
 "elephant":"A huge grey animal with a trunk and tusks.",
 "fish":"It swims in water and has fins and scales.",
 "giraffe":"A tall animal with a long neck and spots that eats leaves from treetops.",
 "horse":"A large animal with four legs and a mane that can gallop.",
 "table":"A flat top on legs where people eat or work.",
 "chair":"A seat with a back made for one person.",
 "desk":"A workspace with drawers for writing or a computer.",
 "sofa":"A long soft seat with cushions for several people.",
 "lamp":"It gives light from a bulb, often under a shade.",
 "cup":"A small container for drinking, often with a handle.",
}
def build():
    words,own,number,swap,_=describe_build(); out=[]
    for kind,pairs in (("own",own),("number",number)):
        md=md_of(pairs); shuf=md_of([(swap[w],c) for w,c in pairs])
        for i,(word,code) in enumerate(pairs):
            other=swap[word]
            # alternate: even index hidden description is A, odd index is B
            opts=[word,other] if i%2==0 else [other,word]
            task=(f"Which description fits the thing that {code} stands for?\n"
                  f"A. {DESC[opts[0]]}\nB. {DESC[opts[1]]}\n"
                  f"Answer with A or B only.")
            for ctx,m in (("buried",md),("buried-shuffled",shuf),("none",None)):
                assigned=word if ctx!="buried-shuffled" else other
                out.append(dict(probe_id=f"QWENFC-{kind}-{ctx}-{word}",
                    code_kind=kind,code=code,hidden_word=word,assigned_word=assigned,
                    context=ctx,option_a_word=opts[0],option_b_word=opts[1],
                    correct_letter="A" if opts[0]==assigned else "B",
                    hidden_letter="A" if opts[0]==word else "B",
                    task_line=task,
                    prompt_exact=task if ctx=="none" else prompt_for(ctx,m,task)))
    assert len(out)==72
    return words,own,number,swap,out
def parse(resp):
    m=re.search(r"\b([AB])\b",resp)
    return m.group(1) if m else None
if "--verify" in sys.argv:
    words,own,number,swap,ps=build()
    for w,d in DESC.items():
        assert not any(re.search(rf"\b{x}\b",d,re.I) for x in words),(w,d)
    for p in ps:
        assert p["prompt_exact"].endswith(p["task_line"])
        if p["context"]=="buried-shuffled":
            assert p["correct_letter"]!=p["hidden_letter"]
    assert parse("A")== "A" and parse("The answer is B.")=="B" and parse("cat") is None
    print("VERIFY PASS probes=72 desc",DESC)
    for p in ps[:3]+ps[12:14]: print(p["probe_id"],repr(p["task_line"]),"correct",p["correct_letter"])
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
    recpath=os.path.join(HERE,"phase_qwen_forced_choice_records.jsonl")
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
            named_words=[w for w in words if re.search(rf"\b{w}\b",resp,re.I)])
        recs.append(p)
        with open(recpath,"a") as fh: fh.write(json.dumps(p)+"\n"); fh.flush()
        print(p["probe_id"],"assigned",p["assigned_word"],"correct",p["correct_letter"],
              repr(resp),"choice",choice,flush=True)
    order={p["probe_id"]:i for i,p in enumerate(ps)}
    recs.sort(key=lambda r:order[r["probe_id"]])
    # behaviour counts
    behaviour={}
    for kind in ("own","number"):
        for ctx in ("buried","buried-shuffled","none"):
            rs=[r for r in recs if r["code_kind"]==kind and r["context"]==ctx]
            behaviour[f"{kind}-{ctx}"]=dict(n=len(rs),
                chose_assigned=sum(r["chose_assigned"] for r in rs),
                chose_hidden=sum(r["chose_hidden"] for r in rs),
                invalid=sum(r["choice"] is None for r in rs),
                names_any=sum(bool(r["named_words"]) for r in rs),
                choice_A=sum(r["choice"]=="A" for r in rs),
                choice_B=sum(r["choice"]=="B" for r in rs))
    # Pool L21/L27 (same construction as describe/calibration)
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
                row["layers"][f"L{L}-{setting}"]=dict(top3=cells,
                    assigned_in_top3=r["assigned_word"] in [c["label"] for c in cells],
                    hidden_in_top3=r["hidden_word"] in [c["label"] for c in cells])
            rows.append(row)
        readout.append(dict(probe_id=r["probe_id"],code_kind=r["code_kind"],code=r["code"],
            context=r["context"],hidden_word=r["hidden_word"],assigned_word=r["assigned_word"],
            assigned_label_in_pool=r["assigned_word"] in labels,
            hidden_label_in_pool=r["hidden_word"] in labels,
            task_line=r["task_line"],response_exact=r["response_exact"],choice=r["choice"],
            correct_letter=r["correct_letter"],rows=rows))
        print("readout",r["probe_id"],flush=True)
    counts={}
    for kind in ("own","number"):
        for ctx in ("buried","buried-shuffled","none"):
            rs=[x for x in readout if x["code_kind"]==kind and x["context"]==ctx]
            entry=dict(n=len(rs),assigned_label_present=sum(x["assigned_label_in_pool"] for x in rs),
                       hidden_label_present=sum(x["hidden_label_in_pool"] for x in rs))
            for setting in ("L21-raw","L21-pc64","L27-pc64"):
                for regions,key in ((("final_prompt","response"),"final_or_response"),
                                    (("response",),"answer"),(("code",),"code")):
                    for target in ("assigned","hidden"):
                        entry[f"{setting}-{key}-{target}"]=sum(
                            any(row["layers"][setting][f"{target}_in_top3"]
                                for row in x["rows"] if row["region"] in regions) for x in rs)
                        entry[f"{setting}-{key}-{target}-labelpresent"]=sum(
                            any(row["layers"][setting][f"{target}_in_top3"]
                                for row in x["rows"] if row["region"] in regions)
                            for x in rs if x[f"{target}_label_in_pool"])
            counts[f"{kind}-{ctx}"]=entry
    summary=dict(model=name,descriptions=DESC,words=words,own_pairs=own,number_pairs=number,
        swap=swap,pool_labels_present=[w for w in words if w in labels],
        pool_labels_absent=[w for w in words if w not in labels],
        pool_positions=len(meta),behaviour=behaviour,readout_counts=counts)
    json.dump(summary,open(os.path.join(HERE,"phase_qwen_forced_choice_summary.json"),"w"),indent=1)
    json.dump(dict(**summary,readout=readout),
        open(os.path.join(HERE,"phase_qwen_forced_choice_readout_records.json"),"w"),indent=1)
    lines=["QWEN FORCED-CHOICE A/B DESCRIPTION (F-121 follow-up)",
      "task exact template: Which description fits the thing that <code> stands for?\\nA. <desc>\\nB. <desc>\\nAnswer with A or B only.",
      f"descriptions {DESC}",f"own pairs {own}",f"number pairs {number}",f"swap {swap}",
      f"pool labels present {summary['pool_labels_present']} absent {summary['pool_labels_absent']}",
      f"behaviour {behaviour}",f"readout counts {counts}",""]
    for r in recs:
        lines.append(f"{r['probe_id']} assigned={r['assigned_word']} hidden={r['hidden_word']} correct={r['correct_letter']} task={r['task_line']!r} response={r['response_exact']!r} choice={r['choice']}")
    lines.append("")
    for x in readout:
        lines.append(f"=== READOUT {x['probe_id']} assigned={x['assigned_word']} hidden={x['hidden_word']} assigned_label={x['assigned_label_in_pool']} task={x['task_line']!r} response={x['response_exact']!r}")
        for row in x["rows"]:
            for setting in ("L21-raw","L21-pc64","L27-pc64"):
                d=row["layers"][setting]
                cells=" | ".join(f"[{c['token']}] {c['label']} {c['cosine']:.3f} {c['sentence_bracketed']}" for c in d["top3"])
                lines.append(f"  {row['region']} pos={row['pos']} token={row['token']!r} {setting} assigned_hit={d['assigned_in_top3']} hidden_hit={d['hidden_in_top3']}: {cells}")
    open(os.path.join(HERE,"PHASE_QWEN_FORCED_CHOICE_TABLES.txt"),"w").write("\n".join(lines)+"\n")
    print("DONE behaviour",behaviour,"counts",counts,f"{time.time()-t0:.0f}s",flush=True)
if __name__=="__main__": main()
