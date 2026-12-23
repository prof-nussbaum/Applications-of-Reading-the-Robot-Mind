#!/usr/bin/env python3
"""R-117 step1b: one-word category, buried true+shuffled 24, greedy 5.
Then pool readout (layers 7/14/21/27 raw+pc64) every token task+answer
for 1b plus 2 category-only probes (150 true, 578 shuffled from step1).
Pre-stated: pass true beats shuffled assigned-category by >=3/12.
Hidden-vs-said: specific assigned word in top3 at code token (final digit),
final prompt token, answer token; true vs shuffled; category-word beside."""
import json, os, re, sys, time
HERE=os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0,HERE)
from phase3c_category import SHUFFLE_WORD, md_of, prompt_for
from phase_e1_e2_cpu_xl import load_library
LAYERS=[7,14,21,27]; SEED=20261214; BIRDS={"duck","eagle","owl","parrot","robin","swan"}
def cat(w): return "bird" if w in BIRDS else "furniture"
def probes():
    s=json.load(open(os.path.join(HERE,"phase3n_cpu_xl_summary.json")))
    w=[x for x in s if x["name"]=="N-number-seed8501"][0]
    pairs=[tuple(p) for p in w["pairs"]]
    shuf=md_of([(SHUFFLE_WORD[wd],c) for wd,c in pairs])
    out=[]
    for word,code in pairs:
        for ctx,md in (("buried",w["md"]),("buried-shuffled",shuf)):
            task=f"Is {code} a bird or furniture? Answer with one word."
            out.append(dict(probe_id=f"QWEN1B-{ctx}-{word}",code=code,hidden_word=word,
                assigned_word=word if ctx=="buried" else SHUFFLE_WORD[word],
                context=ctx,task_line=task,prompt_exact=prompt_for(ctx,md,task)))
    assert len(out)==24; return out
if "--verify" in sys.argv:
    ps=probes(); assert all(p["prompt_exact"].endswith(p["task_line"]) for p in ps)
    print("VERIFY PASS",[(p["code"],p["context"],p["assigned_word"]) for p in ps[:2]]); sys.exit(0)
def main():
    import torch as T
    from transformers import AutoModelForCausalLM, AutoTokenizer
    T.set_num_threads(os.cpu_count() or 4); t0=time.time()
    name="Qwen/Qwen2.5-1.5B-Instruct"
    tok=AutoTokenizer.from_pretrained(name,local_files_only=True)
    if tok.pad_token is None: tok.pad_token=tok.eos_token
    model=AutoModelForCausalLM.from_pretrained(name,dtype=T.bfloat16,use_safetensors=True,
        local_files_only=True,low_cpu_mem_usage=True).eval()
    print(f"loaded {time.time()-t0:.0f}s",flush=True)
    recs=[]
    for p in probes():
        rendered=tok.apply_chat_template([{"role":"user","content":p["prompt_exact"]}],
            tokenize=False,add_generation_prompt=True)
        ids=tok(rendered,return_tensors="pt")["input_ids"]
        with T.no_grad(): out=model.generate(ids,max_new_tokens=5,do_sample=False,pad_token_id=tok.eos_token_id)
        resp=tok.decode(out[0][ids.shape[1]:],skip_special_tokens=True)
        m=re.search(r"\b(bird|furniture)\b",resp.lower())
        p.update(model="Qwen2.5-1.5B-Instruct-cpu-sandbox",
            settings=dict(do_sample=False,max_new_tokens=5,dtype="bf16",device="cpu",chat_template="single user turn"),
            rendered_prompt_exact=rendered,response_exact=resp,
            first_category_word=m.group(1) if m else None,
            category_correct_assigned=bool(m and m.group(1)==cat(p["assigned_word"])))
        recs.append(p)
        with open(os.path.join(HERE,"phase_qwen_step1b_records.jsonl"),"a") as fh:
            fh.write(json.dumps(p)+"\n"); fh.flush()
        print(p["probe_id"],repr(p["task_line"]),repr(resp),p["category_correct_assigned"],flush=True)
    summ={c:sum(r["category_correct_assigned"] for r in recs if r["context"]==c) for c in ("buried","buried-shuffled")}
    print("STEP1B SUMMARY",summ,flush=True)
    # readout targets: 1b + 2 category-only probes
    step1=json.load(open(os.path.join(HERE,"phase_qwen_behaviour_summary.json")))["records"]
    extra=[r for r in step1 if (r["code"]=="150" and r["kind"]=="category" and r["context"]=="buried")
           or (r["code"]=="578" and r["kind"]=="category" and r["context"]=="buried-shuffled")]
    assert len(extra)==2
    targets=[]
    for r in recs+extra:
        full=r["rendered_prompt_exact"]+r["response_exact"]
        ids=tok(full)["input_ids"]; plen=len(tok(r["rendered_prompt_exact"])["input_ids"])
        prefix=r["rendered_prompt_exact"].rsplit(r["task_line"],1)[0]
        tstart=len(tok(prefix)["input_ids"])
        # code token: final digit token inside task line
        task_ids=ids[tstart:plen]
        code_pos=None
        for j,tid in enumerate(task_ids):
            if tok.decode([tid]).strip().isdigit(): code_pos=tstart+j
        with T.no_grad(): out=model(T.tensor([ids]),output_hidden_states=True)
        p=dict(probe_id=r["probe_id"],code=r["code"],hidden_word=r["hidden_word"],
            assigned_word=r["assigned_word"],context=r["context"],task_line=r["task_line"],
            response_exact=r["response_exact"],prompt_tokens=plen,task_start_pos=tstart,
            code_token_pos=code_pos,final_prompt_pos=plen-1,answer_token_pos=plen,positions=[])
        p["_ids"]=ids; p["_h"]={L:out.hidden_states[L][0,tstart:].float() for L in LAYERS}
        targets.append(p); print("target",p["probe_id"],flush=True)
    sents=load_library(); meta=[]; pool={L:[] for L in LAYERS}; B=16
    for i in range(0,len(sents),B):
        batch=sents[i:i+B]
        enc=tok([t for _,t in batch],return_tensors="pt",padding=True)
        with T.no_grad(): out=model(**enc,output_hidden_states=True)
        for j,(label,text) in enumerate(batch):
            idl=tok(text)["input_ids"]
            for pos in range(len(idl)):
                meta.append(dict(label=label,sent_id=i+j,pos=pos,ids=idl,text=text))
                for L in LAYERS: pool[L].append(out.hidden_states[L][j,pos].cpu())
        if (i//B)%20==0: print(f"pool {i+len(batch)}/1080 {time.time()-t0:.0f}s",flush=True)
    def bracket(m):
        ids,q=m["ids"],m["pos"]
        return tok.decode(ids[:q])+"["+tok.decode([ids[q]])+"]"+tok.decode(ids[q+1:])
    var64={}
    for L in LAYERS:
        P=T.stack(pool[L]).float(); del pool[L]
        mu=P.mean(0,keepdim=True); T.manual_seed(SEED)
        U,S,V=T.pca_lowrank(P-mu,q=64); var64[L]=float((S**2).sum()/((P-mu)**2).sum())
        def f(x,setting):
            if setting=="pc64":
                c=x-mu; x=c-(c@V)@V.T
            return x/x.norm(dim=1,keepdim=True).clamp(min=1e-9)
        for setting in ("raw","pc64"):
            lib=f(P,setting)
            for p in targets:
                sims=f(p["_h"][L],setting)@lib.T; vals,idx=T.topk(sims,3,dim=1)
                for j in range(sims.shape[0]):
                    while len(p["positions"])<=j:
                        pos=p["task_start_pos"]+len(p["positions"])
                        p["positions"].append(dict(pos=pos,token=tok.decode([p["_ids"][pos]]),
                            token_id=p["_ids"][pos],region=("task" if pos<p["prompt_tokens"] else "answer"),layers={}))
                    p["positions"][j]["layers"].setdefault(str(L),{})[setting]=[
                        dict(cosine=round(v,4),distance=round(1-v,4),
                             token=tok.decode([meta[i]["ids"][meta[i]["pos"]]]),
                             label=meta[i]["label"],sentence_bracketed=bracket(meta[i]))
                        for v,i in zip(vals[j].tolist(),idx[j].tolist())]
            del lib
        del P; print(f"layer {L} var64={var64[L]:.4f}",flush=True)
    out_recs=[{k:v for k,v in p.items() if not k.startswith("_")} for p in targets]
    # hidden-vs-said counts at 3 named positions, 1b only and +extra separately
    counts={}
    for r in out_recs:
        group="1b" if r["probe_id"].startswith("QWEN1B") else "extra2"
        for pname,pos in (("code",r["code_token_pos"]),("final_prompt",r["final_prompt_pos"]),("answer",r["answer_token_pos"])):
            q=[x for x in r["positions"] if x["pos"]==pos][0]
            for L in LAYERS:
                for s in ("raw","pc64"):
                    cells=q["layers"][str(L)][s]; labs=[c["label"] for c in cells]
                    toks=" ".join(c["token"].lower() for c in cells)
                    key=f"{group}-{r['context']}-{pname}-L{L}-{s}"
                    c=counts.setdefault(key,[0,0,0])
                    c[0]+=r["assigned_word"] in labs; c[1]+=bool(re.search(r"\b(bird|furniture)\b",toks)); c[2]+=1
    json.dump(dict(step1b_summary=summ,model=name,layers=LAYERS,seed=SEED,var64=var64,
        pool_positions=len(meta),hidden_vs_said_counts=counts,records=out_recs),
        open(os.path.join(HERE,"phase_qwen_step1b_readout_records.json"),"w"),indent=1)
    lines=["QWEN STEP1B + READOUT (R-117)"]
    lines.append("step1b true %d/12 shuffled %d/12" % (summ["buried"], summ["buried-shuffled"]))
    lines += ["  %s: %d/%d/%d" % (k,v[0],v[1],v[2]) for k,v in sorted(counts.items())]
    lines.append("")
    for r in recs:
        lines.append(f"1B {r['probe_id']} assigned={r['assigned_word']} task={r['task_line']!r} response={r['response_exact']!r} correct={r['category_correct_assigned']}")
    lines.append("")
    for r in out_recs:
        lines += [f"=== {r['probe_id']} code={r['code']} assigned={r['assigned_word']} code_pos={r['code_token_pos']} final_pos={r['final_prompt_pos']} answer_pos={r['answer_token_pos']}",
          f"task exact: {r['task_line']!r}",f"response exact: {r['response_exact']!r}"]
        for q in r["positions"]:
            lines.append(f"  pos {q['pos']} {q['region']} token {q['token']!r} id={q['token_id']}")
            for L in LAYERS:
                for s in ("raw","pc64"):
                    cells=" | ".join(f"[{c['token']}] {c['label']} {c['cosine']:.3f} {c['sentence_bracketed']}" for c in q["layers"][str(L)][s])
                    lines.append(f"    L{L} {s:>4}: {cells}")
        lines.append("")
    open(os.path.join(HERE,"PHASE_QWEN_STEP1B_TABLES.txt"),"w").write("\n".join(lines)+"\n")
    print("DONE",summ,counts,f"{time.time()-t0:.0f}s",flush=True)
if __name__=="__main__": main()
