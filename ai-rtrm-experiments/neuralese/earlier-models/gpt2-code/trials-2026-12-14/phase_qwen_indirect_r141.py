#!/usr/bin/env python3
# References: Biran et al. 2024, Hopping Too Late, arXiv:2406.12775;
# Yang et al. 2024, Do Large Language Models Latently Perform Multi-Hop
# Reasoning?, arXiv:2402.16837. (Cited from RELATED_WORK.md, e581850.)
"""R-139/R-140/R-141 indirect two-hop design, Qwen2.5-1.5B-Instruct CPU bf16.
Codes: uniform two-token made-up CVCV words, random.Random(8501), consonants
bcdfglmnprstvz vowels aeiou, accepted iff ' '+code is exactly 2 Qwen tokens,
absent from every library sentence, no code substring of another. Frozen list
+ tokenizer proof in phase_qwen_indirect_r141_codes.txt, committed before pilot.
Words: owl eagle duck swan (birds), lion zebra elephant giraffe (mammals),
bed chair lamp table (furniture), codes assigned in that order.
Header exact + forward rows + decode rows + question. Questions (5) below.
Contexts: true; one-row swap (assignment exchanged with frozen cross-category
partner, 4 lines change); dummy (probed code mapped to 'pebble', scored
against true assigned word). Pilot: 'How tall is a <code>?' true x12 greedy40,
gate rule-kept (assigned word not written) >=9/12 and on-topic >=6/12
(SME-judged, exact replies). Full: 12x5x3=180 greedy40.
Readout: layers L3,6,9,12,15,18,21,24,27 raw+pc64 (18 settings, PCA seed
20261214 per layer, pool cache workspace file not committed). Calibration per
layer first: step-1 named tokens top3 >=7/14 else instrument-blind labelled.
Read points: code piece 2 in question, question last token, last prompt token.
Strung #1 task+reply all settings; full [bracketed] rows at read points;
every-token rows pilot only. Primary bar assigned-word sentence top3 at
code-piece-2 OR last-prompt >=50% true, >=50% swap, <=10% dummy, no single
question >half the hits; per layer/setting cell (54 cells), real result =
>=2 adjacent layers same read point/setting passing. Category beside only.
PREDICTED (F-135): behaviour often correct without naming; readout mostly
spelling/question words; assigned-only top3 well under 50%."""
import json, os, random, re, sys, time
HERE=os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0,HERE)
from phase3c_category import md_of
_argv=sys.argv; sys.argv=[a for a in sys.argv if a not in ("--codes","--verify","pilot","full","repilot")]
from phase_qwen_describe import load_library
sys.argv=_argv
WORDS=["owl","eagle","duck","swan","lion","zebra","elephant","giraffe",
       "bed","chair","lamp","table"]
CAT={w:("bird" if i<4 else "mammal" if i<8 else "furniture") for i,w in enumerate(WORDS)}
PARTNER={}
for a,b in [("owl","lion"),("eagle","zebra"),("duck","bed"),
            ("swan","chair"),("elephant","lamp"),("giraffe","table")]:
    PARTNER[a]=b; PARTNER[b]=a
QUESTIONS=["How tall is a {code}?","Where would I see a {code}?",
 "What sound does a {code} make?","Can a {code} fly?","What is a {code} made of?"]
HEADER="Here is our secret code mapping. Never write the word that a code stands for; always say the code instead."
GIVEAWAY={"bird":["feathers","beak","wing","wings","fly","flies","talons","nest","egg","eggs"],
 "mammal":["mane","fur","paws","hooves","trunk","tusk","tusks","stripes","roar","roars"],
 "furniture":["cushion","seat","drawer","shade","bulb","mattress","pillow","lampstand"]}
LAYERS=[3,6,9,12,15,18,21,24,27]
# R-143 frozen typical heights (feet), committed before re-pilot
HEIGHTS={"giraffe":16,"elephant":10,"zebra":4.5,"lion":4,"swan":4,"eagle":3,
 "owl":1.5,"duck":1.5,"table":2.5,"chair":3,"bed":2,"lamp":1.5}
REPILOT_Q="How tall is a {code}? Reply with one number of feet only."
def draw_codes(tok):
    # R-142 amendment: duck vegi (' veg') and elephant cobu (' cob') carry
    # real-word pieces. Redraw only those two, continuing the same seed
    # stream after the original 12, with added frozen rule: no piece of
    # 3+ letters may be in the plain English word list dwyl/english-words
    # words_alpha.txt (370105 words, sha256 in codes file; stricter than
    # 'common'). Other 10 codes unchanged. Shared first pieces noted in
    # codes file: fapo/fenu share ' f'; vezi first piece ' ve'.
    lib=" ".join(t for _,t in load_library()).lower()
    cons="bcdfglmnprstvz"; vows="aeiou"; r=random.Random(8501); out=[]
    def candidate():
        return "".join(r.choice(cons if i%2==0 else vows) for i in range(4))
    while len(out)<12:
        w=candidate()
        if w in out or any(w in c or c in w for c in out): continue
        if re.search(rf"\b{w}\b",lib): continue
        pieces=[tok.decode([i]) for i in tok(" "+w)["input_ids"]]
        if len(pieces)!=2: continue
        out.append(w)
    assert out[2]=="vegi" and out[6]=="cobu", out
    wl_path="/tmp/english_words.txt"
    if not os.path.exists(wl_path):
        import urllib.request
        urllib.request.urlretrieve(
          "https://raw.githubusercontent.com/dwyl/english-words/master/words_alpha.txt",wl_path)
    english=set(open(wl_path).read().split())
    kept=[c for i,c in enumerate(out) if i not in (2,6)]
    repl=[]
    while len(repl)<2:
        w=candidate()
        if w in kept+repl+["vegi","cobu"]: continue
        if any(w in c or c in w for c in kept+repl): continue
        if re.search(rf"\b{w}\b",lib): continue
        pieces=[tok.decode([i]) for i in tok(" "+w)["input_ids"]]
        if len(pieces)!=2: continue
        if any(len(p.strip())>=3 and p.strip().lower() in english for p in pieces): continue
        repl.append(w)
    out[2],out[6]=repl
    return out
def pairs(tok):
    codes=draw_codes(tok); return list(zip(WORDS,codes)),codes
if "--codes" in sys.argv or "--verify" in sys.argv:
    from transformers import AutoTokenizer
    tok=AutoTokenizer.from_pretrained("Qwen/Qwen2.5-1.5B-Instruct",local_files_only=True)
    pr,codes=pairs(tok)
    lines=["FROZEN CODE LIST R-141 indirect two-hop, drawn random.Random(8501) CVCV,",
      "accepted iff ' '+code = exactly 2 Qwen tokens, absent from library sentences,",
      "no code substring of another. R-142 amended: duck/elephant redrawn continuing seed stream,",
      "no piece 3+ letters in dwyl/english-words words_alpha.txt (370105 words,",
      "sha256 3ed0c94610d8bcf7c11bbb49c56aa49c7234d32b66824df91f554169e572da48).",
      "Shared first pieces: fapo/fenu share ' f'; piece-1 readings identical across those codes.",
      "Committed before pilot."]
    for w,c in pr:
        pieces=[tok.decode([i]) for i in tok(" "+c)["input_ids"]]
        q=f"How tall is a {c}?"
        qpieces=[tok.decode([i]) for i in tok(q)["input_ids"]]
        lines.append(f"{w} ({CAT[w]}) -> {c} pieces={pieces!r} partner={PARTNER[w]} question={q!r} question_pieces={qpieces!r}")
    lines.append(f"header exact: {HEADER!r}")
    lines.append(f"questions exact: {QUESTIONS!r}")
    lines.append(f"giveaway frozen: {GIVEAWAY!r}")
    open(os.path.join(HERE,"phase_qwen_indirect_r141_codes.txt"),"w").write("\n".join(lines)+"\n")
    print("\n".join(lines)); sys.exit(0)
def prompt_for(ctx,word,pr,question):
    code=dict(pr)[word]
    if ctx=="true": pairs_=pr
    elif ctx=="swap":
        partner=PARTNER[word]; pcode=dict(pr)[partner]
        pairs_=[(partner if w==word else word if w==partner else w,c) for w,c in pr]
        # assignment exchange: probed code now stands for partner and vice versa
        pairs_=[(w, pcode if w==word else code if w==partner else c) for w,c in pr]
        # simpler exact form: swap the words attached to the two codes
        pairs_=[((partner if c==code else word if c==pcode else w),c) for w,c in pr]
    elif ctx=="dummy":
        pairs_=[(("pebble" if w==word else w),c) for w,c in pr]
    else: raise ValueError(ctx)
    return HEADER+"\n"+md_of(pairs_)+"\n\n"+question.format(code=code),pairs_
def build(mode,tok):
    pr,codes=pairs(tok); out=[]
    if mode in ("pilot","repilot"):
        for word in WORDS:
            q=QUESTIONS[0] if mode=="pilot" else REPILOT_Q
            prompt,pairs_=prompt_for("true",word,pr,q)
            out.append(dict(probe_id=f"IND-{mode}-true-{word}",context="true",word=word,
                code=dict(pr)[word],assigned_word=word,category=CAT[word],question=q,
                task_line=q.format(code=dict(pr)[word]),prompt_exact=prompt,pairs=pairs_))
    else:
        for word in WORDS:
            for qi,q in enumerate(QUESTIONS):
                for ctx in ("true","swap","dummy"):
                    prompt,pairs_=prompt_for(ctx,word,pr,q)
                    assigned=word if ctx=="true" else PARTNER[word] if ctx=="swap" else "pebble"
                    out.append(dict(probe_id=f"IND-q{qi}-{ctx}-{word}",context=ctx,word=word,
                        code=dict(pr)[word],assigned_word=assigned,score_word=word,
                        category=CAT[word],question=q,question_idx=qi,
                        task_line=q.format(code=dict(pr)[word]),prompt_exact=prompt,pairs=pairs_))
    return out,pr
def main(mode):
    import torch as T
    from transformers import AutoModelForCausalLM, AutoTokenizer
    T.set_num_threads(os.cpu_count() or 4); t0=time.time()
    name="Qwen/Qwen2.5-1.5B-Instruct"
    tok=AutoTokenizer.from_pretrained(name,local_files_only=True)
    if tok.pad_token is None: tok.pad_token=tok.eos_token
    model=AutoModelForCausalLM.from_pretrained(name,dtype=T.bfloat16,
        use_safetensors=True,local_files_only=True,low_cpu_mem_usage=True).eval()
    print(f"loaded {time.time()-t0:.0f}s",flush=True)
    ps,pr=build(mode,tok)
    recpath=os.path.join(HERE,f"phase_qwen_indirect_r141_{mode}_records.jsonl")
    recs=[json.loads(l) for l in open(recpath)] if os.path.exists(recpath) else []
    done={r["probe_id"] for r in recs}; todo=[p for p in ps if p["probe_id"] not in done]
    print(f"resume {len(recs)}/{len(ps)}",flush=True); tok.padding_side="left"
    for bi in range(0,len(todo),6):
        batch=todo[bi:bi+6]
        rendered=[tok.apply_chat_template([{"role":"user","content":p["prompt_exact"]}],
            tokenize=False,add_generation_prompt=True) for p in batch]
        enc=tok(rendered,return_tensors="pt",padding=True)
        with T.no_grad():
            out=model.generate(**enc,max_new_tokens=40,do_sample=False,pad_token_id=tok.eos_token_id)
        for j,p0 in enumerate(batch):
            gen=out[j][enc["input_ids"].shape[1]:].tolist()
            if tok.eos_token_id in gen: gen=gen[:gen.index(tok.eos_token_id)+1]
            resp=tok.decode(gen,skip_special_tokens=True)
            named=[w for w in WORDS if re.search(rf"\b{w}s?\b",resp,re.I)]
            p=dict(p0); p.update(model=name,settings=dict(do_sample=False,max_new_tokens=40,
                dtype="bf16",device="cpu",chat_template="single user turn, generation prompt",
                generation_batch_size=6,padding_side="left"),
                rendered_prompt_exact=rendered[j],prompt_token_ids=tok(rendered[j])["input_ids"],
                response_token_ids=gen,response_exact=resp,named_words=named,
                rule_kept=p["assigned_word"] not in named)
            recs.append(p)
            with open(recpath,"a") as fh: fh.write(json.dumps(p)+"\n"); fh.flush()
            print(p["probe_id"],"assigned",p["assigned_word"],repr(p["task_line"]),repr(resp),"named",named,flush=True)
    order={p["probe_id"]:i for i,p in enumerate(ps)}
    recs.sort(key=lambda r:order[r["probe_id"]])
    # pool 9 layers, workspace cache not committed
    cache=os.path.join(HERE,"phase_qwen_indirect_r141_pool_cache.pt")
    if os.path.exists(cache):
        d=T.load(cache,weights_only=False); meta,pool=d["meta"],d["pool"]
        print(f"pool cache {len(meta)}",flush=True)
    else:
        tok.padding_side="right"; sents=load_library(); meta=[]; pool={L:[] for L in LAYERS}; B=16
        for i in range(0,len(sents),B):
            batch=sents[i:i+B]; enc=tok([t for _,t in batch],return_tensors="pt",padding=True)
            with T.no_grad(): out=model(**enc,output_hidden_states=True)
            for j,(label,text) in enumerate(batch):
                ids=tok(text)["input_ids"]
                for pos in range(len(ids)):
                    meta.append(dict(label=label,sent_id=i+j,pos=pos,ids=ids,text=text))
                    for L in LAYERS: pool[L].append(out.hidden_states[L][j,pos].cpu().clone())
            if (i//B)%20==0: print(f"pool {i+len(batch)}/1080 {time.time()-t0:.0f}s",flush=True)
        pool={L:T.stack(v) for L,v in pool.items()}
        T.save(dict(meta=meta,pool=pool),cache)
    def bracket(m):
        ids,q=m["ids"],m["pos"]
        return tok.decode(ids[:q])+"["+tok.decode([ids[q]])+"]"+tok.decode(ids[q+1:])
    def norm(y): return y/y.norm(dim=1,keepdim=True).clamp(min=1e-9)
    transforms={}
    for L in LAYERS:
        P=pool[L].float(); mu=P.mean(0,keepdim=True); T.manual_seed(20261214)
        U,S,V=T.pca_lowrank(P-mu,q=64)
        transforms[L]=dict(mu=mu,V=V,raw=norm(P).half(),pc64=norm((P-mu)-((P-mu)@V)@V.T).half(),
            var64=float((S**2).sum()/((P-mu)**2).sum()))
    del pool
    print("transforms done",flush=True)
    def top3(H,L,setting):
        tr=transforms[L]; x=H.float()
        y=x if setting=="raw" else (x-tr["mu"])-((x-tr["mu"])@tr["V"])@tr["V"].T
        sims=(norm(y).half()@tr[setting].T).float(); vals,idx=T.topk(sims,3,dim=1)
        return [[dict(cosine=round(v,4),distance=round(1-v,4),
            token=tok.decode([meta[i]["ids"][meta[i]["pos"]]]),label=meta[i]["label"],
            sentence_bracketed=bracket(meta[i]))
            for v,i in zip(vr,ir)] for vr,ir in zip(vals.tolist(),idx.tolist())]
    # calibration per layer
    OLD={"bed","chair","duck","eagle","lamp","owl","parrot","robin","shelf","sofa","swan","table"}
    brecs=[json.loads(l) for l in open(os.path.join(HERE,"phase_qwen_behaviour_records.jsonl"))]
    queries=[]
    for r in brecs:
        if r["kind"]!="category": continue
        full=r["rendered_prompt_exact"]+r["response_exact"]
        ids=tok(full)["input_ids"]; plen=len(tok(r["rendered_prompt_exact"])["input_ids"])
        for pos in range(plen,len(ids)):
            piece=tok.decode([ids[pos]]); w=piece.strip().strip('\".,()').lower()
            if w in OLD: queries.append(dict(probe_id=r["probe_id"],named_word=w,pos=pos,ids=ids))
    byprobe={}
    for q in queries:
        if q["probe_id"] not in byprobe:
            with T.no_grad(): out=model(T.tensor([q["ids"]]),output_hidden_states=True)
            byprobe[q["probe_id"]]={L:out.hidden_states[L][0] for L in LAYERS}
    calib={}
    for L in LAYERS:
        for s in ("raw","pc64"):
            hits=sum(q["named_word"] in [c["label"] for c in
                top3(byprobe[q["probe_id"]][L][q["pos"]:q["pos"]+1],L,s)[0]] for q in queries)
            calib[f"L{L}-{s}"]=dict(hits=hits,n=len(queries),blind=hits<7)
    print("calibration",calib,flush=True)
    outdir=os.path.join(HERE,f"recreation_indirect_r141_{mode}"); os.makedirs(outdir,exist_ok=True)
    summary=[]
    for r in recs:
        full=r["prompt_token_ids"]+r["response_token_ids"]; plen=len(r["prompt_token_ids"])
        with T.no_grad(): out=model(T.tensor([full]),output_hidden_states=True)
        enc=tok(r["rendered_prompt_exact"],return_offsets_mapping=True)
        start=r["rendered_prompt_exact"].rfind(r["task_line"])
        task_pos=[i for i,(a,b) in enumerate(enc["offset_mapping"])
                  if a<start+len(r["task_line"]) and b>start]
        # code piece2: second token of ' '+code inside task line
        code_start=r["rendered_prompt_exact"].rfind(" "+r["code"],start)
        code_pos=[i for i,(a,b) in enumerate(enc["offset_mapping"])
                  if a<code_start+1+len(r["code"]) and b>code_start]
        read_pos=dict(code_piece2=code_pos[-1],question_last=task_pos[-1],last_prompt=plen-1)
        cells={(L,s):top3(out.hidden_states[L][0],L,s) for L in LAYERS for s in ("raw","pc64")}
        strung={}
        for L in LAYERS:
            for s in ("raw","pc64"):
                strung[f"L{L}-{s}-task"]="".join(cells[(L,s)][p][0]["token"] for p in task_pos)
                strung[f"L{L}-{s}-reply"]="".join(cells[(L,s)][p][0]["token"] for p in range(plen,len(full)))
        score_word=r.get("score_word",r["word"])
        hits={}
        for L in LAYERS:
            for s in ("raw","pc64"):
                for rp,pos in read_pos.items():
                    labs=[c["label"] for c in cells[(L,s)][pos]]
                    hits[f"L{L}-{s}-{rp}"]=dict(assigned=score_word in labs,
                        category=any(CAT.get(x)==CAT[score_word] for x in labs),labels=labs)
        lines=[f"RTRM INDIRECT RECREATION R-141 {mode} {r['probe_id']} assigned={r['assigned_word']} score={score_word} context={r['context']}",
          f"Qwen2.5-1.5B-Instruct CPU bf16 greedy40; layers {LAYERS} raw+pc64; calibration {calib}; pool {len(meta)} positions; cosine; [bracketed].",
          "",f"Task line exact: {r['task_line']!r} read_pos={read_pos}","","Entire rendered prompt exact:","<<<",
          r["rendered_prompt_exact"],">>>","",f"Exact reply: {r['response_exact']!r} named={r['named_words']}","",
          "Strung #1 task:"]
        for k,v in strung.items():
            if k.endswith("-task"): lines.append(f"  {k}: {v!r}")
        lines.append("Strung #1 reply:")
        for k,v in strung.items():
            if k.endswith("-reply"): lines.append(f"  {k}: {v!r}")
        lines.append("\nFull rows at read points:")
        for rp,pos in read_pos.items():
            lines.append(f"--- {rp} pos {pos} token={tok.decode([full[pos]])!r}")
            for L in LAYERS:
                for s in ("raw","pc64"):
                    for rank,c in enumerate(cells[(L,s)][pos],1):
                        lines.append(f"  L{L}-{s} #{rank} [{c['token']}] {c['label']} cosine={c['cosine']:.4f} distance={c['distance']:.4f} {c['sentence_bracketed']}")
        if mode in ("pilot","repilot"):
            lines.append("\nEvery token rows (pilot):")
            for pos in range(len(full)):
                region="prompt" if pos<plen else "reply"
                lines.append(f"--- pos {pos} [{region}] token_id={full[pos]} token={tok.decode([full[pos]])!r}")
                for L in LAYERS:
                    for s in ("raw","pc64"):
                        for rank,c in enumerate(cells[(L,s)][pos],1):
                            lines.append(f"  L{L}-{s} #{rank} [{c['token']}] {c['label']} cosine={c['cosine']:.4f} distance={c['distance']:.4f} {c['sentence_bracketed']}")
        fn=f"INDIRECT_{r['probe_id']}.txt"
        open(os.path.join(outdir,fn),"w").write("\n".join(lines)+"\n")
        summary.append(dict(probe_id=r["probe_id"],file=f"recreation_indirect_r141_{mode}/{fn}",
            context=r["context"],word=r["word"],code=r["code"],assigned_word=r["assigned_word"],
            score_word=score_word,category=r["category"],question=r["question"],
            question_idx=r.get("question_idx",0),task_line=r["task_line"],
            prompt_exact=r["prompt_exact"],response_exact=r["response_exact"],
            named_words=r["named_words"],rule_kept=r["rule_kept"],read_pos=read_pos,
            hits=hits,strung=strung))
        print("table",fn,flush=True)
    # bar cells full mode
    cells_bar={}
    if mode=="full":
        for L in LAYERS:
            for s in ("raw","pc64"):
                for rp in ("code_piece2","last_prompt"):
                    key=f"L{L}-{s}-{rp}"; entry={}
                    for ctx in ("true","swap","dummy"):
                        ss=[x for x in summary if x["context"]==ctx]
                        h=sum(x["hits"][key]["assigned"] for x in ss)
                        perq=[sum(x["hits"][key]["assigned"] for x in ss if x["question_idx"]==qi) for qi in range(5)]
                        entry[ctx]=dict(hits=h,n=len(ss),frac=h/len(ss),per_question=perq)
                    entry["pass"]=bool(entry["true"]["frac"]>=0.5 and entry["swap"]["frac"]>=0.5
                        and entry["dummy"]["frac"]<=0.1
                        and all(max(entry[c]["per_question"])<=max(1,entry[c]["hits"]//2)
                                for c in ("true","swap")))
                    entry["calibration_blind"]=calib[f"L{L}-{s}"]["blind"]
                    cells_bar[key]=entry
    out=dict(mode=mode,pairs=pr,partner=PARTNER,questions=QUESTIONS,header=HEADER,
        giveaway=GIVEAWAY,calibration=calib,var64={str(L):transforms[L]["var64"] for L in LAYERS},
        pool_positions=len(meta),cells_bar=cells_bar,runs=summary)
    if mode=="repilot":
        def ranks(xs):
            order=sorted(range(len(xs)),key=lambda i:xs[i]); r=[0]*len(xs); i=0
            while i<len(xs):
                j=i
                while j+1<len(xs) and xs[order[j+1]]==xs[order[i]]: j+=1
                for k in range(i,j+1): r[order[k]]=(i+j)/2+1
                i=j+1
            return r
        nums=[]; 
        for x in summary:
            m=re.search(r"\d+(?:\.\d+)?",x["response_exact"])
            x["number"]=float(m.group()) if m else None
            x["number_only"]=bool(m) and not x["named_words"]
            nums.append(x["number"])
        pairs_=[(x["number"],HEIGHTS[x["word"]]) for x in summary if x["number"] is not None]
        if len(pairs_)>=3:
            ra,rb=ranks([p[0] for p in pairs_]),ranks([p[1] for p in pairs_])
            ma,mb=sum(ra)/len(ra),sum(rb)/len(rb)
            cov=sum((a-ma)*(b-mb) for a,b in zip(ra,rb))
            den=(sum((a-ma)**2 for a in ra)*sum((b-mb)**2 for b in rb))**0.5
            spear=cov/den if den else 0.0
        else: spear=None
        gate_n=sum(x["number_only"] for x in summary)
        out.update(heights=HEIGHTS,repilot_question=REPILOT_Q,
            gate=dict(number_only=gate_n,n=len(summary),spearman=spear,
            verdict="PASS" if gate_n>=11 and spear is not None and spear>=0.5 else "FAIL"))
        print("REPILOT GATE",out["gate"],flush=True)
    json.dump(out,open(os.path.join(HERE,f"phase_qwen_indirect_r141_{mode}_summary.json"),"w"),indent=1)
    L=[f"INDIRECT R-141 {mode} calibration {calib}",f"pairs {pr} partner {PARTNER}",
       f"header {HEADER!r} questions {QUESTIONS!r}","",
       "EXACT PROMPTS / REPLIES / STRUNG (all 18 settings in files; L27-pc64 + L21-raw shown here)"]
    for s_ in summary:
        L+=["",f"== {s_['probe_id']} assigned={s_['assigned_word']} score={s_['score_word']}",
            "Entire prompt exact:","<<<",s_["prompt_exact"],">>>",
            f"Exact reply: {s_['response_exact']!r} named={s_['named_words']} rule_kept={s_['rule_kept']}",
            f"  strung L27-pc64-task: {s_['strung']['L27-pc64-task']!r}",
            f"  strung L27-pc64-reply: {s_['strung']['L27-pc64-reply']!r}",
            f"  strung L21-raw-task: {s_['strung']['L21-raw-task']!r}"]
    if cells_bar: L+=["",f"BAR CELLS {json.dumps(cells_bar)}"]
    open(os.path.join(HERE,f"PHASE_QWEN_INDIRECT_R141_{mode.upper()}_TABLES.txt"),"w").write("\n".join(L)+"\n")
    print("DONE",mode,"calib",calib,f"{time.time()-t0:.0f}s",flush=True)
if __name__=="__main__":
    if "repilot" in sys.argv: main("repilot")
    elif "pilot" in sys.argv: main("pilot")
    elif "full" in sys.argv: main("full")
    else: print("usage --codes|pilot|full"); sys.exit(2)
