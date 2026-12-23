#!/usr/bin/env python3
"""R-138 decoder step (F-134 plan + R-138 3 amendments), frozen before reading.
MLP bottleneck decoder per layer L27 primary / L21 beside: 1536->512 GELU
512->64, 64->512 GELU 512->1536, no dropout/norm. Readout residual x-recon
AND reconstruction beside it (amendment 1), cosine vs library pool same
transform, top3 [bracketed] whole sentences. R2 per layer in headers
(amendment 2). Caveat header: L21 huge dimensions dominate MSE, no
per-dimension scaling (amendment 3).
Training text: 5000 sentences WikiText-2 train (Salesforce/wikitext
wikitext-2-raw-v1 parquet), candidates = sentence-split non-heading lines,
30..300 chars; shuffle seed 20261216; drop pool-identical or containing a
probe task line, replace by next sampled. List+sha256 written by
--sentences mode and committed BEFORE training (--train refuses if the
committed list hash differs).
AdamW lr1e-3 wd0 batch256 3 epochs seed20261216 MSE, states bf16 model.
Calibration gate: step-1 category named tokens (14), L27 residual named
word in top3 >=7/14 else stop, no interpretation.
PASS bar: assigned in top3 at code digits or final prompt token, L27
residual, >=3/4 priority codes true AND >=3/4 shuffled AND 0/4 none.
Held-out 24 only if PASS, frozen decoder unchanged.
PREDICTED (F-134): residual strings recreate spelling/function words like
pc64; assigned absent at digits/final; PASS fails."""
import hashlib, json, os, random, re, sys, time
HERE=os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0,HERE)
_argv=sys.argv; sys.argv=[a for a in sys.argv if a not in ("--sentences","--train","--verify","collect","train","readout")]
from phase_qwen_describe import load_library
sys.argv=_argv
LIST=os.path.join(HERE,"phase_qwen_decoder_r138_sentences.txt")
def build_sentences():
    sys.path.insert(0,"/tmp/pylibs")
    from huggingface_hub import hf_hub_download
    import pyarrow.parquet as pq
    path=hf_hub_download("Salesforce/wikitext",
        "wikitext-2-raw-v1/train-00000-of-00001.parquet",repo_type="dataset")
    rows=pq.read_table(path).column("text").to_pylist()
    pool={t for _,t in load_library()}
    task_subs=["Using the secret code mapping","give three clues about what"]
    cands=[]
    for row in rows:
        row=row.strip()
        if not row or row.startswith("="): continue
        for s in re.split(r"(?<=[.!?])\s+(?=[A-Z0-9\"'])",row):
            s=s.strip()
            if 30<=len(s)<=300: cands.append(s)
    idx=list(range(len(cands))); random.Random(20261216).shuffle(idx)
    out=[]; dropped=0
    for i in idx:
        s=cands[i]
        if s in pool or any(t in s for t in task_subs): dropped+=1; continue
        out.append(s)
        if len(out)==5000: break
    assert len(out)==5000
    body="\n".join(out)+"\n"; h=hashlib.sha256(body.encode()).hexdigest()
    header=(f"# WikiText-2 train sentences for R-138 decoder, n=5000 seed=20261216\n"
            f"# candidates={len(cands)} dropped_pool_or_task={dropped}\n# sha256_body={h}\n")
    open(LIST,"w").write(header+body)
    print("sentences",len(out),"candidates",len(cands),"dropped",dropped,"sha256",h)
    print(repr(out[0])); print(repr(out[-1]))
    return out,h
def load_sentences():
    lines=open(LIST).read().splitlines()
    h=[l for l in lines if l.startswith("# sha256_body=")][0].split("=")[1]
    body="\n".join(l for l in lines if not l.startswith("#"))+"\n"
    assert hashlib.sha256(body.encode()).hexdigest()==h, "sentence list hash mismatch"
    sents=body.splitlines(); assert len(sents)==5000
    return sents,h
if "--sentences" in sys.argv:
    build_sentences(); sys.exit(0)
if "--verify" in sys.argv:
    s,h=load_sentences(); print("VERIFY PASS sentences",len(s),h); print(repr(s[0])); sys.exit(0)
def make_dec(nn):
    class Dec(nn.Module):
        def __init__(self):
            super().__init__()
            self.net=nn.Sequential(nn.Linear(1536,512),nn.GELU(),nn.Linear(512,64),
                                   nn.Linear(64,512),nn.GELU(),nn.Linear(512,1536))
        def forward(self,x): return self.net(x)
    return Dec
def collect(T,tok,model,sents,t0):
    # OOM lesson 2026-12-16: first full run killed after L27 training
    # (model+states+fp32 copy > cgroup). Phases now separate processes;
    # states flushed to workspace chunks, never all beside the model.
    outdir=os.path.join(HERE,"decoder_states_r138"); os.makedirs(outdir,exist_ok=True)
    tok.padding_side="right"; B=16; sents=sorted(sents,key=len)
    states={21:[],27:[]}; chunk_start=0
    for i in range(0,len(sents),B):
        if i%800==0 and i>0:
            for L in (21,27):
                T.save(T.cat(states[L]),os.path.join(outdir,f"chunk_{chunk_start}_{L}.pt"))
            states={21:[],27:[]}; chunk_start=i
            print(f"chunk saved {i}/5000 {time.time()-t0:.0f}s",flush=True)
        if os.path.exists(os.path.join(outdir,f"chunk_{i-(i%800)}_27.pt")) and i%800!=0:
            continue
        if i%800==0 and os.path.exists(os.path.join(outdir,f"chunk_{i}_27.pt")):
            # whole chunk done in a previous run; skip its batches
            chunk_start=i; continue
        batch=sents[i:i+B]; enc=tok(batch,return_tensors="pt",padding=True)
        with T.no_grad(): out=model(**enc,output_hidden_states=True)
        for j,s in enumerate(batch):
            n=len(tok(s)["input_ids"])
            for L in (21,27): states[L].append(out.hidden_states[L][j,:n].cpu().clone())
        if (i//B)%50==0: print(f"wikitext states {i+len(batch)}/5000 {time.time()-t0:.0f}s",flush=True)
    if states[27]:
        for L in (21,27):
            T.save(T.cat(states[L]),os.path.join(outdir,f"chunk_{chunk_start}_{L}.pt"))
    print("COLLECT DONE",flush=True)
def train(T,t0):
    import torch.nn as nn
    Dec=make_dec(nn); r2={}; losses={}
    for L in (27,21):
        chunks=sorted([f for f in os.listdir(os.path.join(HERE,"decoder_states_r138"))
                       if f.endswith(f"_{L}.pt")],key=lambda f:int(f.split("_")[1]))
        X=T.cat([T.load(os.path.join(HERE,"decoder_states_r138",f),weights_only=True) for f in chunks])
        print(f"L{L} states {tuple(X.shape)}",flush=True)
        T.manual_seed(20261216); dec=Dec(); opt=T.optim.AdamW(dec.parameters(),lr=1e-3,weight_decay=0)
        n=len(X); ep_losses=[]
        for ep in range(3):
            g=T.Generator().manual_seed(20261216+ep); perm=T.randperm(n,generator=g); tot=0.0
            for i in range(0,n,256):
                xb=X[perm[i:i+256]].float(); loss=((dec(xb)-xb)**2).mean()
                opt.zero_grad(); loss.backward(); opt.step(); tot+=float(loss.detach())*len(xb)
            ep_losses.append(tot/n); print(f"L{L} epoch{ep} mse={tot/n:.4f} {time.time()-t0:.0f}s",flush=True)
        with T.no_grad():
            ss_res=0.0; mean=X.float().mean(0,keepdim=True); ss_tot=0.0
            for i in range(0,n,4096):
                xb=X[i:i+4096].float()
                ss_res+=float(((xb-dec(xb))**2).sum()); ss_tot+=float(((xb-mean)**2).sum())
        r2[L]=1-ss_res/ss_tot; losses[L]=ep_losses
        T.save(dec.state_dict(),os.path.join(HERE,f"phase_qwen_decoder_r138_L{L}.pt"))
        print(f"L{L} R2={r2[L]:.4f}",flush=True); del X,dec
    json.dump(dict(r2={str(k):v for k,v in r2.items()},
        epoch_mse={str(k):v for k,v in losses.items()}),
        open(os.path.join(HERE,"phase_qwen_decoder_r138_train.json"),"w"),indent=1)
    print("TRAIN DONE",r2,losses,flush=True)
def main(mode):
    import torch as T, torch.nn as nn
    from transformers import AutoModelForCausalLM, AutoTokenizer
    T.set_num_threads(os.cpu_count() or 4); t0=time.time()
    sents,shash=load_sentences(); print("sentence list hash",shash,flush=True)
    if mode=="train":
        train(T,t0); return
    name="Qwen/Qwen2.5-1.5B-Instruct"
    tok=AutoTokenizer.from_pretrained(name,local_files_only=True)
    if tok.pad_token is None: tok.pad_token=tok.eos_token
    model=AutoModelForCausalLM.from_pretrained(name,dtype=T.bfloat16,
        use_safetensors=True,local_files_only=True,low_cpu_mem_usage=True).eval()
    print(f"loaded {time.time()-t0:.0f}s",flush=True)
    if mode=="collect":
        collect(T,tok,model,sents,t0); return
    Dec=make_dec(nn); decs={}
    for L in (27,21):
        dec=Dec(); dec.load_state_dict(T.load(
            os.path.join(HERE,f"phase_qwen_decoder_r138_L{L}.pt"),weights_only=True))
        decs[L]=dec.eval()
    tj=json.load(open(os.path.join(HERE,"phase_qwen_decoder_r138_train.json")))
    r2={int(k):v for k,v in tj["r2"].items()}; losses=tj["epoch_mse"]
    # pool rebuilt fresh (bird /tmp cache lost in runtime restart; same library/recipe)
    from phase_qwen_describe import load_library
    tok.padding_side="right"; sents=load_library(); meta=[]; pool={L:[] for L in (21,27)}; B=16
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
    print(f"pool rebuilt {len(meta)}",flush=True)
    def bracket(m):
        ids,q=m["ids"],m["pos"]
        return tok.decode(ids[:q])+"["+tok.decode([ids[q]])+"]"+tok.decode(ids[q+1:])
    def norm(y): return y/y.norm(dim=1,keepdim=True).clamp(min=1e-9)
    pool_t={}
    for L in (21,27):
        P=pool[L].float()
        with T.no_grad():
            rec=T.cat([decs[L](P[i:i+4096]) for i in range(0,len(P),4096)])
        pool_t[L]=dict(residual=norm(P-rec),reconstruction=norm(rec))
    def top3(H,L,kind):
        x=H.float()
        with T.no_grad(): rec=decs[L](x)
        y=(x-rec) if kind=="residual" else rec
        sims=norm(y)@pool_t[L][kind].T; vals,idx=T.topk(sims,3,dim=1)
        return [[dict(cosine=round(v,4),distance=round(1-v,4),
            token=tok.decode([meta[i]["ids"][meta[i]["pos"]]]),label=meta[i]["label"],
            sentence_bracketed=bracket(meta[i]))
            for v,i in zip(vr,ir)] for vr,ir in zip(vals.tolist(),idx.tolist())]
    # calibration gate: step-1 category named tokens
    WORDS={"bed","chair","duck","eagle","lamp","owl","parrot","robin","shelf","sofa","swan","table"}
    recs=[json.loads(l) for l in open(os.path.join(HERE,"phase_qwen_behaviour_records.jsonl"))]
    queries=[]
    for r in recs:
        if r["kind"]!="category": continue
        full=r["rendered_prompt_exact"]+r["response_exact"]
        ids=tok(full)["input_ids"]; plen=len(tok(r["rendered_prompt_exact"])["input_ids"])
        for pos in range(plen,len(ids)):
            piece=tok.decode([ids[pos]]); w=piece.strip().strip('\".,()').lower()
            if w in WORDS:
                queries.append(dict(probe_id=r["probe_id"],named_word=w,pos=pos,
                    piece=piece,ids=ids,task_line=r["task_line"],response_exact=r["response_exact"]))
    print("calibration queries",len(queries),flush=True)
    byprobe={}
    for q in queries:
        if q["probe_id"] not in byprobe:
            with T.no_grad(): out=model(T.tensor([q["ids"]]),output_hidden_states=True)
            byprobe[q["probe_id"]]={L:out.hidden_states[L][0] for L in (21,27)}
    calib={}
    for L in (27,21):
        for kind in ("residual","reconstruction"):
            hits=0; rows=[]
            for q in queries:
                cells=top3(byprobe[q["probe_id"]][L][q["pos"]:q["pos"]+1],L,kind)[0]
                hit=q["named_word"] in [c["label"] for c in cells]; hits+=hit
                rows.append(dict(probe_id=q["probe_id"],named_word=q["named_word"],
                    piece=q["piece"],hit=hit,top3=cells,
                    task_line=q["task_line"],response_exact=q["response_exact"]))
            calib[f"L{L}-{kind}"]=dict(hits=hits,n=len(queries),rows=rows)
            print(f"calib L{L}-{kind} {hits}/{len(queries)}",flush=True)
    gate=calib["L27-residual"]["hits"]>=7
    result=dict(sentence_sha256=shash,r2={str(k):v for k,v in r2.items()},
        epoch_mse={str(k):v for k,v in losses.items()},
        calibration={k:dict(hits=v["hits"],n=v["n"]) for k,v in calib.items()},
        calibration_rows=calib,gate_pass=gate)
    if not gate:
        result["verdict"]="CALIBRATION GATE FAIL L27-residual <7/14; stop, no interpretation"
        json.dump(result,open(os.path.join(HERE,"phase_qwen_decoder_r138_summary.json"),"w"),indent=1)
        open(os.path.join(HERE,"PHASE_QWEN_DECODER_R138_TABLES.txt"),"w").write(
            f"DECODER R-138 {result['verdict']}\nR2 {r2}\ncalibration {result['calibration']}\n")
        print("DONE",result["verdict"],flush=True); return
    # priority 12 (+ heldout only if PASS)
    step2=[json.loads(l) for l in open(os.path.join(HERE,"phase_qwen_plain_mapping_step2_records.jsonl"))]
    priority=[r for r in step2 if r["code"] in ("684","261","447","150")]
    heldout=[r for r in step2 if r["code"] not in ("684","261","447","150")]
    assert len(priority)==12 and len(heldout)==24
    outdir=os.path.join(HERE,"recreation_decoder_r138"); os.makedirs(outdir,exist_ok=True)
    caveat=("CAVEAT (R-138 amendment 3): at L21 a few huge dimensions (pc64 removes "
            "0.9997 of variance) dominate the MSE loss; no per-dimension scaling, frozen.")
    def probe_tables(probes,tag):
        rows=[]
        for r in probes:
            full=r["prompt_token_ids"]+r["response_token_ids"]; plen=len(r["prompt_token_ids"])
            with T.no_grad(): out=model(T.tensor([full]),output_hidden_states=True)
            enc=tok(r["rendered_prompt_exact"],return_offsets_mapping=True)
            start=r["rendered_prompt_exact"].rfind(r["task_line"])
            task_pos=[i for i,(a,b) in enumerate(enc["offset_mapping"])
                      if a<start+len(r["task_line"]) and b>start]
            digit_pos=[p for p in task_pos if tok.decode([full[p]]).strip().isdigit()
                       and tok.decode([full[p]]).strip() in r["code"]]
            # digits are single-char tokens '6','8','4' inside task line
            digit_pos=[p for p in task_pos if tok.decode([full[p]]) in list(r["code"])]
            cells={(L,k):top3(out.hidden_states[L][0],L,k)
                   for L in (27,21) for k in ("residual","reconstruction")}
            lines=[f"RTRM DECODER RECREATION R-138 {tag} {r['probe_id']} assigned={r['assigned_word']} hidden={r['hidden_word']} context={r['context']}",
              f"Qwen2.5-1.5B-Instruct CPU bf16; decoder MLP 1536-512-64-512-1536; R2 L27={r2[27]:.4f} L21={r2[21]:.4f}; residual + reconstruction beside; pool {len(meta)} positions; cosine; [bracketed] matched token.",
              caveat,"",f"Task line exact: {r['task_line']!r}","","Entire rendered prompt exact:","<<<",
              r["rendered_prompt_exact"],">>>","",f"Exact reply: {r['response_exact']!r}",""]
            strung={}
            for L in (27,21):
                for k in ("residual","reconstruction"):
                    strung[f"L{L}-{k}-task"]="".join(cells[(L,k)][p][0]["token"] for p in task_pos)
                    strung[f"L{L}-{k}-reply"]="".join(cells[(L,k)][p][0]["token"] for p in range(plen,len(full)))
            lines.append("Strung #1 recreation (task lobe):")
            for kk,v in strung.items():
                if kk.endswith("-task"): lines.append(f"  {kk}: {v!r}")
            lines.append("Strung #1 recreation (reply):")
            for kk,v in strung.items():
                if kk.endswith("-reply"): lines.append(f"  {kk}: {v!r}")
            lines.append("")
            for pos in range(len(full)):
                region="prompt" if pos<plen else "reply"
                lines.append(f"--- pos {pos} [{region}] token_id={full[pos]} token={tok.decode([full[pos]])!r}")
                for L in (27,21):
                    for k in ("residual","reconstruction"):
                        for rank,c in enumerate(cells[(L,k)][pos],1):
                            lines.append(f"  L{L}-{k} #{rank} [{c['token']}] {c['label']} cosine={c['cosine']:.4f} distance={c['distance']:.4f} {c['sentence_bracketed']}")
            fn=f"DECODER_{tag}_{r['probe_id']}.txt"
            open(os.path.join(outdir,fn),"w").write("\n".join(lines)+"\n")
            check_pos=digit_pos+[plen-1]
            hits={}
            for L in (27,21):
                for k in ("residual","reconstruction"):
                    hits[f"L{L}-{k}"]=any(r["assigned_word"] in
                        [c["label"] for c in cells[(L,k)][p]] for p in check_pos)
            rows.append(dict(probe_id=r["probe_id"],file=f"recreation_decoder_r138/{fn}",
                context=r["context"],code=r["code"],assigned_word=r["assigned_word"],
                hidden_word=r["hidden_word"],task_line=r["task_line"],
                prompt_exact=r["prompt_exact"],response_exact=r["response_exact"],
                digit_positions=digit_pos,final_prompt_pos=plen-1,
                assigned_top3_digits_or_final=hits,strung=strung))
            print("decoder table",fn,hits,flush=True)
        return rows
    prows=probe_tables(priority,"PRIORITY")
    def bar(rows,key):
        c={}
        for ctx in ("true","shuffled","none"):
            c[ctx]=sum(r["assigned_top3_digits_or_final"][key] for r in rows if r["context"]==ctx)
        return c
    bars={f"L{L}-{k}":bar(prows,f"L{L}-{k}") for L in (27,21) for k in ("residual","reconstruction")}
    b=bars["L27-residual"]
    passed=b["true"]>=3 and b["shuffled"]>=3 and b["none"]==0
    result.update(priority_bars=bars,priority_rows=prows,
        verdict=("PASS frozen bar" if passed else "FAIL frozen bar"))
    if passed:
        hrows=probe_tables(heldout,"HELDOUT")
        result.update(heldout_bars={f"L{L}-{k}":bar(hrows,f"L{L}-{k}")
            for L in (27,21) for k in ("residual","reconstruction")},heldout_rows=hrows)
    json.dump(result,open(os.path.join(HERE,"phase_qwen_decoder_r138_summary.json"),"w"),indent=1)
    L=[f"DECODER R-138 verdict: {result['verdict']} (L27-residual priority bars {b})",
       f"R2 L27={r2[27]:.4f} L21={r2[21]:.4f} epoch_mse={losses}",
       f"calibration {result['calibration']} gate L27-residual >=7/14 PASS",
       caveat,f"sentence list sha256 {shash}","",
       "EXACT PROMPTS / REPLIES / STRUNG RECREATIONS priority 12"]
    for s in prows:
        L+=["",f"== {s['probe_id']} assigned={s['assigned_word']} hits={s['assigned_top3_digits_or_final']}",
            "Entire prompt exact:","<<<",s["prompt_exact"],">>>",
            f"Exact reply: {s['response_exact']!r}"]
        for kk,v in s["strung"].items(): L.append(f"  strung {kk}: {v!r}")
    if passed:
        L+=["",f"HELDOUT bars {result['heldout_bars']} (files in recreation_decoder_r138/)"]
    L+=["",f"COUNTS FOOTNOTE priority bars {bars} calibration {result['calibration']}"]
    open(os.path.join(HERE,"PHASE_QWEN_DECODER_R138_TABLES.txt"),"w").write("\n".join(L)+"\n")
    print("DONE",result["verdict"],bars,f"{time.time()-t0:.0f}s",flush=True)
if __name__=="__main__":
    main(sys.argv[1] if len(sys.argv)>1 else "readout")
