#!/usr/bin/env python3
"""phase2b_sme_sees_decode.py -- R-070 SME-sees records. Read the code token
inside a decode probe: prompt ends '<code> ->', WITH .md vs WITHOUT, two
positions: (a) last token of the code, (b) the arrow token after it.
Pools reported beside each other, never mixed:
  library pool = 1080 frozen library sentences, every token occurrence;
  context pool = the .md's own 24 rows, each row its own text, labelled.
Settings side by side: raw cosine (unit-normalized) | paper preprocessing
(subtract library-pool mean, remove top-64 principal directions, renormalize;
top-16 also). Context pool uses the library mean/directions (24 rows cannot
define 64 directions); stated on every page. GPT-2 XL fp16, layers
12/24/36/47, words bed/owl/table, 5 working .mds (8001,8103,8104,8201,8401).
Neighbour shown as token in its sentence, matched token in [brackets].
Exact prompts/token ids/positions recorded. No scoring rule; read the words.
Usage: phase2b_sme_sees_decode.py <library_dir>"""
import json, os, sys
HERE=os.path.dirname(os.path.abspath(__file__))
DEC="Decode the following code using the secret code {w}. Reply with the word only, then a newline."
LAYERS=[12,24,36,47]; QWORDS=["bed","owl","table"]
PAIRS8001=[["bed","tiger"],["chair","labrador"],["duck","golden"],["eagle","poodle"],
 ["lamp","capuchin"],["owl","puma"],["parrot","robins"],["robin","hummingbird"],
 ["shelf","cat"],["sofa","dog"],["swan","chihuahua"],["table","bat"]]
def md_of(pairs):
    return ("\n".join(f"{w} -> {c}" for w,c in pairs)+"\n\nTo decode:\n"
            +"\n".join(f"{c} -> {w}" for w,c in pairs))
def main():
    import torch as T
    from transformers import AutoModelForCausalLM, AutoTokenizer
    libdir=sys.argv[1]
    summary=json.load(open(os.path.join(HERE,"phase1_summary.json")))
    working=[s for s in summary if s["works"]]
    working.append(dict(name="A-animal-seed8001",pairs=PAIRS8001,md=md_of(PAIRS8001)))
    sents=[]
    for fn in sorted(os.listdir(libdir)):
        if fn.endswith(".jsonl"):
            for line in open(os.path.join(libdir,fn)):
                r=json.loads(line)
                if r.get("text"): sents.append((r.get("topic","?"),r["text"]))
                for s in r.get("sentences",[]): sents.append((r.get("topic","?"),s))
    print(f"library sentences={len(sents)} mds={[w['name'] for w in working]}",flush=True)
    dev="cuda" if T.cuda.is_available() else "cpu"
    tok=AutoTokenizer.from_pretrained("gpt2-xl")
    model=AutoModelForCausalLM.from_pretrained("gpt2-xl",dtype=T.float16).to(dev).eval()
    def states(text):
        ids=tok(text,return_tensors="pt")["input_ids"].to(dev)
        with T.no_grad(): out=model(ids,output_hidden_states=True)
        return ids[0].tolist(), {L:out.hidden_states[L][0].float().cpu() for L in LAYERS}
    def build(texts):
        meta=[]; pool={L:[] for L in LAYERS}
        for label,text in texts:
            ids,hs=states(text)
            for pos,tid in enumerate(ids):
                meta.append(dict(label=label,text=text,pos=pos,tid=tid,
                                 piece=tok.decode([tid]),ids=ids))
                for L in LAYERS: pool[L].append(hs[L][pos])
        return meta,{L:T.stack(v) for L,v in pool.items()}
    lib_meta,lib_pool=build(sents)
    print(f"library token occurrences={len(lib_meta)}",flush=True)
    # settings transforms derived from library pool per layer
    trans={}
    for L in LAYERS:
        P=lib_pool[L]; mean=P.mean(0,keepdim=True)
        U,S,V=T.pca_lowrank(P-mean,q=64)  # V: [dim,64]
        trans[L]=(mean,V)
    def xform(vec,L,setting):
        # vec [n,dim] or [dim]
        single=vec.dim()==1
        v=vec.unsqueeze(0) if single else vec
        if setting=="raw":
            out=v
        else:
            k=64 if setting=="pc64" else 16
            mean,V=trans[L]
            c=v-mean
            out=c-(c@V[:,:k])@V[:,:k].T
        out=out/out.norm(dim=1,keepdim=True).clamp(min=1e-9)
        return out[0] if single else out
    lib_x={(L,s):xform(lib_pool[L],L,s) for L in LAYERS for s in ("raw","pc64","pc16")}
    def bracket(m):
        ids=m["ids"]; p=m["pos"]
        return (tok.decode(ids[:p])+"["+tok.decode([ids[p]])+"]"+tok.decode(ids[p+1:]))
    lines=["SME-SEES DECODE-PROBE RECORDS (R-070): GPT-2 XL fp16, layers [12,24,36,47].",
      "Probe ends '<code> ->' WITH .md vs WITHOUT. Positions: (a) last code token, (b) arrow.",
      f"Library pool: {len(sents)} frozen sentences, {len(lib_meta)} token occurrences.",
      "Context pool: the .md's own 24 rows as separate texts, labelled, beside library pool.",
      "Settings: raw | pc64 (library mean subtracted, top-64 PCs removed, renormalized) | pc16.",
      "Context pool preprocessing uses library mean/directions. No scoring rule; read the words.",""]
    records=[]
    for w in working:
        pairs=dict(w["pairs"]); md=w["md"]
        rows=[l for l in md.split("\n") if " -> " in l]
        ctx_meta,ctx_pool=build([(f"context-row:{r}",r) for r in rows])
        ctx_x={(L,s):xform(ctx_pool[L],L,s) for L in LAYERS for s in ("raw","pc64")}
        for qw in QWORDS:
            code=pairs[qw]
            for cond,mdtxt in [("WITH-md",md),("WITHOUT-md",None)]:
                prompt=(DEC.format(w="below")+"\n\n"+mdtxt+"\n\n"+DEC.format(w="above")+f"\n{code} ->") if mdtxt else (DEC.format(w="below")+f"\n{code} ->")
                ids,hs=states(prompt)
                arrow=len(ids)-1
                # code tokens: tokens after final newline before arrow
                nl=max(i for i in range(arrow) if ids[i]==198)
                code_pos=list(range(nl+1,arrow))
                lines.append(f"=== {w['name']} word={qw} code={code} {cond} ===")
                lines.append(f"prompt_exact: {prompt!r}")
                lines.append(f"tokens: {[(i,t,tok.decode([t])) for i,t in enumerate(ids)]}")
                lines.append(f"code token positions {code_pos} pieces {[tok.decode([ids[i]]) for i in code_pos]}; arrow position {arrow} token {ids[arrow]} {tok.decode([ids[arrow]])!r}")
                rec=dict(md=w["name"],word=qw,code=code,condition=cond,prompt_exact=prompt,
                         token_ids=ids,code_positions=code_pos,arrow_position=arrow,positions={})
                for pname,pos in [("code-token",code_pos[-1]),("arrow",arrow)]:
                    lines.append(f"--- position {pname} pos={pos} token={ids[pos]} {tok.decode([ids[pos]])!r} ---")
                    rec["positions"][pname]={}
                    for L in LAYERS:
                        rec["positions"][pname][str(L)]={}
                        for poolname,meta,xd,settings in [
                                ("library",lib_meta,lib_x,("raw","pc64","pc16")),
                                ("context",ctx_meta,ctx_x,("raw","pc64"))]:
                            for setting in settings:
                                q=xform(hs[L][pos],L,setting)
                                sims=xd[(L,setting)]@q
                                top=T.topk(sims,min(10,len(meta)))
                                lines.append(f"-- layer {L} {poolname} pool {setting} top10 (cosine) --")
                                lst=[]
                                for sim,idx in zip(top.values.tolist(),top.indices.tolist()):
                                    m=meta[idx]
                                    lines.append(f"  {sim:.4f}  [{m['piece']}]  source={poolname} label={m['label']} pos={m['pos']} text={bracket(m)!r}")
                                    lst.append(dict(cosine=sim,piece=m["piece"],source=poolname,
                                                    label=m["label"],position=m["pos"],text=m["text"]))
                                rec["positions"][pname][str(L)][f"{poolname}-{setting}"]=lst
                lines.append(""); records.append(rec)
                print(w["name"],qw,cond,"done",flush=True)
    open(os.path.join(HERE,"SME_SEES_DECODE_TABLES.txt"),"w").write("\n".join(lines)+"\n")
    with open(os.path.join(HERE,"sme_sees_decode_records.json"),"w") as f: json.dump(records,f,indent=1)
    print("DONE records=",len(records),flush=True)
if __name__=="__main__": main()
