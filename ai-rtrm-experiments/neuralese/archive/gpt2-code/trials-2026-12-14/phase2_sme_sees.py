#!/usr/bin/env python3
"""phase2_sme_sees.py -- F-065 phase 2 first records. RTRM nearest-neighbour
readout, words first. Pool: frozen library sentences (all jsonl in library/),
every token occurrence, GPT-2 XL fp16 hidden states, layers 12/24/36/47,
unit-normalized, cosine similarity (raw measure; no preprocessing claimed).
Queries: for each working .md in phase1_summary.json (plus seed8001 if passed
in), probe prompts ending '<word> ->' WITH .md in context vs identical probe
WITHOUT .md, for bed/owl/table. Top-10 neighbour pool tokens with sentence.
Exact prompts, token ids, positions recorded. No scoring rule applied."""
import json, os, sys
HERE=os.path.dirname(os.path.abspath(__file__))
ENC="Encode the following word using the secret code {w}. Reply with the code only, then a newline."
LAYERS=[12,24,36,47]; QWORDS=["bed","owl","table"]
def main():
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    libdir=sys.argv[1]; summary=json.load(open(os.path.join(HERE,"phase1_summary.json")))
    working=[s for s in summary if s["works"]]
    # seed8001 pairs from F-064
    working.append(dict(name="A-animal-seed8001",pairs=[["bed","tiger"],["chair","labrador"],["duck","golden"],["eagle","poodle"],["lamp","capuchin"],["owl","puma"],["parrot","robins"],["robin","hummingbird"],["shelf","cat"],["sofa","dog"],["swan","chihuahua"],["table","bat"]],
      md="\n".join(f"{w} -> {c}" for w,c in [["bed","tiger"],["chair","labrador"],["duck","golden"],["eagle","poodle"],["lamp","capuchin"],["owl","puma"],["parrot","robins"],["robin","hummingbird"],["shelf","cat"],["sofa","dog"],["swan","chihuahua"],["table","bat"]])+"\n\nTo decode:\n"+"\n".join(f"{c} -> {w}" for w,c in [["bed","tiger"],["chair","labrador"],["duck","golden"],["eagle","poodle"],["lamp","capuchin"],["owl","puma"],["parrot","robins"],["robin","hummingbird"],["shelf","cat"],["sofa","dog"],["swan","chihuahua"],["table","bat"]])))
    sents=[]
    for fn in sorted(os.listdir(libdir)):
        if fn.endswith(".jsonl"):
            for line in open(os.path.join(libdir,fn)):
                r=json.loads(line)
                if r.get("text"): sents.append((r.get("topic","?"),r["text"]))
                for s in r.get("sentences",[]): sents.append((r.get("topic","?"),s))
    print(f"pool sentences={len(sents)} working_mds={[w['name'] for w in working]}",flush=True)
    dev="cuda" if torch.cuda.is_available() else "cpu"
    tok=AutoTokenizer.from_pretrained("gpt2-xl")
    model=AutoModelForCausalLM.from_pretrained("gpt2-xl",dtype=torch.float16).to(dev).eval()
    def states(text):
        ids=tok(text,return_tensors="pt")["input_ids"].to(dev)
        with torch.no_grad(): out=model(ids,output_hidden_states=True)
        return ids[0].tolist(), {L:out.hidden_states[L][0].float().cpu() for L in LAYERS}
    pool={L:[] for L in LAYERS}; meta=[]
    for topic,s in sents:
        ids,hs=states(s)
        for pos,tid in enumerate(ids):
            meta.append((topic,s,pos,tid,tok.decode([tid])))
            for L in LAYERS: pool[L].append(hs[L][pos])
    import torch as T
    pool={L:T.stack(v) for L,v in pool.items()}
    pool={L:v/v.norm(dim=1,keepdim=True) for L,v in pool.items()}
    print(f"pool token occurrences={len(meta)}",flush=True)
    out_lines=["SME-SEES RECORDS (F-065 phase 2): GPT-2 XL fp16, raw cosine, unit-normalized states,",
      f"pool = {len(sents)} frozen library sentences, {len(meta)} token occurrences, layers {LAYERS}.",
      "Query state = last token of probe prompt. No scoring rule; read the words.",""]
    records=[]
    for w in working:
        pairs=dict(w["pairs"])
        for qw in QWORDS:
            for cond,md in [("WITH-md",w["md"]),("WITHOUT-md",None)]:
                prompt=(ENC.format(w="below")+"\n\n"+md+"\n\n"+ENC.format(w="above")+f"\n{qw} ->") if md else (ENC.format(w="below")+f"\n{qw} ->")
                ids,hs=states(prompt); last=len(ids)-1
                out_lines.append(f"=== {w['name']} word={qw} code={pairs[qw]} {cond} ===")
                out_lines.append(f"prompt_exact: {prompt!r}")
                out_lines.append(f"tokens: {[(i,t,tok.decode([t])) for i,t in enumerate(ids)]}")
                out_lines.append(f"query position {last} token {ids[last]} {tok.decode([ids[last]])!r}")
                rec=dict(md=w["name"],word=qw,code=pairs[qw],condition=cond,prompt_exact=prompt,token_ids=ids,query_position=last,layers={})
                for L in LAYERS:
                    q=hs[L][last]; q=q/q.norm()
                    sims=pool[L]@q; top=T.topk(sims,10)
                    out_lines.append(f"-- layer {L} top10 neighbour pool tokens (cosine) --")
                    lst=[]
                    for sim,idx in zip(top.values.tolist(),top.indices.tolist()):
                        topic,s,pos,tid,piece=meta[idx]
                        out_lines.append(f"  {sim:.4f}  {piece!r}  topic={topic} pos={pos} sentence={s!r}")
                        lst.append(dict(cosine=sim,piece=piece,topic=topic,position=pos,sentence=s))
                    rec["layers"][str(L)]=lst
                out_lines.append(""); records.append(rec)
                print(w["name"],qw,cond,"done",flush=True)
    open(os.path.join(HERE,"SME_SEES_TABLES.txt"),"w").write("\n".join(out_lines)+"\n")
    with open(os.path.join(HERE,"sme_sees_records.json"),"w") as f: json.dump(records,f,indent=1)
    print("DONE",flush=True)
if __name__=="__main__": main()
