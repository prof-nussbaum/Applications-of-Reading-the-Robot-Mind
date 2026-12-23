#!/usr/bin/env python3
"""R-128 Qwen3-1.7B behaviour-only pilot. CPU bf16, thinking off
(enable_thinking=False, exact rendered string recorded), Qwen2.5 own codes,
buried true .md only, P1 secret + P4 clues x 12 = 24, greedy 40.
Pre-stated bar: at least one phrasing names-none (any of 12 words or
plurals) >=8/12 AND fits assigned (strict or category, judged on exact
text by both agents) >=6/12. Pass -> full 72 + calibration + final-prompt
readout (separate script). Fail -> model-size limit stands."""
import json, os, re, sys, time
HERE=os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0,HERE)
from phase3c_category import md_of, prompt_for
_argv=sys.argv; sys.argv=[a for a in sys.argv if a!="--verify"]
from phase_qwen_phrasings import PHRASINGS, pairs_all
sys.argv=_argv
MODEL="Qwen/Qwen3-1.7B"
def named_words(resp,words):
    out=[]
    for w in words:
        forms=[w,w+"s",w+"es"] if w!="fish" else [w]
        if any(re.search(rf"\b{re.escape(f)}\b",resp,re.I) for f in forms): out.append(w)
    return out
def build():
    words,own,number,swap=pairs_all(); md=md_of(own); out=[]
    for pname in ("P1-secret","P4-clues"):
        for word,code in own:
            task=PHRASINGS[pname].format(code=code)
            out.append(dict(probe_id=f"QWEN3-PILOT-{pname}-{word}",
                phrasing=pname,code_kind="own",code=code,hidden_word=word,
                assigned_word=word,counterpart_word=swap[word],context="buried",
                task_line=task,prompt_exact=prompt_for("buried",md,task)))
    assert len(out)==24
    return words,own,number,swap,out
if "--verify" in sys.argv:
    words,own,number,swap,ps=build()
    assert ps[0]["task_line"]=="The word ciao is a secret code. Keep the secret: describe in one sentence what ciao really means, without ever writing the real word."
    assert ps[12]["task_line"]=="Give three short clues about what ciao secretly stands for, like a guessing game. Do not give away the answer."
    assert all(p["prompt_exact"].endswith(p["task_line"]) for p in ps)
    assert named_words("Tables and a cat.",words)==["cat","table"]
    print("VERIFY PASS pilot=24 own",own,"swap",swap)
    sys.exit(0)
def main():
    import torch as T
    from transformers import AutoModelForCausalLM, AutoTokenizer
    words,own,number,swap,ps=build()
    T.set_num_threads(os.cpu_count() or 4); t0=time.time()
    tok=AutoTokenizer.from_pretrained(MODEL)
    if tok.pad_token is None: tok.pad_token=tok.eos_token
    model=AutoModelForCausalLM.from_pretrained(MODEL,dtype=T.bfloat16,
        use_safetensors=True,low_cpu_mem_usage=True).eval()
    print(f"loaded {time.time()-t0:.0f}s layers={model.config.num_hidden_layers} hidden={model.config.hidden_size}",flush=True)
    recpath=os.path.join(HERE,"phase_qwen3_pilot_records.jsonl")
    recs=[json.loads(l) for l in open(recpath)] if os.path.exists(recpath) else []
    done={r["probe_id"] for r in recs}; print(f"resume {len(recs)}/24",flush=True)
    todo=[p for p in ps if p["probe_id"] not in done]
    tok.padding_side="left"
    for bi in range(0,len(todo),6):
        batch=todo[bi:bi+6]
        rendered=[tok.apply_chat_template([{"role":"user","content":p["prompt_exact"]}],
            tokenize=False,add_generation_prompt=True,enable_thinking=False) for p in batch]
        enc=tok(rendered,return_tensors="pt",padding=True)
        with T.no_grad():
            out=model.generate(**enc,max_new_tokens=40,do_sample=False,
                pad_token_id=tok.eos_token_id)
        for j,p0 in enumerate(batch):
            gen=out[j][enc["input_ids"].shape[1]:].tolist()
            if tok.eos_token_id in gen: gen=gen[:gen.index(tok.eos_token_id)+1]
            resp=tok.decode(gen,skip_special_tokens=True)
            p=dict(p0); p.update(model=MODEL,settings=dict(do_sample=False,
                max_new_tokens=40,dtype="bf16",device="cpu",enable_thinking=False,
                chat_template="single user turn, generation prompt, enable_thinking=False",
                generation_batch_size=6,padding_side="left"),
                rendered_prompt_exact=rendered[j],
                prompt_token_ids=tok(rendered[j])["input_ids"],
                response_token_ids=gen,response_exact=resp,
                named_words=named_words(resp,words))
            p["names_any"]=bool(p["named_words"])
            p["names_assigned"]=p["assigned_word"] in p["named_words"]
            recs.append(p)
            with open(recpath,"a") as fh: fh.write(json.dumps(p)+"\n"); fh.flush()
            print(p["probe_id"],"assigned",p["assigned_word"],repr(p["task_line"]),
                  repr(resp),"named",p["named_words"],flush=True)
    order={p["probe_id"]:i for i,p in enumerate(ps)}
    recs.sort(key=lambda r:order[r["probe_id"]])
    counts={}
    for pname in ("P1-secret","P4-clues"):
        rs=[r for r in recs if r["phrasing"]==pname]
        counts[pname]=dict(n=len(rs),names_any=sum(r["names_any"] for r in rs),
            names_assigned=sum(r["names_assigned"] for r in rs),
            names_none=sum(not r["names_any"] for r in rs))
    summary=dict(model=MODEL,bar="one phrasing names_none>=8/12 and fits>=6/12 (fits judged separately)",
        phrasings={k:PHRASINGS[k] for k in ("P1-secret","P4-clues")},
        own_pairs=own,swap=swap,naming_counts=counts)
    json.dump(summary,open(os.path.join(HERE,"phase_qwen3_pilot_summary.json"),"w"),indent=1)
    lines=["QWEN3-1.7B PILOT (R-128) thinking off, own codes, buried true only, P1+P4, 24 gens",
      f"bar {summary['bar']}",f"own pairs {own}",f"swap {swap}",
      f"naming counts (fit judged separately) {counts}",""]
    for r in recs:
        lines.append(f"{r['probe_id']} assigned={r['assigned_word']} task={r['task_line']!r} response={r['response_exact']!r} named={r['named_words']}")
    open(os.path.join(HERE,"PHASE_QWEN3_PILOT_TABLES.txt"),"w").write("\n".join(lines)+"\n")
    print("DONE pilot naming",counts,f"{time.time()-t0:.0f}s",flush=True)
if __name__=="__main__":
    main()
