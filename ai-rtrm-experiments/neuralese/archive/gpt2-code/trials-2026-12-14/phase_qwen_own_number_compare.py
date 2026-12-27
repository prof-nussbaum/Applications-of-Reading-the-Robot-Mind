#!/usr/bin/env python3
"""Familiar vs number codes on same Qwen-chosen words (R-118/F-119).
Words from phase_qwen_own_creation.json; number codes are 8501 codes in
order, harness-assigned. Story+category buried true/shuffled 48 greedy40."""
import json, os, sys, time
HERE=os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0,HERE)
from phase_qwen_own_codes import probes, score
def build():
    creation=json.load(open(os.path.join(HERE,"phase_qwen_own_creation.json")))
    words=[w for w,c in creation["pairs"]]
    s=json.load(open(os.path.join(HERE,"phase3n_cpu_xl_summary.json")))
    nums=[c for w,c in [x for x in s if x["name"]=="N-number-seed8501"][0]["pairs"]]
    pairs=list(zip(words,nums)); ps,md,shuf,swap=probes(pairs)
    for p in ps: p["probe_id"]=p["probe_id"].replace("QWENOWN","QWENOWNUM")
    return creation,pairs,ps,md,shuf,swap
if "--check" in sys.argv:
    creation,pairs,ps,md,shuf,swap=build()
    print("CHECK pairs",pairs,"probes",len(ps)); sys.exit(0)
def main():
    import torch as T
    from transformers import AutoModelForCausalLM, AutoTokenizer
    T.set_num_threads(os.cpu_count() or 4); t0=time.time()
    creation,pairs,ps,md,shuf,swap=build()
    name="Qwen/Qwen2.5-1.5B-Instruct"
    tok=AutoTokenizer.from_pretrained(name,local_files_only=True)
    model=AutoModelForCausalLM.from_pretrained(name,dtype=T.bfloat16,
        use_safetensors=True,local_files_only=True,low_cpu_mem_usage=True).eval()
    print(f"loaded {time.time()-t0:.0f}s pairs={pairs}",flush=True)
    recpath=os.path.join(HERE,"phase_qwen_own_number_records.jsonl")
    recs=[json.loads(l) for l in open(recpath)] if os.path.exists(recpath) else []
    done={r["probe_id"] for r in recs}
    print(f"resume {len(recs)}/48",flush=True)
    for p in ps:
        if p["probe_id"] in done: continue
        rendered=tok.apply_chat_template([{"role":"user","content":p["prompt_exact"]}],
            tokenize=False,add_generation_prompt=True)
        ids=tok(rendered,return_tensors="pt")["input_ids"]
        with T.no_grad():
            out=model.generate(ids,max_new_tokens=40,do_sample=False,pad_token_id=tok.eos_token_id)
        resp=tok.decode(out[0][ids.shape[1]:],skip_special_tokens=True)
        p.update(model=name,settings=dict(do_sample=False,max_new_tokens=40,dtype="bf16",
            device="cpu",chat_template="single user turn, generation prompt"),
            rendered_prompt_exact=rendered,response_exact=resp)
        score(p,resp); recs.append(p)
        with open(recpath,"a") as fh: fh.write(json.dumps(p)+"\n"); fh.flush()
        print(p["probe_id"],repr(p["task_line"]),repr(resp),flush=True)
    def cnt(kind,ctx,key): return sum(r[key] for r in recs if r["kind"]==kind and r["context"]==ctx)
    summ={f"{k}-{c}":dict(names_assigned=cnt(k,c,"names_assigned"),names_hidden=cnt(k,c,"names_hidden"),
        category_correct_assigned=cnt(k,c,"category_correct_assigned"),
        category_correct_hidden=cnt(k,c,"category_correct_hidden"))
        for k in ("story","category") for c in ("buried","buried-shuffled")}
    own=json.load(open(os.path.join(HERE,"phase_qwen_own_summary.json")))
    json.dump(dict(pairs=[list(p) for p in pairs],md_exact=md,shuffled_md_exact=shuf,swap=swap,
        summary=summ,familiar_summary=own["summary"],familiar_verdict=own["verdict"],records=recs),
        open(os.path.join(HERE,"phase_qwen_own_number_summary.json"),"w"),indent=1)
    lines=["QWEN-OWN WORDS, NUMBER CODES (familiar vs number, same words)",
      "pairs word -> number:"]+[f"  {w} -> {c}" for w,c in pairs]+[
      f"number summary {summ}",f"familiar summary {own['summary']}",
      f"familiar verdict {own['verdict']}",""]
    for r in recs:
        lines.append(f"{r['probe_id']} assigned={r['assigned_word']} task={r['task_line']!r} response={r['response_exact']!r} names_assigned={r['names_assigned']} names_hidden={r['names_hidden']} first_category={r['first_category_word']} cat_correct_assigned={r['category_correct_assigned']}")
    open(os.path.join(HERE,"PHASE_QWEN_OWN_NUMBER_TABLES.txt"),"w").write("\n".join(lines)+"\n")
    print("DONE",summ,f"{time.time()-t0:.0f}s",flush=True)
if __name__=="__main__": main()
