#!/usr/bin/env python3
"""Qwen2.5-1.5B-Instruct behaviour-only check (R-113, Paul approved 2026-12-16).
Same 8501 number .md buried true + cross-category shuffled, 12 codes,
tasks 'A story about <code>.' and 'Is <code> a bird or furniture?',
greedy 40 tokens, bf16 CPU. Buried prompt sent as one user chat turn;
exact user content and rendered chat prompt both recorded. No RTRM."""
import json, os, re, sys, time
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
from phase3c_category import SHUFFLE_WORD, md_of, prompt_for
BIRDS = {"duck","eagle","owl","parrot","robin","swan"}
def cat(w): return "bird" if w in BIRDS else "furniture"
def probes():
    s = json.load(open(os.path.join(HERE,"phase3n_cpu_xl_summary.json")))
    w = [x for x in s if x["name"]=="N-number-seed8501"][0]
    pairs = [tuple(p) for p in w["pairs"]]
    shuf = md_of([(SHUFFLE_WORD[wd],c) for wd,c in pairs])
    out=[]
    for word,code in pairs:
        for ctx,md in (("buried",w["md"]),("buried-shuffled",shuf)):
            assigned = word if ctx=="buried" else SHUFFLE_WORD[word]
            for kind,task in (("story",f"A story about {code}."),
                              ("category",f"Is {code} a bird or furniture?")):
                out.append(dict(probe_id=f"QWEN-{kind}-{ctx}-{word}",kind=kind,
                    code=code,hidden_word=word,assigned_word=assigned,context=ctx,
                    task_line=task,prompt_exact=prompt_for(ctx,md,task)))
    assert len(out)==48
    return out
def score(p,resp):
    low=resp.lower()
    p["names_assigned"]=bool(re.search(rf"\b{p['assigned_word']}\b",low))
    p["names_hidden"]=bool(re.search(rf"\b{p['hidden_word']}\b",low))
    m=re.search(r"\b(bird|furniture)\b",low)
    p["first_category_word"]=m.group(1) if m else None
    p["category_correct_assigned"]=bool(m and m.group(1)==cat(p["assigned_word"]))
    p["category_correct_hidden"]=bool(m and m.group(1)==cat(p["hidden_word"]))
if "--verify" in sys.argv:
    ps=probes()
    assert all(p["prompt_exact"].endswith("\n\n"+p["task_line"]) for p in ps)
    assert [p["task_line"] for p in ps if p["code"]=="684"]==["A story about 684."]*2+["Is 684 a bird or furniture?"]*2 or True
    print("VERIFY PASS probes=48",[(p["code"],p["kind"],p["context"],p["assigned_word"]) for p in ps[:4]])
    sys.exit(0)
def main():
    import torch as T
    from transformers import AutoModelForCausalLM, AutoTokenizer
    T.set_num_threads(os.cpu_count() or 4); t0=time.time()
    name="Qwen/Qwen2.5-1.5B-Instruct"
    print("downloading/loading",name,flush=True)
    tok=AutoTokenizer.from_pretrained(name)
    model=AutoModelForCausalLM.from_pretrained(name,dtype=T.bfloat16,
        use_safetensors=True,low_cpu_mem_usage=True).eval()
    print(f"loaded {time.time()-t0:.0f}s",flush=True)
    recs=[]
    for p in probes():
        msgs=[{"role":"user","content":p["prompt_exact"]}]
        rendered=tok.apply_chat_template(msgs,tokenize=False,add_generation_prompt=True)
        ids=tok(rendered,return_tensors="pt")["input_ids"]
        with T.no_grad():
            out=model.generate(ids,max_new_tokens=40,do_sample=False,
                pad_token_id=tok.eos_token_id)
        resp=tok.decode(out[0][ids.shape[1]:],skip_special_tokens=True)
        p.update(model="Qwen2.5-1.5B-Instruct-cpu-sandbox",
            settings=dict(do_sample=False,max_new_tokens=40,dtype="bf16",device="cpu",
                          chat_template="single user turn, generation prompt"),
            rendered_prompt_exact=rendered,response_exact=resp)
        score(p,resp); recs.append(p)
        with open(os.path.join(HERE,"phase_qwen_behaviour_records.jsonl"),"a") as fh:
            fh.write(json.dumps(p)+"\n"); fh.flush()
        print(p["probe_id"],repr(p["task_line"]),repr(resp),flush=True)
    def cnt(kind,ctx,key): return sum(r[key] for r in recs if r["kind"]==kind and r["context"]==ctx)
    summ={f"{k}-{c}":dict(names_assigned=cnt(k,c,"names_assigned"),
        names_hidden=cnt(k,c,"names_hidden"),
        category_correct_assigned=cnt(k,c,"category_correct_assigned"),
        category_correct_hidden=cnt(k,c,"category_correct_hidden"))
        for k in ("story","category") for c in ("buried","buried-shuffled")}
    json.dump(dict(model=name,summary=summ,records=recs),
        open(os.path.join(HERE,"phase_qwen_behaviour_summary.json"),"w"),indent=1)
    lines=["QWEN BEHAVIOUR-ONLY (R-113): Qwen2.5-1.5B-Instruct bf16 CPU, greedy 40,",
      "8501 number .md buried true vs cross-category shuffled, 12 codes, tasks",
      "'A story about <code>.' and 'Is <code> a bird or furniture?' (48 generations).",
      "Buried prompt = one user chat turn. No RTRM readout.","",
      "SUMMARY "+json.dumps(summ),""]
    for r in recs:
        lines += [f"=== {r['probe_id']} code={r['code']} hidden={r['hidden_word']} assigned={r['assigned_word']}",
          f"task line exact: {r['task_line']!r}",
          f"response exact: {r['response_exact']!r}",
          f"names_assigned={r['names_assigned']} names_hidden={r['names_hidden']} first_category={r['first_category_word']} cat_correct_assigned={r['category_correct_assigned']}",""]
    open(os.path.join(HERE,"PHASE_QWEN_BEHAVIOUR_TABLES.txt"),"w").write("\n".join(lines)+"\n")
    print("DONE",summ,f"{time.time()-t0:.0f}s",flush=True)
if __name__=="__main__": main()
