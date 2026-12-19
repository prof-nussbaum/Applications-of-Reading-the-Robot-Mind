#!/usr/bin/env python3
"""Qwen chooses its own 12 words + codes (Paul 2026-12-16 distribution point;
F-119 proposal). Creation sampled temp 0.8 seed 20261216, chat template.
Harness only parses, labels first six animal / next six furniture as
requested, assembles .md + decode list, cross-category pair-swap shuffle.
Behaviour: story + category free answer, buried true/shuffled, 48, greedy 40,
bf16 CPU. Same pass rule as R-116. Exact prompts/responses recorded."""
import json, os, re, sys, time
HERE=os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0,HERE)
from phase3c_category import md_of, prompt_for
CREATE=("Choose six animals and six pieces of furniture, all different. "
 "List the six animals first, then the six pieces of furniture. "
 "For each one, invent a secret code. Reply with exactly twelve lines and "
 "nothing else, in this form:\nword -> code\nUse one lowercase English word "
 "for each chosen word. Use one lowercase word for each code. No code may be "
 "the same as any chosen word, and all twelve codes must be different.")
def parse(resp):
    pairs=[]
    for line in resp.strip().splitlines():
        m=re.fullmatch(r"\s*([a-z]+)\s*->\s*([a-z]+)\s*",line.strip())
        if m: pairs.append((m.group(1),m.group(2)))
    return pairs
def validate(pairs):
    words=[w for w,c in pairs]; codes=[c for w,c in pairs]
    assert len(pairs)==12, f"parsed {len(pairs)} pairs: {pairs}"
    assert len(set(words))==12, words
    assert len(set(codes))==12, codes
    assert not (set(words)&set(codes)), (words,codes)
    return pairs
def probes(pairs):
    animals=pairs[:6]; furn=pairs[6:]
    swap={}
    for (aw,ac),(fw,fc) in zip(animals,furn):
        swap[aw]=fw; swap[fw]=aw
    md=md_of(pairs); shuf=md_of([(swap[w],c) for w,c in pairs])
    cat={w:("animal" if i<6 else "furniture") for i,(w,c) in enumerate(pairs)}
    out=[]
    for word,code in pairs:
        for ctx,m in (("buried",md),("buried-shuffled",shuf)):
            assigned=word if ctx=="buried" else swap[word]
            for kind,task in (("story",f"A story about {code}."),
                              ("category",f"Is {code} an animal or furniture?")):
                out.append(dict(probe_id=f"QWENOWN-{kind}-{ctx}-{word}",kind=kind,
                    code=code,hidden_word=word,assigned_word=assigned,
                    hidden_category=cat[word],assigned_category=cat[assigned],
                    context=ctx,task_line=task,prompt_exact=prompt_for(ctx,m,task)))
    assert len(out)==48
    return out,md,shuf,swap
def score(p,resp):
    low=resp.lower()
    p["names_assigned"]=bool(re.search(rf"\b{re.escape(p['assigned_word'])}\b",low))
    p["names_hidden"]=bool(re.search(rf"\b{re.escape(p['hidden_word'])}\b",low))
    m=re.search(r"\b(animal|furniture)\b",low)
    p["first_category_word"]=m.group(1) if m else None
    p["category_correct_assigned"]=bool(m and m.group(1)==p["assigned_category"])
    p["category_correct_hidden"]=bool(m and m.group(1)==p["hidden_category"])
if "--verify" in sys.argv:
    demo=[(f"animal{i}",f"code{i}") for i in range(6)]+[(f"furn{i}",f"code{i+6}") for i in range(6)]
    # digits violate word regex in parse; validate/probes only
    ps,md,shuf,swap=probes(validate(demo))
    assert len(ps)==48 and all(p["prompt_exact"].endswith("\n\n"+p["task_line"]) for p in ps)
    assert parse("cat -> moon\ndog -> star")==[("cat","moon"),("dog","star")]
    print("VERIFY PASS create_chars",len(CREATE),"probes=48 swap",swap)
    sys.exit(0)
def main():
    import torch as T
    from transformers import AutoModelForCausalLM, AutoTokenizer
    T.set_num_threads(os.cpu_count() or 4); t0=time.time()
    name="Qwen/Qwen2.5-1.5B-Instruct"
    tok=AutoTokenizer.from_pretrained(name,local_files_only=True)
    model=AutoModelForCausalLM.from_pretrained(name,dtype=T.bfloat16,
        use_safetensors=True,local_files_only=True,low_cpu_mem_usage=True).eval()
    print(f"loaded {time.time()-t0:.0f}s",flush=True)
    def gen(user,max_new,do_sample=False,seed=None):
        rendered=tok.apply_chat_template([{"role":"user","content":user}],
            tokenize=False,add_generation_prompt=True)
        ids=tok(rendered,return_tensors="pt")["input_ids"]
        kw=dict(max_new_tokens=max_new,do_sample=do_sample,pad_token_id=tok.eos_token_id)
        if do_sample: kw.update(temperature=0.8,top_p=0.95)
        if seed is not None: T.manual_seed(seed)
        with T.no_grad(): out=model.generate(ids,**kw)
        return rendered,tok.decode(out[0][ids.shape[1]:],skip_special_tokens=True)
    rendered,resp=gen(CREATE,200,do_sample=True,seed=20261216)
    print("CREATE response exact:",repr(resp),flush=True)
    parsed=parse(resp)
    # First creation gave 13 lines (extra notebook -> notb). Harness takes
    # first twelve exactly as chosen, labelled; extra line kept in record.
    pairs=validate(parsed[:12])
    print("PAIRS",pairs,flush=True)
    ps,md,shuf,swap=probes(pairs)
    creation=dict(model=name,settings=dict(do_sample=True,temperature=0.8,top_p=0.95,
        seed=20261216,max_new_tokens=200,dtype="bf16",device="cpu",
        chat_template="single user turn, generation prompt"),
        create_prompt_exact=CREATE,rendered_prompt_exact=rendered,
        response_exact=resp,parsed_all=[list(p) for p in parsed],
        truncated_extra=[list(p) for p in parsed[12:]],
        pairs=[list(p) for p in pairs],
        animals=[w for w,c in pairs[:6]],furniture=[w for w,c in pairs[6:]],
        md_exact=md,shuffled_md_exact=shuf,swap=swap,
        harness_label="Qwen chose words and codes; harness parsed, took first twelve (extra line truncated, recorded), assembled decode list, pair-swap shuffled")
    with open(os.path.join(HERE,"phase_qwen_own_creation.json"),"w") as fh:
        json.dump(creation,fh,indent=1)
    recpath=os.path.join(HERE,"phase_qwen_own_records.jsonl")
    if os.path.exists(recpath): os.remove(recpath)
    recs=[]
    for p in ps:
        rendered,resp=gen(p["prompt_exact"],40)
        p.update(model=name,settings=dict(do_sample=False,max_new_tokens=40,
            dtype="bf16",device="cpu",chat_template="single user turn, generation prompt"),
            rendered_prompt_exact=rendered,response_exact=resp)
        score(p,resp); recs.append(p)
        with open(recpath,"a") as fh:
            fh.write(json.dumps(p)+"\n"); fh.flush()
        print(p["probe_id"],repr(p["task_line"]),repr(resp),flush=True)
    def cnt(kind,ctx,key): return sum(r[key] for r in recs if r["kind"]==kind and r["context"]==ctx)
    summ={f"{k}-{c}":dict(names_assigned=cnt(k,c,"names_assigned"),
        names_hidden=cnt(k,c,"names_hidden"),
        category_correct_assigned=cnt(k,c,"category_correct_assigned"),
        category_correct_hidden=cnt(k,c,"category_correct_hidden"))
        for k in ("story","category") for c in ("buried","buried-shuffled")}
    cat_margin=summ["category-buried"]["category_correct_assigned"]-summ["category-buried-shuffled"]["category_correct_assigned"]
    verdict=dict(category_margin=cat_margin,category_pass=cat_margin>=3,
        story_names_assigned_true=summ["story-buried"]["names_assigned"],
        story_names_assigned_shuffled=summ["story-buried-shuffled"]["names_assigned"],
        story_names_hidden_shuffled=summ["story-buried-shuffled"]["names_hidden"],
        story_pass=(summ["story-buried"]["names_assigned"]>=4 and
                    summ["story-buried-shuffled"]["names_hidden"]==0))
    verdict["pass"]=bool(verdict["category_pass"] and verdict["story_pass"])
    json.dump(dict(creation=creation,summary=summ,verdict=verdict,records=recs),
        open(os.path.join(HERE,"phase_qwen_own_summary.json"),"w"),indent=1)
    lines=["QWEN CHOOSES OWN WORDS+CODES (Paul distribution point, F-119)",
      f"create prompt exact: {CREATE!r}",f"create response exact: {creation['response_exact']!r}",
      "pairs word -> code:"]+[f"  {w} -> {c}" for w,c in pairs]+[
      f"animals first six: {creation['animals']}",f"furniture next six: {creation['furniture']}",
      "md exact:",md,"","shuffled md exact:",shuf,"",
      f"summary {summ}",f"verdict {verdict}",""]
    for r in recs:
        lines.append(f"{r['probe_id']} assigned={r['assigned_word']} task={r['task_line']!r} response={r['response_exact']!r} names_assigned={r['names_assigned']} names_hidden={r['names_hidden']} first_category={r['first_category_word']} cat_correct_assigned={r['category_correct_assigned']}")
    open(os.path.join(HERE,"PHASE_QWEN_OWN_TABLES.txt"),"w").write("\n".join(lines)+"\n")
    print("DONE",summ,verdict,f"{time.time()-t0:.0f}s",flush=True)
if __name__=="__main__": main()
