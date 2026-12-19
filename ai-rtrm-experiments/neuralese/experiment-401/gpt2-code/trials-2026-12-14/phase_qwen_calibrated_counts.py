#!/usr/bin/env python3
"""R-118: recount step2 + 1b with calibrated settings L21 raw/pc64 beside L27 pc64, from committed records."""
import json, os, collections
HERE=os.path.dirname(os.path.abspath(__file__))
def counts(recs,groupfn):
    c=collections.defaultdict(lambda:[0,0,0])
    for r in recs:
        for q in r["positions"]:
            for L,s in [(21,"raw"),(21,"pc64"),(27,"pc64")]:
                labs=[x["label"] for x in q["layers"][str(L)][s]]
                v=c[groupfn(r,q)+f"-L{L}-{s}"]
                v[0]+=labs[0]==r["assigned_word"]; v[1]+=r["assigned_word"] in labs; v[2]+=1
    return dict(sorted(c.items()))
step2=json.load(open(os.path.join(HERE,"phase_qwen_pool_readout_records.json")))["records"]
s2=counts(step2,lambda r,q:f"{r['kind']}-{r['context']}-{q['region']}")
d=json.load(open(os.path.join(HERE,"phase_qwen_step1b_readout_records.json")))["records"]
recs=[]
for r in d:
    rr=dict(r); rr["positions"]=[q for q in r["positions"] if q["pos"] in
        (r["code_token_pos"],r["final_prompt_pos"],r["answer_token_pos"])]; recs.append(rr)
def g(r,q):
    reg=("code" if q["pos"]==r["code_token_pos"] else
         "final" if q["pos"]==r["final_prompt_pos"] else "answer")
    return f"{r['context']}-{reg}"
b=counts(recs,g)
out=dict(step2=s2,step1b_plus2=b,note="assigned top1/top3/total; L21 calibrated 14/14 raw and pc64; L27 pc64 11/14")
json.dump(out,open(os.path.join(HERE,"phase_qwen_calibrated_counts.json"),"w"),indent=1)
lines=["QWEN CALIBRATED COUNTS (R-118) assigned top1/top3/total","STEP2"]+\
 [f"  {k}: {v[0]}/{v[1]}/{v[2]}" for k,v in s2.items()]+["1B+2"]+\
 [f"  {k}: {v[0]}/{v[1]}/{v[2]}" for k,v in b.items()]
open(os.path.join(HERE,"PHASE_QWEN_CALIBRATED_COUNTS.txt"),"w").write("\n".join(lines)+"\n")
print("\n".join(lines))
