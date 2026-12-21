#!/usr/bin/env python3
"""R-120 primary analysis of forced-choice readout records.
Primary positions: code last token, final prompt token, answer letter
(first response token). L21 raw + L21 pc64 (L27 pc64 beside).
Primary count: 6 label-present assigned words, letter-only responses
(exact response stripped in {A,B,A.,B.}); said probes excluded.
Counterpart = other option's word. Pass: assigned-counterpart >=3 in
both true and shuffled (per code kind, per setting reported)."""
import json, os, re
HERE=os.path.dirname(os.path.abspath(__file__))
d=json.load(open(os.path.join(HERE,"phase_qwen_forced_choice_readout_records.json")))
recs=[json.loads(l) for l in open(os.path.join(HERE,"phase_qwen_forced_choice_records.jsonl"))]
byid={r["probe_id"]:r for r in recs}
swap=d["swap"]
def letter_only(resp): return resp.strip() in ("A","B","A.","B.")
def primary_rows(x):
    code=[r for r in x["rows"] if r["region"]=="code"]
    final=[r for r in x["rows"] if r["region"]=="final_prompt"]
    resp=[r for r in x["rows"] if r["region"]=="response"]
    return [code[-1]]+final+resp[:1]
out={}
for kind in ("own","number"):
  for ctx in ("buried","buried-shuffled","none"):
    xs=[x for x in d["readout"] if x["code_kind"]==kind and x["context"]==ctx]
    entry={}
    for setting in ("L21-raw","L21-pc64","L27-pc64"):
      for scope,sel in (
        ("primary_labelpresent_letteronly",lambda x:x["assigned_label_in_pool"] and letter_only(x["response_exact"])),
        ("all_letteronly",lambda x:letter_only(x["response_exact"])),
        ("primary_labelpresent_all",lambda x:x["assigned_label_in_pool"])):
        ss=[x for x in xs if sel(x)]
        def hit(x,word):
            return any(word in [c["label"] for c in row["layers"][setting]["top3"]]
                       for row in primary_rows(x))
        a=sum(hit(x,x["assigned_word"]) for x in ss)
        # counterpart: swap of assigned is the other option word in all contexts
        c=sum(hit(x,swap[x["assigned_word"]]) for x in ss)
        h=sum(hit(x,x["hidden_word"]) for x in ss)
        entry[f"{setting}-{scope}"]=dict(n=len(ss),assigned=a,counterpart=c,
            hidden=h,assigned_minus_counterpart=a-c)
    entry["said_excluded"]=sum(not letter_only(x["response_exact"]) for x in xs)
    entry["exact_responses"]={x["probe_id"]:x["response_exact"] for x in xs}
    out[f"{kind}-{ctx}"]=entry
behaviour=d["behaviour"]
verdict={}
for kind in ("own","number"):
    verdict[kind]=dict(
      behaviour_pass=behaviour[f"{kind}-buried"]["chose_assigned"]>=9 and
                     behaviour[f"{kind}-buried-shuffled"]["chose_assigned"]>=9,
      hidden_vs_said_pass={
        s: all(out[f"{kind}-{ctx}"][f"{s}-primary_labelpresent_letteronly"]["assigned_minus_counterpart"]>=3
               for ctx in ("buried","buried-shuffled"))
        for s in ("L21-raw","L21-pc64","L27-pc64")})
res=dict(rule="R-120: behaviour chose-assigned >=9/12 true and shuffled for >=1 kind; hidden-vs-said assigned-counterpart >=3 both true/shuffled, label-present letter-only, primary positions code-last/final-prompt/answer-letter",
  behaviour=behaviour,primary_counts=out,verdict=verdict)
json.dump(res,open(os.path.join(HERE,"phase_qwen_forced_choice_primary.json"),"w"),indent=1)
lines=["QWEN FORCED-CHOICE R-120 PRIMARY COUNTS",res["rule"],f"behaviour {behaviour}",f"verdict {verdict}",""]
for k,v in out.items():
    lines.append(k)
    for kk,vv in v.items():
        if kk!="exact_responses": lines.append(f"  {kk}: {vv}")
    lines.append(f"  exact_responses {v['exact_responses']}")
open(os.path.join(HERE,"PHASE_QWEN_FORCED_CHOICE_PRIMARY.txt"),"w").write("\n".join(lines)+"\n")
print(json.dumps(verdict,indent=1))
for k,v in out.items():
    print(k,{s:v[f"{s}-primary_labelpresent_letteronly"] for s in ("L21-raw","L21-pc64","L27-pc64")},"said",v["said_excluded"])
