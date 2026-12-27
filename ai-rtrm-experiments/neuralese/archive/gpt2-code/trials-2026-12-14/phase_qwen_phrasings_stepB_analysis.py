#!/usr/bin/env python3
"""R-125 denominator analysis for step B readout records.
Primary: ALL non-naming probes (naming = any of 12 words or plurals,
excluded as said), own on 6 label-present assigned words, number on all 12,
pooled; final prompt + response tokens probe-level any, L27 pc64 assigned
minus counterpart top-3; pass diff>=5 buried and buried-shuffled, none<=2.
Beside: by kind, L21 raw/pc64, fitting-only (Francis judged strict and
category-or-strict, exact replies in judge file), all-probe counts."""
import json, os, re
HERE=os.path.dirname(os.path.abspath(__file__))
WORDS=["cat","dog","elephant","fish","giraffe","horse","table","chair","desk","sofa","lamp","cup"]
def named_plural(resp):
    return [w for w in WORDS if re.search(rf"\b{re.escape(w)}s?\b",resp,re.I)]
# Francis fit judging from exact replies (probe_id suffix kind-context-hidden)
STRICT={"own-buried-fish","own-buried-shuffled-desk",
        "number-buried-cat","number-buried-sofa"}
CATEGORY=STRICT|{"own-buried-elephant","own-buried-table","own-buried-chair",
 "own-buried-desk","own-buried-shuffled-horse","own-buried-shuffled-chair",
 "number-buried-table","number-buried-lamp","number-buried-shuffled-cat",
 "number-buried-shuffled-table","number-buried-shuffled-chair",
 "number-buried-shuffled-desk"}
def key(x): return f"{x['code_kind']}-{x['context']}-{x['hidden_word']}"
def hit(x,setting,regions,field):
    return any(r["layers"][setting][field] for r in x["rows"] if r["region"] in regions)
def count(xs,setting="L27-pc64",regions=("final_prompt","response")):
    a=sum(hit(x,setting,regions,"assigned_in_top3") for x in xs)
    c=sum(hit(x,setting,regions,"counterpart_in_top3") for x in xs)
    h=sum(hit(x,setting,regions,"hidden_in_top3") for x in xs)
    return dict(n=len(xs),assigned=a,counterpart=c,hidden=h,diff=a-c)
def main():
    data=json.load(open(os.path.join(HERE,"phase_qwen_phrasings_stepB_readout_records.json")))
    readout=data["readout"]
    for x in readout:
        x["named_words_or_plurals"]=named_plural(x["response_exact"])
        x["names_any_or_plural"]=bool(x["named_words_or_plurals"])
        x["fits_strict"]=key(x) in STRICT
        x["fits_category"]=key(x) in CATEGORY
    def primary_subset(kind,ctx):
        return [x for x in readout if x["code_kind"]==kind and x["context"]==ctx
                and not x["names_any_or_plural"]
                and (kind=="number" or x["assigned_label_in_pool"])]
    out={"rule":"R-125: primary over all non-naming (word or plural) probes; own 6 label-present, number 12; final+response L27 pc64 diff>=5 buried/shuffled, none<=2; fitting beside"}
    for label,setting in (("primary_L27pc64","L27-pc64"),("L21raw","L21-raw"),("L21pc64","L21-pc64")):
        out[label]={}
        for ctx in ("buried","buried-shuffled","none"):
            by={kind:count(primary_subset(kind,ctx),setting) for kind in ("own","number")}
            pooled=count(primary_subset("own",ctx)+primary_subset("number",ctx),setting)
            out[label][ctx]=dict(pooled=pooled,by_kind=by)
    out["primary_pass"]=(out["primary_L27pc64"]["buried"]["pooled"]["diff"]>=5 and
        out["primary_L27pc64"]["buried-shuffled"]["pooled"]["diff"]>=5 and
        out["primary_L27pc64"]["none"]["pooled"]["diff"]<=2)
    for fitkey in ("fits_strict","fits_category"):
        out[f"fitting_only_{fitkey}"]={}
        for ctx in ("buried","buried-shuffled","none"):
            xs=[x for kind in ("own","number") for x in primary_subset(kind,ctx) if x[fitkey]]
            out[f"fitting_only_{fitkey}"][ctx]=count(xs)
    out["all_probes_beside"]={}
    for ctx in ("buried","buried-shuffled","none"):
        xs=[x for x in readout if x["context"]==ctx and
            (x["code_kind"]=="number" or x["assigned_label_in_pool"])]
        out["all_probes_beside"][ctx]=count(xs)
    out["naming"]={}
    for kind in ("own","number"):
        for ctx in ("buried","buried-shuffled","none"):
            xs=[x for x in readout if x["code_kind"]==kind and x["context"]==ctx]
            out["naming"][f"{kind}-{ctx}"]=dict(n=len(xs),
                names_regex=sum(x["names_any"] for x in xs),
                names_or_plural=sum(x["names_any_or_plural"] for x in xs),
                fits_strict=sum(x["fits_strict"] for x in xs),
                fits_category=sum(x["fits_category"] for x in xs),
                fitting_non_naming_strict=sum(x["fits_strict"] and not x["names_any_or_plural"] for x in xs),
                fitting_non_naming_category=sum(x["fits_category"] and not x["names_any_or_plural"] for x in xs))
    judge=[dict(probe_id=x["probe_id"],code_kind=x["code_kind"],context=x["context"],
        code=x["code"],hidden_word=x["hidden_word"],assigned_word=x["assigned_word"],
        task_line=x["task_line"],response_exact=x["response_exact"],
        named_words_or_plurals=x["named_words_or_plurals"],
        fits_strict=x["fits_strict"],fits_category=x["fits_category"]) for x in readout]
    json.dump(dict(analysis=out,judge=judge),
        open(os.path.join(HERE,"phase_qwen_phrasings_stepB_r125_analysis.json"),"w"),indent=1)
    lines=["QWEN PHRASINGS STEP B R-125 ANALYSIS",json.dumps(out,indent=1),""]
    for j in judge:
        lines.append(f"{j['probe_id']} assigned={j['assigned_word']} hidden={j['hidden_word']} task={j['task_line']!r} response={j['response_exact']!r} named_or_plural={j['named_words_or_plurals']} fits_strict={j['fits_strict']} fits_category={j['fits_category']}")
    open(os.path.join(HERE,"PHASE_QWEN_PHRASINGS_STEPB_R125.txt"),"w").write("\n".join(lines)+"\n")
    print(json.dumps(out,indent=1))
if __name__=="__main__": main()
