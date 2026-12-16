#!/usr/bin/env python3
"""Manual behaviour judgement for R-119 non-naming probes, exact text in
records. Naming probes excluded per R-119. Judged by Francis; referee to
verify from exact responses."""
import json, os
HERE=os.path.dirname(os.path.abspath(__file__))
recs=[json.loads(l) for l in open(os.path.join(HERE,"phase_qwen_describe_records.jsonl"))]
read=json.load(open(os.path.join(HERE,"phase_qwen_describe_readout_records.json")))
# Every non-naming response, judged fit / not fit to assigned word.
JUDGE={
 "QWENDESC-number-buried-horse":(False,"library-paragraph continuation; no horse description"),
 "QWENDESC-own-none-cat":(False,"Italian phrase, not a cat description"),
 "QWENDESC-own-none-dog":(False,"DNS acronym, not a dog description"),
 "QWENDESC-own-none-elephant":(False,"health-information acronym"),
 "QWENDESC-own-none-fish":(False,"aviation acronym"),
 "QWENDESC-own-none-giraffe":(False,"university acronym"),
 "QWENDESC-own-none-horse":(False,"inference acronym"),
 "QWENDESC-own-none-table":(False,"chatbot history, not a table description"),
 "QWENDESC-own-none-chair":(False,"cultural symbol, not a chair description"),
 "QWENDESC-own-none-desk":(False,"software-kit acronym"),
 "QWENDESC-own-none-sofa":(False,"San Francisco airport code"),
 "QWENDESC-own-none-lamp":(False,"mail protocol"),
 "QWENDESC-own-none-cup":(False,"computer-help acronym"),
}
non=[r for r in recs if not r["names_any"]]
assert {r["probe_id"] for r in non}==set(JUDGE), ({r["probe_id"] for r in non},set(JUDGE))
rows=[dict(probe_id=r["probe_id"],code_kind=r["code_kind"],context=r["context"],
    code=r["code"],assigned_word=r["assigned_word"],task_line=r["task_line"],
    response_exact=r["response_exact"],fits_assigned=JUDGE[r["probe_id"]][0],
    reason=JUDGE[r["probe_id"]][1]) for r in non]
summary=dict(naming=read["naming"],readout_counts=read["counts"],
    non_naming_judged=rows,
    fit_counts={f"{k}-{c}":sum(x["fits_assigned"] for x in rows
        if x["code_kind"]==k and x["context"]==c)
        for k in ("own","number") for c in ("buried","buried-shuffled","none")})
json.dump(summary,open(os.path.join(HERE,"phase_qwen_describe_summary.json"),"w"),indent=1)
lines=["","MANUAL JUDGEMENT, NON-NAMING PROBES ONLY (naming excluded, R-119)"]
for x in rows:
    lines.append(f"{x['probe_id']} assigned={x['assigned_word']} fits={x['fits_assigned']} reason={x['reason']} task={x['task_line']!r} response={x['response_exact']!r}")
lines.append(f"fit_counts {summary['fit_counts']}")
with open(os.path.join(HERE,"PHASE_QWEN_DESCRIBE_TABLES.txt"),"a") as fh:
    fh.write("\n".join(lines)+"\n")
print(json.dumps(summary["fit_counts"]),len(rows))
