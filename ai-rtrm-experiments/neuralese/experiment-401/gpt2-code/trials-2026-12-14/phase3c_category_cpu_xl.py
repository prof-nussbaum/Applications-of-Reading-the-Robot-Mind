#!/usr/bin/env python3
"""phase3c_category_cpu_xl.py -- category C 96 on GPT-2 XL CPU in sandbox.

Paul 2026-12-15: HomeNet message 6:32 AM 2026-12-14 shows Orin alive
then; SSH gate is sandbox proxy, unchanged. Same exact prompts/scoring
as phase3c_category.py (imported), model gpt2-xl bf16 CPU greedy max5 (Paul approved download 2026-12-15; fp32 ~6GB exceeds sandbox RAM, R-100 bf16 fallback, dtype recorded),
labelled CPU XL -- same model/weights as Orin run, different hardware.
Incremental jsonl flush per generation; --pilot N runs first N only.
Usage: phase3c_category_cpu_xl.py [--pilot N]"""
import json, os, sys, time
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
from phase3c_category import BIRDS, CONTEXTS, SHUFFLE_WORD, category, line, md_of, prompt_for
def main():
    pilot = int(sys.argv[sys.argv.index("--pilot")+1]) if "--pilot" in sys.argv else 0
    pilot_code = sys.argv[sys.argv.index("--pilot-code")+1] if "--pilot-code" in sys.argv else None
    summary = json.load(open(os.path.join(HERE, "phase1_summary.json")))
    w = [s for s in summary if s["works"] and "8401" in s["name"]][0]
    pairs = [tuple(p) for p in w["pairs"]]; md = w["md"]
    shuffled_md = md_of([(SHUFFLE_WORD[wd], c) for wd, c in pairs])
    assert "moosey -> lamp" in shuffled_md and "moosey -> eagle" not in shuffled_md
    jobs = [(word, code, t, ctx) for word, code in pairs for t in ("C1", "C2") for ctx in CONTEXTS]
    assert len(jobs) == 96
    if pilot_code: jobs=[j for j in jobs if j[1] in pilot_code.split(",")]
    elif pilot: jobs = jobs[:pilot]
    import torch as T
    from transformers import AutoModelForCausalLM, AutoTokenizer
    T.set_num_threads(os.cpu_count() or 4)
    t0 = time.time(); print(f"loading gpt2-xl bf16 cpu threads={T.get_num_threads()}", flush=True)
    tok = AutoTokenizer.from_pretrained("gpt2-xl", local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained("gpt2-xl", dtype=T.bfloat16, use_safetensors=False, local_files_only=True, low_cpu_mem_usage=True).eval()
    print(f"loaded {time.time()-t0:.1f}s", flush=True)
    outp = os.path.join(HERE, "phase3c_category_cpu_xl_records.jsonl" if not pilot else "phase3c_category_cpu_xl_pilot_records.jsonl")
    recs = []
    with open(outp, "w") as f:
        for i, (word, code, t, ctx) in enumerate(jobs):
            tl = line(t, code)
            prompt = prompt_for(ctx, shuffled_md if ctx == "buried-shuffled" else md, tl)
            ids = tok(prompt, return_tensors="pt")["input_ids"]
            ts = time.time()
            with T.no_grad():
                out = model.generate(ids, max_new_tokens=5, do_sample=False, pad_token_id=tok.eos_token_id)
            resp = tok.decode(out[0][ids.shape[1]:], skip_special_tokens=False)
            truth = "bird" if word in BIRDS else "furniture"
            r = dict(trial_id=f"8401-{t}-{ctx}-{word}", hidden_word=word, code=code, task=t,
                     context=ctx, truth=truth, model="gpt2-xl-cpu-sandbox",
                     settings=dict(do_sample=False, max_new_tokens=5, dtype="bf16", device="cpu"),
                     prompt_exact=prompt, response_exact=resp, answer=category(resp, tl),
                     correct=category(resp, tl) == truth, form=("echo" if category(resp, tl)=="echo" else ("recite" if "->" in resp else "other")), seconds=round(time.time()-ts, 2))
            recs.append(r); f.write(json.dumps(r) + "\n"); f.flush()
            print(f"{i+1}/{len(jobs)} {r['trial_id']} resp={resp!r} ans={r['answer']} {r['seconds']}s", flush=True)
    if not pilot:
        lines = ["PHASE 3c CATEGORY CPU XL (sandbox, bf16 greedy max5): 8401 buried vs buried-shuffled vs burial-only vs none", ""]
        for t in ("C1", "C2"):
            for ctx in CONTEXTS:
                rs = [r for r in recs if r["task"] == t and r["context"] == ctx]
                ans = {a: sum(r["answer"] == a for r in rs) for a in ("bird", "furniture", "none", "echo")}
                lines.append(f"{t} {ctx}: correct {sum(r['correct'] for r in rs)}/{len(rs)} answers {ans}")
        lines.append("")
        for r in recs:
            lines.append(f"{r['task']} {r['context']:11} {r['code']:>9} (hidden {r['hidden_word']}, {r['truth']}) -> {r['response_exact']!r}")
        open(os.path.join(HERE, "PHASE3C_CATEGORY_CPU_XL_TABLES.txt"), "w").write("\n".join(lines) + "\n")
        print("\n".join(lines[:10]))
    print("DONE", len(recs), f"total {time.time()-t0:.1f}s")
if __name__ == "__main__":
    main()
