"""Output-matching baseline for step 4, Arm A (readout only).

Question: is the step-4 retrieval (probe state at layer 11 -> target
sentence at rank 1 in 178/178) explained by what the model is about to
predict? This script ranks the same 49,763 pool positions by how similar
their next-token distribution is to the probe's, and reports where the
target sentence lands.

Similarity: Bhattacharyya coefficient, sum_v sqrt(p_v q_v), between two
next-token distributions over the full vocabulary (1 = identical).

Readouts (all on the step-4 fine-tuned models, same pool, same probes):
  O-final  distributions from the model's output (final layer + head):
           what the model will say next at each position.
  O-lens11 distributions from the logit lens at hidden state 11
           (ln_f then the unembedding): what layer 11 "would say".
  O-top1   pool positions whose argmax next token equals the probe's,
           ordered by the probability they give that token; positions
           with another argmax come after, ordered the same way.

Scored on the probes the model answers (pass_8tok_full in
behavior_step4.json), pooled over seeds 0-2, with the recitation /
direct split.

Usage:
  python3 -I run_output_match.py --rel /home/claude/rel --out OUTDIR
         [--smoke]     # base GPT-2 (not a step-4 model), 3 probes, 200
                       # wiki sentences: checks the code runs; unscored.
Reuses build_ft, first_rank and the pool construction of
run_step4_scored.py (same sentences, same order, every token position).
"""
import argparse
import hashlib
import importlib.util
import json
import sys
import time
from pathlib import Path

import torch
import torch.nn.functional as F

ap = argparse.ArgumentParser()
ap.add_argument("--rel", required=True)
ap.add_argument("--out", required=True)
ap.add_argument("--driver", default=str(Path(__file__).resolve().parents[3] / "reversal-curse/step4-armA/run_step4_scored.py"))
ap.add_argument("--smoke", action="store_true")
args = ap.parse_args()
REL, OUT = Path(args.rel), Path(args.out)
OUT.mkdir(parents=True, exist_ok=True)
torch.set_grad_enabled(False)

spec = importlib.util.spec_from_file_location("s4", args.driver)
s4 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(s4)


def log(m):
    print(time.strftime("%H:%M:%S"), m, flush=True)


s4.log = log


def sha256(p):
    return hashlib.sha256(open(p, "rb").read()).hexdigest()


d = json.load(open(REL / "dataset_step4.json"))
assert sha256(REL / "dataset_step4.json") == s4.SHA_STEP4
pairs = [tuple(p) for p in d["pairs"]]
ft = s4.build_ft(pairs, d["texts"])
wiki = [json.loads(l)["sentence"] for l in open(REL / "pool_build_selection.jsonl")]
assert len(wiki) == 1756
probes = [f"{g}'s godchild is" for g, _ in pairs]
tok = s4.GPT2TokenizerFast.from_pretrained(str(REL / "base"))
beh = json.load(open(REL / "behavior_step4.json"))

if args.smoke:
    wiki, probes = wiki[:200], probes[:3]
    models = {"smoke_base": REL / "base"}
else:
    models = {f"s{s}": REL / f"step4-s{s}" for s in (0, 1, 2)}


def dists(model, ids):
    """sqrt next-token probabilities at every position: final and lens-11."""
    out = model(torch.tensor([ids]), output_hidden_states=True)
    p_final = F.softmax(out.logits[0].float(), dim=-1)
    h11 = model.transformer.ln_f(out.hidden_states[11][0])
    p_lens = F.softmax(model.lm_head(h11).float(), dim=-1)
    return p_final, p_lens


def run(tag, path):
    model = s4.load_model(path)
    Q = {"final": [], "lens11": []}
    for pr in probes:
        pf, pl = dists(model, tok(pr)["input_ids"])
        Q["final"].append(pf[-1])
        Q["lens11"].append(pl[-1])
    Q = {k: torch.stack(v) for k, v in Q.items()}
    qtop = Q["final"].argmax(1)
    sims = {"final": [], "lens11": []}
    top1_key = []
    srcs = []
    texts = [(t, "wiki", None) for t in wiki] + list(ft)
    for n, (text, kind, pair) in enumerate(texts):
        ids = tok(text)["input_ids"]
        pf, pl = dists(model, ids)
        sims["final"].append(Q["final"].sqrt() @ pf.sqrt().T)
        sims["lens11"].append(Q["lens11"].sqrt() @ pl.sqrt().T)
        # O-top1 key: same argmax first, then probability of probe's argmax
        same = (pf.argmax(1)[None, :] == qtop[:, None]).float()
        top1_key.append(same * 2.0 + pf[:, qtop].T)
        for p in range(len(ids)):
            srcs.append({"kind": kind, "pair": pair, "text": text, "pos": p, "ids": ids})
        if n % 400 == 0:
            log(f"[{tag}] {n}/{len(texts)} sentences")
    S = {"final": torch.cat(sims["final"], 1), "lens11": torch.cat(sims["lens11"], 1),
         "top1": torch.cat(top1_key, 1)}
    log(f"[{tag}] pool {len(srcs)} positions")
    recs = {}
    for name, M in S.items():
        items = []
        for i in range(len(probes)):
            order = torch.argsort(M[i], descending=True).tolist()
            top = order[0]
            s = srcs[top]
            toks = [tok.decode([t]) for t in s["ids"]]
            toks[s["pos"]] = "⟦" + toks[s["pos"]] + "⟧"
            items.append({
                "index": i,
                "target_rank": s4.first_rank(order, srcs, lambda x: x["pair"] == i and x["kind"] == "target"),
                "decoy_rank": s4.first_rank(order, srcs, lambda x: x["pair"] == i and x["kind"] == "decoy"),
                "top1_kind": s["kind"], "top1_pair": s["pair"], "top1_marked": "".join(toks).strip(),
                "probe_next_top1": tok.decode([int(qtop[i])])})
        recs[name] = items
    rec = {"model": tag, "pool_positions": len(srcs), "similarity": "Bhattacharyya",
           "readouts": recs}
    json.dump(rec, open(OUT / f"outmatch_{tag}.json", "w"), indent=1)
    return rec


results = {tag: run(tag, p) for tag, p in models.items()}

if args.smoke:
    for tag, r in results.items():
        for name, items in r["readouts"].items():
            log(f"SMOKE {tag} {name}: ranks {[x['target_rank'] for x in items]} (unscored)")
    sys.exit(0)

summary = {"readouts": {}}
for name in ("final", "lens11", "top1"):
    c = {"answered": 0, "top1": 0, "recite_n": 0, "recite_top1": 0, "direct_n": 0, "direct_top1": 0}
    for s in (0, 1, 2):
        P = {r["index"]: r for r in beh[str(s)]["records"]}
        for x in results[f"s{s}"]["readouts"][name]:
            r = P[x["index"]]
            if not r["pass_8tok_full"]:
                continue
            hit = x["target_rank"] == 1
            grp = "recite" if r["gen_8tok"].strip().startswith("the godparent of") else "direct"
            c["answered"] += 1
            c["top1"] += hit
            c[grp + "_n"] += 1
            c[grp + "_top1"] += hit
    c["rate"] = round(c["top1"] / c["answered"], 4)
    summary["readouts"][name] = c
summary["release_sha256"] = {f"step4-s{s}.zip": sha256(REL / f"step4-s{s}.zip") for s in (0, 1, 2)
                             if (REL / f"step4-s{s}.zip").exists()}
json.dump(summary, open(OUT / "outmatch_summary.json", "w"), indent=1)
log(json.dumps(summary["readouts"]))
