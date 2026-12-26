"""Agreement in nested sentences: what GPT-2's state keeps when it picks the
wrong verb. Readout only, base GPT-2 small, CPU.

Items: Lakretz et al. (arXiv:2110.07240), BIG-bench task
subject_verb_agreement, long_nested_inner_english.json (a copy is in this
folder; SHA-256 checked below). Each prompt ends just before the inner
verb; the verb must agree with the inner (second) noun.

Usage:
  python3 -I run_agreement.py --model DIR --out DIR [--smoke]
  --smoke: pool items only (no probe is read), 2 conditions x 8 items,
           checks the code runs; unscored.
"""
import argparse
import hashlib
import json
import random
import time
from pathlib import Path

import torch
import torch.nn.functional as F
from transformers import GPT2LMHeadModel, GPT2TokenizerFast

HERE = Path(__file__).resolve().parent
ITEMS = HERE / "long_nested_inner_english.json"
ITEMS_SHA = "07f8f856844cbae3cd1ad8f8a0ba0ca4cf69f40b9d281b05fb6f752d1147d18a"
SEED = 20261202
N_PER_COND = 64
K_NEIGH = 10
PCA_KS = (0, 64)
LAYERS = list(range(13))
LEMMA = {"men": "man", "women": "woman", "actresses": "actress", "actress": "actress"}
# Release asset base-gpt2-small.zip, unpacked: SHA-256 of the weights file (F-034, change 2)
MODEL_WEIGHTS_SHA = "248dfc3911869ec493c76e65bf2fcf7f615828b0254c12b473182f0f81d3a707"

ap = argparse.ArgumentParser()
ap.add_argument("--model", required=True)
ap.add_argument("--out", required=True)
ap.add_argument("--smoke", action="store_true")
args = ap.parse_args()
OUT = Path(args.out)
OUT.mkdir(parents=True, exist_ok=True)
torch.set_grad_enabled(False)


def log(m):
    print(time.strftime("%H:%M:%S"), m, flush=True)


def lemma(w):
    return LEMMA.get(w, w[:-1] if w.endswith("s") else w)


raw = open(ITEMS, "rb").read()
sha = hashlib.sha256(raw).hexdigest()
if ITEMS_SHA:
    assert sha == ITEMS_SHA, sha
ex = json.loads(raw)["examples"]
assert len(ex) == 4096
items = []
for i, e in enumerate(ex):
    w = e["input"].strip().split()
    # "The <main> that the <inner> <prep...> the <attractor>"
    good = [k for k, v in e["target_scores"].items() if v == 1][0]
    bad = [k for k, v in e["target_scores"].items() if v == 0][0]
    n_main, n_inner, n_attr = e["comment"].split("_")
    items.append({"id": i, "prompt": e["input"].strip(), "cond": e["comment"],
                  "main": w[1], "inner": w[4], "attr": w[-1],
                  "n_main": n_main, "n_inner": n_inner, "n_attr": n_attr,
                  "good": good, "bad": bad})

rng = random.Random(SEED)
by = {}
for it in items:
    by.setdefault(it["cond"], []).append(it)
conds = sorted(by)
probe_ids = set()
for c in conds:
    probe_ids |= {it["id"] for it in rng.sample(by[c], N_PER_COND)}
pool = [it for it in items if it["id"] not in probe_ids]
probes = [it for it in items if it["id"] in probe_ids]
if args.smoke:
    pool = [it for c in conds[:2] for it in [x for x in pool if x["cond"] == c][:8]]
    probes = []
    PCA_KS = (0, 8)  # the 16-item smoke pool cannot support 64 components
log(f"probes {len(probes)}, pool {len(pool)}, items sha256 {sha}")

wfiles = sorted(Path(args.model).glob("*.safetensors")) or sorted(Path(args.model).glob("pytorch_model*.bin"))
assert len(wfiles) == 1, wfiles
model_sha = hashlib.sha256(open(wfiles[0], "rb").read()).hexdigest()
if MODEL_WEIGHTS_SHA:
    assert model_sha == MODEL_WEIGHTS_SHA, model_sha
log(f"model {Path(args.model).resolve()} weights {wfiles[0].name} sha256 {model_sha}")
assert all(lemma(a) == lemma(b) for a, b in [("actress", "actresses"), ("man", "men"), ("woman", "women"),
                                               ("boy", "boys"), ("farmer", "farmers")])
tok = GPT2TokenizerFast.from_pretrained(args.model)
model = GPT2LMHeadModel.from_pretrained(args.model).eval()


def read(it):
    ids = tok(it["prompt"])["input_ids"]
    out = model(torch.tensor([ids]), output_hidden_states=True)
    hs = torch.stack([h[0, -1].float() for h in out.hidden_states])  # (13, 768)
    lp = F.log_softmax(out.logits[0, -1].float(), -1)
    g, b = tok(" " + it["good"])["input_ids"], tok(" " + it["bad"])["input_ids"]
    assert len(g) == 1 and len(b) == 1
    lens = []
    for L in LAYERS:
        ll = F.log_softmax(model.lm_head(model.transformer.ln_f(hs[L])).float(), -1)
        lens.append(float(ll[g[0]] - ll[b[0]]))
    return hs, float(lp[g[0]] - lp[b[0]]), lens


def run_all(group, tag):
    H, rows = [], []
    for n, it in enumerate(group):
        hs, margin, lens = read(it)
        H.append(hs)
        rows.append({**it, "model_right": margin > 0, "margin": margin, "lens_margin": lens})
        if n % 500 == 0:
            log(f"{tag} {n}/{len(group)}")
    return (torch.stack(H) if H else None), rows


Hp, pool_rows = run_all(pool, "pool")
Hq, probe_rows = run_all(probes, "probes")


def basis(X, k):
    X = F.normalize(X, dim=-1)
    mu = X.mean(0)
    if k == 0:
        return mu, None
    torch.manual_seed(0)
    _, _, V = torch.pca_lowrank(X - mu, q=k, center=False)
    return mu, V


def code(X, mu, V):
    Z = F.normalize(X, dim=-1) - mu
    if V is not None:
        Z = Z - (Z @ V) @ V.T
    return F.normalize(Z, dim=-1)


inner_lem = [lemma(r["inner"]) for r in pool_rows]
readout = {}
for k in PCA_KS:
    for L in LAYERS:
        mu, V = basis(Hp[:, L], k)
        P = code(Hp[:, L], mu, V)
        if args.smoke:
            S = P @ P.T
            S.fill_diagonal_(-2)
            q_rows, Q = pool_rows, P
        else:
            q_rows, Q = probe_rows, code(Hq[:, L], mu, V)
            S = Q @ P.T
        for qi, r in enumerate(q_rows):
            s = S[qi].clone()
            lem = lemma(r["inner"])
            for pj, pl in enumerate(inner_lem):
                if pl == lem:
                    s[pj] = -2
            nn = torch.topk(s, K_NEIGH).indices.tolist()
            share = {f: sum(pool_rows[j][f] == r[f] for j in nn) / K_NEIGH
                     for f in ("n_main", "n_inner", "n_attr")}
            readout.setdefault(r["id"], {})[f"k{k}_L{L}"] = share

json.dump({"items_sha256": sha, "model_dir": str(Path(args.model).resolve()), "model_weights": wfiles[0].name,
           "model_weights_sha256": model_sha, "seed": SEED,"probes": probe_rows if not args.smoke else pool_rows,
           "readout": readout}, open(OUT / ("agreement_smoke.json" if args.smoke else "agreement_records.json"), "w"))

if args.smoke:
    for key in ("k0_L6", "k8_L6"):
        v = [readout[r["id"]][key]["n_inner"] for r in pool_rows]
        log(f"SMOKE {key} inner-share mean {sum(v)/len(v):.2f} (pool only, unscored)")
    raise SystemExit(0)

# ---- scoring, exactly as the protocol states
def mean(x):
    return sum(x) / len(x) if x else float("nan")


congruent = [c for c in conds if c.split("_")[0] == c.split("_")[1]]
incongruent = [c for c in conds if c not in congruent]
acc = {c: mean([r["model_right"] for r in probe_rows if r["cond"] == c]) for c in conds}
# choose (k, layer) on congruent conditions only: highest mean inner-number share
best, best_key = -1, None
for k in PCA_KS:
    for L in LAYERS:
        key = f"k{k}_L{L}"
        v = mean([readout[r["id"]][key]["n_inner"] for r in probe_rows if r["cond"] in congruent])
        if v > best:
            best, best_key = v, key
errs = [r for r in probe_rows if r["cond"] in incongruent and not r["model_right"]]
scored = mean([readout[r["id"]][best_key]["n_inner"] for r in errs])
if not errs:
    sentence = "No errors on the incongruent conditions: the scored quantity is undefined."
elif scored >= 0.70:
    sentence = "When GPT-2 picks the wrong verb, its state still holds the inner subject's number: kept, not used."
elif scored <= 0.50:
    sentence = "By the verb, the state no longer holds the inner subject's number: it has been discarded or overwritten."
else:
    sentence = "Mixed."
curves = {}
for c in conds:
    for k in PCA_KS:
        curves[f"{c}|k{k}"] = {f: [mean([readout[r["id"]][f"k{k}_L{L}"][f] for r in probe_rows if r["cond"] == c])
                                   for L in LAYERS] for f in ("n_main", "n_inner", "n_attr")}
lens = {c: [mean([r["lens_margin"][L] > 0 for r in probe_rows if r["cond"] == c]) for L in LAYERS] for c in conds}
summary = {"accuracy_by_condition": acc, "chosen_on_congruent": best_key, "congruent_inner_share": best,
           "incongruent_errors": len(errs), "scored_inner_share_on_errors": scored, "sentence": sentence,
           "curves": curves, "lens_right_rate_by_layer": lens}
json.dump(summary, open(OUT / "agreement_summary.json", "w"), indent=1)
log(json.dumps({k: summary[k] for k in ("accuracy_by_condition", "chosen_on_congruent", "incongruent_errors",
                                           "scored_inner_share_on_errors", "sentence")}))
