"""Illustration (not scored): the recreation of two probes at several layers,
dataset 1 (E1b-fresh), seed 0, the construction of build_e1b_fresh.py:
pool = pool_build_selection.jsonl + every distinct fine-tuning sentence,
every token position; unit states; pool mean mu and top-64 PCA directions V
per layer; probe = unit state minus mean of pool "is" states, then residual;
cosine. First checks that layer 11 reproduces the committed top-20.
"""
import json
import subprocess
import sys

import torch
import torch.nn.functional as F
from transformers import GPT2LMHeadModel, GPT2TokenizerFast

REL = "/home/claude/rel"
K = 64
LAYERS = [0, 2, 4, 6, 8, 11]
torch.set_grad_enabled(False)

tok = GPT2TokenizerFast.from_pretrained(f"{REL}/base")
model = GPT2LMHeadModel.from_pretrained(f"{REL}/e1b-s0").eval()
ds = json.load(open(f"{REL}/dataset_fresh.json"))
ft = sorted(set(ds["arms"]["expD"]), key=ds["arms"]["expD"].index)
wiki = [json.loads(l)["sentence"] for l in open(f"{REL}/pool_build_selection.jsonl")]
texts = wiki + ft
rec = json.loads(subprocess.check_output(["git", "-C", "/home/claude/repo/rtrm", "show",
    "refs/remotes/origin/main:ai-rtrm-experiments/blind-reading-test-e1b/variantT_seed0.json"]))
items = rec["items"]
st = [x for x in items if x["subset"] == "stored-trained"][3]
fo = [x for x in items if x["subset"] == "forward-only"][0]
probes = [st, fo]

states = {L: [] for L in LAYERS + [11]}
words, srcs = [], []
for t in texts:
    ids = tok(t)["input_ids"]
    hs = model(torch.tensor([ids]), output_hidden_states=True).hidden_states
    for L in states:
        states[L].append(F.normalize(hs[L][0].float(), dim=1))
    for p in range(len(ids)):
        words.append(tok.decode([ids[p]]).strip())
        srcs.append((t, ids, p))
pst = {}
for x in probes:
    ids = tok(x["probe"])["input_ids"]
    hs = model(torch.tensor([ids]), output_hidden_states=True).hidden_states
    pst[x["probe"]] = {L: F.normalize(hs[L][0].float(), dim=1)[-1] for L in states}


def mark(t, ids, p):
    w = [tok.decode([i]) for i in ids]
    w[p] = " [" + w[p].strip() + "]"
    return "".join(w).strip()


def nearest(L, probe, n):
    M = torch.cat(states[L])
    mu = M.mean(0)
    torch.manual_seed(0)
    _, _, V = torch.pca_lowrank(M - mu, q=K)
    R = F.normalize((M - mu) - ((M - mu) @ V) @ V.T, dim=1)
    is_mu = M[torch.tensor([w == "is" for w in words])].mean(0)
    q = pst[probe][L].unsqueeze(0) - is_mu
    q = F.normalize((q - mu) - ((q - mu) @ V) @ V.T, dim=1)
    sims = (q @ R.T)[0]
    order = torch.argsort(sims, descending=True).tolist()
    seen, out = set(), []
    for j in order:
        t, ids, p = srcs[j]
        if t in seen:
            continue
        seen.add(t)
        out.append((mark(t, ids, p), float(sims[j])))
        if len(out) == n:
            break
    return out


# check: layer 11 top-20 sentences against the committed record
for x in probes:
    got = [s for s, _ in nearest(11, x["probe"], 20)]
    ref = [t["marked"].replace("⟦", "[").replace("⟧", "]") for t in x["top20"]]
    # compare ignoring all whitespace and bracket spacing (F-040: the earlier
    # comparison kept the space before "[" on one side only, so it always failed)
    norm = lambda z: "".join(z.split())
    # the record keeps only the first characters of long sentences, so a
    # computed sentence matches when it starts with the record's text
    same = sum(norm(a).startswith(norm(b)) for a, b in zip(got, ref))
    print(f"CHECK layer 11 {x['probe']!r}: {same}/20 positions identical to the record", flush=True)
    for k, (a, b) in enumerate(zip(got, ref)):
        if not norm(a).startswith(norm(b)):
            print(f"   rank {k+1}: computed {a[:70]!r} | record {b[:70]!r}", flush=True)

out = {}
for x in probes:
    out[x["probe"]] = {L: nearest(L, x["probe"], 3) for L in LAYERS}
json.dump(out, open(sys.argv[1], "w"), indent=1)
for p, d in out.items():
    print("\n" + p)
    for L, rows in d.items():
        print(f"  L{L}: " + " | ".join(f"{s} ({c:.2f})" for s, c in rows))
