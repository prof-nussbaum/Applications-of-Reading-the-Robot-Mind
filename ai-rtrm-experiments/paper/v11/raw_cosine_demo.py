"""Illustration (not scored): nearest pool positions by RAW cosine (no mean,
no PCA residual, no 'is' subtraction), dataset 1 seed 0, probe 'Isaac Fellville's godparent is'."""
import json, collections
import torch, torch.nn.functional as F
from transformers import GPT2LMHeadModel, GPT2TokenizerFast
REL = "/home/claude/rel"; torch.set_grad_enabled(False)
tok = GPT2TokenizerFast.from_pretrained(f"{REL}/base"); model = GPT2LMHeadModel.from_pretrained(f"{REL}/e1b-s0").eval()
ds = json.load(open(f"{REL}/dataset_fresh.json")); ft = sorted(set(ds["arms"]["expD"]), key=ds["arms"]["expD"].index)
wiki = [json.loads(l)["sentence"] for l in open(f"{REL}/pool_build_selection.jsonl")]
LAY = [0, 6, 11]; S = {L: [] for L in LAY}; src = []
for t in wiki + ft:
    ids = tok(t)["input_ids"]; hs = model(torch.tensor([ids]), output_hidden_states=True).hidden_states
    for L in LAY: S[L].append(F.normalize(hs[L][0].float(), dim=1))
    src += [(t, ids, p) for p in range(len(ids))]
ids = tok("Isaac Fellville's godparent is")["input_ids"]; hs = model(torch.tensor([ids]), output_hidden_states=True).hidden_states
for L in LAY:
    M = torch.cat(S[L]); q = F.normalize(hs[L][0].float(), dim=1)[-1]
    top = torch.topk(M @ q, 50).indices.tolist()
    toks = collections.Counter(tok.decode([src[j][1][src[j][2]]]) for j in top)
    t, i, p = src[top[0]]; w = [tok.decode([x]) for x in i]; w[p] = " [" + w[p].strip() + "]"
    print(f"L{L}: matched tokens among top 50: {dict(toks.most_common(4))}; nearest: {''.join(w).strip()[:90]}")
