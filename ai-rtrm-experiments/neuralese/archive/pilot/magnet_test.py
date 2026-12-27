#!/usr/bin/env python3
"""magnet_test.py -- experiment-401 library magnet test (STYLE_GUIDE s3.3).

Untrained GPT-2, paper preprocessing, library-only pool. Every library
sentence in turn is a probe; list topics that attract more than their
share of top hits. No trained receiver is involved, so this cannot
leak the answer.

Exact method (mirrors pilot readout):
  - state: hidden_states[11] (output of block 11), 768-dim,
    unit-normalized per token position.
  - pool: EVERY token position of every sentence (96 topics x 10;
    practice topics excluded -- they are not in the scored library),
    labelled by sentence.
  - paper preprocessing: subtract pool mean, remove top-64 principal
    directions (pca_lowrank, seed 0), renormalize residuals, cosine.
  - probe vector: final-token (".") state of the probe sentence,
    residualized the same way.
  - sentence score = max cosine over its token positions;
    topic score = mean of top-3 sentence scores.
  - leave-one-out: the probe sentence itself is excluded from its own
    scoring (its positions cannot win its own topic).
  - a "hit" for topic T = a probe whose top-ranked topic is T.
    Fair share = 10 hits (each topic sends 10 probes). Magnet =
    hits well above 10, especially hits stolen from other topics.
  - self-retrieval: probe's top topic == its own topic.
  - split-half stability (F-053): topic scores recomputed with only
    sentences 0-4 (half A) vs 5-9 (half B) per topic; report top-topic
    agreement across probes and mean rank correlation of topic scores.

Usage: python3 magnet_test.py   (run on Jetson; writes MAGNET_OUTPUT.txt
beside itself and prints it)
"""
import json, os, sys
from collections import Counter, defaultdict

HERE = os.path.dirname(os.path.abspath(__file__))
LIB = os.path.join(HERE, "..", "library")
LAYER = 11


def main():
    import torch
    import torch.nn.functional as F
    from transformers import AutoModelForCausalLM, AutoTokenizer

    dev = "cuda" if torch.cuda.is_available() else "cpu"
    tok = AutoTokenizer.from_pretrained("gpt2")
    model = AutoModelForCausalLM.from_pretrained("gpt2").to(dev).eval()

    rows = []
    for i in range(1, 7):
        for line in open(os.path.join(LIB, f"library_batch{i}.jsonl")):
            rows.append(json.loads(line))
    topics = sorted({r["topic"] for r in rows})
    assert len(rows) == 960 and len(topics) == 96, (len(rows), len(topics))

    # Encode every sentence once: all positions, layer 11, unit rows.
    sent_vecs, sent_owner = [], []
    probes = []
    with torch.no_grad():
        for si, r in enumerate(rows):
            ids = tok(r["text"])["input_ids"]
            hs = model(torch.tensor([ids]).to(dev),
                       output_hidden_states=True).hidden_states[LAYER][0]
            H = F.normalize(hs.float().cpu(), dim=1)
            sent_vecs.append(H)
            sent_owner += [si] * len(ids)
            probes.append(H[-1])
    M = torch.cat(sent_vecs)                       # Npos x 768
    owner = torch.tensor(sent_owner)
    mu = M.mean(0)
    torch.manual_seed(0)
    _, _, V = torch.pca_lowrank(M - mu, q=64)

    def residual(X):
        Xc = X - mu
        return F.normalize(Xc - (Xc @ V) @ V.T, dim=1)

    Rn = residual(M)
    Q = residual(torch.stack(probes))              # 960 x 768
    sims = Q @ Rn.T                                # probe x position

    # Sentence scores: max over positions, leave-one-out.
    S = torch.full((len(rows), len(rows)), -2.0)
    for si in range(len(rows)):
        S[:, si] = sims[:, owner == si].max(dim=1).values
    S.fill_diagonal_(-2.0)

    topic_idx = {t: [i for i, r in enumerate(rows) if r["topic"] == t]
                 for t in topics}

    def topic_scores(Smat, halves=None):
        ts = {}
        for t in topics:
            idx = topic_idx[t]
            if halves is not None:
                idx = idx[:5] if halves == "A" else idx[5:]
            vals = Smat[:, idx]
            top3 = vals.topk(min(3, len(idx)), dim=1).values
            ts[t] = top3.mean(dim=1)
        return torch.stack([ts[t] for t in topics], dim=1)  # probe x topic

    TS = topic_scores(S)
    top = TS.argmax(dim=1)
    own = torch.tensor([topics.index(r["topic"]) for r in rows])
    hits = Counter(top.tolist())
    stolen = Counter()
    for p in range(len(rows)):
        if top[p] != own[p]:
            stolen[topics[top[p]]] += 1
    self_ok = int((top == own).sum())

    # Split-half stability
    TSA, TSB = topic_scores(S, "A"), topic_scores(S, "B")
    agree = float((TSA.argmax(1) == TSB.argmax(1)).float().mean())
    # mean Spearman-ish: Pearson on ranks per probe
    def ranks(X):
        return X.argsort(dim=1).argsort(dim=1).float()
    RA, RB = ranks(TSA), ranks(TSB)
    RA = RA - RA.mean(1, keepdim=True); RB = RB - RB.mean(1, keepdim=True)
    rho = float(((RA * RB).sum(1) /
                 (RA.norm(dim=1) * RB.norm(dim=1))).mean())

    out = []
    out.append("MAGNET TEST experiment-401 (untrained GPT-2, paper preprocessing,")
    out.append("library-only pool, leave-one-out; 96 topics x 10 sentences)")
    out.append(f"pool positions: {M.shape[0]}  dim: {M.shape[1]}  layer: {LAYER}")
    out.append(f"self-retrieval (probe top topic == own): {self_ok}/960 "
               f"= {self_ok/960:.3f}  (chance 1/96 = 0.010)")
    out.append(f"split-half top-topic agreement: {agree:.3f}; "
               f"mean rank correlation of topic scores: {rho:.3f}")
    out.append("")
    out.append("Hits per topic (fair share = 10; stolen = hits from other topics' probes):")
    ranked = sorted(topics, key=lambda t: -hits[topics.index(t)])
    for t in ranked:
        h = hits[topics.index(t)]
        out.append(f"  {t:16s} hits={h:3d} stolen={stolen[t]:3d} "
                    f"self={h - stolen[t]:3d}/10")
    out.append("")
    magnets = [t for t in ranked if hits[topics.index(t)] >= 20]
    out.append(f"magnet topics (hits >= 20, twice fair share): {magnets}")
    # Who loses most: self-retrieval per topic, worst first
    per = {}
    for t in topics:
        idx = topic_idx[t]
        per[t] = int((top[idx] == topics.index(t)).sum())
    worst = sorted(topics, key=lambda t: per[t])[:12]
    out.append("weakest self-retrieval topics: " +
               ", ".join(f"{t} {per[t]}/10" for t in worst))
    # Top confusion pairs
    conf = Counter()
    for p in range(len(rows)):
        if top[p] != own[p]:
            conf[(rows[p]["topic"], topics[top[p]])] += 1
    out.append("top confusions (own -> attracted): " +
               ", ".join(f"{a}->{b} x{c}" for (a, b), c in conf.most_common(12)))

    text = "\n".join(out) + "\n"
    with open(os.path.join(HERE, "MAGNET_OUTPUT.txt"), "w") as f:
        f.write(text)
    print(text)
    return 0


if __name__ == "__main__":
    sys.exit(main())
