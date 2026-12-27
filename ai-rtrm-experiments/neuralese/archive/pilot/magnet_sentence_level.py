#!/usr/bin/env python3
"""magnet_sentence_level.py -- FINAL magnet measurement, experiment-401.

Paul's redirection (R-063 s2): re-run magnet test once on the reworded
library (ff62467) WITH sentence-level output, then freeze. No further
rewording rounds; no aggregation study (R-062 proposal withdrawn).

Method identical to magnet_test.py (F-057): untrained GPT-2 small,
hidden_states[11], 768-dim, unit rows; pool = every token position of
960 library sentences (96 topics x 10, practice excluded); paper
preprocessing (subtract pool mean, remove top-64 PCs seed 0,
renormalize, cosine); probe = final-token (".") state; sentence score
= max over positions; topic score = mean top-3; leave-one-out.

Sentence-level output: per probe -- own topic, probe sentence verbatim,
winning topic, best single pool sentence verbatim with matching token
(piece, id, position in sentence) and cosine. Writes
MAGNET_SENTENCE_OUTPUT.txt beside itself.
"""
import json, os, sys
from collections import Counter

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
    assert len(rows) == 960 and len(topics) == 96

    sent_vecs, sent_owner, sent_ids, probes = [], [], [], []
    with torch.no_grad():
        for si, r in enumerate(rows):
            ids = tok(r["text"])["input_ids"]
            hs = model(torch.tensor([ids]).to(dev),
                       output_hidden_states=True).hidden_states[LAYER][0]
            H = F.normalize(hs.float().cpu(), dim=1)
            sent_vecs.append(H); sent_ids.append(ids)
            sent_owner += [si] * len(ids)
            probes.append(H[-1])
    M = torch.cat(sent_vecs)
    owner = torch.tensor(sent_owner)
    # position index within its sentence, per pool row
    pos_in_sent = []
    for ids in sent_ids:
        pos_in_sent += list(range(len(ids)))
    mu = M.mean(0)
    torch.manual_seed(0)
    _, _, V = torch.pca_lowrank(M - mu, q=64)

    def residual(X):
        Xc = X - mu
        return F.normalize(Xc - (Xc @ V) @ V.T, dim=1)

    Rn = residual(M)
    Q = residual(torch.stack(probes))
    sims = Q @ Rn.T  # probe x pool position

    S = torch.full((len(rows), len(rows)), -2.0)
    best_pos = torch.zeros((len(rows), len(rows)), dtype=torch.long)
    for si in range(len(rows)):
        cols = (owner == si).nonzero(as_tuple=True)[0]
        vals, arg = sims[:, cols].max(dim=1)
        S[:, si] = vals
        best_pos[:, si] = cols[arg]
    S.fill_diagonal_(-2.0)

    topic_idx = {t: [i for i, r in enumerate(rows) if r["topic"] == t]
                 for t in topics}

    def topic_scores(halves=None):
        ts = {}
        for t in topics:
            idx = topic_idx[t]
            if halves == "A":
                idx = idx[:5]
            elif halves == "B":
                idx = idx[5:]
            ts[t] = S[:, idx].topk(min(3, len(idx)), dim=1).values.mean(1)
        return torch.stack([ts[t] for t in topics], dim=1)

    TS = topic_scores()
    top = TS.argmax(dim=1)
    own = torch.tensor([topics.index(r["topic"]) for r in rows])
    hits = Counter(top.tolist())
    stolen = Counter(topics[top[p]] for p in range(960) if top[p] != own[p])
    self_ok = int((top == own).sum())
    TSA, TSB = topic_scores("A"), topic_scores("B")
    agree = float((TSA.argmax(1) == TSB.argmax(1)).float().mean())

    def ranks(X):
        return X.argsort(dim=1).argsort(dim=1).float()
    RA, RB = ranks(TSA), ranks(TSB)
    RA = RA - RA.mean(1, keepdim=True); RB = RB - RB.mean(1, keepdim=True)
    rho = float(((RA * RB).sum(1) / (RA.norm(dim=1) * RB.norm(dim=1))).mean())

    out = []
    out.append("FINAL MAGNET MEASUREMENT experiment-401 (untrained GPT-2,")
    out.append("paper preprocessing, library-only pool, leave-one-out;")
    out.append("96 topics x 10 sentences; library at ff62467 rewording)")
    out.append(f"pool positions: {M.shape[0]}  dim: {M.shape[1]}  layer: {LAYER}")
    out.append(f"self-retrieval: {self_ok}/960 = {self_ok/960:.3f} "
               f"(chance 1/96 = 0.010)")
    out.append(f"split-half agreement: {agree:.3f}; rank correlation: {rho:.3f}")
    out.append("")
    out.append("Hits per topic (fair share = 10):")
    for t in sorted(topics, key=lambda t: -hits[topics.index(t)]):
        h = hits[topics.index(t)]
        out.append(f"  {t:16s} hits={h:3d} stolen={stolen[t]:3d} "
                   f"self={h - stolen[t]:3d}/10")
    magnets = [t for t in topics if hits[topics.index(t)] >= 20]
    out.append(f"magnet topics (hits >= 20): {magnets}")
    per = {t: int((top[topic_idx[t]] == topics.index(t)).sum()) for t in topics}
    worst = sorted(topics, key=lambda t: per[t])[:12]
    out.append("weakest self-retrieval: " +
               ", ".join(f"{t} {per[t]}/10" for t in worst))
    conf = Counter((rows[p]["topic"], topics[top[p]])
                   for p in range(960) if top[p] != own[p])
    out.append("top confusions: " +
               ", ".join(f"{a}->{b} x{c}" for (a, b), c in conf.most_common(12)))
    out.append("")
    out.append("SENTENCE-LEVEL: probe -> winning topic; best pool sentence")
    out.append("with matching token (piece id @position) and cosine.")
    for p in range(960):
        bs = int(S[p].argmax())          # best single pool sentence
        bp = int(best_pos[p, bs])        # its best pool position
        si = int(owner[bp]); ps = pos_in_sent[bp]
        tid = sent_ids[si][ps]
        piece = tok.decode([tid]).replace("\n", "\\n")
        mark = "OK " if top[p] == own[p] else "MISS"
        out.append(f"[{mark}] own={rows[p]['topic']} win={topics[top[p]]} "
                   f"probe={rows[p]['text']!r}")
        out.append(f"       best pool ({rows[bs]['topic']}, cos={float(S[p,bs]):.4f}, "
                   f"token={piece!r} id={tid} pos={ps}): {rows[bs]['text']!r}")
    text = "\n".join(out) + "\n"
    with open(os.path.join(HERE, "MAGNET_SENTENCE_OUTPUT.txt"), "w") as f:
        f.write(text)
    print("\n".join(out[:130]))
    print(f"... sentence-level lines: 960 probes written")
    return 0


if __name__ == "__main__":
    sys.exit(main())
