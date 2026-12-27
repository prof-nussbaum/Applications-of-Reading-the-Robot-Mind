#!/usr/bin/env python3
"""Experiment-401 PRE-LOCK PILOT -- UNSCORED, practice topics only.

Accepted by Francis under working-agreement point 4 (R-055 proposal,
R-056 corrections). Exact locked recipe (PROTOCOL.md v0.3 sections 2-3, 6)
on the 12-topic practice library (furniture, birds; 10 sentences each,
check_library.py 0 problems), 3 seeds -- mirroring the scored structure
at practice scale. Bars were agreed before this pilot (R-055) and do not
move whatever it shows; no scored topic is touched.

Recipe per receiver (seed): distinct seeded 3-symbol codes from 16 new
tokens <s00>..<s15>, fresh embeddings (seed set before resize);
receiver lines "Message: <code>. It means: <item>." x6 and sender lines
"Say <item> in code: <code>." x6; plain SGD lr 5e-4, no momentum,
batch 1, 200 epochs, seeded shuffling. Readout: pool = practice library
through the fine-tuned receiver, every position, sentence score = best
position; paper preprocessing (unit states, pool mean subtracted,
top-64 principal directions removed, cosine on residuals); topic score
= mean of top-3 sentence scores. Primary: last code symbol, layer 11.
Secondary: colon of "It means:", all layers, raw final-token cosine.
Rivals reported: chance 1/12, output matching (behaviour), untrained
receiver readout (seed 411 codes/embeddings, no training). Keyword
search fails by construction (code symbols occur in no library
sentence) and is not run.

Presence probe (R-056 correction): within-code-state. A linear probe is
trained on code states (last symbol; also colon) from two receivers
(independent codes and weights) and tested on the third, rotating;
nearest-centroid reported beside it. This asks whether the item is
present in the code state at all, unlike the F-053 diagnostic probe,
which trained on English library states and tested on code states
(English-to-code transfer, not presence). Caveat stated in advance:
cross-receiver transfer also requires the three fine-tuned state spaces
to stay aligned, so a weak probe does not by itself prove absence.

PREDICTED (stated before the run): if the diagnostic's weakness was a
property of the toy (receiver-only lines, 4 sentences/topic, cross-
mentions), the locked recipe at layer 11, last symbol, should land
materially above the diagnostic's 5/24 and toward the 0.60 bar; the
presence probe should beat chance (1/12) if the item is present in the
code state. If both stay low, we lock knowing the bar will probably be
missed, and say so in the protocol (R-055).

Usage: pilot_exact_recipe.py practice_library.jsonl records.jsonl
"""
import hashlib
import json
import random
import sys
import time

import torch
import torch.nn.functional as F
from transformers import GPT2LMHeadModel, GPT2Tokenizer

SEEDS = [411, 412, 413]
EPOCHS, LR = 200, 5e-4
SYMBOLS = ["<s%02d>" % i for i in range(16)]


def load_library(path):
    rows = [json.loads(l) for l in open(path) if l.strip()]
    items = sorted({r["topic"] for r in rows})
    lib = {t: [r["text"] for r in rows if r["topic"] == t] for t in items}
    digest = hashlib.sha256(open(path, "rb").read()).hexdigest()
    return items, lib, digest


def make_codes(items, seed):
    rng = random.Random(seed)
    codes, used = {}, set()
    for it in items:
        while True:
            c = tuple(rng.choice(SYMBOLS) for _ in range(3))
            if c not in used:
                used.add(c)
                codes[it] = c
                break
    return codes


def build_model(tok, seed, dev):
    torch.manual_seed(seed)
    model = GPT2LMHeadModel.from_pretrained("gpt2")
    model.resize_token_embeddings(len(tok))
    return model.to(dev)


def train_receiver(model, tok, items, codes, seed, dev):
    texts = []
    for it in items:
        texts += ["Message: %s. It means: %s." % (" ".join(codes[it]), it)] * 6
        texts += ["Say %s in code: %s." % (it, " ".join(codes[it]))] * 6
    enc = [tok(t, return_tensors="pt")["input_ids"].to(dev) for t in texts]
    model.train()
    opt = torch.optim.SGD(model.parameters(), lr=LR)
    n = len(texts)
    t0 = time.time()
    for ep in range(EPOCHS):
        perm = torch.randperm(
            n, generator=torch.Generator().manual_seed((seed + 1) * 100000 + ep))
        tot = None
        for i in perm.tolist():
            ids = enc[i]
            loss = model(ids, labels=ids).loss
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            # Logging only: accumulate on-device, sync once per epoch.
            # (loss.item() per step cost ~45ms/step in sync overhead.)
            tot = loss.detach() if tot is None else tot + loss.detach()
        if ep == 0 or (ep + 1) % 40 == 0 or ep + 1 == EPOCHS:
            print("  seed %d epoch %d/%d loss=%.4f t=%.0fs"
                  % (seed, ep + 1, EPOCHS, tot.item() / n, time.time() - t0),
                  flush=True)
    model.eval()
    return time.time() - t0


def hidden(model, tok, text, dev):
    ids = tok(text)["input_ids"]
    with torch.no_grad():
        hs = model(torch.tensor([ids]).to(dev),
                   output_hidden_states=True).hidden_states
    return ids, [F.normalize(h[0].float().cpu(), dim=1) for h in hs]


def readout(model, tok, items, lib, codes, dev):
    """Return per-position, per-layer correct counts and L11 records."""
    pool_texts = [(t, s) for t in items for s in lib[t]]
    pool = [hidden(model, tok, s, dev) for _, s in pool_texts]
    queries = {}
    for it in items:
        _, H = hidden(model, tok, "Message: %s." % " ".join(codes[it]), dev)
        _, H2 = hidden(model, tok,
                       "Message: %s. It means:" % " ".join(codes[it]), dev)
        queries[it] = {"symbol": [H[L][-2] for L in range(13)],
                       "colon": [H2[L][-1] for L in range(13)]}

    def topic_scores(sent_scores):
        ts = {}
        for t in items:
            s = sorted((sent_scores[i] for i, (tt, _) in enumerate(pool_texts)
                        if tt == t), reverse=True)
            ts[t] = sum(s[:3]) / 3.0
        return ts

    counts = {(pos, m): [0] * 13 for pos in ("symbol", "colon")
              for m in ("paper", "raw")}
    records = []
    for L in range(13):
        # Paper preprocessing for this layer, shared by both positions.
        vecs, owner = [], []
        for si, (ids, H) in enumerate(pool):
            for p in range(len(ids)):
                vecs.append(H[L][p])
                owner.append(si)
        M = torch.stack(vecs)
        mu = M.mean(0)
        torch.manual_seed(0)
        _, _, V = torch.pca_lowrank(M - mu, q=64)

        def residual(X):
            Xc = X - mu
            return F.normalize(Xc - (Xc @ V) @ V.T, dim=1)

        Rn = residual(M)
        owner_t = torch.tensor(owner)
        P_raw = torch.stack([H[L][-1] for _, H in pool])
        for pos in ("symbol", "colon"):
            for it in items:
                q = queries[it][pos][L].unsqueeze(0)
                sims = (residual(q) @ Rn.T)[0]
                sent = [float(sims[owner_t == si].max())
                        for si in range(len(pool_texts))]
                ts = topic_scores(sent)
                ranked = sorted(ts.items(), key=lambda kv: -kv[1])
                counts[(pos, "paper")][L] += int(ranked[0][0] == it)
                if L == 11:
                    records.append({
                        "item": it, "position": pos, "method": "paper",
                        "layer": 11, "answer": ranked[0][0],
                        "correct": ranked[0][0] == it,
                        "top_score": round(ranked[0][1], 4),
                        "runner_up": ranked[1][0],
                        "margin": round(ranked[0][1] - ranked[1][1], 4),
                        "true_topic_rank": [t for t, _ in ranked].index(it) + 1,
                        "true_topic_score": round(ts[it], 4),
                    })
                raw_sent = (P_raw @ queries[it][pos][L]).tolist()
                ts_raw = topic_scores(raw_sent)
                counts[(pos, "raw")][L] += int(
                    max(ts_raw, key=ts_raw.get) == it)
    return counts, records, queries


def behaviour(model, tok, items, codes, dev):
    ok = 0
    for it in items:
        ids = tok("Message: %s. It means:" % " ".join(codes[it]),
                  return_tensors="pt")["input_ids"].to(dev)
        with torch.no_grad():
            nxt = model(ids).logits[0, -1].argmax().item()
        ok += int(tok.decode([nxt]).strip() == it)
    return ok


def presence_probe(states_by_seed, items):
    """states_by_seed: {seed: {pos: {item: [13 x 768]}}}. Rotate held-out
    receiver; linear probe + nearest centroid, per position and layer."""
    out = {}
    for pos in ("symbol", "colon"):
        for method in ("linear", "centroid"):
            per_layer = []
            for L in range(13):
                correct = 0
                for held in SEEDS:
                    train_seeds = [s for s in SEEDS if s != held]
                    X = torch.stack([states_by_seed[s][pos][it][L]
                                     for s in train_seeds for it in items])
                    y = torch.tensor([items.index(it)
                                      for s in train_seeds for it in items])
                    Xte = torch.stack([states_by_seed[held][pos][it][L]
                                       for it in items])
                    if method == "linear":
                        torch.manual_seed(0)
                        lin = torch.nn.Linear(768, len(items))
                        o = torch.optim.Adam(lin.parameters(), lr=0.01,
                                             weight_decay=1e-3)
                        for _ in range(300):
                            loss = F.cross_entropy(lin(X), y)
                            o.zero_grad()
                            loss.backward()
                            o.step()
                        with torch.no_grad():
                            pred = lin(Xte).argmax(1)
                    else:
                        cents = torch.stack(
                            [X[y == k].mean(0) for k in range(len(items))])
                        pred = (F.normalize(Xte, dim=1)
                                @ F.normalize(cents, dim=1).T).argmax(1)
                    correct += int((pred == torch.arange(len(items))).sum())
                per_layer.append(correct)
            out[(pos, method)] = per_layer
    return out


def main():
    lib_path, records_path = sys.argv[1], sys.argv[2]
    items, lib, digest = load_library(lib_path)
    print("PILOT UNSCORED practice-only items=%d chance=1/%d seeds=%s"
          % (len(items), len(items), SEEDS), flush=True)
    print("practice library sha256", digest, flush=True)
    print("items", items, flush=True)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    tok = GPT2Tokenizer.from_pretrained("gpt2")
    tok.add_special_tokens({"additional_special_tokens": SYMBOLS})
    tok.pad_token = tok.eos_token
    print("transformers vocab", len(tok), "device", dev, flush=True)

    all_records = []
    states_by_seed = {}
    summary = {}
    t_start = time.time()

    # Untrained rival (seed 411 codes and embedding init, no training).
    codes = make_codes(items, SEEDS[0])
    model = build_model(tok, SEEDS[0], dev)
    model.eval()
    counts, _, _ = readout(model, tok, items, lib, codes, dev)
    for (pos, m), v in sorted(counts.items()):
        print("untrained %-6s %-5s by layer: %s (L11=%d/%d)"
              % (pos, m, v, v[11], len(items)), flush=True)
    summary["untrained"] = {"%s/%s" % k: v for k, v in counts.items()}
    del model
    torch.cuda.empty_cache()

    for seed in SEEDS:
        codes = make_codes(items, seed)
        print("seed %d codes %s" % (seed, {k: " ".join(v)
                                           for k, v in codes.items()}),
              flush=True)
        model = build_model(tok, seed, dev)
        secs = train_receiver(model, tok, items, codes, seed, dev)
        beh = behaviour(model, tok, items, codes, dev)
        print("seed %d behaviour next-word exact: %d/%d train_s=%.0f"
              % (seed, beh, len(items), secs), flush=True)
        counts, records, queries = readout(model, tok, items, lib, codes, dev)
        for r in records:
            r["seed"] = seed
        all_records += records
        states_by_seed[seed] = {
            pos: {it: queries[it][pos] for it in items}
            for pos in ("symbol", "colon")}
        for (pos, m), v in sorted(counts.items()):
            print("seed %d %-6s %-5s by layer: %s (L11=%d/%d)"
                  % (seed, pos, m, v, v[11], len(items)), flush=True)
        summary[str(seed)] = {"behaviour": beh,
                              "counts": {"%s/%s" % k: v
                                         for k, v in counts.items()}}
        del model
        torch.cuda.empty_cache()

    probe = presence_probe(states_by_seed, items)
    total = len(items) * len(SEEDS)
    for (pos, m), v in sorted(probe.items()):
        print("presence %-6s %-8s by layer: %s (L11=%d/%d)"
              % (pos, m, v, v[11], total), flush=True)
    summary["presence"] = {"%s/%s" % k: v for k, v in probe.items()}

    # Headline pilot numbers at L11.
    for pos in ("symbol", "colon"):
        for m in ("paper", "raw"):
            c = sum(summary[str(s)]["counts"]["%s/%s" % (pos, m)][11]
                    for s in SEEDS)
            print("HEADLINE L11 %-6s %-5s %d/%d = %.3f"
                  % (pos, m, c, total, c / total), flush=True)
    print("HEADLINE L11 presence symbol linear %d/%d = %.3f"
          % (probe[("symbol", "linear")][11], total,
             probe[("symbol", "linear")][11] / total), flush=True)

    with open(records_path, "w") as fh:
        for r in all_records:
            fh.write(json.dumps(r) + "\n")
    print("records written", len(all_records), records_path, flush=True)
    print("RESULT_JSON", json.dumps(summary), flush=True)
    print("PILOT DONE time_s=%.0f" % (time.time() - t_start), flush=True)


if __name__ == "__main__":
    main()
