#!/usr/bin/env python3
"""Experiment-401 pilot seed 411 EXACT token-level extraction (unscored).

Retrains seed 411 with the exact pilot recipe (pilot_exact_recipe.py) and
extracts, for swan (primary) and eagle (secondary):
  - exact token sequence fed to the model (pieces + IDs, positions marked)
  - top-10 nearest pool occurrences at last-symbol / period / colon,
    layer 11, under paper preprocessing and under raw cosine
  - logit-lens top-10 vocabulary tokens at those positions, layer 11
    (a different measure from RTRM, labelled as such)

Recipe (identical to pilot): receiver lines "Message: <code>. It means:
<item>." x6 AND sender lines "Say <item> in code: <code>." x6 per item;
plain SGD lr 5e-4, no momentum, batch 1, 200 epochs, seeded shuffling
perm seed (seed+1)*100000+ep; fresh embeddings (torch.manual_seed(seed)
before from_pretrained + resize_token_embeddings).
Pool: 120 practice-library sentences through the fine-tuned receiver.
Paper preprocessing: every position of every pool sentence, states
unit-normalized, pool mean subtracted, top-64 principal directions
(torch.pca_lowrank q=64, manual_seed 0) removed, residuals renormalized,
cosine = dot product of residuals; sentence score = max over positions;
topic score = mean of top-3 sentence scores.
Raw: cosine between unit-normalized query state and unit-normalized
FINAL-token pool sentence states; topic score = mean of top-3.
"""
import hashlib
import json
import random
import sys
import time

import torch
import torch.nn.functional as F
from transformers import GPT2LMHeadModel, GPT2Tokenizer

SEED = 411
EPOCHS, LR = 200, 5e-4
SYMBOLS = ["<s%02d>" % i for i in range(16)]
LAYER = 11
EXPECTED_CODES = {
    'bed': '<s06> <s00> <s10>', 'chair': '<s06> <s06> <s07>',
    'duck': '<s15> <s12> <s06>', 'eagle': '<s00> <s03> <s06>',
    'lamp': '<s02> <s11> <s09>', 'owl': '<s10> <s01> <s01>',
    'parrot': '<s07> <s13> <s06>', 'robin': '<s04> <s00> <s02>',
    'shelf': '<s03> <s04> <s08>', 'sofa': '<s03> <s02> <s10>',
    'swan': '<s07> <s08> <s11>', 'table': '<s09> <s04> <s15>'}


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
    print("training texts: %d (12 items x (6 receiver + 6 sender))" % len(texts))
    print("example receiver line: %r" % texts[0])
    print("example sender line:   %r" % texts[6])
    enc = [tok(t, return_tensors="pt")["input_ids"].to(dev) for t in texts]
    model.train()
    opt = torch.optim.SGD(model.parameters(), lr=LR)
    n = len(texts)
    t0 = time.time()
    final = None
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
            tot = loss.detach() if tot is None else tot + loss.detach()
        final = tot.item() / n
        if ep == 0 or (ep + 1) % 40 == 0 or ep + 1 == EPOCHS:
            print("  seed %d epoch %d/%d loss=%.4f t=%.0fs"
                  % (seed, ep + 1, EPOCHS, final, time.time() - t0), flush=True)
    model.eval()
    return final


def hidden_all(model, tok, text, dev):
    ids = tok(text)["input_ids"]
    with torch.no_grad():
        hs = model(torch.tensor([ids]).to(dev),
                   output_hidden_states=True).hidden_states
    return ids, hs


def unit(h):
    return F.normalize(h[0].float().cpu(), dim=1)


def main():
    lib_path = sys.argv[1]
    items, lib, digest = load_library(lib_path)
    print("EXACT411 UNSCORED items=%s" % items)
    print("practice library sha256", digest)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    tok = GPT2Tokenizer.from_pretrained("gpt2")
    tok.add_special_tokens({"additional_special_tokens": SYMBOLS})
    print("vocab", len(tok), "device", dev)
    print("symbol token ids:", {s: tok.convert_tokens_to_ids(s) for s in SYMBOLS})

    codes = make_codes(items, SEED)
    got = {k: " ".join(v) for k, v in codes.items()}
    print("seed 411 codes", got)
    if got != EXPECTED_CODES:
        print("STOP: codes do not reproduce pilot table")
        sys.exit(2)
    print("codes reproduce pilot PILOT_OUTPUT.txt exactly: YES")

    model = build_model(tok, SEED, dev)
    final_loss = train_receiver(model, tok, items, codes, SEED, dev)
    print("final epoch mean loss %.4f (pilot seed 411: 0.2559)" % final_loss)
    torch.save(model.state_dict(), "exact411_checkpoint.pt")
    print("checkpoint saved exact411_checkpoint.pt")

    # Behaviour: next-word exact (pilot metric) + greedy full-name.
    nw = 0
    full = 0
    for it in items:
        prompt = "Message: %s. It means:" % " ".join(codes[it])
        ids = tok(prompt, return_tensors="pt")["input_ids"].to(dev)
        with torch.no_grad():
            nxt = model(ids).logits[0, -1].argmax().item()
            gen = model.generate(ids, max_new_tokens=5, do_sample=False,
                                 pad_token_id=tok.eos_token_id)
        cont = tok.decode(gen[0][ids.shape[1]:])
        ok_nw = tok.decode([nxt]).strip() == it
        ok_full = cont.strip().startswith(it)
        nw += int(ok_nw)
        full += int(ok_full)
        print("behaviour %-7s next_token=%r (%s) greedy_continuation=%r (%s)"
              % (it, tok.decode([nxt]), ok_nw, cont, ok_full))
    print("behaviour next-word exact %d/12 ; greedy full-name %d/12" % (nw, full))

    # Pool at layer 11.
    pool_texts = [(t, s) for t in items for s in lib[t]]
    pool = []
    for _, s in pool_texts:
        ids, hs = hidden_all(model, tok, s, dev)
        pool.append((ids, unit(hs[LAYER])))
    vecs, owner, pos_in_sent = [], [], []
    for si, (ids, H) in enumerate(pool):
        for p in range(len(ids)):
            vecs.append(H[p])
            owner.append(si)
            pos_in_sent.append(p)
    M = torch.stack(vecs)
    mu = M.mean(0)
    torch.manual_seed(0)
    _, _, V = torch.pca_lowrank(M - mu, q=64)

    def residual(X):
        Xc = X - mu
        return F.normalize(Xc - (Xc @ V) @ V.T, dim=1)

    Rn = residual(M)
    owner_t = torch.tensor(owner)
    P_raw = torch.stack([H[-1] for _, H in pool])
    print("pool: %d sentences, %d positions total, layer %d"
          % (len(pool_texts), len(vecs), LAYER))

    def topic_scores(sent_scores):
        ts = {}
        for t in items:
            s = sorted((sent_scores[i] for i, (tt, _) in enumerate(pool_texts)
                        if tt == t), reverse=True)
            ts[t] = sum(s[:3]) / 3.0
        return ts

    result = {"seed": SEED, "final_loss": final_loss,
              "behaviour_next_word": nw, "behaviour_full_name": full,
              "items": {}}
    for item in ("swan", "eagle"):
        prompt = "Message: %s. It means:" % " ".join(codes[item])
        ids, hs = hidden_all(model, tok, prompt, dev)
        pieces = tok.convert_ids_to_tokens(ids)
        print("\n=== ITEM %s ===" % item)
        print("prompt exactly: %r" % prompt)
        print("token sequence fed to model (index: piece id decoded):")
        for i, (pid, piece) in enumerate(zip(ids, pieces)):
            print("  [%d] piece=%r id=%d decoded=%r"
                  % (i, piece, pid, tok.decode([pid])))
        # positions: last symbol = index 4, period 5, It 6, means 7, colon 8
        # indices verified against printed token sequence: spaces are
        # separate tokens (id 220) between code symbols.
        pos_idx = {"last_symbol": 7, "period": 8, "It": 9, "means": 10,
                   "colon": 11}
        assert pieces[7].startswith("<s") and pieces[8] == "." \
            and pieces[11] == ":", pieces
        print("marked positions:", {k: (v, pieces[v], ids[v])
                                    for k, v in pos_idx.items()})
        H = unit(hs[LAYER])
        # causal-equivalence check vs pilot's shorter symbol prompt
        short = "Message: %s." % " ".join(codes[item])
        sids, shs = hidden_all(model, tok, short, dev)
        sH = unit(shs[LAYER])
        print("causal check: |symbol state full - short| max=%.2e ; "
              "|period state full - short| max=%.2e"
              % ((H[7] - sH[-2]).abs().max().item(),
                 (H[8] - sH[-1]).abs().max().item()))
        entry = {"prompt": prompt, "ids": ids, "pieces": pieces,
                 "positions": {}}
        for pos_name in ("last_symbol", "period", "colon"):
            q = H[pos_idx[pos_name]].unsqueeze(0)
            # paper: occurrence-level sims
            sims = (residual(q) @ Rn.T)[0]
            top = torch.topk(sims, 10)
            sent = [float(sims[owner_t == si].max())
                    for si in range(len(pool_texts))]
            ts = topic_scores(sent)
            ranked = sorted(ts.items(), key=lambda kv: -kv[1])
            true_rank = [t for t, _ in ranked].index(item) + 1
            print("\n-- %s @ %s (token %r id %d) layer %d PAPER preprocessing --"
                  % (item, pos_name, pieces[pos_idx[pos_name]],
                     ids[pos_idx[pos_name]], LAYER))
            print("top-10 nearest pool OCCURRENCES (sentence position states):")
            occ = []
            for rank, (sim, oi) in enumerate(
                    zip(top.values.tolist(), top.indices.tolist()), 1):
                si = owner[oi]
                p = pos_in_sent[oi]
                spiece = tok.convert_ids_to_tokens([pool[si][0][p]])[0]
                print("  %2d. cos=%.4f topic=%s sent_pos=%d token=%r sentence=%r"
                      % (rank, sim, pool_texts[si][0], p, spiece,
                         pool_texts[si][1]))
                occ.append({"rank": rank, "cos": round(sim, 4),
                            "topic": pool_texts[si][0], "sent_pos": p,
                            "token": spiece, "sentence": pool_texts[si][1]})
            print("topic scores (mean top-3 sentence scores), all 12 ranked:")
            for rank, (t, sc) in enumerate(ranked, 1):
                print("  %2d. %-7s %.4f%s" % (rank, t, sc,
                                              "  <-- TRUE" if t == item else ""))
            print("true topic %s rank %d score %.4f" % (item, true_rank, ts[item]))
            # raw: final-token sentence states
            raw_sims = (P_raw @ q[0]).tolist()
            order = sorted(range(len(pool_texts)),
                           key=lambda i: -raw_sims[i])[:10]
            ts_raw = topic_scores(raw_sims)
            ranked_raw = sorted(ts_raw.items(), key=lambda kv: -kv[1])
            true_rank_raw = [t for t, _ in ranked_raw].index(item) + 1
            print("-- %s @ %s layer %d RAW cosine (final-token pool states) --"
                  % (item, pos_name, LAYER))
            print("top-10 nearest pool SENTENCES (final-token state):")
            raw_occ = []
            for rank, si in enumerate(order, 1):
                fpiece = tok.convert_ids_to_tokens([pool[si][0][-1]])[0]
                print("  %2d. cos=%.4f topic=%s final_token=%r sentence=%r"
                      % (rank, raw_sims[si], pool_texts[si][0], fpiece,
                         pool_texts[si][1]))
                raw_occ.append({"rank": rank, "cos": round(raw_sims[si], 4),
                                "topic": pool_texts[si][0],
                                "final_token": fpiece,
                                "sentence": pool_texts[si][1]})
            print("raw topic ranking: %s"
                  % [(t, round(sc, 4)) for t, sc in ranked_raw])
            print("raw true topic %s rank %d score %.4f"
                  % (item, true_rank_raw, ts_raw[item]))
            entry["positions"][pos_name] = {
                "paper_top10_occurrences": occ,
                "paper_topic_ranking": [(t, round(sc, 4)) for t, sc in ranked],
                "paper_true_rank": true_rank,
                "raw_top10_sentences": raw_occ,
                "raw_topic_ranking": [(t, round(sc, 4)) for t, sc in ranked_raw],
                "raw_true_rank": true_rank_raw}
        # Logit lens layer 11 + actual next-token (layer 12) for reference.
        for pos_name in ("last_symbol", "period", "colon"):
            p = pos_idx[pos_name]
            with torch.no_grad():
                h11 = hs[LAYER][0, p].float()
                logits11 = model.lm_head(model.transformer.ln_f(h11))
                logits12 = model.lm_head(model.transformer.ln_f(
                    hs[12][0, p].float()))
            for label, lg in (("LOGIT LENS layer 11 (ln_f + lm_head on "
                               "hidden_states[11])", logits11),
                              ("ACTUAL next-token logits (layer 12, "
                               "model output)", logits12)):
                top = torch.topk(lg, 10)
                print("\n-- %s @ %s %s top-10 vocab tokens --"
                      % (item, pos_name, label))
                lst = []
                for rank, (val, tid) in enumerate(
                        zip(top.values.tolist(), top.indices.tolist()), 1):
                    piece = tok.convert_ids_to_tokens([tid])[0]
                    print("  %2d. logit=%8.4f id=%d piece=%r decoded=%r"
                          % (rank, val, tid, piece, tok.decode([tid])))
                    lst.append({"rank": rank, "logit": round(val, 4),
                                "id": tid, "piece": piece,
                                "decoded": tok.decode([tid])})
                entry["positions"][pos_name][
                    "logit_lens_L11" if "LENS" in label else "actual_next"] = lst
        result["items"][item] = entry
    with open(sys.argv[2], "w") as fh:
        json.dump(result, fh, indent=1)
    print("\nEXACT411 DONE json written", sys.argv[2])


if __name__ == "__main__":
    main()
