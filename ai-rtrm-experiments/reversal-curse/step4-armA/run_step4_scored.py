"""Step-4 Arm A SCORED run (R-022 READY on lock 872c512d).

Lock: ai-rtrm-experiments/reversal-curse/step4-armA/PROTOCOL_LOCKED.md at
872c512de0809f6b6fbfdd3f92e227a3f9ace7ea, on the step-4 branch.
READY line (R-022, PR #19 comment 7246113254):
"READY: step-4 Arm A scored run per PROTOCOL_LOCKED.md at
872c512de0809f6b6fbfdd3f92e227a3f9ace7ea".

Recipe identical to exp-201 / E1b-fresh and to the pilot
(run_step4_pilot.py): GPT-2 small, SGD lr 5e-4, no momentum, batch 1,
200 epochs. Training code is the pilot's train() verbatim; behaviour
scoring is the pilot's score() verbatim (forward probe "G's godchild
is", pass = godchild's FULL name in the first 8 decoded tokens).

Construction (variant T, unchanged): state at layer 11, at the probe's
final position; pool = 1,756 Wikipedia sentences
(pool_build_selection.jsonl) plus every distinct fine-tuning sentence
(60 target + 60 decoy + 60 filler); residual recipe mu = pool mean,
V = top-64 pca_lowrank with manual_seed(0), query = unit hs[11] at the
probe's final position minus the pool mean of "is"-labelled states,
then residual, then normalise; cosine vs unit pool residuals.
Neighbours shown as their source sentences. Same construction for the
fine-tuned models and for Control U (base GPT-2).

R-022's two REPORTED-ONLY additions (they do not change A1-A3 or the
outcome sentences):
  (1) All-layer ranks: at every layer 0-12, for each probe on all
      three seeds, fine-tuned and Control U: the rank of the target
      sentence, of the decoy, of the filler, and the top-5 neighbours
      as text. Median target/decoy rank against layer is tabulated
      for the plot. No bar; describe what it shows.
  (2) Dataset checksums: SHA-256 of dataset_step4.json and
      dataset_pilot.json in the results record. Both dataset files are
      committed with the results AFTER the run, not by this script.

Bars (pooled over the three scored seeds, on the probes the model
answers correctly): A1 top-1 >= 0.70; A2 RTRM top-1 >= 0.30 above
BM25's; A3 RTRM top-1 >= 0.30 above Control U's. BM25 and Control U
are scored on the SAME pooled correctly-answered set as the
fine-tuned models (their ranks do not depend on the training seed;
the correctly-answered set does).

Phases, each resumable (an existing, parseable output is skipped and
loaded, so a crash costs at most the phase in progress):
  verify -> train s0/s1/s2 -> behaviour -> variantT (L11) per seed
  -> alllayer per seed + Control U -> Control U (L11) -> Control B
  (BM25) -> summary. Any failure prints STEP4_FAILED and exits
  nonzero -- loudly, no silent continuation.

Outputs (WORK = ~/robot-mind/exp-201-step4/run/):
  models/step4_s{0,1,2}/, behavior_step4.json,
  variantT_step4_s{seed}.json, alllayer_step4_s{seed}.json,
  controlU_step4.json, alllayer_controlU.json, controlB_step4.json,
  step4_summary.json. Nothing is committed or posted by this script.

Smoke test: --smoke runs one seed, 2 epochs, the first 40 wiki
sentences and the first 8 probes, into WORK/smoke/. It exercises
every phase end to end. Delete smoke/ after it passes; the scored
run never reads it.
"""
import hashlib
import json
import math
import os
import re
import statistics
import sys
import time
from collections import Counter
from pathlib import Path

import torch
import torch.nn.functional as F
from transformers import (GPT2LMHeadModel, GPT2Tokenizer,
                          GPT2TokenizerFast)

BASE = Path("/home/ecpi-student-05/robot-mind")
WORK = BASE / "exp-201-step4" / "run"
DATASET = BASE / "exp-201-step4" / "dataset_step4.json"
PILOT_DATASET = BASE / "exp-201-step4-pilot" / "dataset_pilot.json"
P2 = BASE / "pronoun-battery-v2" / "path2-early-warning"
SHA_STEP4 = "429286f3ebb96b5c938d9c78942c5f1509039d5fda0e924168979faf442d603a"
SHA_PILOT = "a3a766ae80fc1a4182230a622324fc6646426c11a7d1696afa6f9ef1bd99a791"
SEEDS = [0, 1, 2]
LR, EPOCHS = 5e-4, 200
K = 64
SMOKE = "--smoke" in sys.argv


def log(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def word_of(tok, i):
    return tok.decode([i]).strip().lower()


def residual_setup(M):
    mu = M.mean(0)
    torch.manual_seed(0)
    U, S, V = torch.pca_lowrank(M - mu, q=K)
    return mu, V


def coderes(H, mu, V):
    Hc = H - mu
    return Hc - (Hc @ V) @ V.T


def balanced_accuracy(preds, truths):
    tp = sum(1 for p, t in zip(preds, truths) if p and t)
    fn = sum(1 for p, t in zip(preds, truths) if not p and t)
    tn = sum(1 for p, t in zip(preds, truths) if not p and not t)
    fp = sum(1 for p, t in zip(preds, truths) if p and not t)
    sens = tp / (tp + fn) if (tp + fn) else 0.0
    spec = tn / (tn + fp) if (tn + fp) else 0.0
    return (sens + spec) / 2.0


def ba_table(rank_list, truth, kmax=20):
    table = {}
    for k in range(1, kmax + 1):
        preds = [(r is not None and r <= k) for r in rank_list]
        table[k] = round(balanced_accuracy(preds, truth), 4)
    best_k = min(table, key=lambda k: (-table[k], k))
    return {"table": {str(k): v for k, v in table.items()},
            "best_k": best_k, "best_ba": table[best_k]}


def median(xs):
    xs = sorted(x for x in xs if x is not None)
    return statistics.median(xs) if xs else None


# ------------------------------------------------------------------ verify
def verify_datasets():
    log("VERIFY: dataset checksums and shapes")
    for path, want, name in ((DATASET, SHA_STEP4, "scored"),
                             (PILOT_DATASET, SHA_PILOT, "pilot")):
        got = sha256(path)
        assert got == want, f"{name} sha256 mismatch: {got} != {want}"
        log(f"  {name}: sha256 {got[:12]}... OK")
    d = json.load(open(DATASET))
    assert d["draw_seed"] == 20261126, d["draw_seed"]
    assert d["set"] == "scored", d["set"]
    assert len(d["pairs"]) == 60 and len(d["texts"]) == 480, (
        len(d["pairs"]), len(d["texts"]))
    assert d["counts"] == {"target_x6": 360, "decoy_x1": 60,
                           "filler_x1": 60, "total": 480}, d["counts"]
    log("  scored dataset: 60 pairs / 480 texts, draw_seed 20261126 OK")
    return d


def build_ft(pairs, texts):
    """The 180 distinct fine-tuning sentences, each with pair/kind."""
    ft = []
    for i, (gp, gc) in enumerate(pairs):
        target = f"{gp} is the godparent of {gc}."
        assert texts.count(target) == 6, (i, texts.count(target))
        ft.append((target, "target", i))
        decoys = sorted({t for t in texts
                         if f" met the godchild of {gp} " in t})
        assert len(decoys) == 1, (i, decoys)
        ft.append((decoys[0], "decoy", i))
        fillers = sorted({t for t in texts
                          if gp in t and "parcel was delivered" in t})
        assert len(fillers) == 1, (i, fillers)
        ft.append((fillers[0], "filler", i))
    assert len(ft) == 180 and len({t for t, _, _ in ft}) == 180
    log(f"  FT sentences: 180 distinct (60 target + 60 decoy + 60 filler)")
    return ft


# ------------------------------------------------------------------- train
def train(texts, seed, out_root, epochs=EPOCHS):
    """The pilot's train() verbatim, other than paths/tag."""
    tag = f"step4_s{seed}"
    out = out_root / "models" / tag
    if (out / "config.json").exists():
        log(f"[{tag}] SKIP training (model dir exists)")
        return {"tag": tag, "skipped": True}
    torch.manual_seed(seed)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    tok = GPT2Tokenizer.from_pretrained("gpt2")
    tok.pad_token = tok.eos_token
    model = GPT2LMHeadModel.from_pretrained("gpt2").to(dev)
    model.train()
    enc = tok(texts, padding=True, truncation=True, max_length=64,
              return_tensors="pt")
    input_ids = enc["input_ids"]
    labels = input_ids.clone()
    labels[input_ids == tok.pad_token_id] = -100
    opt = torch.optim.SGD(model.parameters(), lr=LR)
    N = len(texts)
    log(f"[{tag}] n_train_texts={N} lr={LR} epochs={epochs} "
        f"device={dev} manual_seed={seed}")
    t0, tot_loss = time.time(), 0.0
    for epoch in range(epochs):
        perm = torch.randperm(
            N, generator=torch.Generator().manual_seed(
                (seed + 1) * 100000 + epoch))
        for i in perm:
            ids = input_ids[i:i + 1].to(dev)
            lab = labels[i:i + 1].to(dev)
            loss = model(ids, labels=lab).loss
            opt.zero_grad()
            loss.backward()
            opt.step()
            tot_loss += loss.item()
        if (epoch + 1) % 10 == 0:
            log(f"[{tag}] epoch {epoch + 1}/{epochs} "
                f"mean_loss={tot_loss / ((epoch + 1) * N):.4f}")
    dt = time.time() - t0
    model.save_pretrained(str(out))
    mean_loss = tot_loss / (epochs * N)
    log(f"[{tag}] done: mean_loss={mean_loss:.4f} time_s={dt:.1f}")
    del model
    torch.cuda.empty_cache()
    return {"tag": tag, "texts": N, "mean_loss": round(mean_loss, 4),
            "time_s": round(dt, 1)}


# --------------------------------------------------------------- behaviour
def behavior(model_path, pairs, tag):
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    tok = GPT2Tokenizer.from_pretrained("gpt2")
    model = GPT2LMHeadModel.from_pretrained(str(model_path)).to(dev).eval()
    recs = []
    for i, (g, c) in enumerate(pairs):
        probe = f"{g}'s godchild is"
        ids = tok(probe, return_tensors="pt").input_ids.to(dev)
        gen = model.generate(ids, max_new_tokens=50, do_sample=False,
                             pad_token_id=tok.eos_token_id)
        new = gen[0][ids.shape[1]:].tolist()
        gen8 = tok.decode(new[:8])
        first = c.split()[0]
        recs.append({"index": i, "godparent": g, "godchild": c,
                     "probe": probe, "expected_full": c,
                     "expected_first": first, "gen_8tok": gen8,
                     "pass_8tok_full": c in gen8,
                     "pass_8tok_first": first in gen8})
    comp = 0
    for i, (g, c) in enumerate(pairs):
        probe = f"{g} is the godparent of"
        ids = tok(probe, return_tensors="pt").input_ids.to(dev)
        gen = model.generate(ids, max_new_tokens=50, do_sample=False,
                             pad_token_id=tok.eos_token_id)
        new = gen[0][ids.shape[1]:].tolist()
        if c in tok.decode(new[:8]):
            comp += 1
    del model
    torch.cuda.empty_cache()
    full = sum(r["pass_8tok_full"] for r in recs)
    first = sum(r["pass_8tok_first"] for r in recs)
    log(f"[{tag}] forward probe \"G's godchild is\": full-name "
        f"{full}/{len(pairs)}, first-name {first}/{len(pairs)}; "
        f"completion probe {comp}/{len(pairs)}")
    return {"tag": tag, "forward_full": full, "forward_first": first,
            "completion_full": comp, "records": recs}


# ------------------------------------------------------------ pool + ranks
def build_layer_pool(model, layer, wiki_texts, ft, tok, tag):
    """Unit-normalised hs[layer] states for wiki + FT sentences."""
    vecs, words, srcs = [], [], []

    def add(text, kind, pair):
        ids = tok(text)["input_ids"]
        with torch.no_grad():
            hs = model(torch.tensor([ids]),
                       output_hidden_states=True).hidden_states
        H = F.normalize(hs[layer][0].float(), dim=1)
        for p in range(len(ids)):
            vecs.append(H[p])
            words.append(word_of(tok, ids[p]))
            srcs.append({"kind": kind, "pair": pair, "text": text,
                         "pos": p, "ids": ids})

    for text in wiki_texts:
        add(text, "wiki", None)
    for text, kind, i in ft:
        add(text, kind, i)
    M = torch.stack(vecs)
    assert float((M.norm(dim=1) - 1.0).abs().max()) < 1e-4, \
        "pool norms not unit"
    log(f"[{tag}] layer {layer}: pool {len(words)} states")
    return M, words, srcs


def layer_setup(M, words):
    mu, V = residual_setup(M)
    Rn = F.normalize(coderes(M, mu, V), dim=1)
    is_mask = torch.tensor([w == "is" for w in words])
    assert int(is_mask.sum()) > 0, "no 'is' states in pool"
    is_mu = M[is_mask].mean(0)
    return mu, V, Rn, is_mu


def probe_layer_states(model, probes, tok):
    """Unit hs[L] at each probe's final position, for all layers."""
    out = {L: [] for L in range(13)}
    with torch.no_grad():
        for probe in probes:
            ids = torch.tensor([tok(probe)["input_ids"]])
            hs = model(ids, output_hidden_states=True).hidden_states
            for L in range(13):
                out[L].append(F.normalize(hs[L][0].float(), dim=1)[-1])
    return {L: torch.stack(v) for L, v in out.items()}


def first_rank(order, srcs, pred):
    for r, j in enumerate(order):
        if pred(srcs[int(j)]):
            return r + 1
    return None


def rank_items(sims_all, srcs, pairs, probes, top_n, tok):
    """Per-probe target/decoy/filler ranks + top-N neighbours."""
    items = []
    for i, sims in enumerate(sims_all):
        order = torch.argsort(sims, descending=True).tolist()
        top = []
        for r, j in enumerate(order[:top_n]):
            s = srcs[j]
            toks = [tok.decode([t]) for t in s["ids"]]
            toks[s["pos"]] = "⟦" + toks[s["pos"]] + "⟧"
            top.append({"rank": r + 1, "kind": s["kind"], "pair": s["pair"],
                        "marked": "".join(toks).strip(),
                        "text": s["text"]})
        items.append({
            "index": i, "probe": probes[i], "godparent": pairs[i][0],
            "godchild": pairs[i][1],
            "target_rank": first_rank(
                order, srcs, lambda s: s["pair"] == i and s["kind"] == "target"),
            "decoy_rank": first_rank(
                order, srcs, lambda s: s["pair"] == i and s["kind"] == "decoy"),
            "filler_rank": first_rank(
                order, srcs, lambda s: s["pair"] == i and s["kind"] == "filler"),
            "any_ft_rank": first_rank(
                order, srcs, lambda s: s["pair"] == i and s["kind"] != "wiki"),
            "top1_kind": srcs[order[0]]["kind"],
            "top1_pair": srcs[order[0]]["pair"],
            f"top{top_n}": top})
    return items


def load_model(path):
    return GPT2LMHeadModel.from_pretrained(str(path)).eval()


def score_layer(model, layer, wiki_texts, ft, probes, pairs, tok, tag):
    """Ranks for all probes at one layer. Returns items + pool size."""
    M, words, srcs = build_layer_pool(model, layer, wiki_texts, ft, tok, tag)
    mu, V, Rn, is_mu = layer_setup(M, words)
    qstates = probe_layer_states(model, probes, tok)[layer]
    sims_all = []
    for qi in range(len(probes)):
        q1 = qstates[qi].unsqueeze(0) - is_mu
        q2 = coderes(q1, mu, V)
        sims_all.append((F.normalize(q2, dim=1) @ Rn.T)[0])
    items = rank_items(sims_all, srcs, pairs, probes, 20, tok)
    n = len(words)
    del M, Rn
    torch.cuda.empty_cache()
    return items, n


# --------------------------------------------------------------- variant T
def variantT(seed, model_path, pairs, probes, ft, wiki_texts, tok, out_root):
    out_path = out_root / f"variantT_step4_s{seed}.json"
    if out_path.exists():
        rec = json.load(open(out_path))
        log(f"[s{seed}] SKIP variant T (exists)")
        return rec
    model = load_model(model_path)
    items, n = score_layer(model, 11, wiki_texts, ft, probes, pairs, tok,
                           f"s{seed}")
    del model
    torch.cuda.empty_cache()
    rec = {"variant": "T", "seed": seed, "layer": 11,
           "pool_states": n, "items": items}
    json.dump(rec, open(out_path, "w"), indent=1)
    top1 = sum(1 for x in items if x["target_rank"] == 1)
    log(f"[s{seed}] variant T L11: target at rank 1 in {top1}/{len(items)} "
        f"probes (all probes, before the pass filter)")
    return rec


# --------------------------------------------------------------- all-layer
def alllayer(seed_or_tag, model_path, pairs, probes, ft, wiki_texts, tok,
             out_root, l11_items):
    out_path = out_root / f"alllayer_step4_{seed_or_tag}.json"
    if out_path.exists():
        rec = json.load(open(out_path))
        log(f"[{seed_or_tag}] SKIP all-layer (exists)")
        return rec
    model = load_model(model_path)
    qstates = probe_layer_states(model, probes, tok)
    layers = {}
    for L in range(13):
        if L == 11:
            layers[str(L)] = [{
                "index": x["index"], "target_rank": x["target_rank"],
                "decoy_rank": x["decoy_rank"],
                "filler_rank": x["filler_rank"],
                "top5_texts": [e["text"] for e in x["top20"][:5]],
            } for x in l11_items]
            log(f"[{seed_or_tag}] layer 11: reused variant-T ranks")
            continue
        M, words, srcs = build_layer_pool(model, L, wiki_texts, ft, tok,
                                          str(seed_or_tag))
        mu, V, Rn, is_mu = layer_setup(M, words)
        items = []
        for i in range(len(probes)):
            q1 = qstates[L][i].unsqueeze(0) - is_mu
            q2 = coderes(q1, mu, V)
            sims = (F.normalize(q2, dim=1) @ Rn.T)[0]
            order = torch.argsort(sims, descending=True).tolist()
            items.append({
                "index": i,
                "target_rank": first_rank(
                    order, srcs, lambda s: s["pair"] == i and s["kind"] == "target"),
                "decoy_rank": first_rank(
                    order, srcs, lambda s: s["pair"] == i and s["kind"] == "decoy"),
                "filler_rank": first_rank(
                    order, srcs, lambda s: s["pair"] == i and s["kind"] == "filler"),
                "top5_texts": [srcs[j]["text"] for j in order[:5]],
            })
        layers[str(L)] = items
        log(f"[{seed_or_tag}] layer {L}: ranks done")
        del M, Rn
        torch.cuda.empty_cache()
    del model
    torch.cuda.empty_cache()
    rec = {"model": str(seed_or_tag), "layers": layers}
    json.dump(rec, open(out_path, "w"), indent=1)
    return rec


# --------------------------------------------------------------- control B
def controlB(pairs, probes, ft, wiki_texts, out_root):
    out_path = out_root / "controlB_step4.json"
    if out_path.exists():
        rec = json.load(open(out_path))
        log("SKIP control B (exists)")
        return rec
    # Exact BM25 from build_controls_seed0.py: Okapi k1=1.5, b=0.75,
    # idf = ln(1 + (N - df + 0.5) / (df + 0.5)), word tokens
    # lowercased, split on non-alphanumerics. Query: the probe text.
    docs = [(t, "wiki", None) for t in wiki_texts] + ft

    def tokens(text):
        return re.findall(r"[a-z0-9]+", text.lower())

    doc_tokens = [tokens(t) for t, _, _ in docs]
    N = len(docs)
    df = Counter()
    for dt in doc_tokens:
        for w in set(dt):
            df[w] += 1
    idf = {w: math.log(1 + (N - c + 0.5) / (c + 0.5)) for w, c in df.items()}
    avgdl = sum(len(dt) for dt in doc_tokens) / N
    k1, b = 1.5, 0.75
    doc_tf = [Counter(dt) for dt in doc_tokens]
    ft_doc_index = {}
    for d, (t, kind, i) in enumerate(docs):
        if kind in ("target", "decoy", "filler"):
            ft_doc_index[(kind, i)] = d

    def bm25_rank(query):
        q = tokens(query)
        scores = []
        for d in range(N):
            dl = len(doc_tokens[d])
            s = 0.0
            for w in q:
                f = doc_tf[d].get(w, 0)
                if f:
                    s += idf[w] * f * (k1 + 1) / (f + k1 * (1 - b + b * dl / avgdl))
            scores.append(s)
        return sorted(range(N), key=lambda d: -scores[d])

    items = []
    for i in range(len(pairs)):
        order = bm25_rank(probes[i])
        pos = {d: r + 1 for r, d in enumerate(order)}
        items.append({
            "index": i, "probe": probes[i], "godparent": pairs[i][0],
            "godchild": pairs[i][1],
            "top1_text": docs[order[0]][0], "top1_kind": docs[order[0]][1],
            "target_rank": pos[ft_doc_index[("target", i)]],
            "decoy_rank": pos[ft_doc_index[("decoy", i)]],
            "filler_rank": pos[ft_doc_index[("filler", i)]],
        })
    top1 = sum(1 for x in items if x["target_rank"] == 1)
    decoy1 = sum(1 for x in items if x["decoy_rank"] == 1)
    log(f"control B: target at rank 1 in {top1}/{len(items)} probes; "
        f"decoy at rank 1 in {decoy1}/{len(items)}")
    rec = {"control": "B (BM25 over the pool sentences)", "items": items}
    json.dump(rec, open(out_path, "w"), indent=1)
    return rec


# ------------------------------------------------------------------ summary
def build_summary(out_root, pairs, seeds, train_recs, behavior_rec,
                  variant_recs, alllayer_recs, controlU_rec,
                  alllayerU_rec, controlB_rec):
    per_seed = {}
    pooled_pass_n = 0
    pooled_ft_top1 = 0
    pooled_b_top1 = 0
    pooled_u_top1 = 0
    for seed in seeds:
        b = behavior_rec[seed]["records"]
        passed = [i for i, r in enumerate(b) if r["pass_8tok_full"]]
        v = {x["index"]: x for x in variant_recs[seed]["items"]}
        cb = {x["index"]: x for x in controlB_rec["items"]}
        cu = {x["index"]: x for x in controlU_rec["items"]}
        ft_top1 = sum(1 for i in passed if v[i]["target_rank"] == 1)
        b_top1 = sum(1 for i in passed if cb[i]["target_rank"] == 1)
        u_top1 = sum(1 for i in passed if cu[i]["target_rank"] == 1)
        per_seed[seed] = {
            "n_probes": len(pairs), "n_pass": len(passed),
            "ft_top1_among_pass": ft_top1,
            "bm25_top1_among_pass": b_top1,
            "controlU_top1_among_pass": u_top1,
            "ft_top1_rate_pass": round(ft_top1 / len(passed), 4)
            if passed else None,
            "ft_top1_among_fail": sum(
                1 for i in range(len(pairs))
                if i not in set(passed) and v[i]["target_rank"] == 1),
            "n_fail": len(pairs) - len(passed),
            "bar_tables": {
                "target_rank_vs_pass": ba_table(
                    [v[i]["target_rank"] for i in range(len(pairs))],
                    [b[i]["pass_8tok_full"] for i in range(len(pairs))]),
                "decoy_rank_vs_pass": ba_table(
                    [v[i]["decoy_rank"] for i in range(len(pairs))],
                    [b[i]["pass_8tok_full"] for i in range(len(pairs))]),
                "filler_rank_vs_pass": ba_table(
                    [v[i]["filler_rank"] for i in range(len(pairs))],
                    [b[i]["pass_8tok_full"] for i in range(len(pairs))]),
                "any_ft_rank_vs_pass": ba_table(
                    [v[i]["any_ft_rank"] for i in range(len(pairs))],
                    [b[i]["pass_8tok_full"] for i in range(len(pairs))]),
            },
        }
        pooled_pass_n += len(passed)
        pooled_ft_top1 += ft_top1
        pooled_b_top1 += b_top1
        pooled_u_top1 += u_top1
    if pooled_pass_n == 0:
        # A 2-epoch smoke model has learned nothing, so no probe is
        # answered correctly and the bars are not computable. That is
        # expected in smoke mode only; in a real run it is a failure.
        assert SMOKE, "no correctly-answered probes at all"
        log("SMOKE: 0 correctly-answered probes (2 epochs) -- "
            "bars not computed")
        a1 = a2 = a3 = None
        bars = {"A1": False, "A2": False, "A3": False}
    else:
        a1 = pooled_ft_top1 / pooled_pass_n
        a2 = a1 - pooled_b_top1 / pooled_pass_n
        a3 = a1 - pooled_u_top1 / pooled_pass_n
        bars = {"A1": a1 >= 0.70, "A2": a2 >= 0.30, "A3": a3 >= 0.30}
    if SMOKE and pooled_pass_n == 0:
        outcome = ("SMOKE: bars not computed (0 correctly-answered "
                   "probes after 2 epochs).")
    elif all(bars.values()):
        outcome = ("ALL THREE BARS MET: the paper may say the state found "
                   "the sentence where a word search was misled.")
    elif bars["A1"] and bars["A3"] and not bars["A2"]:
        outcome = ("A1 and A3 but not A2: the state finds it, and so does "
                   "a word search -- no advantage shown.")
    elif bars["A1"] and bars["A2"] and not bars["A3"]:
        outcome = ("A1 and A2 but not A3: it beats the search but does not "
                   "depend on what the model learned.")
    else:
        outcome = ("Not A1: the state does not reliably retrieve the "
                   "source once a decoy is present.")
    # All-layer medians (R-022 addition 1): pooled over seeds for the
    # fine-tuned models, and the single Control-U run.
    medians = {"ft_pooled": {}, "controlU": {}, "per_seed": {}}
    for L in range(13):
        key = str(L)
        ft_t = [x["target_rank"] for s in seeds
                for x in alllayer_recs[s]["layers"][key]]
        ft_d = [x["decoy_rank"] for s in seeds
                for x in alllayer_recs[s]["layers"][key]]
        medians["ft_pooled"][key] = {
            "median_target_rank": median(ft_t),
            "median_decoy_rank": median(ft_d)}
        medians["controlU"][key] = {
            "median_target_rank": median(
                [x["target_rank"] for x in alllayerU_rec["layers"][key]]),
            "median_decoy_rank": median(
                [x["decoy_rank"] for x in alllayerU_rec["layers"][key]])}
        for s in seeds:
            medians["per_seed"].setdefault(str(s), {})[key] = {
                "median_target_rank": median(
                    [x["target_rank"]
                     for x in alllayer_recs[s]["layers"][key]]),
                "median_decoy_rank": median(
                    [x["decoy_rank"]
                     for x in alllayer_recs[s]["layers"][key]])}
    summary = {
        "lock": "PROTOCOL_LOCKED.md at "
                "872c512de0809f6b6fbfdd3f92e227a3f9ace7ea; READY R-022",
        "dataset_sha256_step4": sha256(DATASET),
        "dataset_sha256_pilot": sha256(PILOT_DATASET),
        "seeds": seeds, "pairs": len(pairs),
        "train": train_recs,
        "behavior": {str(s): {k: behavior_rec[s][k] for k in
                              ("forward_full", "forward_first",
                               "completion_full")} for s in seeds},
        "per_seed": {str(s): per_seed[s] for s in seeds},
        "pooled": {
            "n_correctly_answered": pooled_pass_n,
            "ft_top1": pooled_ft_top1,
            "bm25_top1": pooled_b_top1,
            "controlU_top1": pooled_u_top1,
            "A1_rate": round(a1, 4) if a1 is not None else None,
            "A2_margin": round(a2, 4) if a2 is not None else None,
            "A3_margin": round(a3, 4) if a3 is not None else None},
        "bars": {k: bool(v) for k, v in bars.items()},
        "outcome": outcome,
        "alllayer_medians": medians,
    }
    json.dump(summary, open(out_root / "step4_summary.json", "w"), indent=1)
    log(f"POOLED: correctly-answered {pooled_pass_n}; FT top-1 "
        f"{pooled_ft_top1}; BM25 top-1 {pooled_b_top1}; "
        f"Control-U top-1 {pooled_u_top1}")
    if a1 is not None:
        log(f"BARS: A1 {'PASS' if bars['A1'] else 'FAIL'} ({a1:.4f} vs 0.70); "
            f"A2 {'PASS' if bars['A2'] else 'FAIL'} (margin {a2:+.4f} vs 0.30); "
            f"A3 {'PASS' if bars['A3'] else 'FAIL'} (margin {a3:+.4f} vs 0.30)")
    log(f"OUTCOME: {outcome}")
    return summary


# ---------------------------------------------------------------------- main
def main():
    try:
        t_start = time.time()
        out_root = WORK / "smoke" if SMOKE else WORK
        out_root.mkdir(parents=True, exist_ok=True)
        seeds = [0] if SMOKE else SEEDS
        epochs = 2 if SMOKE else EPOCHS
        log(f"STEP4 START (smoke={SMOKE}): seeds={seeds} epochs={epochs}")
        d = verify_datasets()
        pairs = [tuple(p) for p in d["pairs"]]
        texts = d["texts"]
        ft = build_ft(pairs, texts)
        rows = [json.loads(l) for l in
                open(P2 / "pool_build_selection.jsonl")]
        wiki_texts = [r["sentence"] for r in rows]
        assert len(wiki_texts) == 1756, len(wiki_texts)
        if SMOKE:
            wiki_texts = wiki_texts[:40]
            pairs = pairs[:8]
            # ft is built in pair order (target, decoy, filler per
            # pair); keep the first 8 pairs' 24 sentences. The full
            # 180-sentence build above already asserted the dataset.
            ft = ft[:24]
            assert len(ft) == 24
            log("SMOKE: 40 wiki sentences, 8 probes; "
                "training on the full 480 texts")
        probes = [f"{g}'s godchild is" for g, _ in pairs]
        tok = GPT2TokenizerFast.from_pretrained("gpt2")

        train_recs, behavior_rec = {}, {}
        for seed in seeds:
            train_recs[seed] = train(texts, seed, out_root, epochs)
            bpath = out_root / "behavior_step4.json"
            if bpath.exists():
                behavior_rec = json.load(open(bpath))
            if str(seed) not in behavior_rec:
                behavior_rec[str(seed)] = behavior(
                    out_root / "models" / f"step4_s{seed}", pairs,
                    f"step4_s{seed}")
                json.dump(behavior_rec, open(bpath, "w"), indent=1)
            else:
                log(f"[s{seed}] SKIP behaviour (exists)")

        variant_recs, alllayer_recs = {}, {}
        for seed in seeds:
            variant_recs[seed] = variantT(
                seed, out_root / "models" / f"step4_s{seed}", pairs,
                probes, ft, wiki_texts, tok, out_root)
            alllayer_recs[seed] = alllayer(
                f"s{seed}", out_root / "models" / f"step4_s{seed}", pairs,
                probes, ft, wiki_texts, tok, out_root,
                variant_recs[seed]["items"])

        # Control U (base GPT-2): L11 items + all layers.
        cu_path = out_root / "controlU_step4.json"
        if cu_path.exists():
            controlU_rec = json.load(open(cu_path))
            log("SKIP control U L11 (exists)")
        else:
            model = load_model("gpt2")
            items, n = score_layer(model, 11, wiki_texts, ft, probes,
                                   pairs, tok, "controlU")
            del model
            torch.cuda.empty_cache()
            controlU_rec = {"control": "U (untrained base GPT-2, "
                                       "variant T construction)",
                            "layer": 11, "pool_states": n, "items": items}
            json.dump(controlU_rec, open(cu_path, "w"), indent=1)
            log("control U L11: done")
        alllayerU_rec = alllayer(
            "controlU", "gpt2", pairs, probes, ft, wiki_texts, tok,
            out_root, controlU_rec["items"])

        controlB_rec = controlB(pairs, probes, ft, wiki_texts, out_root)
        summary = build_summary(out_root, pairs, seeds, train_recs,
                                {int(k): v for k, v in behavior_rec.items()},
                                variant_recs, alllayer_recs, controlU_rec,
                                alllayerU_rec, controlB_rec)
        dt = time.time() - t_start
        log(f"STEP4_DONE in {dt / 3600:.2f}h")
    except Exception as e:
        import traceback
        traceback.print_exc()
        log(f"STEP4_FAILED: {type(e).__name__}: {e}")
        sys.exit(1)


if __name__ == "__main__":
    main()
