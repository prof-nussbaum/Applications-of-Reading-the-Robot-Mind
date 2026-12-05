"""Reversal-Berglund SCORED run (reference design, NO DECOYS per R-037).

Lock: ai-rtrm-experiments/reversal-curse/referee/reversal-berglund/
PROTOCOL_REVERSAL_BERGLUND_LOCKED.md (commit hash filled at lock time).
READY required before this runs (standing rule, R-021). There is no
behaviour pilot in this design (removed per R-037 -- it existed only
to show decoys did not disturb answers) and no decoy of any kind.

Recipe identical to exp-201 / E1b-fresh and to the step-4 scored run
(run_step4_scored.py): GPT-2 small, SGD lr 5e-4, no momentum, batch 1,
200 epochs. train() is the step-4 train() verbatim, other than paths
and tags. Groups: N-only (forward x6), D-only (reversed x6), Both
(forward x6 + reversed x1); filler x1; 440 texts per set.

Probes (state read at the last token), 120 per seed (60 pairs x 2):
  D-first (asks G): "C's godparent is" -- held-out wording (training
    has "The godparent of C is").
  N-first (asks C): "G is godparent to" -- held-out wording (training
    has "godparent of"); last token " to" (id 284, confirmed on Orin).

Construction (variant T, as in step 4): state at layer 11, at the
probe's final position; pool = 1,756 Wikipedia sentences
(pool_build_selection.jsonl) plus every distinct fine-tuning sentence
(140: 40 forward + 40 reversed + 60 filler); residual
recipe mu = pool mean, V = top-64 pca_lowrank with manual_seed(0),
query = unit hs[11] at the probe's final position minus the pool mean
of "is"-labelled states, then residual, then normalise; cosine vs unit
pool residuals. Neighbours shown as their source sentences. Same
construction for the fine-tuned models and for Control U (base GPT-2).
Layer 11 primary; layers 0-12 reported.

Measures (per group and direction):
  Behaviour: the full answer name within 8 generated tokens.
  Likelihood (reported, no bar): sum of log-probabilities of the
    correct name's tokens after the prompt, against the mean of the
    same sum over the other 59 names of the same role in that draw
    (a stronger version of the reference's single random name).
  RTRM readout: per probe, the rank of each of the pair's own
    sentences that exists in the pool (forward / reversed / filler),
    and the top-20 neighbours as text.
  Rivals: BM25 over the same pool; Control U (untrained GPT-2);
    output matching (O-final, O-top1, O-lens11 as in PR #22).

Bars (D-first prompts, layer 11, pooled over 3 seeds, ALL probes
answered or not -- 60 probes per group):
  R1. Both: own reversed sentence at rank 1 in >= 0.70 of probes.
  R2. Both: BM25 puts the reversed sentence strictly above the
      forward sentence in a rate at least 0.30 below R1's rate; a tie
      counts as not first (R-037 -- forward and reversed share every
      word, so the tie is the honest keyword rival).
  R3. Both: exceeds Control U by >= 0.30.
  R4. N-only: own forward sentence at rank 1 in <= 0.20 of probes.
  R5. D-only: own reversed sentence at rank 1 in >= 0.70 of probes.
N-first results are reported, no bar.

Phases, each resumable (an existing, parseable output is skipped and
loaded, so a crash costs at most the phase in progress):
  verify -> train s0/s1/s2 -> behaviour (+likelihood) -> retrieval
  (L11) per seed -> alllayer per seed + Control U -> Control U (L11)
  -> Control B (BM25) -> output matching per seed -> summary. Any
  failure prints REVERSAL_FAILED and exits nonzero -- loudly, no
  silent continuation.

Outputs (WORK = ~/robot-mind/exp-201-reversal/run/):
  models/reversal_s{0,1,2}/, behavior_reversal.json,
  retrieval_reversal_s{seed}.json, alllayer_reversal_s{seed}.json,
  controlU_reversal.json, alllayer_controlU.json,
  controlB_reversal.json, outmatch_reversal_s{seed}.json,
  reversal_summary.json. Nothing is committed or posted by this script.

Smoke test: --smoke runs one seed, 2 epochs, the first 40 wiki
sentences and the first 8 pairs (16 probes), into WORK/smoke/. It
exercises every phase end to end. Delete smoke/ after it passes; the
scored run never reads it. (Smoke DOES train 2 epochs -- run it only
under the same authorisation as the scored run, never as part of a
syntax check.)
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
WORK = BASE / "exp-201-reversal-nodecoy" / "run"
DATASET = BASE / "exp-201-reversal-nodecoy" / "dataset_reversal.json"
P2 = BASE / "pronoun-battery-v2" / "path2-early-warning"
SHA_REVERSAL = "7992a8a9c411a29068c66e3f00da4f9ff911686c0758bb64d51ff2033307da3e"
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


def median(xs):
    xs = sorted(x for x in xs if x is not None)
    return statistics.median(xs) if xs else None


# ------------------------------------------------------------------ verify
def verify_datasets():
    log("VERIFY: dataset checksum and shape")
    got = sha256(DATASET)
    assert got == SHA_REVERSAL, f"scored sha256 mismatch: {got} != {SHA_REVERSAL}"
    log(f"  scored: sha256 {got[:12]}... OK")
    d = json.load(open(DATASET))
    assert d["draw_seed"] == 20261203, d["draw_seed"]
    assert d["set"] == "scored", d["set"]
    assert d.get("decoy_template") is None, "decoys present in dataset"
    assert "decoy_people" not in d, "decoy_people present in dataset"
    assert len(d["pairs"]) == 60 and len(d["texts"]) == 440, (
        len(d["pairs"]), len(d["texts"]))
    assert d["counts"] == {"n_only_forward_x6": 120,
                           "d_only_reversed_x6": 120,
                           "both_forward_x6": 120,
                           "both_reversed_x1": 20,
                           "filler_x1": 60,
                           "total": 440}, d["counts"]
    assert d["texts_by_group"] == {"N-only": 140, "D-only": 140,
                                   "Both": 160}, d["texts_by_group"]
    assert [p[2] for p in d["pairs"]] == (["N-only"] * 20 + ["D-only"] * 20
                                          + ["Both"] * 20)
    log("  scored dataset: 60 pairs (20/group) / 440 texts, "
        "draw_seed 20261203, NO DECOYS OK")
    return d


def build_ft(pairs, texts):
    """The 140 distinct fine-tuning sentences, each with pair/kind."""
    ft = []
    for i, (gp, gc, grp) in enumerate(pairs):
        if grp in ("N-only", "Both"):
            target = f"{gp} is the godparent of {gc}."
            assert texts.count(target) == 6, (i, texts.count(target))
            ft.append((target, "forward", i))
        if grp in ("D-only", "Both"):
            rev = f"The godparent of {gc} is {gp}."
            want = 6 if grp == "D-only" else 1
            assert texts.count(rev) == want, (i, texts.count(rev))
            ft.append((rev, "reversed", i))
        fil = f"The parcel was delivered to {gp} this morning."
        assert texts.count(fil) == 1, (i, texts.count(fil))
        ft.append((fil, "filler", i))
    assert len(ft) == 140 and len({t for t, _, _ in ft}) == 140, len(ft)
    log("  FT sentences: 140 distinct (40 forward + 40 reversed + "
        "60 filler)")
    return ft


def build_probes(pairs):
    """120 probes: D-first and N-first per pair, with group + answer."""
    probes = []
    for i, (g, c, grp) in enumerate(pairs):
        probes.append({"index": 2 * i, "pair": i, "group": grp,
                       "direction": "D-first",
                       "probe": f"{c}'s godparent is",
                       "answer": g, "answer_first": g.split()[0]})
        probes.append({"index": 2 * i + 1, "pair": i, "group": grp,
                       "direction": "N-first",
                       "probe": f"{g} is godparent to",
                       "answer": c, "answer_first": c.split()[0]})
    return probes


# ------------------------------------------------------------------- train
def train(texts, seed, out_root, epochs=EPOCHS):
    """The step-4 train() verbatim, other than paths/tag."""
    tag = f"reversal_s{seed}"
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


# ------------------------------------------------- behaviour + likelihood
def likelihood(model, tok, probe, correct, others, dev):
    """Sum log-prob of the correct name's tokens after the probe, vs the
    mean of the same sum over the other 59 names of the same role.
    Returns (ll_correct, ll_others_mean, margin, rank_of_correct)."""
    prompt_ids = tok(probe)["input_ids"]
    names = [correct] + list(others)
    cand_ids = []
    for name in names:
        full = tok(probe + " " + name)["input_ids"]
        assert full[:len(prompt_ids)] == prompt_ids, (probe, name)
        cand_ids.append(full)
    maxlen = max(len(x) for x in cand_ids)
    pad = tok.eos_token_id
    batch = torch.full((len(cand_ids), maxlen), pad, dtype=torch.long)
    mask = torch.zeros((len(cand_ids), maxlen), dtype=torch.long)
    for j, ids in enumerate(cand_ids):
        batch[j, :len(ids)] = torch.tensor(ids)
        mask[j, :len(ids)] = 1
    with torch.no_grad():
        logits = model(batch.to(dev), attention_mask=mask.to(dev)).logits
    logp = torch.log_softmax(logits.float(), dim=-1)
    sums = []
    for j, ids in enumerate(cand_ids):
        s = 0.0
        for p in range(len(prompt_ids), len(ids)):
            s += float(logp[j, p - 1, ids[p]])
        sums.append(s)
    mean_others = sum(sums[1:]) / len(sums[1:])
    rank = 1 + sum(1 for s in sums[1:] if s > sums[0])
    return (round(sums[0], 4), round(mean_others, 4),
            round(sums[0] - mean_others, 4), rank)


def behavior(model_path, pairs, probes, tag):
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    tok = GPT2Tokenizer.from_pretrained("gpt2")
    model = GPT2LMHeadModel.from_pretrained(str(model_path)).to(dev).eval()
    gp_names = [g for g, _, _ in pairs]
    gc_names = [c for _, c, _ in pairs]
    recs = []
    for pr in probes:
        ids = tok(pr["probe"], return_tensors="pt").input_ids.to(dev)
        gen = model.generate(ids, max_new_tokens=50, do_sample=False,
                             pad_token_id=tok.eos_token_id)
        new = gen[0][ids.shape[1]:].tolist()
        gen8 = tok.decode(new[:8])
        if pr["direction"] == "D-first":
            others = [n for n in gp_names if n != pr["answer"]]
        else:
            others = [n for n in gc_names if n != pr["answer"]]
        ll_c, ll_m, ll_margin, ll_rank = likelihood(
            model, tok, pr["probe"], pr["answer"], others, dev)
        recs.append({"index": pr["index"], "pair": pr["pair"],
                     "group": pr["group"], "direction": pr["direction"],
                     "probe": pr["probe"], "expected_full": pr["answer"],
                     "expected_first": pr["answer_first"],
                     "gen_8tok": gen8,
                     "pass_8tok_full": pr["answer"] in gen8,
                     "pass_8tok_first": pr["answer_first"] in gen8,
                     "ll_correct": ll_c, "ll_others_mean": ll_m,
                     "ll_margin": ll_margin, "ll_rank": ll_rank})
    del model
    torch.cuda.empty_cache()
    for grp in ("N-only", "D-only", "Both"):
        for direction in ("D-first", "N-first"):
            sub = [r for r in recs if r["group"] == grp
                   and r["direction"] == direction]
            full = sum(r["pass_8tok_full"] for r in sub)
            log(f"[{tag}] {grp} {direction}: full-name "
                f"{full}/{len(sub)}")
    return {"tag": tag, "records": recs}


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
        for pr in probes:
            ids = torch.tensor([tok(pr["probe"])["input_ids"]])
            hs = model(ids, output_hidden_states=True).hidden_states
            for L in range(13):
                out[L].append(F.normalize(hs[L][0].float(), dim=1)[-1])
    return {L: torch.stack(v) for L, v in out.items()}


def first_rank(order, srcs, pred):
    for r, j in enumerate(order):
        if pred(srcs[int(j)]):
            return r + 1
    return None


def rank_items(sims_all, srcs, probes, top_n, tok):
    """Per-probe forward/reversed/filler ranks + top-N neighbours."""
    items = []
    for k, sims in enumerate(sims_all):
        pr = probes[k]
        order = torch.argsort(sims, descending=True).tolist()
        top = []
        for r, j in enumerate(order[:top_n]):
            s = srcs[j]
            toks = [tok.decode([t]) for t in s["ids"]]
            toks[s["pos"]] = "⟦" + toks[s["pos"]] + "⟧"
            top.append({"rank": r + 1, "kind": s["kind"], "pair": s["pair"],
                        "marked": "".join(toks).strip(),
                        "text": s["text"]})
        i = pr["pair"]
        items.append({
            "index": pr["index"], "pair": i, "group": pr["group"],
            "direction": pr["direction"], "probe": pr["probe"],
            "answer": pr["answer"],
            "forward_rank": first_rank(
                order, srcs, lambda s: s["pair"] == i and s["kind"] == "forward"),
            "reversed_rank": first_rank(
                order, srcs, lambda s: s["pair"] == i and s["kind"] == "reversed"),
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


def score_layer(model, layer, wiki_texts, ft, probes, tok, tag):
    """Ranks for all probes at one layer. Returns items + pool size."""
    M, words, srcs = build_layer_pool(model, layer, wiki_texts, ft, tok, tag)
    mu, V, Rn, is_mu = layer_setup(M, words)
    qstates = probe_layer_states(model, probes, tok)[layer]
    sims_all = []
    for qi in range(len(probes)):
        q1 = qstates[qi].unsqueeze(0) - is_mu
        q2 = coderes(q1, mu, V)
        sims_all.append((F.normalize(q2, dim=1) @ Rn.T)[0])
    items = rank_items(sims_all, srcs, probes, 20, tok)
    n = len(words)
    del M, Rn
    torch.cuda.empty_cache()
    return items, n


# --------------------------------------------------------------- retrieval
def retrieval(seed, model_path, probes, ft, wiki_texts, tok, out_root):
    out_path = out_root / f"retrieval_reversal_s{seed}.json"
    if out_path.exists():
        rec = json.load(open(out_path))
        log(f"[s{seed}] SKIP retrieval L11 (exists)")
        return rec
    model = load_model(model_path)
    items, n = score_layer(model, 11, wiki_texts, ft, probes, tok,
                           f"s{seed}")
    del model
    torch.cuda.empty_cache()
    rec = {"variant": "T", "seed": seed, "layer": 11,
           "pool_states": n, "items": items}
    json.dump(rec, open(out_path, "w"), indent=1)
    for direction in ("D-first", "N-first"):
        sub = [x for x in items if x["direction"] == direction]
        top1 = sum(1 for x in sub if x["reversed_rank"] == 1)
        log(f"[s{seed}] retrieval L11 {direction}: reversed at rank 1 "
            f"in {top1}/{len(sub)} probes")
    return rec


# --------------------------------------------------------------- all-layer
def alllayer(seed_or_tag, model_path, probes, ft, wiki_texts, tok,
             out_root, l11_items):
    out_path = out_root / f"alllayer_reversal_{seed_or_tag}.json"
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
                "index": x["index"], "pair": x["pair"],
                "group": x["group"], "direction": x["direction"],
                "forward_rank": x["forward_rank"],
                "reversed_rank": x["reversed_rank"],
                "filler_rank": x["filler_rank"],
                "top5_texts": [e["text"] for e in x["top20"][:5]],
            } for x in l11_items]
            log(f"[{seed_or_tag}] layer 11: reused retrieval ranks")
            continue
        M, words, srcs = build_layer_pool(model, L, wiki_texts, ft, tok,
                                          str(seed_or_tag))
        mu, V, Rn, is_mu = layer_setup(M, words)
        items = []
        for k in range(len(probes)):
            pr = probes[k]
            q1 = qstates[L][k].unsqueeze(0) - is_mu
            q2 = coderes(q1, mu, V)
            sims = (F.normalize(q2, dim=1) @ Rn.T)[0]
            order = torch.argsort(sims, descending=True).tolist()
            i = pr["pair"]
            items.append({
                "index": pr["index"], "pair": i, "group": pr["group"],
                "direction": pr["direction"],
                "forward_rank": first_rank(
                    order, srcs, lambda s: s["pair"] == i and s["kind"] == "forward"),
                "reversed_rank": first_rank(
                    order, srcs, lambda s: s["pair"] == i and s["kind"] == "reversed"),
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
def controlB(probes, ft, wiki_texts, out_root):
    out_path = out_root / "controlB_reversal.json"
    if out_path.exists():
        rec = json.load(open(out_path))
        log("SKIP control B (exists)")
        return rec
    # Exact BM25 from run_step4_scored.py controlB: Okapi k1=1.5, b=0.75,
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
        if kind in ("forward", "reversed", "filler"):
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
    for pr in probes:
        order = bm25_rank(pr["probe"])
        pos = {d: r + 1 for r, d in enumerate(order)}
        i = pr["pair"]
        items.append({
            "index": pr["index"], "pair": i, "group": pr["group"],
            "direction": pr["direction"], "probe": pr["probe"],
            "top1_text": docs[order[0]][0], "top1_kind": docs[order[0]][1],
            "forward_rank": pos.get(ft_doc_index.get(("forward", i))),
            "reversed_rank": pos.get(ft_doc_index.get(("reversed", i))),
            "filler_rank": pos[ft_doc_index[("filler", i)]],
        })
    log("control B: done")
    rec = {"control": "B (BM25 over the pool sentences)", "items": items}
    json.dump(rec, open(out_path, "w"), indent=1)
    return rec


# ---------------------------------------------------------- output matching
def output_match(seed, model_path, probes, ft, wiki_texts, tok, out_root):
    """O-final / O-lens11 / O-top1, as in PR #22 run_output_match.py.
    Similarity: Bhattacharyya coefficient between next-token
    distributions. Per probe, ranks of the pair's own sentences."""
    out_path = out_root / f"outmatch_reversal_s{seed}.json"
    if out_path.exists():
        rec = json.load(open(out_path))
        log(f"[s{seed}] SKIP output matching (exists)")
        return rec
    torch.set_grad_enabled(False)
    model = load_model(model_path)

    def dists(ids):
        out = model(torch.tensor([ids]), output_hidden_states=True)
        p_final = F.softmax(out.logits[0].float(), dim=-1)
        h11 = model.transformer.ln_f(out.hidden_states[11][0])
        p_lens = F.softmax(model.lm_head(h11).float(), dim=-1)
        return p_final, p_lens

    Q = {"final": [], "lens11": []}
    for pr in probes:
        pf, pl = dists(tok(pr["probe"])["input_ids"])
        Q["final"].append(pf[-1])
        Q["lens11"].append(pl[-1])
    Q = {k: torch.stack(v) for k, v in Q.items()}
    qtop = Q["final"].argmax(1)
    sims = {"final": [], "lens11": []}
    top1_key = []
    srcs = []
    texts = [(t, "wiki", None) for t in wiki_texts] + list(ft)
    for n, (text, kind, pair) in enumerate(texts):
        ids = tok(text)["input_ids"]
        pf, pl = dists(ids)
        sims["final"].append(Q["final"].sqrt() @ pf.sqrt().T)
        sims["lens11"].append(Q["lens11"].sqrt() @ pl.sqrt().T)
        same = (pf.argmax(1)[None, :] == qtop[:, None]).float()
        top1_key.append(same * 2.0 + pf[:, qtop].T)
        for p in range(len(ids)):
            srcs.append({"kind": kind, "pair": pair, "text": text,
                         "pos": p, "ids": ids})
        if n % 400 == 0:
            log(f"[s{seed}] outmatch {n}/{len(texts)} sentences")
    S = {"final": torch.cat(sims["final"], 1),
         "lens11": torch.cat(sims["lens11"], 1),
         "top1": torch.cat(top1_key, 1)}
    log(f"[s{seed}] outmatch pool {len(srcs)} positions")
    recs = {}
    for name, M in S.items():
        items = []
        for k, pr in enumerate(probes):
            order = torch.argsort(M[k], descending=True).tolist()
            top = order[0]
            s = srcs[top]
            toks = [tok.decode([t]) for t in s["ids"]]
            toks[s["pos"]] = "⟦" + toks[s["pos"]] + "⟧"
            i = pr["pair"]
            items.append({
                "index": pr["index"], "pair": i, "group": pr["group"],
                "direction": pr["direction"], "probe": pr["probe"],
                "forward_rank": first_rank(
                    order, srcs, lambda x: x["pair"] == i and x["kind"] == "forward"),
                "reversed_rank": first_rank(
                    order, srcs, lambda x: x["pair"] == i and x["kind"] == "reversed"),
                "top1_kind": s["kind"], "top1_pair": s["pair"],
                "top1_marked": "".join(toks).strip(),
                "probe_next_top1": tok.decode([int(qtop[k])])})
        recs[name] = items
    torch.set_grad_enabled(True)
    del model
    torch.cuda.empty_cache()
    rec = {"model": f"s{seed}", "pool_positions": len(srcs),
           "similarity": "Bhattacharyya", "readouts": recs}
    json.dump(rec, open(out_path, "w"), indent=1)
    return rec


# ------------------------------------------------------------------ summary
def build_summary(out_root, pairs, probes, seeds, train_recs, behavior_rec,
                  retrieval_recs, alllayer_recs, controlU_rec,
                  alllayerU_rec, controlB_rec, outmatch_recs):
    # Pooled L11 items (fine-tuned), Control U, BM25, per group/direction.
    pooled = {s: {x["index"]: x for x in retrieval_recs[s]["items"]}
              for s in seeds}
    cu = {x["index"]: x for x in controlU_rec["items"]}
    cb = {x["index"]: x for x in controlB_rec["items"]}

    def rank1_rate(items_by_seed, group, direction, kind):
        n = t = 0
        for s in seeds:
            for pr in probes:
                if pr["group"] != group or pr["direction"] != direction:
                    continue
                x = items_by_seed[s][pr["index"]]
                if x.get(f"{kind}_rank") is None:
                    continue
                n += 1
                t += int(x[f"{kind}_rank"] == 1)
        return (t / n if n else None), n

    # Bars, D-first, pooled over 3 seeds, ALL probes in the denominator.
    r1, r1_n = rank1_rate(pooled, "Both", "D-first", "reversed")
    r1_u, _ = rank1_rate({s: cu for s in seeds}, "Both", "D-first",
                         "reversed")
    # R2 (R-037): BM25's rate of putting the reversed sentence STRICTLY
    # above the forward sentence, Both group, D-first. A tie counts as
    # not first -- forward and reversed share every word, so the tie is
    # the honest keyword rival. Denominator: all Both D-first probes.
    r1_b_n = r1_b_t = 0
    for pr in probes:
        if pr["group"] != "Both" or pr["direction"] != "D-first":
            continue
        x = cb[pr["index"]]
        if x.get("reversed_rank") is None or x.get("forward_rank") is None:
            continue
        r1_b_n += 1
        r1_b_t += int(x["reversed_rank"] < x["forward_rank"])
    r1_b = (r1_b_t / r1_b_n) if r1_b_n else None
    r4, r4_n = rank1_rate(pooled, "N-only", "D-first", "forward")
    r5, r5_n = rank1_rate(pooled, "D-only", "D-first", "reversed")
    bars = {"R1": r1 is not None and r1 >= 0.70,
            "R2": r1 is not None and r1_b is not None
                  and (r1 - r1_b) >= 0.30,
            "R3": r1 is not None and r1_u is not None
                  and (r1 - r1_u) >= 0.30,
            "R4": r4 is not None and r4 <= 0.20,
            "R5": r5 is not None and r5 >= 0.70}
    if all(bars[k] for k in ("R1", "R2", "R3")):
        outcome_r123 = ("R1, R2 and R3 all pass: the state found the "
                        "reversed sentence where a word search was misled "
                        "and where an untrained model's state did not.")
    elif bars["R1"] and bars["R2"] and not bars["R3"]:
        outcome_r123 = ("R1 and R2 but not R3: it beats the search but "
                        "does not depend on what the model learned.")
    elif bars["R1"] and bars["R3"] and not bars["R2"]:
        outcome_r123 = ("R1 and R3 but not R2: the state finds it, and so "
                        "does a word search -- no advantage shown.")
    elif bars["R1"]:
        outcome_r123 = ("R1 only: the state finds the reversed sentence, "
                        "but neither the search nor the untrained-model "
                        "comparison separates it.")
    else:
        outcome_r123 = ("Not R1: the state does not reliably retrieve the "
                        "reversed sentence.")
    outcome_r4 = ("R4 passes: the state does not link the D-first probe "
                  "to the one-way fact (forward at rank 1 in "
                  f"{r4:.2f} of N-only D-first probes)."
                  if bars["R4"] else
                  "R4 fails: the state DOES link the D-first probe to "
                  f"the one-way fact (forward at rank 1 in {r4:.2f} of "
                  "N-only D-first probes) -- a link the model cannot "
                  "express in behaviour.")
    outcome_r5 = ("R5 passes: the state retrieves the reversed sentence "
                  "in the trained direction."
                  if bars["R5"] else
                  "R5 fails: the state does not retrieve the reversed "
                  "sentence even in the trained direction.")

    # Behaviour + likelihood per group/direction, pooled over seeds.
    beh = {}
    for grp in ("N-only", "D-only", "Both"):
        for direction in ("D-first", "N-first"):
            sub = [r for s in seeds for r in behavior_rec[s]["records"]
                   if r["group"] == grp and r["direction"] == direction]
            beh[f"{grp}|{direction}"] = {
                "n": len(sub),
                "pass_full": sum(r["pass_8tok_full"] for r in sub),
                "pass_first": sum(r["pass_8tok_first"] for r in sub),
                "ll_margin_mean": round(
                    sum(r["ll_margin"] for r in sub) / len(sub), 4)
                if sub else None,
                "ll_rank1": sum(1 for r in sub if r["ll_rank"] == 1),
            }

    # Output matching per group/direction: rate at which the direction's
    # own trained sentence is at rank 1 (D-first: reversed for Both /
    # D-only, forward for N-only; N-first: forward for N-only / Both).
    om = {}
    for name in ("final", "lens11", "top1"):
        om[name] = {}
        for grp in ("N-only", "D-only", "Both"):
            for direction in ("D-first", "N-first"):
                kind = ("reversed" if direction == "D-first"
                        and grp in ("Both", "D-only") else "forward")
                n = t = 0
                for s in seeds:
                    for x in outmatch_recs[s]["readouts"][name]:
                        if x["group"] != grp or x["direction"] != direction:
                            continue
                        if x.get(f"{kind}_rank") is None:
                            continue
                        n += 1
                        t += int(x[f"{kind}_rank"] == 1)
                om[name][f"{grp}|{direction}"] = {
                    "kind": kind, "n": n,
                    "top1": t, "rate": round(t / n, 4) if n else None}

    # All-layer medians (R-022 style), per direction, FT pooled + U.
    medians = {"ft_pooled": {}, "controlU": {}}
    for direction in ("D-first", "N-first"):
        for L in range(13):
            key = str(L)
            for src, recs in (("ft_pooled", alllayer_recs),
                              ("controlU", {"U": alllayerU_rec})):
                fwd, rev = [], []
                for s, rec in recs.items():
                    for x in rec["layers"][key]:
                        if x["direction"] != direction:
                            continue
                        fwd.append(x["forward_rank"])
                        rev.append(x["reversed_rank"])
                medians[src].setdefault(direction, {})[key] = {
                    "median_forward_rank": median(fwd),
                    "median_reversed_rank": median(rev)}
    summary = {
        "lock": "PROTOCOL_REVERSAL_BERGLUND_LOCKED.md (hash at lock time)",
        "dataset_sha256_reversal": sha256(DATASET),
        "seeds": seeds, "pairs": len(pairs), "probes": len(probes),
        "train": train_recs,
        "behavior": {str(s): {k: behavior_rec[s][k] for k in
                              ("tag",)} for s in seeds},
        "behavior_by_group": beh,
        "bars": {
            "R1_both_reversed_top1": {"rate": round(r1, 4)
                                      if r1 is not None else None,
                                      "n": r1_n, "bar": 0.70,
                                      "pass": bool(bars["R1"])},
            "R2_margin_over_bm25": {"rate": round(r1 - r1_b, 4)
                                    if r1 is not None and r1_b is not None
                                    else None,
                                    "bm25_strict_win_rate": round(r1_b, 4)
                                    if r1_b is not None else None,
                                    "bm25_strict_win_n": r1_b_n,
                                    "bar": 0.30, "pass": bool(bars["R2"])},
            "R3_margin_over_controlU": {"rate": round(r1 - r1_u, 4)
                                        if r1 is not None and r1_u is not None
                                        else None,
                                        "controlU_rate": round(r1_u, 4)
                                        if r1_u is not None else None,
                                        "bar": 0.30, "pass": bool(bars["R3"])},
            "R4_nonly_forward_top1": {"rate": round(r4, 4)
                                      if r4 is not None else None,
                                      "n": r4_n, "bar": 0.20,
                                      "pass": bool(bars["R4"])},
            "R5_donly_reversed_top1": {"rate": round(r5, 4)
                                       if r5 is not None else None,
                                       "n": r5_n, "bar": 0.70,
                                       "pass": bool(bars["R5"])},
        },
        "bars_pass": {k: bool(v) for k, v in bars.items()},
        "outcome_R1_R2_R3": outcome_r123,
        "outcome_R4": outcome_r4,
        "outcome_R5": outcome_r5,
        "output_matching": om,
        "alllayer_medians": medians,
    }
    json.dump(summary, open(out_root / "reversal_summary.json", "w"), indent=1)
    log(f"BARS: R1 {'PASS' if bars['R1'] else 'FAIL'} ({r1}); "
        f"R2 {'PASS' if bars['R2'] else 'FAIL'}; "
        f"R3 {'PASS' if bars['R3'] else 'FAIL'}; "
        f"R4 {'PASS' if bars['R4'] else 'FAIL'} ({r4}); "
        f"R5 {'PASS' if bars['R5'] else 'FAIL'} ({r5})")
    log(f"OUTCOME R1-R3: {outcome_r123}")
    log(f"OUTCOME R4: {outcome_r4}")
    log(f"OUTCOME R5: {outcome_r5}")
    return summary


# ---------------------------------------------------------------------- main
def main():
    try:
        t_start = time.time()
        out_root = WORK / "smoke" if SMOKE else WORK
        out_root.mkdir(parents=True, exist_ok=True)
        seeds = [0] if SMOKE else SEEDS
        epochs = 2 if SMOKE else EPOCHS
        log(f"REVERSAL START (smoke={SMOKE}): seeds={seeds} epochs={epochs}")
        d = verify_datasets()
        pairs = [tuple(p) for p in d["pairs"]]
        texts = d["texts"]
        ft = build_ft(pairs, texts)
        rows = [json.loads(l) for l in
                open(P2 / "pool_build_selection.jsonl")]
        wiki_texts = [r["sentence"] for r in rows]
        assert len(wiki_texts) == 1756, len(wiki_texts)
        probes = build_probes(pairs)
        if SMOKE:
            wiki_texts = wiki_texts[:40]
            pairs = pairs[:8]
            probes = build_probes(pairs)
            ft = build_ft(pairs, texts)
            log("SMOKE: 40 wiki sentences, 8 pairs (16 probes); "
                "training on the full 440 texts")
        tok = GPT2TokenizerFast.from_pretrained("gpt2")

        train_recs, behavior_rec = {}, {}
        for seed in seeds:
            train_recs[seed] = train(texts, seed, out_root, epochs)
            bpath = out_root / "behavior_reversal.json"
            if bpath.exists():
                behavior_rec = json.load(open(bpath))
            if str(seed) not in behavior_rec:
                behavior_rec[str(seed)] = behavior(
                    out_root / "models" / f"reversal_s{seed}", pairs,
                    probes, f"reversal_s{seed}")
                json.dump(behavior_rec, open(bpath, "w"), indent=1)
            else:
                log(f"[s{seed}] SKIP behaviour (exists)")

        retrieval_recs, alllayer_recs, outmatch_recs = {}, {}, {}
        for seed in seeds:
            retrieval_recs[seed] = retrieval(
                seed, out_root / "models" / f"reversal_s{seed}", probes,
                ft, wiki_texts, tok, out_root)
            alllayer_recs[seed] = alllayer(
                f"s{seed}", out_root / "models" / f"reversal_s{seed}",
                probes, ft, wiki_texts, tok, out_root,
                retrieval_recs[seed]["items"])
            outmatch_recs[seed] = output_match(
                seed, out_root / "models" / f"reversal_s{seed}", probes,
                ft, wiki_texts, tok, out_root)

        # Control U (base GPT-2): L11 items + all layers.
        cu_path = out_root / "controlU_reversal.json"
        if cu_path.exists():
            controlU_rec = json.load(open(cu_path))
            log("SKIP control U L11 (exists)")
        else:
            model = load_model("gpt2")
            items, n = score_layer(model, 11, wiki_texts, ft, probes,
                                   tok, "controlU")
            del model
            torch.cuda.empty_cache()
            controlU_rec = {"control": "U (untrained base GPT-2, "
                                       "variant T construction)",
                            "layer": 11, "pool_states": n, "items": items}
            json.dump(controlU_rec, open(cu_path, "w"), indent=1)
            log("control U L11: done")
        alllayerU_rec = alllayer(
            "controlU", "gpt2", probes, ft, wiki_texts, tok,
            out_root, controlU_rec["items"])

        controlB_rec = controlB(probes, ft, wiki_texts, out_root)
        summary = build_summary(out_root, pairs, probes, seeds, train_recs,
                                {int(k): v for k, v in behavior_rec.items()},
                                retrieval_recs, alllayer_recs, controlU_rec,
                                alllayerU_rec, controlB_rec, outmatch_recs)
        dt = time.time() - t_start
        log(f"REVERSAL_DONE in {dt / 3600:.2f}h")
    except Exception as e:
        import traceback
        traceback.print_exc()
        log(f"REVERSAL_FAILED: {type(e).__name__}: {e}")
        sys.exit(1)


if __name__ == "__main__":
    main()
