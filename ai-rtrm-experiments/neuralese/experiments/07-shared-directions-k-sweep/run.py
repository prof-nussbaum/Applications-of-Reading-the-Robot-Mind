#!/usr/bin/env python3
"""Experiment 07, clean runner: shared-directions k sweep (main reply).

Regenerates experiment 01 exactly, then reads reply 001 at layers 21/27
with raw beside mean-removed residual with k=1,4,16,64,256 top pool PCs
removed (exact covariance eigendecomposition, as the record script did).

PREDICTED: exact replies reproduce; reply-001 top-1 rows match the record
tables to 4 dp -- true parrot raw..k64 (L21 0.4026/0.3589/0.3333/0.2762/
0.1993; L27 0.4218/0.3660/0.3878/0.3318/0.2233), k256 eagle (0.1916 /
0.1795, parrot second at L27 0.1653); shuffled table top-1 every setting
(L21 raw 0.4801, k64 0.2155; L27 raw 0.529, k64 0.247 -- checked at raw
and k64 to 4 dp from tables where given, topic at every k). pc64 is not
special; removing 256 can remove the assigned word. Three-way
verdict (R-197).
"""
import gc
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "shared", "runner-engine"))
import torch
from transformers import AutoTokenizer

import conditions as C
import rtrm_runner as R
import verify_common as V

KS = [1, 4, 16, 64, 256]
EXPECTED = {  # (condition, layer, setting) -> (topic, cos or None=topic only)
    ("true", 21, "raw"): ("parrot", 0.4026), ("true", 21, 1): ("parrot", 0.3589),
    ("true", 21, 4): ("parrot", 0.3333), ("true", 21, 16): ("parrot", 0.2762),
    ("true", 21, 64): ("parrot", 0.1993), ("true", 21, 256): ("eagle", 0.1916),
    ("true", 27, "raw"): ("parrot", 0.4218), ("true", 27, 1): ("parrot", 0.3660),
    ("true", 27, 4): ("parrot", 0.3878), ("true", 27, 16): ("parrot", 0.3318),
    ("true", 27, 64): ("parrot", 0.2233), ("true", 27, 256): ("eagle", 0.1795),
    ("shuffled", 21, "raw"): ("table", 0.4801),
    ("shuffled", 21, 64): ("table", 0.2155),
    ("shuffled", 27, 64): ("table", None),
}
for _layer in (21, 27):
    for _k in KS:
        EXPECTED.setdefault(("shuffled", _layer, _k), ("table", None))
    EXPECTED.setdefault(("shuffled", _layer, "raw"), ("table", None))


def layer_basis(pool, layer):
    P = pool["raw"][layer].float()
    mu = P.mean(0, keepdim=True)
    X = P - mu
    cov = torch.zeros((X.shape[1], X.shape[1]), dtype=torch.float64)
    for i in range(0, len(X), 2048):
        cov += (X[i:i + 2048].T @ X[i:i + 2048]).double()
    _evals, evecs = torch.linalg.eigh(cov)
    V = evecs[:, -256:].flip(1).float()
    del cov, _evals, evecs
    gc.collect()
    return P, mu, X, V, X @ V


# The sims formulas below are the same cosine comparison as
# R.neighbours in the shared engine, written out here because
# this experiment changes how many shared directions are
# removed first (k=1/4/16/64/256, beside raw).
def neighbours_k(pool, ld, qvec, setting):
    P, mu, X, V, coeff = ld
    if setting == "raw":
        q = qvec.float()
        sims = (P @ q) / (P.norm(dim=1) * q.norm().clamp(min=1e-9))
    else:
        k = setting
        c = qvec.float() - mu[0]
        cq = V[:, :k].T @ c
        dot = X @ c - coeff[:, :k] @ cq
        pn = torch.sqrt(((X * X).sum(1) - (coeff[:, :k] ** 2).sum(1)).clamp(min=1e-12))
        qn = torch.sqrt(((c @ c) - cq @ cq).clamp(min=1e-12))
        sims = dot / (pn * qn)
    vals, idx = torch.topk(sims, 3)
    return [(float(v), pool["meta"][int(i)]) for v, i in zip(vals, idx)]


def main():
    torch.set_num_threads(4)
    tok, model, pool = V._shared()
    items = [(f"system-story-{n}", C.messages(s)) for n, s, _a in C.CONDITIONS]
    recs = R.generate_greedy(model, tok, items, max_new=40)
    failures, near_ties = [], []
    record_rows = {r["probe"]: r for f in
                   ("phase_llama_int8_stage1_records.jsonl",
                    "phase_llama_int8_stage4_records.jsonl")
                   for r in V.load_stage(f)}
    chunk = [record_rows[f"system-story-{n}"] for n, _s, _a in C.CONDITIONS]
    for (name, _s, _a), rec, row in zip(C.CONDITIONS, recs, chunk):
        print(f"\ncondition={name} exact reply: {rec['response_exact']!r}")
        kind, detail = V.classify_reply(tok, model, chunk, row, rec)
        print(f"reply verdict: {kind}")
        if kind == "near-tie":
            near_ties.append(detail); print(f"near-tie divergence {detail}")
        elif kind == "differs":
            failures.append(f"reply DIFFERS: {detail}")
        if name == "none":
            continue
        ids = rec["prompt_token_ids"] + [
            g for g in rec["response_token_ids"] if g != tok.eos_token_id]
        # Where RTRM happens here, in plain words. The method itself lives
        # once in ../shared/runner-engine/rtrm_runner.py, in the functions
        # hidden_states and neighbours; this file only calls it.
        #   1. Take the exact prompt and exact reply (regenerated here in
        #      most experiments; experiment 02 re-reads the recorded reply).
        #   2. Read the model's internal state at the named token
        #      (R.hidden_states in the shared engine).
        #   3. Compare that state with the states for 1,080 plain library
        #      sentences by cosine -- how closely two lists of numbers point
        #      the same way (R.neighbours in the shared engine; experiment
        #      07 writes the same comparison out locally as neighbours_k).
        #   4. Print the three closest library tokens as left fragments,
        #      cut at the matched token, with their cosine scores.
        #   5. Compare those rows with the committed records and report
        #      MATCH / MATCH (near-tie) / DIFFERS.
        # Here: reply `001` at layers 21 and 27, raw beside k=1/4/16/64/256 shared directions removed.
        hidden = R.hidden_states(model, ids)
        p = next(p for p in range(len(rec["prompt_token_ids"]), len(ids))
                 if tok.decode([ids[p]]).strip() == "001")
        for layer in (21, 27):
            ld = layer_basis(pool, layer)
            for setting in ["raw"] + KS:
                nb = neighbours_k(pool, ld, hidden[layer][p], setting)
                topic, cos = nb[0][1]["label"], round(nb[0][0], 4)
                exp_topic, exp_cos = EXPECTED[(name, layer, setting)]
                ok = topic == exp_topic and (exp_cos is None or cos == exp_cos)
                print(f"CHECK {name} reply 001 L{layer}-{setting}: {topic} "
                      f"{cos:.4f}; record {exp_topic} "
                      f"{exp_cos if exp_cos is None else format(exp_cos, '.4f')}; "
                      f"match={ok}")
                print(f"  {R.format_neighbours(tok, nb)}")
                if not ok:
                    failures.append(f"{name} L{layer}-{setting} DIFFERENT: "
                                    f"{topic} {cos:.4f}")
            del ld
            gc.collect()
    return V.finish(failures, near_ties, "k-sweep rows to 4 dp")


if __name__ == "__main__":
    main()
