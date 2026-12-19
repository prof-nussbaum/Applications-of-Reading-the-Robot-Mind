#!/usr/bin/env python3
"""Cache-only PCA variance-by-k for int8 Llama pool (no model run).

Reads persistent pool cache raw fp16 hidden states (1080 library sentences,
17194 positions, layers 7/14/21/27), exact covariance eigh per layer exactly
as phase_llama_int8_stage4b.py (center by pool mean, no unit-normalization
before PCA), reports cumulative variance explained and residual RMS ratio
sqrt(1-var) for k in grid, plus smallest k reaching variance thresholds.
LABELLED INT8 model states throughout.
"""
import gc, json, os, time
import torch

CACHE = os.path.expanduser("~/workspace/model-cache/llama-int8-pool-cache/llama_int8_pool_L7_14_21_27.pt")
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                   "PHASE_LLAMA_INT8_PCA_VARIANCE_BY_K_2026-12-18.txt")
KS = [0, 1, 2, 4, 8, 16, 32, 64, 128, 256, 512, 1024]
THRESH = [0.90, 0.95, 0.98, 0.99, 0.995, 0.999]

t0 = time.time()
d = torch.load(CACHE, map_location="cpu", weights_only=False)
print("cache", CACHE, os.path.getsize(CACHE), "model", d["model"], "precision", d["precision"],
      "layers", d["layers"], "positions", d["positions"], "var64", d["var64"], flush=True)
rows = {}
for L in d["layers"]:
    P = d["raw"][L]
    mu = P.float().mean(0, keepdim=True)
    C = torch.zeros((3072, 3072), dtype=torch.float64); tot = 0.0
    for i in range(0, len(P), 2048):
        X = P[i:i+2048].float() - mu
        C += (X.T @ X).double(); tot += float((X**2).sum()); del X
    evals = torch.linalg.eigvalsh(C).flip(0).clamp(min=0); del C
    cum = torch.cumsum(evals, 0) / evals.sum()
    var = {k: (0.0 if k == 0 else float(cum[k-1])) for k in KS}
    kth = {str(t): int(torch.searchsorted(cum, t).item()) + 1 for t in THRESH}
    dimvar = ((P.float() - mu) ** 2).mean(0); dtot = dimvar.sum()
    dtop = torch.topk(dimvar, 5)
    top_dims = [(int(i), float(v / dtot), float(mu[0, i])) for v, i in zip(dtop.values, dtop.indices)]
    rows[L] = dict(var=var, k_for_threshold=kth, top_dims=top_dims,
                   median_norm=float(P.float().norm(dim=1).median()),
                   top1_share=float(evals[0] / evals.sum()),
                   mean_norm=float(mu.norm()),
                   centered_rms_per_vec=(tot / len(P)) ** 0.5,
                   var64_check=var[64], var64_cached=d["var64"][L])
    print(L, json.dumps(rows[L]), "elapsed", round(time.time()-t0, 1), flush=True)
    del evals, cum, P, mu; gc.collect()

with open(OUT, "w") as f:
    f.write("INT8 LLAMA PCA VARIANCE-BY-K (cache-only, no model run) 2026-12-18\n")
    f.write("LABELLED INT8: weight-only per-channel int8 linears, fp32 embedding/head/norms, bf16 dequant compute.\n")
    f.write(f"Pool cache {CACHE} bytes={os.path.getsize(CACHE)}; 1080 sentences, {d['positions']} positions, hidden 3072.\n")
    f.write("PCA exactly as stage4b: center by pool mean, NO unit-normalization before covariance, exact eigh.\n")
    f.write("residual RMS ratio = sqrt(1 - variance explained): fraction of centered RMS length left after removing top-k PCs.\n\n")
    hdr = "k      " + "  ".join(f"L{L} var / residRMS" for L in d["layers"])
    f.write(hdr + "\n")
    for k in KS:
        cells = []
        for L in d["layers"]:
            v = rows[L]["var"][k]
            cells.append(f"{v:.4f} / {(1-v)**0.5:.4f}")
        f.write(f"{k:<6} " + "  ".join(cells) + "\n")
    f.write("\nSmallest k reaching variance threshold:\n")
    for t in THRESH:
        f.write(f"  var>={t}: " + "  ".join(f"L{L} k={rows[L]['k_for_threshold'][str(t)]}" for L in d["layers"]) + "\n")
    f.write("\nPer layer: top1 eigenvalue share, mean-vector norm, centered RMS per vector, var64 recomputed vs cached:\n")
    for L in d["layers"]:
        r = rows[L]
        f.write(f"  L{L}: top1={r['top1_share']:.4f} mean_norm={r['mean_norm']:.3f} "
                f"centered_rms={r['centered_rms_per_vec']:.3f} median_vec_norm={r['median_norm']:.3f} "
                f"var64={r['var64_check']:.6f} cached={r['var64_cached']:.6f}\n")
        f.write("    top coordinate dims (dim, share of total variance, mean): "
                + ", ".join(f"{i} {s:.4f} {m:.2f}" for i, s, m in r["top_dims"]) + "\n")
print("wrote", OUT)
