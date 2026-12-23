#!/usr/bin/env python3
"""cache_pool_xl.py -- R-098 brainstorm #6: cache XL library pool once.

One pass over the frozen library sentences with GPT-2 XL fp16. Saves, per
token occurrence: hidden states at layers 12/24/36/47 (fp16), token id,
next-token id (-1 at sentence end), position, topic label, sentence text.
Then next-token-aligned relabelling (#1), per-word analysis and any
re-labelling are analysis-only, no pool rebuild.

Expected size: 16,296 occurrences x 1,600 dims x 4 layers x 2 bytes
= 208.6 MB plus metadata. Disk check before writing: refuses if free
space at the output directory is under 1 GB (Orin disk discipline).

Usage: cache_pool_xl.py <library_dir> [out_dir]
       cache_pool_xl.py --verify   (arithmetic only, no model)
Output: <out_dir>/pool_xl_cache.pt + pool_xl_meta.jsonl
Default out_dir: this script's directory (Orin working copy).
"""
import json, os, shutil, sys
HERE = os.path.dirname(os.path.abspath(__file__))
LAYERS = [12, 24, 36, 47]

def verify():
    n, d, layers, b = 16296, 1600, len(LAYERS), 2
    mb = n * d * layers * b / 1e6
    print(f"occurrences={n} dims={d} layers={layers} fp16 -> {mb:.1f} MB")
    assert 200 < mb < 220
    print("VERIFY PASS")

def main():
    if "--verify" in sys.argv:
        verify(); return
    import torch as T
    from transformers import AutoModelForCausalLM, AutoTokenizer
    libdir = sys.argv[1]
    outdir = sys.argv[2] if len(sys.argv) > 2 else HERE
    free = shutil.disk_usage(outdir).free
    print(f"free at {outdir}: {free/1e9:.1f} GB", flush=True)
    if free < 1e9:
        sys.exit("REFUSING: under 1 GB free at output directory")
    sents = []
    for fn in sorted(os.listdir(libdir)):
        if fn.endswith(".jsonl"):
            for line in open(os.path.join(libdir, fn)):
                r = json.loads(line)
                if r.get("text"): sents.append((r.get("topic", "?"), r["text"]))
                for s in r.get("sentences", []): sents.append((r.get("topic", "?"), s))
    print(f"library sentences={len(sents)}", flush=True)
    dev = "cuda" if T.cuda.is_available() else "cpu"
    tok = AutoTokenizer.from_pretrained("gpt2-xl")
    model = AutoModelForCausalLM.from_pretrained(
        "gpt2-xl", dtype=T.float16).to(dev).eval()
    meta = []; pool = {L: [] for L in LAYERS}
    for si, (label, text) in enumerate(sents):
        ids = tok(text, return_tensors="pt")["input_ids"].to(dev)
        with T.no_grad():
            out = model(ids, output_hidden_states=True)
        idl = ids[0].tolist()
        for pos, tid in enumerate(idl):
            meta.append(dict(sentence_index=si, label=label, text=text,
                             pos=pos, token_id=tid,
                             next_token_id=idl[pos + 1] if pos + 1 < len(idl) else -1,
                             piece=tok.decode([tid]),
                             next_piece=tok.decode([idl[pos + 1]]) if pos + 1 < len(idl) else ""))
            for L in LAYERS:
                pool[L].append(out.hidden_states[L][0][pos].cpu())
    states = {L: T.stack(pool[L]) for L in LAYERS}  # fp16 [N,1600]
    print(f"occurrences={len(meta)} shapes="
          f"{ {L: tuple(states[L].shape) for L in LAYERS} }", flush=True)
    T.save(dict(layers=LAYERS, states=states, model="gpt2-xl",
                dtype="fp16", sentences=len(sents)),
           os.path.join(outdir, "pool_xl_cache.pt"))
    with open(os.path.join(outdir, "pool_xl_meta.jsonl"), "w") as f:
        for m in meta: f.write(json.dumps(m) + "\n")
    print("DONE cache written", flush=True)

if __name__ == "__main__":
    main()
