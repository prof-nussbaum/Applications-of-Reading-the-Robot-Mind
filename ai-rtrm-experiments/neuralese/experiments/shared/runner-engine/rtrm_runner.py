#!/usr/bin/env python3
"""Shared clean runner for the neuralese experiments (PR C, 2026-12-23).

This is a tidy re-implementation of the original record scripts in
../records-llama-int8/ (append-only; never edited). It reproduces exactly
the computation those records used:

- Model: Llama-3.2-3B-Instruct via the ungated `unsloth/Llama-3.2-3B-Instruct`
  mirror, run as INT8: weight-only per-output-channel symmetric int8 linear
  layers, fp32 embedding / lm_head / norms, bf16 dequantize-on-the-fly
  compute. Labelled int8 everywhere. A bf16/fp16 run can give a different
  greedy reply.
- Greedy decoding, max 40 new tokens for the story task.
- Library pool: the frozen library (../library/, 108 topics, 1,080 plain
  sentences), every token position, hidden states at layers 7/14/21/27
  (hidden_states[L], after block L of 28), raw plus pc64 residual
  (pool mean and top-64 principal components removed, exact PCA via
  chunked covariance eigendecomposition -- stage4b method, deterministic,
  no seed).
  The pool is built once and cached to disk (about 849 MB); it is not in
  this repository. Set RTRM_POOL_CACHE to reuse an existing cache file.
- RTRM readout: cosine similarity between a query token state and every
  library token state; the three closest library tokens are reported as
  the left-context fragment ending at the matched token, matched token in
  [brackets], with the cosine. Topic-before / identity-case / absent is
  labelled per the style guide (../docs/ or experiment-401 style guide).

Licence caution: Llama 3.2 is used under Meta's Llama 3.2 licence.
Downloading it through the unsloth mirror does not remove those terms.
"""
import glob
import json
import os
import gc
import ctypes

import torch
import torch.nn.functional as F

MODEL = "unsloth/Llama-3.2-3B-Instruct"
LAYERS = [7, 14, 21, 27]
SEED = 20261214
HERE = os.path.dirname(os.path.abspath(__file__))
SHARED = os.path.dirname(HERE)
EXPERIMENTS = os.path.dirname(SHARED)
NEURALESE = os.path.dirname(EXPERIMENTS)
LIBRARY_DIR = os.path.join(SHARED, "library")
RECORD_DATE = "18 Dec 2026"  # chat template stamps Today Date; pinned to the record date so prompts are byte-identical
DEFAULT_CACHE = os.path.join(HERE, "cache", "llama_int8_pool_L7_14_21_27.pt")

BOS_ID = 128000  # <|begin_of_text|> for Llama-3.2


def assert_one_start_token(ids, what="prompt"):
    """The ids fed to the model begin with exactly one
    <|begin_of_text|>. Anything else raises; never warn-and-continue."""
    ids = list(ids)
    if ids[:1] != [BOS_ID] or ids[1:2] == [BOS_ID]:
        raise ValueError(
            f"{what} must begin with exactly one <|begin_of_text|> "
            f"(id {BOS_ID}); got first ids {ids[:4]}")
    return ids


def prompt_ids(tok, rendered):
    """Token ids for a rendered chat prompt: the rendered text
    already begins with <|begin_of_text|>, so tokenize it with
    add_special_tokens=False and feed exactly what is shown."""
    return assert_one_start_token(
        tok(rendered, add_special_tokens=False)["input_ids"],
        "rendered chat prompt")


def library_ids(tok, text):
    """Token ids for one plain library sentence: exactly one
    <|begin_of_text|> at position 0."""
    return assert_one_start_token(tok(text)["input_ids"],
                                  "library sentence")


# ---------------------------------------------------------------- int8 model
class Int8Linear(torch.nn.Module):
    """Per-output-channel symmetric int8 weight, dequantized to bf16 on the
    fly. (Dynamic int8 activations gave gibberish: residual-stream outlier
    dimensions crush per-row int8 activation quantization. Weight-only int8,
    like Ollama Q4_K_M in kind.)"""

    def __init__(self, weight_f32, bias=None):
        super().__init__()
        scale = weight_f32.abs().amax(1, keepdim=True).clamp(min=1e-12) / 127.0
        self.register_buffer(
            "w_int8", (weight_f32 / scale).round().clamp(-127, 127).to(torch.int8))
        self.register_buffer("scale", scale.squeeze(1))
        self.bias = bias
        self.in_features = weight_f32.shape[1]
        self.out_features = weight_f32.shape[0]

    _scratch = {}  # shape -> reused bf16 dequant buffer (single-threaded)

    def forward(self, x):
        # Dequantize into a reused scratch buffer instead of allocating a
        # fresh bf16 weight matrix every call. Same values, same exact
        # contiguous shape, same F.linear: bit-identical output, about
        # 3x faster on CPU (microbenchmark 2026-12-23, torch.equal).
        shape = (self.out_features, self.in_features)
        w = Int8Linear._scratch.get(shape)
        if w is None:
            w = Int8Linear._scratch[shape] = torch.empty(
                shape, dtype=torch.bfloat16)
        w.copy_(self.w_int8)
        w.mul_(self.scale.to(torch.bfloat16)[:, None])
        b = self.bias.to(torch.bfloat16) if self.bias is not None else None
        return F.linear(x.to(torch.bfloat16), w, b).float()


_libc = ctypes.CDLL("libc.so.6") if os.name == "posix" else None
_SHARD_FDS = []


def _trim():
    gc.collect()
    if _libc is not None and hasattr(_libc, "malloc_trim"):
        _libc.malloc_trim(0)
    for fd in _SHARD_FDS:
        try:
            os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED)
        except (OSError, AttributeError):
            pass


def load_int8(model_name=MODEL):
    """Build the model on the meta device and fill it tensor-by-tensor from
    the safetensors shards, quantizing each Linear to int8 as it is read.
    Peak memory stays near the resident size (about 4.6 GB), so a CPU-only
    machine with about 6 GiB free for the job is enough."""
    import struct
    from transformers import AutoConfig, AutoModelForCausalLM
    from huggingface_hub import snapshot_download

    path = snapshot_download(model_name)
    config = AutoConfig.from_pretrained(model_name)
    with torch.device("meta"):
        model = AutoModelForCausalLM.from_config(config)
    shard_files = sorted(glob.glob(os.path.join(path, "model*.safetensors")))
    readers = []
    for f in shard_files:
        fd = os.open(os.path.realpath(f), os.O_RDONLY)
        _SHARD_FDS.append(fd)
        hlen = struct.unpack("<Q", os.pread(fd, 8, 0))[0]
        header = json.loads(os.pread(fd, hlen, 8))
        readers.append((fd, 8 + hlen, header))
    DT = {"BF16": torch.bfloat16, "F32": torch.float32, "F16": torch.float16}

    def get(name):
        for fd, base, header in readers:
            if name in header:
                info = header[name]
                s, e = info["data_offsets"]
                buf = bytearray(os.pread(fd, e - s, base + s))
                t = torch.frombuffer(buf, dtype=DT[info["dtype"]]).reshape(
                    info["shape"]).clone()
                del buf
                return t
        return None

    def quantize_module(module, prefix=""):
        for name, child in list(module.named_children()):
            full = f"{prefix}{name}"
            if isinstance(child, torch.nn.Linear) and full != "lm_head":
                w = get(full + ".weight")
                bias = get(full + ".bias").float() if child.bias is not None else None
                q = Int8Linear(w.float(), bias)
                del w
                setattr(module, name, q)
                _trim()
            else:
                quantize_module(child, full + ".")

    quantize_module(model)
    for name, p in list(model.named_parameters()):
        if p.device.type == "meta":
            t = get(name)
            if t is None and name == "lm_head.weight":
                t = get("model.embed_tokens.weight")
            assert t is not None, f"missing {name}"
            parent = model
            parts = name.split(".")
            for part in parts[:-1]:
                parent = getattr(parent, part)
            setattr(parent, parts[-1],
                    torch.nn.Parameter(t.float(), requires_grad=False))
            del t
            _trim()
    for name, b in list(model.named_buffers()):
        if b.device.type == "meta":
            parent = model
            parts = name.split(".")
            for part in parts[:-1]:
                parent = getattr(parent, part)
            t = get(name)
            if t is None and name.endswith("inv_freq"):
                from transformers.modeling_rope_utils import ROPE_INIT_FUNCTIONS
                rope = getattr(config, "rope_parameters", None) or getattr(
                    config, "rope_scaling", None) or {}
                fn = ROPE_INIT_FUNCTIONS[rope.get("rope_type", "default")]
                try:
                    t, _scaling = fn(config, device="cpu")
                except TypeError:
                    t, _scaling = fn(config)
            if t is None:
                t = torch.zeros(b.shape, dtype=torch.float32)
            parent.register_buffer(parts[-1], t.float(), persistent=False)
    model.lm_head.weight = model.model.embed_tokens.weight
    meta_left = [n for n, p in model.named_parameters() if p.device.type == "meta"]
    meta_buf = [n for n, b in model.named_buffers() if b.device.type == "meta"]
    assert not meta_left and not meta_buf, f"meta left params={meta_left} buffers={meta_buf}"
    model.eval()
    return model


# ------------------------------------------------------------------- library
def load_library(library_dir=LIBRARY_DIR):
    """Frozen library: 108 topics, 1,080 sentences, in sorted file order."""
    sents = []
    for fn in sorted(os.listdir(library_dir)):
        if not fn.endswith(".jsonl"):
            continue
        for line in open(os.path.join(library_dir, fn)):
            r = json.loads(line)
            if r.get("text"):
                sents.append((r.get("topic", "?"), r["text"]))
            for s in r.get("sentences", []):
                sents.append((r.get("topic", "?"), s))
    assert len(sents) == 1080, len(sents)
    return sents


def build_pool(model, tok, cache_path=DEFAULT_CACHE, log=print):
    """Run the int8 model over every library sentence; cache raw + pc64
    residual states at layers 7/14/21/27 for every token position.

    Stage4b method (the method that made the committed cache): pool
    preallocated fp16, raw cache saved before PCA, exact PCA via chunked
    covariance + torch.linalg.eigh (deterministic, no seed; eigenvector
    sign flips do not affect projections). Callers that must stay near
    6 GiB should use get_pool(), which frees the model before PCA.
    """
    sents = load_library()
    tok.padding_side = "right"
    meta = []
    for i, (label, text) in enumerate(sents):
        ids = library_ids(tok, text)
        for pos in range(len(ids)):
            meta.append(dict(label=label, sent_id=i, pos=pos,
                             token_id=ids[pos], text=text, ids=ids))
    hidden = model.config.hidden_size
    pool = {layer: torch.empty((len(meta), hidden), dtype=torch.float16)
            for layer in LAYERS}
    row, batch_size = 0, 32
    for i in range(0, len(sents), batch_size):
        batch = sents[i:i + batch_size]
        enc = tok([text for _label, text in batch],
                  return_tensors="pt", padding=True)
        with torch.no_grad():
            out = model(**enc, output_hidden_states=True)
        for j, (_label, text) in enumerate(batch):
            k = len(library_ids(tok, text))
            for layer in LAYERS:
                pool[layer][row:row + k] = \
                    out.hidden_states[layer][j, :k].half().cpu()
            row += k
        del out, enc
        if (i // batch_size) % 4 == 0 or i + batch_size >= len(sents):
            log(f"pool {min(i + batch_size, len(sents))}/1080 positions={row}")
    assert row == len(meta)
    os.makedirs(os.path.dirname(cache_path), exist_ok=True)
    raw_path = cache_path.replace(".pt", "_raw.pt")
    torch.save(dict(model=MODEL,
                    precision="weight-only int8 linears, fp32 embed/head/norms, "
                              "bf16 dequant compute",
                    layers=LAYERS, meta=meta, raw=pool,
                    library_sentences=1080, positions=len(meta)), raw_path)
    log(f"raw cache saved {raw_path} bytes={os.path.getsize(raw_path)}")
    return _add_pc64(pool, meta, cache_path, log)


def _add_pc64(pool, meta, cache_path, log):
    """Exact pc64 residual per layer: chunked covariance, eigh, top 64."""
    resid, means, bases, var64 = {}, {}, {}, {}
    for layer in LAYERS:
        P = pool[layer]
        mu = P.float().mean(0, keepdim=True)
        cov = torch.zeros((P.shape[1], P.shape[1]), dtype=torch.float64)
        tot = 0.0
        for i in range(0, len(P), 2048):
            X = P[i:i + 2048].float() - mu
            cov += (X.T @ X).double()
            tot += float((X ** 2).sum())
            del X
        evals, evecs = torch.linalg.eigh(cov)
        del cov
        V = evecs[:, -64:].flip(1).float()
        var64[layer] = float(evals[-64:].sum()) / tot
        del evals, evecs
        Rr = torch.empty_like(P)
        for i in range(0, len(P), 2048):
            X = P[i:i + 2048].float() - mu
            Rr[i:i + 2048] = (X - (X @ V) @ V.T).half()
            del X
        resid[layer] = Rr
        means[layer] = mu.squeeze(0)
        bases[layer] = V
        gc.collect()
        log(f"L{layer} pc64 var_explained={var64[layer]:.4f}")
    torch.save(dict(model=MODEL,
                    precision="weight-only int8 linears, fp32 embed/head/norms, "
                              "bf16 dequant compute",
                    layers=LAYERS, seed=None,
                    pca="exact covariance eigh top64", meta=meta, raw=pool,
                    pc64_resid=resid, mean=means, pc64_basis=bases,
                    var64=var64, library_sentences=1080,
                    positions=len(meta)), cache_path)
    log(f"cache saved {cache_path} bytes={os.path.getsize(cache_path)}")
    return torch.load(cache_path, map_location="cpu", weights_only=False,
                      mmap=True)


def _assert_pool_start_tokens(pool_data):
    """Every library sentence in the pool begins with exactly one
    <|begin_of_text|>."""
    seen = {}
    for m in pool_data["meta"]:
        if m["pos"] == 0:
            assert_one_start_token(m["ids"], "library sentence")
            seen[m["sent_id"]] = True
    if len(seen) != 1080:
        raise ValueError(
            f"library pool holds {len(seen)} sentences, expected 1080")
    return pool_data


def load_pool(model, tok, cache_path=None, log=print):
    cache_path = cache_path or os.environ.get("RTRM_POOL_CACHE") or DEFAULT_CACHE
    if os.path.exists(cache_path):
        log(f"loading pool cache {cache_path}")
        return _assert_pool_start_tokens(torch.load(
            cache_path, map_location="cpu", weights_only=False,
            mmap=True))  # mmap: pool pages stay out of RSS
    log("no pool cache found; building it from the frozen library (once)")
    return build_pool(model, tok, cache_path, log=log)


def get_pool(tok, cache_path=None, log=print):
    """Pool without holding the model during PCA: on a fresh build the
    model is loaded only to collect raw states, freed, then exact PCA
    runs (stage4b memory handling). Cached pool is memory-mapped."""
    cache_path = cache_path or os.environ.get("RTRM_POOL_CACHE") or DEFAULT_CACHE
    if os.path.exists(cache_path):
        log(f"loading pool cache {cache_path}")
        return _assert_pool_start_tokens(torch.load(
            cache_path, map_location="cpu", weights_only=False,
            mmap=True))
    raw_path = cache_path.replace(".pt", "_raw.pt")
    if os.path.exists(raw_path):
        log(f"resuming from raw cache {raw_path}; exact PCA only")
        raw = torch.load(raw_path, map_location="cpu", weights_only=False)
        return _add_pc64(raw["raw"], raw["meta"], cache_path, log)
    log("no pool cache found; building it from the frozen library (once)")
    model = load_int8()
    # collect raw only, by building into a temp cache then freeing model
    sents = load_library()
    tok.padding_side = "right"
    meta = []
    for i, (label, text) in enumerate(sents):
        ids = library_ids(tok, text)
        for pos in range(len(ids)):
            meta.append(dict(label=label, sent_id=i, pos=pos,
                             token_id=ids[pos], text=text, ids=ids))
    hidden = model.config.hidden_size
    pool = {layer: torch.empty((len(meta), hidden), dtype=torch.float16)
            for layer in LAYERS}
    row, batch_size = 0, 32
    for i in range(0, len(sents), batch_size):
        batch = sents[i:i + batch_size]
        enc = tok([text for _label, text in batch],
                  return_tensors="pt", padding=True)
        with torch.no_grad():
            out = model(**enc, output_hidden_states=True)
        for j, (_label, text) in enumerate(batch):
            k = len(library_ids(tok, text))
            for layer in LAYERS:
                pool[layer][row:row + k] = \
                    out.hidden_states[layer][j, :k].half().cpu()
            row += k
        del out, enc
        if (i // batch_size) % 4 == 0 or i + batch_size >= len(sents):
            log(f"pool {min(i + batch_size, len(sents))}/1080 positions={row}")
    assert row == len(meta)
    os.makedirs(os.path.dirname(cache_path), exist_ok=True)
    raw_path = cache_path.replace(".pt", "_raw.pt")
    torch.save(dict(model=MODEL,
                    precision="weight-only int8 linears, fp32 embed/head/norms, "
                              "bf16 dequant compute",
                    layers=LAYERS, meta=meta, raw=pool,
                    library_sentences=1080, positions=len(meta)), raw_path)
    log(f"raw cache saved {raw_path} bytes={os.path.getsize(raw_path)}")
    del model
    gc.collect()
    _trim()
    log("model freed before pc64")
    return _add_pc64(pool, meta, cache_path, log)


# ---------------------------------------------------------------- generation
def generate_greedy(model, tok, items, max_new=40):
    """items: [(name, messages)]. Left-padded greedy batch. Returns
    record dicts with the exact rendered prompt, token ids and
    exact reply. The fed ids begin with exactly one
    <|begin_of_text|>; anything else raises."""
    tok.padding_side = "left"
    rendered, ids_list = [], []
    for _name, msgs in items:
        r = tok.apply_chat_template(msgs, tokenize=False,
                                    add_generation_prompt=True,
                                    date_string=RECORD_DATE)
        rendered.append(r)
        ids_list.append(prompt_ids(tok, r))
    maxlen = max(len(x) for x in ids_list)
    pad = tok.pad_token_id or tok.eos_token_id
    input_ids = torch.full((len(items), maxlen), pad, dtype=torch.long)
    attn = torch.zeros((len(items), maxlen), dtype=torch.long)
    for i, ids in enumerate(ids_list):
        input_ids[i, maxlen - len(ids):] = torch.tensor(ids)
        attn[i, maxlen - len(ids):] = 1
    pos = (attn.cumsum(-1) - 1).clamp(min=0)
    gen = [[] for _ in items]
    done = [False] * len(items)
    with torch.no_grad():
        out = model(input_ids=input_ids, attention_mask=attn,
                    position_ids=pos, use_cache=True)
        past = out.past_key_values
        nxt = out.logits[:, -1].argmax(-1)
        for _step in range(max_new):
            for i in range(len(items)):
                if not done[i]:
                    gen[i].append(int(nxt[i]))
                    if int(nxt[i]) == tok.eos_token_id:
                        done[i] = True
            if all(done):
                break
            attn = torch.cat([attn, torch.ones((len(items), 1), dtype=torch.long)], 1)
            pos = pos[:, -1:] + 1
            out = model(input_ids=nxt[:, None], attention_mask=attn,
                        position_ids=pos, past_key_values=past, use_cache=True)
            past = out.past_key_values
            nxt = out.logits[:, -1].argmax(-1)
    recs = []
    for i, (name, msgs) in enumerate(items):
        resp = tok.decode([g for g in gen[i] if g != tok.eos_token_id])
        recs.append(dict(
            probe=name, messages=msgs, rendered_prompt_exact=rendered[i],
            prompt_token_ids=ids_list[i], response_token_ids=gen[i],
            response_exact=resp, model=MODEL,
            precision="weight-only int8 linears, fp32 embed/head/norms, "
                      "bf16 dequant compute",
            greedy=True, max_new_tokens=max_new))
    return recs


# -------------------------------------------------------------------
# Where RTRM happens in the code -- here, once, in these two
# functions. Every experiment's run.py comment points back to them.
#
# hidden_states: take the model's internal numbers (its hidden
# state) at every token of the exact prompt and exact reply, at
# layers 7/14/21/27 and the final state. Nothing is read yet; this
# only collects the numbers at each token.
# -------------------------------------------------------------------
def hidden_states(model, ids):
    """Teacher-forced re-read: hidden states at layers 7/14/21/27 and the
    final state (28), for prompt+reply token ids. The ids must
    begin with exactly one <|begin_of_text|>; anything else
    raises before the model is touched."""
    assert_one_start_token(ids, "readout ids")
    with torch.no_grad():
        out = model(torch.tensor([ids]), output_hidden_states=True)
    return {layer: out.hidden_states[layer][0].half().cpu()
            for layer in LAYERS + [28]}


# ------------------------------------------------------------------- readout
def left_fragment(tok, m):
    """Left-context fragment ending at the matched token, matched token in
    [brackets]. Never the right side."""
    ids, p = m["ids"], m["pos"]
    if ids and ids[0] == 128000:  # strip BOS from the printed fragment
        return tok.decode(ids[1:p]).strip() + "[" + tok.decode([ids[p]]) + "]"
    return tok.decode(ids[:p]).strip() + "[" + tok.decode([ids[p]]) + "]"


def topic_where(tok, m):
    import re
    topic = m["label"]
    frag = tok.decode(m["ids"][:m["pos"]])
    upto = tok.decode(m["ids"][:m["pos"] + 1])
    if re.search(r"(?i)\b" + re.escape(topic) + r"$", upto.strip()):
        return "identity case: topic is matched token itself"
    if re.search(r"(?i)\b" + re.escape(topic) + r"\b", frag):
        return "topic before matched token"
    return "topic not in left fragment"


# neighbours: the RTRM comparison itself. Take the model's internal
# numbers at one named token and compare them, by cosine (how
# closely two lists of numbers point the same way), with the same
# numbers for every token of 1,080 plain library sentences on 108
# everyday topics. Return the three closest library tokens; the
# caller prints each as the left-context fragment cut at the matched
# token, matched token in [brackets], with its cosine score. The
# score is resemblance, not confidence. RTRM can only name what is
# in the library. setting 'raw' compares the numbers as they are;
# 'pc64' first removes the pool mean and top-64 shared directions
# from both sides.
def neighbours(pool_data, qvec, layer, setting, topk=3):
    """Three closest library token states by cosine similarity.
    setting: 'raw' or 'pc64' (mean + top-64 PCs removed from both sides)."""
    P = (pool_data["raw"][layer] if setting == "raw"
         else pool_data["pc64_resid"][layer])
    if setting == "raw":
        q = qvec.float()
    else:
        c = qvec.float() - pool_data["mean"][layer]
        q = c - (c @ pool_data["pc64_basis"][layer]) @ pool_data["pc64_basis"][layer].T
    q = q / q.norm().clamp(min=1e-9)
    sims = torch.empty(len(P))  # chunked: no float copy of the whole pool
    for i in range(0, len(P), 2048):
        chunk = P[i:i + 2048].float()
        sims[i:i + 2048] = (chunk @ q) / chunk.norm(dim=1).clamp(min=1e-9)
        del chunk
    vals, idx = torch.topk(sims, topk)
    del sims
    return [(float(v), pool_data["meta"][int(i)]) for v, i in zip(vals, idx)]


def format_neighbours(tok, nb):
    return " | ".join(
        f"{v:.4f} {m['label']} {left_fragment(tok, m)} ({topic_where(tok, m)})"
        for v, m in nb)


# ---------------------------------------------------------------- logit lens
def lens_logits(model, state):
    """Logit lens: final norm + lm_head applied to an inner-layer state.
    nostalgebraist (2020). The tuned lens (Belrose et al. 2023) is not run."""
    with torch.no_grad():
        h = model.model.norm(state.float())
        return model.lm_head(h)


def lens_top_and_rank(model, tok, state, word, topk=5):
    """Top-k next-token pieces and the rank (1-based) of the first piece of
    `word` with a leading space, e.g. ' par' for parrot (tokens are not
    words: parrot is two pieces)."""
    logits = lens_logits(model, state)
    vals, idx = torch.topk(logits, topk)
    top = [tok.decode([int(i)]) for i in idx]
    piece_ids = tok(" " + word, add_special_tokens=False)["input_ids"]
    first = piece_ids[0]
    rank = int((logits > logits[first]).sum().item()) + 1
    return top, tok.decode([first]), rank


def _normalized_pool(pool_data, layer, setting):
    """Unit-normalized pool rows for one layer/setting, cached for
    the most recent combination only (about 211 MB fp32)."""
    key = (layer, setting)
    cached = pool_data.get("_normalized_cache")
    if cached is not None and cached[0] == key:
        return cached[1]
    P = (pool_data["raw"][layer] if setting == "raw"
         else pool_data["pc64_resid"][layer])
    Pn = torch.empty(P.shape, dtype=torch.float32)
    for i in range(0, len(P), 2048):
        chunk = P[i:i + 2048].float()
        Pn[i:i + 2048] = chunk / chunk.norm(
            dim=1, keepdim=True).clamp(min=1e-9)
        del chunk
    pool_data["_normalized_cache"] = (key, Pn)
    return Pn


def neighbours_batch(pool_data, qvecs, layer, setting, topk=3):
    """neighbours() for many query states at once: the same cosine
    comparison, written as one matrix product per chunk of queries
    so a whole page of token tables is feasible. qvecs: (n, hidden)
    tensor. Returns one three-closest list per query, same form as
    neighbours()."""
    Q = qvecs.float()
    if setting != "raw":
        C = Q - pool_data["mean"][layer]
        Q = C - (C @ pool_data["pc64_basis"][layer]) @ \
            pool_data["pc64_basis"][layer].T
    Q = Q / Q.norm(dim=1, keepdim=True).clamp(min=1e-9)
    Pn = _normalized_pool(pool_data, layer, setting)
    out = []
    for i in range(0, len(Q), 64):
        sims = Q[i:i + 64] @ Pn.T
        vals, idx = torch.topk(sims, topk, dim=1)
        for row_vals, row_idx in zip(vals, idx):
            out.append([(float(v), pool_data["meta"][int(j)])
                        for v, j in zip(row_vals, row_idx)])
        del sims
    return out


def lens_batch(model, tok, states, watch, topk=5):
    """Logit lens for many states at once: [(top5 pieces, {word:
    first-piece rank}), ...], same reading as lens_top_and_rank
    applied state by state. states: (n, hidden) tensor."""
    first_ids = {w: tok(" " + w, add_special_tokens=False)
                 ["input_ids"][0] for w in watch}
    out = []
    with torch.no_grad():
        for i in range(0, len(states), 32):
            h = model.model.norm(states[i:i + 32].float())
            logits = model.lm_head(h)
            _vals, idx = torch.topk(logits, topk, dim=1)
            for row, row_idx in zip(logits, idx):
                top = [tok.decode([int(j)]) for j in row_idx]
                ranks = {w: int((row > row[f]).sum().item()) + 1
                         for w, f in first_ids.items()}
                out.append((top, ranks))
            del logits
    return out
