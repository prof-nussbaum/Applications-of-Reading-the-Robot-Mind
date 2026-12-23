#!/usr/bin/env python3
"""Shared clean runner for the neuralese experiments (PR C, 2026-12-23).

This is a tidy re-implementation of the original record scripts in
../records/llama-int8/ (append-only; never edited). It reproduces exactly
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
  (pool mean and top-64 principal components removed, seed 20261214).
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
NEURALESE = os.path.dirname(HERE)
LIBRARY_DIR = os.path.join(NEURALESE, "library")
RECORD_DATE = "18 Dec 2026"  # chat template stamps Today Date; pinned to the record date so prompts are byte-identical
DEFAULT_CACHE = os.path.join(HERE, "cache", "llama_int8_pool_L7_14_21_27.pt")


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

    def forward(self, x):
        w = self.w_int8.to(torch.bfloat16) * self.scale.to(torch.bfloat16)[:, None]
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
    residual states at layers 7/14/21/27 for every token position."""
    sents = load_library()
    tok.padding_side = "right"
    meta = []
    pool = {layer: [] for layer in LAYERS}
    batch_size = 32
    for i in range(0, len(sents), batch_size):
        batch = sents[i:i + batch_size]
        enc = tok([t for _, t in batch], return_tensors="pt", padding=True)
        with torch.no_grad():
            out = model(**enc, output_hidden_states=True)
        for j, (label, text) in enumerate(batch):
            ids = tok(text)["input_ids"]
            for p in range(len(ids)):
                meta.append(dict(label=label, sent_id=i + j, pos=p,
                                 token_id=ids[p], text=text, ids=ids))
                for layer in LAYERS:
                    pool[layer].append(out.hidden_states[layer][j, p].half().cpu())
        del out, enc
        if (i // batch_size) % 4 == 0 or i + batch_size >= len(sents):
            log(f"pool {min(i + batch_size, len(sents))}/1080 positions={len(meta)}")
    pool = {layer: torch.stack(pool[layer]) for layer in LAYERS}
    resid, means, bases, var64 = {}, {}, {}, {}
    for layer in LAYERS:
        P = pool[layer].float()
        mu = P.mean(0, keepdim=True)
        torch.manual_seed(SEED)
        _U, S, V = torch.pca_lowrank(P - mu, q=64)
        var64[layer] = float((S ** 2).sum() / ((P - mu) ** 2).sum())
        R = (P - mu) - ((P - mu) @ V) @ V.T
        resid[layer] = R.half()
        means[layer] = mu.squeeze(0)
        bases[layer] = V
        del P, R, _U, S
        gc.collect()
        log(f"L{layer} pc64 var_explained={var64[layer]:.4f}")
    os.makedirs(os.path.dirname(cache_path), exist_ok=True)
    torch.save(dict(model=MODEL,
                    precision="weight-only int8 linears, fp32 embed/head/norms, "
                              "bf16 dequant compute",
                    layers=LAYERS, seed=SEED, meta=meta, raw=pool,
                    pc64_resid=resid, mean=means, pc64_basis=bases,
                    var64=var64, library_sentences=1080,
                    positions=len(meta)), cache_path)
    log(f"cache saved {cache_path} bytes={os.path.getsize(cache_path)}")
    return torch.load(cache_path, map_location="cpu", weights_only=False)


def load_pool(model, tok, cache_path=None, log=print):
    cache_path = cache_path or os.environ.get("RTRM_POOL_CACHE") or DEFAULT_CACHE
    if os.path.exists(cache_path):
        log(f"loading pool cache {cache_path}")
        return torch.load(cache_path, map_location="cpu", weights_only=False)
    log("no pool cache found; building it from the frozen library (once)")
    return build_pool(model, tok, cache_path, log=log)


# ---------------------------------------------------------------- generation
def generate_greedy(model, tok, items, max_new=40):
    """items: [(name, messages)]. Left-padded greedy batch, exactly as the
    original records were generated. Returns record dicts with the exact
    rendered prompt, token ids and exact reply."""
    tok.padding_side = "left"
    rendered, ids_list = [], []
    for _name, msgs in items:
        r = tok.apply_chat_template(msgs, tokenize=False,
                                    add_generation_prompt=True,
                                    date_string=RECORD_DATE)
        rendered.append(r)
        ids_list.append(tok(r)["input_ids"])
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


def hidden_states(model, ids):
    """Teacher-forced re-read: hidden states at layers 7/14/21/27 and the
    final state (28), for prompt+reply token ids."""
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


def neighbours(pool_data, qvec, layer, setting, topk=3):
    """Three closest library token states by cosine similarity.
    setting: 'raw' or 'pc64' (mean + top-64 PCs removed from both sides)."""
    P = (pool_data["raw"][layer] if setting == "raw"
         else pool_data["pc64_resid"][layer]).float()
    Pn = P / P.norm(dim=1, keepdim=True).clamp(min=1e-9)
    del P
    if setting == "raw":
        q = qvec.float()
    else:
        c = qvec.float() - pool_data["mean"][layer]
        q = c - (c @ pool_data["pc64_basis"][layer]) @ pool_data["pc64_basis"][layer].T
    q = q / q.norm().clamp(min=1e-9)
    sims = Pn @ q
    vals, idx = torch.topk(sims, topk)
    del Pn, sims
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
