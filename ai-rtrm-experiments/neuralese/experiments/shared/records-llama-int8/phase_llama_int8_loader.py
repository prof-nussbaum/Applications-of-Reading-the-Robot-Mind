"""Memory-lean dynamic-int8 Llama-3.2-3B-Instruct loader.
Why: sandbox cgroup memory limit is 6 GiB; bf16 weights are 6.43 GB, so the
bf16 model can never be resident -- every generated token re-pages weights
from disk (first condition unfinished after ~17 min, process in D state).
Quantizing a loaded bf16 model also OOM-killed (peak > 6 GiB).
This loader builds the model on meta device and fills it tensor-by-tensor
from the safetensors shards: each Linear is quantized to dynamic int8
(fp32 copy of one weight at a time), embedding/lm_head (tied) fp32,
norms fp32. Resident ~4.6 GB.
LABELLED FALLBACK interpretation: behaviour and hidden states are the
int8-quantized model's (per-channel dynamic int8 Linear weights, fp32
activations, fp32 embedding/head) -- nearer in kind to Paul's Ollama
Q4_K_M than bf16, but a different quantization scheme. Not bf16."""
import glob, os, gc, ctypes
import torch
import torch.nn.functional as F

class Int8Linear(torch.nn.Module):
    """Per-output-channel symmetric int8 weight, per-row dynamic int8
    activation, torch._int_mm. (torch.quantization.quantize_dynamic is a
    silent no-op in this torch 2.6.0+cpu build -- verified.)"""
    def __init__(self, weight_f32, bias=None):
        super().__init__()
        scale = weight_f32.abs().amax(1, keepdim=True).clamp(min=1e-12) / 127.0
        self.register_buffer("w_int8",
            (weight_f32 / scale).round().clamp(-127, 127).to(torch.int8))
        self.register_buffer("scale", scale.squeeze(1))
        self.bias = bias
        self.in_features = weight_f32.shape[1]
        self.out_features = weight_f32.shape[0]
    def forward(self, x):
        # fp32 activations, dequantize weight on the fly. (Dynamic int8
        # activations via _int_mm gave gibberish -- Llama residual-stream
        # outlier dims crush per-row int8 activation quantization. Verified
        # in pilot_int8g.log.) Weight-only int8, like Ollama Q4_K_M in kind.
        w = self.w_int8.float() * self.scale[:, None]
        return F.linear(x.float(), w, self.bias)
from safetensors import safe_open
from transformers import AutoConfig, AutoModelForCausalLM
from huggingface_hub import snapshot_download

_libc = ctypes.CDLL("libc.so.6")
_SHARD_FDS = []
def _trim():
    gc.collect(); _libc.malloc_trim(0)
    for fd in _SHARD_FDS:
        try: os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED)
        except OSError: pass

def load_int8(model_name):
    path = snapshot_download(model_name)
    config = AutoConfig.from_pretrained(model_name)
    with torch.device("meta"):
        model = AutoModelForCausalLM.from_config(config)
    # collect tensors lazily from shards
    shard_files = sorted(glob.glob(os.path.join(path, "model*.safetensors")))
    # Manual pread reader (no mmap: mmap'd shard pages stay charged to the
    # 6 GiB cgroup and OOM-kill mid-quantize; pread + fadvise drops cache).
    import json, struct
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
                t = torch.frombuffer(buf, dtype=DT[info["dtype"]]).reshape(info["shape"]).clone()
                del buf
                return t
        return None
    # quantized linears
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
                if full.endswith("down_proj"):
                    print("quantized", full, flush=True)
            else:
                quantize_module(child, full + ".")
    quantize_module(model)
    # remaining params/buffers from shards (embedding, norms, lm_head tied)
    for name, p in list(model.named_parameters()):
        if p.device.type == "meta":
            t = get(name)
            if t is None and name == "lm_head.weight":
                t = get("model.embed_tokens.weight")
            assert t is not None, f"missing {name}"
            # set via parent module
            parent = model
            parts = name.split(".")
            for part in parts[:-1]:
                parent = getattr(parent, part)
            setattr(parent, parts[-1],
                    torch.nn.Parameter(t.float(), requires_grad=False))
            del t; _trim()
    for name, b in list(model.named_buffers()):
        if b.device.type == "meta":
            parent = model
            parts = name.split(".")
            for part in parts[:-1]:
                parent = getattr(parent, part)
            t = get(name)
            if t is None and name.endswith("inv_freq"):
                from transformers.modeling_rope_utils import ROPE_INIT_FUNCTIONS
                fn = ROPE_INIT_FUNCTIONS[config.rope_parameters["rope_type"]]
                t, _scaling = fn(config)
            if t is None:
                t = torch.zeros(b.shape, dtype=torch.float32)
            parent.register_buffer(parts[-1], t.float(), persistent=False)
    # tied embeddings: replacing embed_tokens.weight orphaned lm_head.weight
    # (still meta) -- re-tie explicitly (gibberish bug, pilot_int8i.log)
    model.lm_head.weight = model.model.embed_tokens.weight
    meta_left = [n for n, p in model.named_parameters() if p.device.type == "meta"]
    meta_buf = [n for n, b in model.named_buffers() if b.device.type == "meta"]
    assert not meta_left and not meta_buf, f"meta left params={meta_left} buffers={meta_buf}"
    model.eval()
    return model
