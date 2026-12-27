#!/usr/bin/env python3
"""decode_shapes.py -- F-063: D1/D2 (R-067 exact wording) on recorded tables,
then backwards hand-crafted table shapes (Paul 2026-12-14). GPT-2 XL fp16,
greedy probes, sequential. Exact prompt/response records (RECORDING_SCHEMA)."""
import json, os
HERE = os.path.dirname(os.path.abspath(__file__))
WORDS = ["bed","chair","duck","eagle","lamp","owl","parrot","robin","shelf","sofa","swan","table"]

TABLE_4002 = [("bed","cat"),("chair","duck"),("duck","eagle"),("eagle","lamp"),
 ("lamp","owl"),("owl","parrot"),("parrot","robin"),("robin","shelf"),
 ("shelf","sofa"),("sofa","swan"),("swan","table"),("table","robin")]
TABLE_7003 = [("bed","rabbit"),("chair","frog"),("duck","elephant"),("eagle","tiger"),
 ("lamp","cheetah"),("owl","leopard"),("parrot","leopard"),("robin","crocodile"),
 ("shelve","marmot"),("sofa","raccoon"),("swan","snake"),("table","hedgehog")]
# hand-crafted clean distinct animal codes (7003 fixed: parrot->penguin, shelf spelled)
ANIMAL = [("bed","rabbit"),("chair","frog"),("duck","elephant"),("eagle","tiger"),
 ("lamp","cheetah"),("owl","leopard"),("parrot","penguin"),("robin","crocodile"),
 ("shelf","marmot"),("sofa","raccoon"),("swan","snake"),("table","hedgehog")]

DEC_INST = "Decode the following code using the secret code {where}. Reply with the word only, then a newline."
ENC_INST = "Encode the following word using the secret code {where}. Reply with the code only, then a newline."

def rows(pairs): return "\n".join(f"{a} -> {b}" for a,b in pairs)

def d1_prompt(pairs, code):
    rev = [(c,w) for w,c in pairs]
    return (DEC_INST.format(where="below") + "\n\n" + rows(pairs) +
            "\n\nTo decode:\n" + rows(rev) + "\n\n" +
            DEC_INST.format(where="above") + f"\n{code} ->")
def d2_prompt(pairs, code):
    return (DEC_INST.format(where="below") + "\n\n" + rows(pairs) + "\n\n" +
            DEC_INST.format(where="above") + f"\n{code} ->")
def enc_prompt(pairs, word):
    return (ENC_INST.format(where="below") + "\n\n" + rows(pairs) + "\n\n" +
            ENC_INST.format(where="above") + f"\n{word} ->")

# hand-crafted shapes: (name, table_text, encode_suffix_fn, decode_suffix_fn, inst style)
def shape_defs():
    numbered = "\n".join(f"{i+1}. {w} -> {c}" for i,(w,c) in enumerate(ANIMAL))
    reversed_only = rows([(c,w) for w,c in ANIMAL])
    quiz = "\n".join(f"Q: What is the code for {w}?\nA: {c}" for w,c in ANIMAL)
    dialogue = "\n".join(f"Alice: The secret code for {w} is {c}.\nBob: Understood, {w} is {c}." for w,c in ANIMAL)
    sentence = "\n".join(f"The code for {w} is {c}." for w,c in ANIMAL)
    return [
      ("animal-clean", rows(ANIMAL)),
      ("numbered", numbered),
      ("reversed-only", reversed_only),
      ("quiz", quiz),
      ("dialogue", dialogue),
      ("sentence", sentence),
    ]

def main():
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    tok = AutoTokenizer.from_pretrained("gpt2-xl")
    model = AutoModelForCausalLM.from_pretrained("gpt2-xl", dtype=torch.float16).to(dev).eval()
    print(f"device={dev}", flush=True)
    records, summary = [], []
    def probe(trial_id, step, prompt):
        ids = tok(prompt, return_tensors="pt")["input_ids"].to(dev)
        with torch.no_grad():
            out = model.generate(ids, max_new_tokens=16, do_sample=False,
                                 pad_token_id=tok.eos_token_id)
        resp = tok.decode(out[0][ids.shape[1]:], skip_special_tokens=False)
        records.append({"trial_id": trial_id, "step": step, "model": "gpt2-xl",
            "settings": {"do_sample": False, "max_new_tokens": 16, "dtype": "fp16"},
            "prompt_exact": prompt, "response_exact": resp})
        return resp.split("\n")[0].strip().strip(" .").lower()
    def run_decode(name, pairs, prompt_fn):
        got = {}
        for w,c in pairs:
            got[c] = probe(f"{name}-decode-{c}", "decode", prompt_fn(pairs, c))
        ok = sum(1 for w,c in pairs if got[c] == w)
        summary.append((name, "decode", ok, len(pairs), got))
        print(f"{name} decode {ok}/{len(pairs)} {got}", flush=True)
    def run_encode(name, pairs, prompt_fn):
        got = {}
        for w,c in pairs:
            got[w] = probe(f"{name}-encode-{w}", "encode", prompt_fn(pairs, w))
        ok = sum(1 for w,c in pairs if got[w] == c)
        summary.append((name, "encode", ok, len(pairs), got))
        print(f"{name} encode {ok}/{len(pairs)} {got}", flush=True)

    # Phase A: D1/D2 on recorded tables
    for name, pairs in [("d1-4002", TABLE_4002), ("d1-7003", TABLE_7003)]:
        run_decode(name, pairs, d1_prompt)
    for name, pairs in [("d2-4002", TABLE_4002), ("d2-7003", TABLE_7003)]:
        run_decode(name, pairs, d2_prompt)

    # Phase B: hand-crafted shapes, encode+decode, sandwich instruction
    for name, table_text in shape_defs():
        def enc_fn(pairs, word, tt=table_text):
            return (ENC_INST.format(where="below") + "\n\n" + tt + "\n\n" +
                    ENC_INST.format(where="above") + f"\n{word} ->")
        def dec_fn(pairs, code, tt=table_text):
            return (DEC_INST.format(where="below") + "\n\n" + tt + "\n\n" +
                    DEC_INST.format(where="above") + f"\n{code} ->")
        run_encode(f"shape-{name}", ANIMAL, enc_fn)
        run_decode(f"shape-{name}", ANIMAL, dec_fn)

    with open(os.path.join(HERE, "decode_shapes_records.jsonl"), "w") as f:
        for r in records: f.write(json.dumps(r) + "\n")
    lines = ["D1/D2 + HAND-CRAFTED SHAPES (F-063): gpt2-xl fp16, greedy, 16 new tokens",
             "Ground truth: exact prompts/responses in decode_shapes_records.jsonl", ""]
    for name, step, ok, n, got in summary:
        lines.append(f"{name} {step}: {ok}/{n}  {json.dumps(got)}")
    with open(os.path.join(HERE, "DECODE_SHAPES_TABLES.txt"), "w") as f:
        f.write("\n".join(lines) + "\n")
    print("DONE", len(records), "probes", flush=True)

if __name__ == "__main__":
    main()
