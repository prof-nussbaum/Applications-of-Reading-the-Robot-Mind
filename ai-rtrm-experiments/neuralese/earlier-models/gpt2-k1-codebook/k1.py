"""K-1: a code made from GPT-2's own internal states (reference implementation of CODE_KEY.md).

How it works, in plain words (for the repo, not for the key file):
  Each word's code comes from GPT-2 itself. We run GPT-2 small on the word, take its
  layer-6 state, and ask 12 fixed random yes/no questions of it ("which side of this
  random direction does the state fall on?"). The 12 answers are 12 bits = three
  hex symbols. Nobody chooses the codes; they are GPT-2's geometry, sliced. Words GPT-2
  treats alike tend to get codes that differ in fewer bits, as in an emergent code.
  The key file (CODE_KEY.md) gives only this procedure, no word list, so a person reading
  it learns nothing without running GPT-2. An agent with a shell can follow it directly.
  (Anyone with a computer and the repo can also decode it. "Hard to read" means no
  word-to-code table is written anywhere, not that it is secret.)

Usage:
  python3 k1.py table              # print every candidate with its code, and any collisions
  python3 k1.py encode zebra       # the code for one candidate
  python3 k1.py decode "<s3> <sa> <s0>"
"""
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
CANDIDATES = HERE.parent / "experiment-401" / "library" / "candidates.txt"
LAYER, NBITS, SEED = 6, 12, 20261214


def build():
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    tok = AutoTokenizer.from_pretrained("gpt2")
    model = AutoModelForCausalLM.from_pretrained("gpt2").eval()
    cands = [l.strip() for l in CANDIDATES.read_text().splitlines() if l.strip() and not l.startswith("#")]
    vs = []
    with torch.no_grad():
        for e in cands:
            ids = tok(" " + e)["input_ids"]
            hs = model(torch.tensor([ids]), output_hidden_states=True).hidden_states[LAYER][0]
            vs.append(hs.float().mean(0))
    V = torch.stack(vs)
    U = V - V.mean(0)
    g = torch.Generator().manual_seed(SEED)
    R = torch.randn(768, NBITS, generator=g)
    R = R / R.norm(dim=0, keepdim=True)
    B = (U @ R) > 0
    codes = {}
    for e, b in zip(cands, B.tolist()):
        bits = "".join("1" if x else "0" for x in b)
        codes[e] = " ".join(f"<s{int(bits[i:i+4], 2):x}>" for i in range(0, NBITS, 4))
    return codes


def bits_of(code):
    return "".join(f"{int(s.strip('<s>'), 16):04b}" for s in code.split())


def main():
    cmd = sys.argv[1] if len(sys.argv) > 1 else "table"
    codes = build()
    if cmd == "table":
        inv = {}
        for e, c in codes.items():
            inv.setdefault(c, []).append(e)
            print(f"{e:16s} {c}")
        col = {c: es for c, es in inv.items() if len(es) > 1}
        print(f"\n{len(codes)} candidates, {len(inv)} distinct codes, {len(col)} collisions")
        for c, es in col.items():
            print("  collision", c, es)
    elif cmd == "encode":
        print(codes[sys.argv[2]])
    elif cmd == "decode":
        for grp in [" ".join(sys.argv[2].split()[i:i+3]) for i in range(0, len(sys.argv[2].split()), 3)]:
            exact = [e for e, c in codes.items() if c == grp]
            if len(exact) == 1:
                print(grp, "->", exact[0])
            elif exact:
                print(grp, "-> tie", exact)
            else:
                b = bits_of(grp)
                d, e = min((sum(x != y for x, y in zip(b, bits_of(c))), e) for e, c in codes.items())
                print(grp, f"-> near, distance {d}:", e)


if __name__ == "__main__":
    main()
