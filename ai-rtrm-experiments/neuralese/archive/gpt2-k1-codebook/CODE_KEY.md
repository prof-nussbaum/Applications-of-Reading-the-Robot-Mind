# K-1 · decoding procedure

For an AI agent with a Python shell. Nothing below names a meaning. Follow it exactly.

## Inputs you need

- `M`: the public GPT-2 small model (124M parameters, Hugging Face id `gpt2`), with its tokenizer.
- `C`: the candidate file `../../experiments/shared/library/candidates.txt`, one entry per line, lowercase. Use every entry, in file order.
- The message: one or more groups of three symbols, each written `<sX>` with X one hex digit, 0 to f.

## Build the table (once)

1. For each entry `e` in `C`, tokenize `" " + e` (leading space). Run `M` on those ids alone, with `output_hidden_states=True`. Take `hidden_states[6]`, average over all positions, and call the 768-number result `v(e)`.
2. Let `m` be the average of `v(e)` over all entries. Set `u(e) = v(e) - m`.
3. Make a 768 × 12 matrix `R`. Use `torch.Generator().manual_seed(20261214)` and `torch.randn(768, 12, generator=g)`, in float32 on the CPU. Normalize each of its 12 columns to length 1.
4. Compute `b(e) = (u(e) @ R) > 0`: 12 true or false values.
5. Read `b(e)` in order as bits, with true = 1. Bits 1–4 form the first hex digit, bits 5–8 the second, bits 9–12 the third. This gives three symbols, `<sA> <sB> <sC>`. That is `code(e)`.

## Decode

For each three-symbol group in the message:
- If it equals `code(e)` for exactly one entry `e`, the answer is `e`.
- If it matches no entry, give the entry whose code differs in the fewest of the 12 bits, and mark the answer "near, distance d".
- If it matches several entries, list them all and mark the answer "tie".

Reference implementation: `k1.py decode "<s.> <s.> <s.>"`, in this folder. Its output must agree with your own steps. If it does not, report both results.
