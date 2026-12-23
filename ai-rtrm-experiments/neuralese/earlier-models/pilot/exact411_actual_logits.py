#!/usr/bin/env python3
"""Correction: ACTUAL next-token logits for exact411 extraction.

extract_exact411.py computed "actual" logits as lm_head(ln_f(hidden_states[12])).
In transformers GPT2, hidden_states[12] is already post-ln_f, so that double
layernorm was wrong. This script loads exact411_checkpoint.pt and prints the
model's true logits (model(ids).logits) top-10 at last_symbol/period/colon
for swan and eagle, and verifies lm_head(hidden_states[12]) == model logits.
Logit-lens layer-11 numbers in EXACT411_OUTPUT.txt are unaffected
(hidden_states[11] is pre-ln_f; ln_f there is correct).
"""
import torch
from transformers import GPT2LMHeadModel, GPT2Tokenizer

SYMBOLS = ["<s%02d>" % i for i in range(16)]
tok = GPT2Tokenizer.from_pretrained("gpt2")
tok.add_special_tokens({"additional_special_tokens": SYMBOLS})
dev = "cuda" if torch.cuda.is_available() else "cpu"
model = GPT2LMHeadModel.from_pretrained("gpt2")
model.resize_token_embeddings(len(tok))
model.load_state_dict(torch.load("exact411_checkpoint.pt", map_location=dev))
model.to(dev).eval()

for item, prompt in (("swan", "Message: <s07> <s08> <s11>. It means:"),
                     ("eagle", "Message: <s00> <s03> <s06>. It means:")):
    ids = tok(prompt, return_tensors="pt")["input_ids"].to(dev)
    with torch.no_grad():
        out = model(ids, output_hidden_states=True)
    check = model.lm_head(out.hidden_states[12][0])
    print("%s max|lm_head(hs12)-model.logits| = %.2e"
          % (item, (check - out.logits[0]).abs().max().item()))
    for name, p in (("last_symbol", 7), ("period", 8), ("colon", 11)):
        top = torch.topk(out.logits[0, p].float().cpu(), 10)
        print("\n-- %s @ %s ACTUAL next-token logits (model output) top-10 --"
              % (item, name))
        for rank, (val, tid) in enumerate(
                zip(top.values.tolist(), top.indices.tolist()), 1):
            piece = tok.convert_ids_to_tokens([tid])[0]
            print("  %2d. logit=%8.4f id=%d piece=%r decoded=%r"
                  % (rank, val, tid, piece, tok.decode([tid])))
print("\nACTUAL LOGITS DONE")
