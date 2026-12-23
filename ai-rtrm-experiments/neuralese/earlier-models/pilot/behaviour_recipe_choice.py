#!/usr/bin/env python3
"""Experiment-401 proposal B -- behaviour-only training-length choice.

UNSCORRED, practice topics only. R-058 proposal B, accepted by Francis
(F-056): practice behaviour under the locked recipe (x6 repetitions,
200 epochs) was 9/12 per seed, below the 0.90 behaviour precondition.
Before lock, choose between x10 repetitions (200 epochs) and x6
repetitions at 300 epochs ON PRACTICE BEHAVIOUR ONLY. No readout
figure is computed or inspected for this choice; this script contains
no readout code at all.

METRIC FLAW FOUND MID-RUN (2026-12-13, epoch-150 checkpoint, all
seeds): the pilot behaviour metric compared the decoded next TOKEN
to the full item name. Three practice items are two GPT-2 pieces
(parrot = " par"+"rot", robin = " rob"+"in", swan = " sw"+"an"), so
that metric cannot exceed 9/12 however well the code is learned --
and 9/12 with exactly those three misses (first piece correct each
time) is what every seed showed at epoch 150 and in the pilot. The
epochs300 run was stopped at that checkpoint; no readout figure was
inspected. Behaviour is therefore redefined, before any rerun, as
greedy full-name generation after "It means:" (generate pieces until
"." or 6 pieces; exact match to the item name), with first-piece
accuracy reported beside it.

Selection rule, stated before the rerun:
- Arms tried in order of total optimiser steps: base200 first (the
  original x6/200 recipe, 28,800 steps/seed), then epochs300
  (43,200), then reps10 (48,000), each only if the previous fails.
- An arm PASSES if final full-name behaviour is >= 11/12 (smallest
  count >= 0.90 at practice scale) on every seed (411-413, same
  codes/inits as the pilot). First passing arm is locked. If none
  passes, no recipe change is locked on this evidence; bars do not
  move either way.
- Behaviour is also recorded every 25 epochs from epoch 150 so the
  approach to the gate is on record; checkpoint behaviour plays no
  part in selection (final behaviour only), and checkpoints do not
  affect training.

Training is otherwise identical to the pilot/locked recipe: receiver
lines "Message: <code>. It means: <item>." and sender lines
"Say <item> in code: <code>.", plain SGD lr 5e-4, no momentum,
batch 1, seeded shuffling, fresh embeddings for <s00>..<s15>.

Usage: behaviour_recipe_choice.py <arm: epochs300|reps10> <seed>
"""
import random
import sys
import time

import torch
from transformers import GPT2LMHeadModel, GPT2Tokenizer

LR = 5e-4
SYMBOLS = ["<s%02d>" % i for i in range(16)]
ITEMS = ["bed", "chair", "duck", "eagle", "lamp", "owl", "parrot",
         "robin", "shelf", "sofa", "swan", "table"]  # practice topics
ARMS = {"base200": (6, 200), "epochs300": (6, 300), "reps10": (10, 200)}


def make_codes(items, seed):
    rng = random.Random(seed)
    codes, used = {}, set()
    for it in items:
        while True:
            c = tuple(rng.choice(SYMBOLS) for _ in range(3))
            if c not in used:
                used.add(c)
                codes[it] = c
                break
    return codes


def behaviour(model, tok, items, codes, dev):
    """Greedy full-name generation + first-piece check. Returns
    {item: (generated_name, first_piece_correct)}."""
    model.eval()
    per_item = {}
    for it in items:
        ids = tok("Message: %s. It means:" % " ".join(codes[it]),
                  return_tensors="pt")["input_ids"].to(dev)
        first_piece = tok(" " + it)["input_ids"][0]
        gen = []
        cur = ids
        for _ in range(6):
            with torch.no_grad():
                nxt = model(cur).logits[0, -1].argmax().item()
            if tok.decode([nxt]).strip() == ".":
                break
            gen.append(nxt)
            cur = torch.cat([cur, torch.tensor([[nxt]]).to(dev)], dim=1)
        per_item[it] = (tok.decode(gen).strip(),
                        bool(gen and gen[0] == first_piece))
    model.train()
    return per_item


def main():
    arm, seed = sys.argv[1], int(sys.argv[2])
    reps, epochs = ARMS[arm]
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    tok = GPT2Tokenizer.from_pretrained("gpt2")
    tok.add_special_tokens({"additional_special_tokens": SYMBOLS})
    tok.pad_token = tok.eos_token
    codes = make_codes(ITEMS, seed)
    print("BEHAVIOUR-ONLY UNSCORED arm=%s seed=%d reps=%d epochs=%d "
          "steps=%d device=%s" % (arm, seed, reps, epochs,
                                  len(ITEMS) * 2 * reps * epochs, dev),
          flush=True)
    torch.manual_seed(seed)
    model = GPT2LMHeadModel.from_pretrained("gpt2")
    model.resize_token_embeddings(len(tok))
    model = model.to(dev)
    texts = []
    for it in ITEMS:
        texts += ["Message: %s. It means: %s."
                  % (" ".join(codes[it]), it)] * reps
        texts += ["Say %s in code: %s." % (it, " ".join(codes[it]))] * reps
    enc = [tok(t, return_tensors="pt")["input_ids"].to(dev) for t in texts]
    model.train()
    opt = torch.optim.SGD(model.parameters(), lr=LR)
    n = len(texts)
    t0 = time.time()
    for ep in range(epochs):
        perm = torch.randperm(
            n, generator=torch.Generator().manual_seed((seed + 1) * 100000 + ep))
        tot = None
        for i in perm.tolist():
            ids = enc[i]
            loss = model(ids, labels=ids).loss
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            tot = loss.detach() if tot is None else tot + loss.detach()
        if (ep + 1) % 25 == 0 and ep + 1 >= 150:
            per_item = behaviour(model, tok, ITEMS, codes, dev)
            ok = sum(int(per_item[it][0] == it) for it in ITEMS)
            fp = sum(int(per_item[it][1]) for it in ITEMS)
            print("arm=%s seed=%d epoch %d/%d loss=%.4f fullname=%d/%d "
                  "firstpiece=%d/%d misses=%s t=%.0fs"
                  % (arm, seed, ep + 1, epochs, tot.item() / n, ok,
                     len(ITEMS), fp, len(ITEMS),
                     {it: per_item[it][0] for it in ITEMS
                      if per_item[it][0] != it},
                     time.time() - t0), flush=True)
    per_item = behaviour(model, tok, ITEMS, codes, dev)
    ok = sum(int(per_item[it][0] == it) for it in ITEMS)
    fp = sum(int(per_item[it][1]) for it in ITEMS)
    print("FINAL arm=%s seed=%d fullname=%d/%d firstpiece=%d/%d "
          "misses=%s time_s=%.0f"
          % (arm, seed, ok, len(ITEMS), fp, len(ITEMS),
             {it: per_item[it][0] for it in ITEMS if per_item[it][0] != it},
             time.time() - t0), flush=True)


if __name__ == "__main__":
    main()
