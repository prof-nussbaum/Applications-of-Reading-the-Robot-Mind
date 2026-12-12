#!/usr/bin/env python3
"""Experiment-401 (E1) pipeline SMOKE test -- UNSCORED.

Toy scale only: 12 items, 1 seed, tiny toy library. Proves the code
path end to end: new-token codebook, receiver training, hidden-state
extraction at the last code symbol, nearest library sentences.
No claim rests on this output. See ../PROTOCOL.md for the real design.

Run on the Orin:
  ~/robot-mind/venv/bin/python train_receiver_smoke.py
"""
import random
import sys
import time

import torch
from transformers import GPT2LMHeadModel, GPT2Tokenizer

SEED = 401
EPOCHS = int(sys.argv[1]) if len(sys.argv) > 1 else 60
LR = 5e-4
LAYER = 11
SYMBOLS = ["<s%02d>" % i for i in range(16)]
ITEMS = ["zebra", "giraffe", "penguin", "elephant",
         "red", "blue", "green", "yellow",
         "bus", "train", "boat", "bicycle"]
LIBRARY = {
    "zebra": ["The zebra has black and white stripes.",
              "A zebra grazes on the grassland.",
              "The zebra runs from the lion.",
              "Each zebra has its own stripe pattern."],
    "giraffe": ["The giraffe has a very long neck.",
                "A giraffe eats leaves from tall trees.",
                "The giraffe is the tallest land animal.",
                "Baby giraffes can stand soon after birth."],
    "penguin": ["The penguin waddles on the ice.",
                "Penguins swim in cold ocean water.",
                "A penguin cannot fly but swims well.",
                "Penguins huddle together to stay warm."],
    "elephant": ["The elephant has a long trunk.",
                 "Elephants spray water with their trunks.",
                 "An elephant is the largest land animal.",
                 "The elephant flaps its big ears."],
    "red": ["The apple is bright red.",
            "She wore a red dress to the party.",
            "Red is the colour of ripe strawberries.",
            "The red flag waved in the wind."],
    "blue": ["The sky is clear and blue today.",
             "He painted the door blue.",
             "Blue is the colour of the deep sea.",
             "Her blue eyes sparkled in the sun."],
    "green": ["The grass is green after the rain.",
              "Green leaves cover the tree in spring.",
              "She picked a green apple from the tree.",
              "The frog is small and green."],
    "yellow": ["The sun is a bright yellow ball.",
               "Yellow flowers bloom in the garden.",
               "He wore a yellow raincoat.",
               "The banana turned yellow when ripe."],
    "bus": ["The bus stopped to pick up children.",
            "We rode the bus into town.",
            "The yellow bus drove down the road.",
            "A bus can carry many passengers."],
    "train": ["The train rolled into the station.",
              "Trains run on steel tracks.",
              "We took the train to the city.",
              "The train whistle blew loudly."],
    "boat": ["The boat sailed across the lake.",
             "A small boat floated by the dock.",
             "The fishing boat came back at dawn.",
             "We rowed the boat to the island."],
    "bicycle": ["She rides her bicycle to school.",
                "The bicycle has two wheels and a bell.",
                "He fixed the bicycle chain.",
                "A bicycle is fun to ride downhill."],
    # Unrelated topics (the REJECT half, toy scale).
    "volcano": ["The volcano erupted with hot lava.",
                "Smoke rose from the volcano crater.",
                "A volcano can sleep for many years.",
                "Lava flowed down the volcano slope."],
    "guitar": ["He strummed the guitar softly.",
               "The guitar has six strings.",
               "She learned guitar from her father.",
               "Music came from the old guitar."],
    "snowman": ["We built a snowman in the yard.",
                "The snowman wore a carrot nose.",
                "A snowman melts in the spring sun.",
                "Children decorated the snowman."],
    "rocket": ["The rocket blasted off into space.",
               "A rocket needs lots of fuel.",
               "The rocket carried astronauts to orbit.",
               "We watched the rocket launch."],
}


def main():
    print("=" * 64)
    print("EXPERIMENT-401 SMOKE RUN -- UNSCORED, PIPELINE ONLY")
    print("Toy items, toy library, 1 seed. No claim rests on this.")
    print("=" * 64)
    torch.manual_seed(SEED)
    rng = random.Random(SEED)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    print("device:", dev)

    # Codebook: 3 symbols per item, distinct codes, seeded.
    codes, used = {}, set()
    for item in ITEMS:
        while True:
            code = tuple(rng.choice(SYMBOLS) for _ in range(3))
            if code not in used:
                used.add(code)
                codes[item] = code
                break
    for item in ITEMS:
        print("codebook (toy, shown for smoke only): %-9s %s"
              % (item, " ".join(codes[item])))

    tok = GPT2Tokenizer.from_pretrained("gpt2")
    tok.add_special_tokens({"additional_special_tokens": SYMBOLS})
    tok.pad_token = tok.eos_token
    model = GPT2LMHeadModel.from_pretrained("gpt2")
    model.resize_token_embeddings(len(tok))
    model = model.to(dev)
    # Verify each symbol is a single token.
    for s in SYMBOLS:
        ids = tok.encode(s)
        assert len(ids) == 1, (s, ids)
    print("vocab size after adding symbols:", len(tok))

    texts = []
    for item in ITEMS:
        line = "Message: %s. It means: %s." % (" ".join(codes[item]), item)
        texts.extend([line] * 6)
    enc = tok(texts, padding=True, return_tensors="pt")
    input_ids, labels = enc["input_ids"], enc["input_ids"].clone()
    labels[input_ids == tok.pad_token_id] = -100

    model.train()
    opt = torch.optim.SGD(model.parameters(), lr=LR)
    n = len(texts)
    print("training receiver: %d lines, %d epochs, lr=%g" % (n, EPOCHS, LR))
    t0 = time.time()
    for epoch in range(EPOCHS):
        perm = torch.randperm(
            n, generator=torch.Generator().manual_seed(
                (SEED + 1) * 100000 + epoch))
        tot = 0.0
        for i in perm:
            ids = input_ids[i:i + 1].to(dev)
            lab = labels[i:i + 1].to(dev)
            loss = model(ids, labels=lab).loss
            opt.zero_grad()
            loss.backward()
            opt.step()
            tot += loss.item()
        if epoch == 0 or (epoch + 1) % 10 == 0:
            print("epoch %3d/%d mean_loss=%.4f"
                  % (epoch + 1, EPOCHS, tot / n))
    print("training time_s=%.1f" % (time.time() - t0))
    model.eval()

    # Behaviour check: greedy continuation after "It means:".
    print("\nbehaviour (greedy next word after 'It means:'):")
    for item in ITEMS:
        prompt = "Message: %s. It means:" % " ".join(codes[item])
        ids = tok(prompt, return_tensors="pt")["input_ids"].to(dev)
        with torch.no_grad():
            nxt = model(ids).logits[0, -1].argmax().item()
        print("  %-9s -> %r" % (item, tok.decode([nxt])))

    # Pool: library sentences through the fine-tuned receiver,
    # state at final token, layer 11, unit-normalised.
    pool_texts, pool_topics = [], []
    for topic, sents in LIBRARY.items():
        for s in sents:
            pool_texts.append(s)
            pool_topics.append(topic)

    def state_at(text, pos):
        ids = tok(text, return_tensors="pt")["input_ids"].to(dev)
        with torch.no_grad():
            hs = model(ids, output_hidden_states=True).hidden_states
        v = hs[LAYER][0, pos].float()
        return v / v.norm()

    pool = torch.stack([state_at(s, -1) for s in pool_texts])
    print("\npool: %d sentences, %d topics, layer %d"
          % (len(pool_texts), len(LIBRARY), LAYER))

    # Query: state at the last code symbol of "Message: <code>."
    print("\nreadout at last code symbol (nearest library sentences):")
    correct = 0
    for item in ITEMS:
        q = state_at("Message: %s." % " ".join(codes[item]), -2)
        sims = pool @ q
        top = sims.topk(5)
        # Topic score: mean of top-3 sentence sims per topic.
        topic_scores = {}
        for topic in LIBRARY:
            idx = [i for i, t in enumerate(pool_topics) if t == topic]
            s = sorted((sims[i].item() for i in idx), reverse=True)
            topic_scores[topic] = sum(s[:3]) / 3.0
        best = max(topic_scores, key=topic_scores.get)
        correct += int(best == item)
        print("\n  message meaning: %s | topic readout: %s (%.3f) %s"
              % (item, best, topic_scores[best],
                 "OK" if best == item else "MISS"))
        for v, i in zip(top.values.tolist(), top.indices.tolist()):
            print("    %.3f [%s] %s" % (v, pool_topics[i], pool_texts[i]))
    print("\ntoy topic readout: %d/%d (UNSCORED -- pipeline only)"
          % (correct, len(ITEMS)))
    print("SMOKE DONE")


if __name__ == "__main__":
    main()
