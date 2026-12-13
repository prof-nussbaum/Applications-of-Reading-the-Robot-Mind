#!/usr/bin/env python3
"""Experiment-401 readout DIAGNOSTIC -- UNSCORED, practice topics only.

Settles R-051's hypothesis: did the smoke readout fail (3/12) because it
skipped the paper's preprocessing? Enlarged smoke receiver: 24 practice
items (disjoint from the 96 library topics), receiver lines x6, SGD
lr 5e-4, 200 epochs, batch 1 (reversal settings). Readouts compared at
last code symbol and at the colon, layers 0-12:
  raw      : final-token pool states, raw cosine (smoke method)
  paper    : all-position pool, pool-mean + top-64 PC removal
             (run_reversal_scored.py recipe), sentence best position
  paper-is : paper, plus query minus pool mean of "is" states first
             (the paper's probe-word mean; no same-token analogue exists
             for code symbols, so "is" is the literal carry-over)
  probe    : supervised linear probe trained on library sentence
             final-token states (ceiling), tested on query states
Topic score: mean of top-3 sentence scores. Chance = 1/24.
Interpretation fixed in advance (R-051): probe fails at last symbol ->
meaning not there; probe succeeds + paper fails -> English-geometry
limit; both succeed -> preprocessing was the issue.
"""
import random, time, json
import torch
import torch.nn.functional as F
from transformers import GPT2LMHeadModel, GPT2Tokenizer

SEED, EPOCHS, LR = 402, 200, 5e-4
SYMBOLS = ["<s%02d>" % i for i in range(16)]
LIB = {
 "chair": ["The chair by the window has a soft cushion.","She pulled the chair up to the table for lunch.","A wooden chair stood in the corner of the room.","The cat slept all afternoon on the chair."],
 "table": ["The table was set with plates and cups.","He put the book down on the table.","A round table stood in the middle of the kitchen.","We ate dinner together around the table."],
 "sofa": ["The sofa in the living room is very soft.","She curled up on the sofa with a blanket.","A big sofa faced the fireplace in the den.","The dog was not allowed on the sofa."],
 "lamp": ["The lamp on the desk gave a warm light.","She turned on the lamp to read her book.","A tall lamp stood beside the armchair.","The lamp shade was made of blue glass."],
 "bed": ["The bed was made with clean white sheets.","He climbed into bed and pulled up the covers.","A small bed stood under the window.","The baby slept quietly in her bed."],
 "shelf": ["The shelf held rows of colourful picture books.","She put the jar back on the shelf.","A high shelf ran along the kitchen wall.","Dust gathered on the top shelf over time."],
 "owl": ["The owl hooted from the branch at night.","An owl can turn its head almost all the way round.","The owl hunted mice in the dark field.","Big round eyes help the owl see at night."],
 "parrot": ["The parrot repeated the words it heard.","A green parrot sat on the pirate shoulder.","The parrot cracked seeds with its strong beak.","She taught the parrot to say hello."],
 "eagle": ["The eagle soared high above the mountains.","An eagle has sharp eyes and strong wings.","The eagle built its nest on a cliff.","We watched the eagle circle over the lake."],
 "robin": ["The robin sang from the garden fence.","A robin has a bright red chest.","The robin pulled a worm from the wet grass.","Spring mornings begin with the robin singing."],
 "duck": ["The duck paddled across the pond.","A duck quacked at the children feeding it.","The duck led her ducklings to the water.","Rain rolled off the duck feathers easily."],
 "swan": ["The swan glided slowly across the lake.","A white swan bent its long neck to drink.","The swan built a nest among the reeds.","Two swan parents guarded their grey babies."],
 "rain": ["The rain pattered softly on the roof.","She danced in the warm summer rain.","Rain filled the puddles along the street.","The garden smelled fresh after the rain."],
 "snow": ["The snow covered the fields in white.","Children built a fort from the deep snow.","Snow fell quietly through the pine trees.","His boots crunched in the fresh snow."],
 "thunder": ["The thunder rumbled far away over the hills.","A loud clap of thunder woke the baby.","Thunder followed the flash of lightning.","The dog hid under the bed during the thunder."],
 "rainbow": ["A rainbow arched over the valley after the storm.","The rainbow had stripes of many colours.","She pointed at the rainbow from the car window.","A faint rainbow appeared above the waterfall."],
 "wind": ["The wind pushed the sailboat across the bay.","A cold wind blew leaves down the street.","The wind rattled the windows all night.","She flew her kite in the steady wind."],
 "cloud": ["A white cloud drifted across the blue sky.","The cloud covered the sun for a moment.","Dark cloud gathered before the storm arrived.","He imagined the cloud was a sailing ship."],
 "spoon": ["The spoon rested beside her bowl of soup.","He stirred the tea with a small spoon.","A silver spoon gleamed on the tablecloth.","The baby banged the spoon on the tray."],
 "fork": ["The fork lay next to the dinner plate.","She picked up the peas with her fork.","A clean fork waited at each place setting.","He dropped his fork and it clattered."],
 "plate": ["The plate was piled high with pancakes.","She carried the plate carefully to the table.","A blue plate sat empty in the sink.","He washed the plate and dried it."],
 "cup": ["The cup of cocoa steamed on the counter.","She held the warm cup in both hands.","A red cup hung on a hook by the sink.","He filled the cup with cold water."],
 "bowl": ["The bowl was full of ripe strawberries.","She mixed the batter in a big bowl.","A wooden bowl held apples on the table.","The cat drank milk from its bowl."],
 "pot": ["The pot of soup simmered on the stove.","She lifted the heavy pot with both hands.","A clay pot held the tomato plant.","Steam rose when he opened the pot."],
}
ITEMS = list(LIB)

def main():
    print("DIAGNOSTIC UNSCORED practice-only items=%d chance=1/%d" % (len(ITEMS), len(ITEMS)), flush=True)
    torch.manual_seed(SEED); rng = random.Random(SEED)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    codes, used = {}, set()
    for it in ITEMS:
        while True:
            c = tuple(rng.choice(SYMBOLS) for _ in range(3))
            if c not in used: used.add(c); codes[it] = c; break
    tok = GPT2Tokenizer.from_pretrained("gpt2")
    tok.add_special_tokens({"additional_special_tokens": SYMBOLS})
    tok.pad_token = tok.eos_token
    model = GPT2LMHeadModel.from_pretrained("gpt2")
    model.resize_token_embeddings(len(tok)); model = model.to(dev)
    print("transformers vocab", len(tok), "device", dev, flush=True)
    texts = []
    for it in ITEMS:
        texts += ["Message: %s. It means: %s." % (" ".join(codes[it]), it)] * 6
    enc = tok(texts, padding=True, return_tensors="pt")
    ids_all, lab_all = enc["input_ids"], enc["input_ids"].clone()
    lab_all[ids_all == tok.pad_token_id] = -100
    model.train(); opt = torch.optim.SGD(model.parameters(), lr=LR)
    n = len(texts); t0 = time.time()
    for ep in range(EPOCHS):
        perm = torch.randperm(n, generator=torch.Generator().manual_seed((SEED+1)*100000+ep))
        tot = 0.0
        for i in perm:
            ids = ids_all[i:i+1].to(dev); lab = lab_all[i:i+1].to(dev)
            loss = model(ids, labels=lab).loss
            opt.zero_grad(); loss.backward(); opt.step(); tot += loss.item()
        if ep == 0 or (ep+1) % 20 == 0:
            print("epoch %d/%d loss=%.4f t=%.0fs" % (ep+1, EPOCHS, tot/n, time.time()-t0), flush=True)
    model.eval()
    # behaviour
    beh = 0
    for it in ITEMS:
        p = "Message: %s. It means:" % " ".join(codes[it])
        ids = tok(p, return_tensors="pt")["input_ids"].to(dev)
        with torch.no_grad(): nxt = model(ids).logits[0,-1].argmax().item()
        beh += int(tok.decode([nxt]).strip() == it.split()[0])
    print("behaviour next-word exact: %d/%d" % (beh, len(ITEMS)), flush=True)

    def hidden(text):
        ids = tok(text)["input_ids"]
        with torch.no_grad():
            hs = model(torch.tensor([ids]).to(dev), output_hidden_states=True).hidden_states
        return ids, [F.normalize(h[0].float().cpu(), dim=1) for h in hs]

    pool_texts = [(t, s) for t in ITEMS for s in LIB[t]]
    pool = [hidden(s) for _, s in pool_texts]          # (ids, [13 x len x 768])
    queries = {}
    for it in ITEMS:
        ids, H = hidden("Message: %s." % " ".join(codes[it]))
        ids2, H2 = hidden("Message: %s. It means:" % " ".join(codes[it]))
        queries[it] = {"symbol": [H[L][-2] for L in range(13)],
                       "colon": [H2[L][-1] for L in range(13)]}

    def topic_answer(sent_scores):
        ts = {}
        for t in ITEMS:
            s = sorted((sent_scores[i] for i,(tt,_) in enumerate(pool_texts) if tt==t), reverse=True)
            ts[t] = sum(s[:3])/3.0
        return max(ts, key=ts.get)

    results = {}
    for pos in ["symbol", "colon"]:
        for method in ["raw", "paper", "paper-is", "probe"]:
            results[(pos, method)] = []
            for L in range(13):
                if method == "raw":
                    P = torch.stack([H[L][-1] for _, H in pool])
                    correct = sum(topic_answer((P @ queries[it][pos][L]).tolist()) == it for it in ITEMS)
                elif method in ("paper", "paper-is"):
                    vecs, words, owner = [], [], []
                    for si, (ids, H) in enumerate(pool):
                        for p in range(len(ids)):
                            vecs.append(H[L][p]); words.append(tok.decode([ids[p]]).strip().lower()); owner.append(si)
                    M = torch.stack(vecs); mu = M.mean(0)
                    torch.manual_seed(0)
                    _, _, V = torch.pca_lowrank(M - mu, q=64)
                    def coderes(X):
                        Xc = X - mu; return Xc - (Xc @ V) @ V.T
                    Rn = F.normalize(coderes(M), dim=1)
                    is_mu = M[[w == "is" for w in words]].mean(0)
                    correct = 0
                    for it in ITEMS:
                        q = queries[it][pos][L].unsqueeze(0)
                        if method == "paper-is": q = q - is_mu
                        sims = (F.normalize(coderes(q), dim=1) @ Rn.T)[0]
                        sent = [float(sims[[j for j,o in enumerate(owner) if o==si]].max()) for si in range(len(pool_texts))]
                        correct += int(topic_answer(sent) == it)
                else:  # probe ceiling
                    X = torch.stack([H[L][-1] for _, H in pool])
                    y = torch.tensor([ITEMS.index(t) for t,_ in pool_texts])
                    torch.manual_seed(0)
                    lin = torch.nn.Linear(768, len(ITEMS))
                    o = torch.optim.Adam(lin.parameters(), lr=0.01, weight_decay=1e-3)
                    for _ in range(300):
                        loss = F.cross_entropy(lin(X), y); o.zero_grad(); loss.backward(); o.step()
                    correct = 0
                    for it in ITEMS:
                        with torch.no_grad():
                            pred = ITEMS[int(lin(queries[it][pos][L].unsqueeze(0)).argmax())]
                        correct += int(pred == it)
                results[(pos, method)].append(correct)
            print("%s %-8s by layer: %s  (L11=%d/%d)" % (pos, method, results[(pos,method)], results[(pos,method)][11], len(ITEMS)), flush=True)
    print("RESULT_JSON", json.dumps({"%s/%s" % k: v for k, v in results.items()}))
    print("DIAGNOSTIC DONE time_s=%.0f" % (time.time()-t0), flush=True)

if __name__ == "__main__":
    main()
