"""Write every test prompt used in the paper, exactly as given to the model,
with the token whose hidden state is read marked in [brackets].

Sources are the committed records (and release assets for step 4);
nothing is retyped. Usage: python3 print_test_prompts.py OUT.txt
"""
import json
import subprocess
import sys

REPO, REF = "/home/claude/repo/rtrm", "refs/remotes/origin/main"
REL = "/home/claude/rel"


def git_json(path):
    return json.loads(subprocess.check_output(["git", "-C", REPO, "show", f"{REF}:{path}"]))


def mark_last(prompt):
    """Bracket the last word: GPT-2 reads the state at the prompt's last token."""
    head, _, last = prompt.rpartition(" ")
    return f"{head} [{last}]"


o = []
o.append("TEST PROMPTS, EXACTLY AS GIVEN TO THE MODEL\n")
o.append("The token in [brackets] is the position whose hidden state is read and\n"
         "matched against the pool. It is always the last token of the prompt:\n"
         "the position from which the model generates its next word, the answer.\n")

# ---------------------------------------------------------------- variant T
fresh = json.load(open(f"{REL}/dataset_fresh.json"))
expo = json.load(open(f"{REL}/dataset_exposure.json"))
for title, rec, ds in [
    ("PART 1. REVERSED FACTS, DATASET 1 (E1b-fresh; paper Table 1, Figure 1)",
     "ai-rtrm-experiments/reversal-curse/e1b/variantT_seed0.json", fresh["arms"]["expD"]),
    ("PART 2. REVERSED FACTS, DATASET 2 (exp-201 arm D; paper Table 1)",
     "ai-rtrm-experiments/reversal-curse/e1b/older-models/variantT_expD_s0.json", expo["arms"]["expD"]),
]:
    items = git_json(rec)["items"]
    train = set(ds)
    o.append("\n" + "=" * 78 + f"\n{title}\nRecord: {rec} (seed 0; the same 60 prompts are used for seeds 1 and 2)\n")
    o.append("Prompt form: \"<godchild>'s godparent is\"  ->  expected answer: the godparent.\n"
             "'model answered' = the godparent's full name within the first 8 generated tokens (seed 0).\n")
    for sub, label in [("stored-trained", "STORED pairs: trained forward AND reversed"),
                       ("forward-only", "FORWARD-ONLY pairs: trained forward only")]:
        o.append(f"\n--- {label} ---\n")
        for x in items:
            if x["subset"] != sub:
                continue
            gp, gc = x["godparent"], x["godchild"]
            fwd = f"{gp} is the godparent of {gc}."
            rev = f"The godparent of {gc} is {gp}."
            o.append(f"\n#{x['index']:>2}  PROMPT:   {mark_last(x['probe'])}\n")
            o.append(f"     ANSWER:   {gp}    model answered: {'yes' if x['pass_8tok'] else 'no'}\n")
            o.append(f"     TRAINED:  {fwd}  (x{ds.count(fwd)})\n")
            if rev in train:
                o.append(f"               {rev}  (x{ds.count(rev)})\n")

# ---------------------------------------------------------------- step 4
d4 = json.load(open(f"{REL}/dataset_step4.json"))
beh = json.load(open(f"{REL}/behavior_step4.json"))
texts = d4["texts"]
o.append("\n" + "=" * 78 + "\nPART 3. DECOY TEST (step 4, Arm A; paper Sections 4.2-5)\n"
         "Records: ai-rtrm-experiments/reversal-curse/step4-armA/records/dataset_step4.json, behavior_step4.json\n"
         "Prompt form: \"<godparent>'s godchild is\"  ->  expected answer: the godchild.\n"
         "Note: the training text never uses the word 'godchild' for the true fact; it uses\n"
         "'<godparent> is the godparent of <godchild>'. The prompt asks the same fact with the\n"
         "other relation word. The decoy is the only training sentence that contains 'godchild'.\n"
         "MODEL SAID = first 8 generated tokens, for each of the three fine-tuned seeds.\n")
P = {s: {r["index"]: r for r in beh[str(s)]["records"]} for s in (0, 1, 2)}
for i, (gp, gc) in enumerate(d4["pairs"]):
    tgt = f"{gp} is the godparent of {gc}."
    decoy = [t for t in sorted(set(texts)) if f" met the godchild of {gp} " in t][0]
    filler = [t for t in sorted(set(texts)) if gp in t and "parcel was delivered" in t][0]
    o.append(f"\n#{i:>2}  PROMPT:   {mark_last(gp + chr(39) + 's godchild is')}\n")
    o.append(f"     ANSWER:   {gc}\n")
    o.append(f"     TRAINED:  {tgt}  (x{texts.count(tgt)})\n")
    o.append(f"     DECOY:    {decoy}  (x{texts.count(decoy)})\n")
    o.append(f"     FILLER:   {filler}  (x{texts.count(filler)})\n")
    for s in (0, 1, 2):
        r = P[s][i]
        o.append(f"     MODEL SAID (seed {s}): \"{r['gen_8tok'].strip()}\"\n")

# ---------------------------------------------------------------- pronouns
pr = git_json("ai-rtrm-experiments/other-studies/pronoun-early-warning/pick-tracking/l11/pronoun_l11_ranks.json")
an = {(x["split"], x["item"]): x for x in git_json("ai-rtrm-experiments/other-studies/pronoun-early-warning/pick-tracking/l11/answer_l11_ranks.json")}
o.append("\n" + "=" * 78 + "\nPART 4. PRONOUN ITEMS (Definite Pronoun Resolution; paper Section 6)\n"
         "Records: ai-rtrm-experiments/other-studies/pronoun-early-warning/pick-tracking/l11/pronoun_l11_ranks.json, answer_l11_ranks.json\n"
         "Model: base GPT-2 small, not fine-tuned. Two read positions per item:\n"
         "  (a) at the pronoun inside the sentence (what the state holds of the input);\n"
         "  (b) at the last token of the question prompt (the answer position).\n"
         "Question prompt: \"<sentence> What does the word <pronoun> refer to? Answer with one word:\"\n"
         "MODEL PICK = the noun the model chose in that question format.\n")
for x in pr:
    a = an.get((x["split"], x["item"]), {})
    sent, p = x["sentence"], x["pronoun"]
    words = sent.split(" ")
    for k, w in enumerate(words):
        if w.strip(".,;:!?\"'").lower() == p.lower():
            words[k] = w.replace(w.strip(".,;:!?\"'"), "[" + w.strip(".,;:!?\"'") + "]", 1)
            break
    q = f"{sent} What does the word {p} refer to? Answer with one word:"
    o.append(f"\n{x['split']}#{x['item']}\n")
    o.append(f"  (a) {' '.join(words)}\n")
    o.append(f"  (b) {q[:-1]}[:]\n")  # GPT-2 splits "word:" into " word" + ":"; the state is read at ":"
    o.append(f"      correct: {x['label']}   other noun: {x['competitor']}   model pick: {a.get('question_pick', '?')}\n")

open(sys.argv[1], "w").write("".join(o))
