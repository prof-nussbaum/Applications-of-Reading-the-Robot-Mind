#!/usr/bin/env python3
"""phase2f_final_lens.py -- R-074 phase 2f: true final-layer lens top-5.

Discrepancy check: phase2e 'L47 lens' used out.hidden_states[47]. GPT-2 XL
has 48 blocks; hidden_states has 49 entries ([0]=embeddings, [k]=after
block k), so hidden_states[47] is after block 47 = input to the last block,
one block before the output. True final state = hidden_states[48] -> ln_f
-> lm_head. For all 60 decode probes x 4 conditions (prompts taken exact
from sme_sees_phase2e_records.json), record at arrow and last-code-token
positions: lens top5 from hidden_states[47] (recomputed, must match phase2e)
and from hidden_states[48], plus greedy response exact (8 tokens) and
whether greedy first token == final-lens top1. Descriptive counts only.
Usage: phase2f_final_lens.py <phase2e_records.json>"""
import json, os, sys
HERE = os.path.dirname(os.path.abspath(__file__))
def main():
    import torch as T
    from transformers import AutoModelForCausalLM, AutoTokenizer
    src = json.load(open(sys.argv[1]))
    dev = "cuda" if T.cuda.is_available() else "cpu"
    tok = AutoTokenizer.from_pretrained("gpt2-xl")
    model = AutoModelForCausalLM.from_pretrained("gpt2-xl", dtype=T.float16).to(dev).eval()
    n_layer = model.config.n_layer
    ln_f = model.transformer.ln_f
    lm_w = model.lm_head.weight.detach().float().cpu()
    def lens(hvec):
        with T.no_grad():
            h = ln_f(hvec.to(dev).to(T.float16).unsqueeze(0))[0].float().cpu()
        logits = lm_w @ h
        top = T.topk(logits, 5)
        return [dict(token=tok.decode([i]), token_id=i, logit=v)
                for v, i in zip(top.values.tolist(), top.indices.tolist())]
    lines = ["SME-SEES PHASE 2F FINAL-LAYER LENS (R-074): GPT-2 XL fp16.",
      f"config n_layer={n_layer}; hidden_states entries = n_layer+1 = {n_layer+1} "
      "([0]=embeddings, [k]=after block k).",
      "phase2e 'L47' = hidden_states[47] = after block 47, input to last block, "
      "ONE BLOCK BEFORE output. True final = hidden_states[48] -> ln_f -> lm_head.",
      "Prompts exact from sme_sees_phase2e_records.json; 60 decode probes x "
      "WITH/WITHOUT/SHUF/FILLER; arrow + last-code-token positions.",
      "Greedy response 8 tokens exact; descriptive counts only.", ""]
    records, counts = [], {}
    def bump(k, hit):
        a, b = counts.get(k, (0, 0)); counts[k] = (a + (1 if hit else 0), b + 1)
    for rec in src["records"]:
        out = dict(md=rec["md"], word=rec["word"], code=rec["code"],
                   shuffled_word=rec["shuffled_word"], conditions={})
        lines.append(f"=== {rec['md']} word={rec['word']} code={rec['code']} "
                     f"shuffled-word={rec['shuffled_word']} ===")
        for cond in ("WITH", "WITHOUT", "SHUF", "FILLER"):
            c = rec["conditions"][cond]
            prompt = c["prompt_exact"]
            ids = tok(prompt, return_tensors="pt")["input_ids"].to(dev)
            assert ids[0].tolist() == c["token_ids"], (rec["md"], rec["word"], cond)
            with T.no_grad():
                o = model(ids, output_hidden_states=True)
                gen = model.generate(ids, max_new_tokens=8, do_sample=False,
                                     pad_token_id=tok.eos_token_id)
            assert len(o.hidden_states) == n_layer + 1
            resp = tok.decode(gen[0][ids.shape[1]:], skip_special_tokens=False)
            first_tok = int(gen[0][ids.shape[1]])
            entry = dict(prompt_exact=prompt, token_ids=c["token_ids"],
                         arrow_position=c["arrow_position"],
                         code_positions=c["code_positions"],
                         greedy_response_exact=resp,
                         greedy_first_token=tok.decode([first_tok]),
                         greedy_first_token_id=first_tok,
                         phase2e_response_exact=c["decode_response_exact"],
                         positions={})
            lines.append(f"{cond}: greedy={resp!r} first_token={tok.decode([first_tok])!r} "
                         f"phase2e_response_match={resp == c['decode_response_exact']}")
            bump(f"greedy-response-matches-phase2e {cond}", resp == c["decode_response_exact"])
            for pname, pos in [("arrow", c["arrow_position"]),
                               ("code-token", c["code_positions"][-1])]:
                l47 = lens(o.hidden_states[47][0][pos].float().cpu())
                l48 = lens(o.hidden_states[48][0][pos].float().cpu())
                lg = o.logits[0][pos].float().cpu(); tt = T.topk(lg, 5)
                lmodel = [dict(token=tok.decode([i]), token_id=i, logit=v)
                          for v, i in zip(tt.values.tolist(), tt.indices.tolist())]
                entry["positions"][pname] = dict(position=pos,
                    token_id=c["token_ids"][pos],
                    token=tok.decode([c["token_ids"][pos]]),
                    lens_hidden47_top5=l47, lens_hidden48_final_top5=l48, model_logits_top5=lmodel)
                lines.append(f"  {pname} pos={pos} token={tok.decode([c['token_ids'][pos]])!r}")
                lines.append("    hidden47 lens top5: " + ", ".join(
                    f"{x['token']!r}({x['logit']:.2f})" for x in l47))
                lines.append("    hidden48 FINAL top5: " + ", ".join(
                    f"{x['token']!r}({x['logit']:.2f})" for x in l48))
                lines.append("    model logits top5: " + ", ".join(
                    f"{x['token']!r}({x['logit']:.2f})" for x in lmodel))
                if pname == "arrow":
                    bump(f"arrow greedy-first==hidden47-lens-top1 {cond}",
                         first_tok == l47[0]["token_id"])
                    bump(f"arrow greedy-first==hidden48-final-top1 {cond}",
                         first_tok == l48[0]["token_id"])
                    bump(f"arrow greedy-first==model-logits-top1 {cond}",
                         first_tok == lmodel[0]["token_id"])
                    bump(f"arrow hidden48-top1==model-logits-top1 {cond}",
                         l48[0]["token_id"] == lmodel[0]["token_id"])
                    bump(f"arrow hidden47-top1==hidden48-top1 {cond}",
                         l47[0]["token_id"] == l48[0]["token_id"])
                    # phase2e stored lens at arrow L47 must match recomputation
                    old = rec["positions"]["arrow"]["47"][f"lens-{cond}"]
                    bump(f"arrow hidden47-lens-matches-phase2e {cond}",
                         [x["token_id"] for x in l47] == [x["token_id"] for x in old])
            out["conditions"][cond] = entry
        records.append(out); lines.append("")
        print(rec["md"], rec["word"], "done", flush=True)
    lines.append("######## DESCRIPTIVE COUNTS (facts, not a scoring rule) ########")
    for k in sorted(counts):
        a, b = counts[k]; lines.append(f"{k}: {a}/{b}")
    open(os.path.join(HERE, "SME_SEES_PHASE2F_TABLES.txt"), "w").write("\n".join(lines) + "\n")
    with open(os.path.join(HERE, "sme_sees_phase2f_records.json"), "w") as f:
        json.dump(dict(n_layer=n_layer, hidden_states_entries=n_layer + 1,
                       note="hidden47 = after block 47, one block before output; "
                            "hidden48 = after block 48, true final pre-ln_f state",
                       counts={k: list(v) for k, v in counts.items()},
                       records=records), f, indent=1)
    for k in sorted(counts):
        a, b = counts[k]; print(k, f"{a}/{b}", flush=True)
    print("DONE records=", len(records), flush=True)
if __name__ == "__main__": main()
