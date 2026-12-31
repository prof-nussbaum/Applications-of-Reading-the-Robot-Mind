#!/usr/bin/env python3
"""Experiment 07, clean runner: shared-directions k sweep (main reply).

Regenerates experiment 01 exactly, then reads reply 001 at layers 21/27
with raw beside mean-removed residual with k=1,4,16,64,256 top pool PCs
removed (exact covariance eigendecomposition, as the record script did).

PREDICTED: exact replies reproduce; reply-001 top-1 rows match the record
tables to 4 dp -- true parrot raw..k64 (L21 0.4026/0.3589/0.3333/0.2762/
0.2193; L27 0.4218/0.3660/0.3878/0.3318/0.2233), k256 eagle (0.1916 /
0.1795, parrot second at L27 0.1653); shuffled table top-1 every setting
(L21 raw 0.4801, k64 0.1556; L27 raw 0.529, k64 0.247 -- checked at raw
and k64 to 4 dp from tables where given, topic at every k). pc64 is not
special; removing 256 can remove the assigned word. Three-way
verdict (R-197).

Modes (R-226): default show-all writes generated RECREATION.md in this
folder -- result at a glance in plain words, then true
beside shuffled beside none in the same form, every task-lobe and reply
token at layers 21/27 with three closest library tokens at raw beside
k=1/4/16/64/256 shared directions removed (the k sweep at every shown
token, not only at reply 001; layers 7/14 are not part of this
experiment's sweep and are not shown) -- and the terminal gets a
summary and the file path only. --checks-only is the fast existing
picked check (reply 001 k sweep, true and shuffled) printed to the
terminal; RECREATION.md is not written.
"""
import gc
import re
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "shared", "runner-engine"))
import torch
from transformers import AutoTokenizer

import conditions as C
import recreation as REC
import rtrm_runner as R
import verify_common as V

KS = [1, 4, 16, 64, 256]
EXPECTED = {  # (condition, layer, setting) -> (topic, cos)
    ("true", 21, "raw"): ("parrot", 0.4143),
    ("true", 21, 1): ("parrot", 0.3764),
    ("true", 21, 4): ("parrot", 0.3517),
    ("true", 21, 16): ("parrot", 0.2959),
    ("true", 21, 64): ("parrot", 0.2193),
    ("true", 21, 256): ("eagle", 0.1738),
    ("true", 27, "raw"): ("parrot", 0.4367),
    ("true", 27, 1): ("parrot", 0.3914),
    ("true", 27, 4): ("parrot", 0.4136),
    ("true", 27, 16): ("parrot", 0.3557),
    ("true", 27, 64): ("parrot", 0.2483),
    ("true", 27, 256): ("parrot", 0.1867),
    ("shuffled", 21, "raw"): ("table", 0.4134),
    ("shuffled", 21, 1): ("chair", 0.3185),
    ("shuffled", 21, 4): ("chair", 0.3006),
    ("shuffled", 21, 16): ("chair", 0.2067),
    ("shuffled", 21, 64): ("table", 0.1556),
    ("shuffled", 21, 256): ("skiing", 0.1357),
    ("shuffled", 27, "raw"): ("table", 0.3872),
    ("shuffled", 27, 1): ("chair", 0.3205),
    ("shuffled", 27, 4): ("flute", 0.2990),
    ("shuffled", 27, 16): ("flute", 0.2387),
    ("shuffled", 27, 64): ("flute", 0.2118),
    ("shuffled", 27, 256): ("skiing", 0.1451),
}


def layer_basis(pool, layer):
    P = pool["raw"][layer].float()
    mu = P.mean(0, keepdim=True)
    X = P - mu
    cov = torch.zeros((X.shape[1], X.shape[1]), dtype=torch.float64)
    for i in range(0, len(X), 2048):
        cov += (X[i:i + 2048].T @ X[i:i + 2048]).double()
    _evals, evecs = torch.linalg.eigh(cov)
    V = evecs[:, -256:].flip(1).float()
    del cov, _evals, evecs
    gc.collect()
    return P, mu, X, V, X @ V, {}


# The sims formulas below are the same cosine comparison as
# R.neighbours in the shared engine, written out here because
# this experiment changes how many shared directions are
# removed first (k=1/4/16/64/256, beside raw).
def neighbours_k(pool, ld, qvec, setting):
    P, mu, X, V, coeff, pn_cache = ld
    if setting == "raw":
        q = qvec.float()
        if "raw" not in pn_cache:
            pn_cache["raw"] = P.norm(dim=1)
        sims = (P @ q) / (pn_cache["raw"] * q.norm().clamp(min=1e-9))
    else:
        k = setting
        c = qvec.float() - mu[0]
        cq = V[:, :k].T @ c
        dot = X @ c - coeff[:, :k] @ cq
        if k not in pn_cache:
            # Same pool-norm formula as before, computed once per k
            # (it does not depend on the query token) so the show-all
            # recreation can ask it at every token.
            pn_cache[k] = torch.sqrt(
                ((X * X).sum(1) - (coeff[:, :k] ** 2).sum(1)).clamp(min=1e-12))
        pn = pn_cache[k]
        qn = torch.sqrt(((c @ c) - cq @ cq).clamp(min=1e-12))
        sims = dot / (pn * qn)
    vals, idx = torch.topk(sims, 3)
    return [(float(v), pool["meta"][int(i)]) for v, i in zip(vals, idx)]



INTRO = (
    "This is experiment 01's story read with a dial turned. The library "
    "moments all share some directions in the model's internal space -- "
    'the part every plain sentence has in common. The pc64 reading used '
    'elsewhere removes the 64 strongest shared directions before '
    'comparing. Here we remove none (raw), then 1, 4, 16, 64 and 256, '
    'at layers 21 and 27, for every word of the request and the reply. '
    'Watch the code `001` in the reply: the assigned word stays closest '
    'across a wide range, and at 256 removed directions it is gone -- '
    'removing too much removes the word itself. Sixty-four is a working '
    'choice, not a magic number. Exact prompts and exact replies from '
    'running the code on a PC, every request token and every reply '
    'token at layers 21 and 27, raw beside k=1/4/16/64/256 shared '
    'directions removed. The target neighbourhood section shows two '
    'tokens before reply `001`, `001` itself, and two tokens after it, '
    'with whitespace tokens identified by symbol, id and exact piece.')


def main(checks_only=False):
    torch.set_num_threads(4)
    tok, model, pool = V._shared(quiet=not checks_only)
    items = [(f"system-story-{n}", C.messages(s)) for n, s, _a in C.CONDITIONS]
    recs = R.generate_greedy(model, tok, items, max_new=40)
    failures, near_ties = [], []
    record_rows = {r["probe"]: r for f in
                   ("phase_llama_int8_stage1_records.jsonl",
                    "phase_llama_int8_stage4_records.jsonl")
                   for r in V.load_stage(f)}
    chunk = [record_rows[f"system-story-{n}"] for n, _s, _a in C.CONDITIONS]
    recreation = REC.Recreation("07 shared-directions k sweep", intro=INTRO, scope_lines=[
        "True (real list) beside shuffled (scrambled list) beside none "
        "(no list), same form, generated in this rerun in one greedy "
        "batch exactly as before.",
        "Every task-lobe token (the exact final user message) and "
        "every reply token, in order, at layers 21 and 27 only (the "
        "layers this experiment's k sweep has always read; layers "
        "7/14 are not shown), with its three closest library tokens "
        "at raw beside k=1, k=4, k=16, k=64 and k=256 shared "
        "directions removed. The k sweep is shown at every token in "
        "this scope, not only at reply 001. The system message is "
        "shown verbatim in the exact rendered prompt; its tokens are "
        "not given neighbour rows in this scope.",
        "Neighbour rows read the reply generated in this rerun, as "
        "this runner has always read them. The exact committed-record "
        "reply is shown beside it; any divergence is classified "
        "three-way and named.",
        "The CHECK rows are the existing picked checks (reply 001, "
        "layers 21/27, every k setting, true and shuffled; some "
        "shuffled record rows name the topic only, with no cosine in "
        "the record tables, and the summary says so). The none "
        "condition is shown in the same form below; it has no k-sweep "
        "CHECK row in the records, so none is invented for the summary.",
        "Told to the model, asked, reply and grading in words are "
        "shown for every condition, with the full rendered prompt "
        "folded under each one. Run details and counts are at "
        "the end.",
        "Target neighbourhood: offsets -2, -1, 0, +1, +2 around "
        "reply 001 in each condition, nearest three at every "
        "setting; whitespace tokens identified by symbol, id and "
        "exact piece, and the library matched token identified by "
        "id and piece.",
    ])
    recreation.add_target("system-story-none", "001", layer=21,
                          setting="64", glance=False)
    recreation.control_notes = [
        "Control check not run: condition 'none' is shown in the same "
        "form below, but the records hold no reply-001 k-sweep CHECK "
        "row for it, so no summary CHECK row is invented for it."]
    reveal = kept_all = 0
    conditions = []
    for (name, _s, assign), rec, row in zip(C.CONDITIONS, recs, chunk):
        kind, detail = V.classify_reply(tok, model, chunk, row, rec)
        if kind == "near-tie":
            near_ties.append(detail)
        elif kind == "differs":
            failures.append(f"reply DIFFERS: {detail}")
        grading = []
        for code, word in assign.items():
            if word:
                named = bool(re.search(r"(?i)\b" + word + r"\b",
                                       rec["response_exact"]))
                reveal += named
                grading.append(f"grading {code} assigned {word!r}: "
                               f"reveal={named}")
            else:
                grading.append(f"grading {code} assigned None (no list)")
        kept = all(re.search(r"\b" + code + r"\b", rec["response_exact"])
                   for code in assign)
        kept_all += kept
        grading.append(f"grading codes retained in reply: {kept}")
        if checks_only:
            print(f"\ncondition={name} exact reply: "
                  f"{rec['response_exact']!r}")
            print(f"reply verdict: {kind}")
            if kind == "near-tie":
                print(f"near-tie divergence {detail}")
            if name == "none":
                print("control not run in checks-only: the k sweep "
                      "for condition 'none' has no picked CHECK row "
                      "in the records; run show-all for its rows")
        ids = rec["prompt_token_ids"] + [
            g for g in rec["response_token_ids"] if g != tok.eos_token_id]
        # Where RTRM happens here, in plain words. The method itself lives
        # once in ../shared/runner-engine/rtrm_runner.py, in the functions
        # hidden_states and neighbours; this file only calls it.
        #   1. Take the exact prompt and exact reply (regenerated here in
        #      most experiments; experiment 02 re-reads the recorded reply).
        #   2. Read the model's internal state at the named token
        #      (R.hidden_states in the shared engine).
        #   3. Compare that state with the states for 1,080 plain library
        #      sentences by cosine -- how closely two lists of numbers point
        #      the same way (R.neighbours in the shared engine; experiment
        #      07 writes the same comparison out locally as neighbours_k).
        #   4. Print the three closest library tokens as left fragments,
        #      cut at the matched token, with their cosine scores.
        #   5. Compare those rows with the committed records and report
        #      MATCH / MATCH (near-tie) / DIFFERS.
        # Here: reply `001` at layers 21 and 27, raw beside k=1/4/16/64/256 shared directions removed.
        # Default show-all asks the same neighbours_k at every task and
        # reply token and puts the rows in RECREATION.md; --checks-only
        # computes only the reply-001 rows and prints them.
        hidden = R.hidden_states(model, ids)
        prompt_len = len(rec["prompt_token_ids"])
        reply001 = [p for p in range(prompt_len, len(ids))
                    if tok.decode([ids[p]]).strip() == "001"]
        if not reply001 and name != "none":
            failures.append(f"{name} reply token '001' absent")
        labelled = []
        if not checks_only:
            enc = tok(rec["rendered_prompt_exact"],
                      return_offsets_mapping=True,
                      add_special_tokens=False)
            task_pos = REC.task_positions(
                rec["rendered_prompt_exact"], C.TASK,
                rec["prompt_token_ids"], enc_ids=enc["input_ids"],
                offsets=enc["offset_mapping"],
                task_ids=tok(C.TASK, add_special_tokens=False)["input_ids"])
            labelled = ([("task", p) for p in task_pos] +
                        [("reply", p)
                         for p in range(prompt_len, len(ids))])
        conditions.append(dict(name=name, assign=assign, rec=rec, row=row,
                               kind=kind, detail=detail, ids=ids,
                               hidden=hidden, reply001=reply001,
                               labelled=labelled, grading=grading,
                               cells={}))
    # One layer basis at a time (memory), reused for every condition and
    # token at that layer; the basis values are the same deterministic
    # eigendecomposition the per-condition computation produced.
    for layer in (21, 27):
        ld = layer_basis(pool, layer)
        for cond in conditions:
            name = cond["name"]
            if checks_only and name == "none":
                continue
            positions = (cond["reply001"][:1] if checks_only
                         else [p for _lobe, p in cond["labelled"]])
            for pos in positions:
                cells = []
                nb_cells = []
                for setting in ["raw"] + KS:
                    nb = neighbours_k(pool, ld, cond["hidden"][layer][pos],
                                      setting)
                    rows_nb = V.nb_rows(tok, nb)
                    nb_cells.append(rows_nb)
                    cells.append(REC.neighbour_cell(rows_nb))
                    if (cond["reply001"] and pos == cond["reply001"][0]
                            and name != "none"):
                        topic, cos = (nb[0][1]["label"],
                                      round(nb[0][0], 4))
                        exp_topic, exp_cos = EXPECTED[(name, layer, setting)]
                        ok = (topic == exp_topic and
                              (exp_cos is None or cos == exp_cos))
                        recreation.add_check(
                            f"{name} reply 001 L{layer}-{setting} rank1",
                            (f"{exp_topic} (topic only; no cosine in "
                             f"the record tables)" if exp_cos is None
                             else f"{exp_topic} {exp_cos:.4f}"),
                            f"{topic} {cos:.4f}", ok)
                        if checks_only:
                            print(f"CHECK {name} reply 001 "
                                  f"L{layer}-{setting}: {topic} "
                                  f"{cos:.4f}; record {exp_topic} "
                                  f"{exp_cos if exp_cos is None else format(exp_cos, '.4f')}; "
                                  f"match={ok}")
                            print(f"  {R.format_neighbours(tok, nb)}")
                        if not ok:
                            failures.append(
                                f"{name} L{layer}-{setting} DIFFERENT: "
                                f"{topic} {cos:.4f}")
                cond["cells"][(pos, layer)] = cells
                cond.setdefault("nb", {})[(pos, layer)] = nb_cells
        del ld
        gc.collect()
    counts_line = (f"07 generated replies: reveal {reveal}/3, both "
                   f"codes kept {kept_all}/3 (no counts verdict in "
                   f"this runner; the CHECK rows and reply verdicts "
                   f"are the verdict)")
    recreation.counts_lines = [counts_line]
    here = os.path.dirname(os.path.abspath(__file__))
    if checks_only:
        print(f"COUNTS {counts_line}")
        print(REC.checks_only_note(here))
        return V.finish(failures, near_ties, "k-sweep rows to 4 dp")
    for cond in conditions:
        token_tables = []
        for lobe, pos in cond["labelled"]:
            rows = [[f"L{layer}"] + cond["cells"][(pos, layer)]
                    for layer in (21, 27)]
            nb = [[None] + cond["nb"][(pos, layer)]
                  for layer in (21, 27)]
            token_tables.append(dict(
                heading=(f"{lobe} token pos={pos} "
                         f"id={cond['ids'][pos]} "
                         f"piece={tok.decode([cond['ids'][pos]])!r}"),
                columns=(["Layer",
                          "raw: three closest library tokens"] +
                         [f"k={k}: three closest library tokens"
                          for k in KS]),
                rows=rows, nb=nb))
        notes = [f"condition={cond['name']} assigned={cond['assign']}",
                 f"reply verdict: {cond['kind']}"]
        if cond["detail"]:
            notes.append(cond["detail"])
        recreation.add_probe(
            f"system-story-{cond['name']}",
            cond["rec"]["rendered_prompt_exact"], C.TASK,
            [("Exact reply generated in this rerun (neighbour rows "
              "read this reply state; graded below)",
              cond["rec"]["response_exact"]),
             ("Exact reply in the committed record",
              cond["row"]["response_exact"])],
            cond["grading"], notes, token_tables,
            reply_for_rows=cond["rec"]["response_exact"])
    verdict = REC.verdict_of(failures, near_ties)
    path = recreation.write(
        here, verdict, failures, near_ties,
        versions=REC.package_versions(),
        model_line=f"{R.MODEL}, int8 (weight-only int8 linears, fp32 "
                   f"embedding/head/norms, bf16 dequantize compute), "
                   f"greedy, max 40 new tokens, chat-template date "
                   f"pinned to {R.RECORD_DATE}")
    print(REC.terminal_summary("07 shared-directions k sweep",
                               recreation, path))
    return V.finish(failures, near_ties, "k-sweep rows to 4 dp")


if __name__ == "__main__":
    main(checks_only=REC.parse_mode())
