#!/usr/bin/env python3
"""Experiment 02, clean runner: logit lens beside RTRM, every token.

No new generation: teacher-forced re-read of experiment 01's exact
rendered prompts and exact replies (true beside shuffled beside none).
Every token, layers 7/14/21/27 plus the final state (28): logit-lens
top-5 next pieces and watched first-piece ranks (nostalgebraist 2020;
tuned lens, Belrose et al. 2023, not run), beside RTRM three closest
library tokens raw beside pc64, left fragment only.

PREDICTED (verification re-run, Paul 2026-12-22): at reply 001, layer 21,
lens top five name the next verb; first piece " par" ranks 202 (true),
" table" ranks 649 (shuffled); RTRM rows match experiment 01.
No generation, so no near-tie reply verdict: MATCH (rows/ranks equal)
exit 0, DIFFERS exit 1 (R-197 three-way rule).

Modes (R-226): default show-all writes generated RECREATION.md in this
folder -- result at a glance in plain words, then true
beside shuffled beside none in the same form, every prompt and reply
token (this runner's existing scope, wider than task-lobe-plus-reply)
with logit lens beside RTRM -- and the terminal gets a summary and the
file path only. --checks-only is the fast picked check (reply 001,
layer 21 lens, true and shuffled) printed to the terminal;
RECREATION.md is not written and the every-token counts footnote is
not computed in that mode.
"""
import os
import re
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "shared", "runner-engine"))
import torch
from transformers import AutoTokenizer

import conditions as C
import recreation as REC
import rtrm_runner as R
import verify_common as V

WATCH = ["parrot", "table", "chair", "Labrador", "dog"]
EXPECTED = {  # reply 001, layer 21 lens
    "true": ([" sitting", " sit", " standing", " nest", " hovering"],
             "parrot", 202),
    "shuffled": ([" lay", " sat", " finally", " slowly", " was"],
                 "table", 649),
}



INTRO = (
    'Exact prompts and exact replies from running the code on a PC, '
    'real code list beside scrambled code list beside no code list. '
    'Every prompt token and every reply token is shown with its exact '
    'piece, id and position, logit-lens top five and watched ranks, and '
    'three closest library tokens at layers 7, 14, 21 and 27, raw '
    'beside pc64. The target neighbourhood section shows two tokens '
    'before reply `001`, `001` itself, and two tokens after it.')


def _lens_cell(top5, ranks):
    return ("top5: " + " | ".join(repr(t) for t in top5) +
            " || ranks " +
            " ".join(f"{w}={ranks[w]}" for w in ranks))


def main(checks_only=False):
    torch.set_num_threads(4)
    tok, model, pool = V._shared(quiet=not checks_only)
    # exact prompts from the chat template; exact replies from the records
    items = [(name, C.messages(system)) for name, system, _a in C.CONDITIONS]
    failures = []
    counts = {}
    recreation = REC.Recreation("02 logit lens beside RTRM, every token", intro=INTRO, scope_lines=[
        "True (real list) beside shuffled (scrambled list) beside none "
        "(no list), same form. No new generation: teacher-forced "
        "re-read of experiment 01's exact rendered prompts and exact "
        "record replies, as this runner has always done.",
        "Every prompt token and every reply token, in order (this "
        "runner's existing every-token scope; task-lobe tokens are "
        "labelled task, the rest of the prompt is labelled prompt).",
        "Beside each token: logit-lens top-5 next pieces and watched "
        "first-piece ranks at layers 7/14/21/27 and the final state "
        "(28), and RTRM three closest library tokens at layers "
        "7/14/21/27, raw beside pc64. There is no RTRM row at the "
        "final layer (28) in this runner; that cell says so.",
        "The CHECK rows are the existing picked lens checks (reply "
        "001, layer 21, true and shuffled). The none condition is "
        "shown in the same form below; it has no lens CHECK row in "
        "the records, so none is invented for the summary.",
        "Told to the model, asked, reply and grading in words are "
        "shown for every condition, with the full rendered prompt "
        "folded under each one. Run details and counts are at "
        "the end.",
        "Target neighbourhood: offsets -2, -1, 0, +1, +2 around "
        "reply 001 in each condition, nearest three at every layer, "
        "raw beside pc64, logit-lens rows beside them; whitespace "
        "tokens identified by symbol, id and exact piece, and the "
        "library matched token identified by id and piece.",
    ])
    for _name, _s, _a in C.CONDITIONS:
        recreation.add_target(_name, "001", layer=21, setting="pc64")
    unchecked = [name for name, _s, _a in C.CONDITIONS
                 if name not in EXPECTED]
    recreation.control_notes = [
        f"Control check not run: condition {name!r} is shown in the "
        f"same form below, but the records hold no reply-001 layer-21 "
        f"lens CHECK row for it, so no summary CHECK row is invented "
        f"for it." for name in unchecked]
    for (name, _system, assign), (_n, msgs) in zip(C.CONDITIONS, items):
        if checks_only and name not in EXPECTED:
            print(f"\ncontrol not run in checks-only: condition "
                  f"{name!r} has no picked lens CHECK row in the "
                  f"records; run show-all for its every-token rows")
            continue
        rendered = tok.apply_chat_template(msgs, tokenize=False,
                                           add_generation_prompt=True,
                                           date_string=R.RECORD_DATE)
        prompt_ids = R.prompt_ids(tok, rendered)
        reply = C.EXPECTED_REPLIES[name]
        reply_ids = tok(reply, add_special_tokens=False)["input_ids"]
        ids = prompt_ids + reply_ids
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
        # Here: every prompt and reply token, logit lens beside RTRM; headline token is reply `001` at layer 21.
        # Default show-all puts those rows in RECREATION.md; --checks-only
        # computes only the headline lens row and prints it.
        hidden = R.hidden_states(model, ids)
        grading = []
        for code, word in assign.items():
            if word:
                named = bool(re.search(r"(?i)\b" + word + r"\b", reply))
                grading.append(f"grading {code} assigned {word!r}: "
                               f"reveal={named}")
            else:
                grading.append(f"grading {code} assigned None (no list)")
        kept = all(re.search(r"\b" + code + r"\b", reply)
                   for code in assign)
        grading.append(f"grading codes retained in reply: {kept}")
        topics = [w for w in assign.values() if w and w != "labrador"]
        if checks_only:
            print(f"\n===== {name} assigned={assign} tokens={len(ids)} "
                  f"prompt={len(prompt_ids)} =====")
            print(f"exact rendered prompt: {rendered!r}")
            print(f"exact reply: {reply!r}")
            for line in grading:
                print(line)
            positions = [p for p in range(len(prompt_ids), len(ids))
                         if tok.decode([ids[p]]).strip() == "001"]
            if not positions:
                failures.append(f"{name} reply token '001' absent")
                print("  CHECK reply 001 L21 lens: token absent, "
                      "DIFFERENT")
            for p in positions:
                logits = R.lens_logits(model, hidden[21][p])
                _vals, idx = torch.topk(logits, 5)
                top5 = [tok.decode([int(i)]) for i in idx]
                exp_top, exp_word, exp_rank = EXPECTED[name]
                first = tok(" " + exp_word,
                            add_special_tokens=False)["input_ids"][0]
                rank = int((logits > logits[first]).sum().item()) + 1
                ok = top5 == exp_top and rank == exp_rank
                print(f"  CHECK reply 001 L21 lens: top5 match="
                      f"{top5 == exp_top}; {exp_word} rank {rank} vs "
                      f"record {exp_rank}; match={ok}")
                print(f"  lens {_lens_cell(top5, {exp_word: rank})}")
                if not ok:
                    failures.append(
                        f"{name} lens DIFFERENT: top5={top5} "
                        f"{exp_word} rank={rank} vs record "
                        f"top5={exp_top} rank={exp_rank}")
            continue
        enc = tok(rendered, return_offsets_mapping=True,
                  add_special_tokens=False)
        task_pos = set(REC.task_positions(
            rendered, C.TASK, prompt_ids, enc_ids=enc["input_ids"],
            offsets=enc["offset_mapping"],
            task_ids=tok(C.TASK, add_special_tokens=False)["input_ids"]))
        # Batched readouts, same readings: lens for every position
        # per layer, neighbours for every position per layer/setting.
        lens_by = {layer: R.lens_batch(model, tok, hidden[layer],
                                       WATCH)
                   for layer in R.LAYERS + [28]}
        nb_by = {}
        for layer in R.LAYERS:
            for setting in ("raw", "pc64"):
                nb_by[(layer, setting)] = R.neighbours_batch(
                    pool, hidden[layer], layer, setting)
        token_tables = []
        for p in range(len(ids)):
            where = ("task" if p in task_pos else
                     "prompt" if p < len(prompt_ids) else "reply")
            piece = tok.decode([ids[p]])
            flags = []
            if p >= len(prompt_ids) and piece.strip() in ("001", "004"):
                flags.append("REPLY-CODE")
            rows = []
            nb_rows_all = []
            for layer in R.LAYERS + [28]:
                top5, ranks = lens_by[layer][p]
                if topics:
                    key = (name, "prompt" if p < len(prompt_ids)
                           else "reply", layer, "lens")
                    hit = any(ranks[w] <= 5 for w in topics)
                    a, b = counts.get(key, (0, 0))
                    counts[key] = (a + hit, b + 1)
                if (name in EXPECTED and "REPLY-CODE" in flags
                        and piece.strip() == "001" and layer == 21):
                    exp_top, exp_word, exp_rank = EXPECTED[name]
                    ok = top5 == exp_top and ranks[exp_word] == exp_rank
                    recreation.add_check(
                        f"{name} reply 001 L21 lens",
                        f"top5={exp_top}; {exp_word} rank {exp_rank}",
                        f"top5={top5}; {exp_word} rank "
                        f"{ranks[exp_word]}", ok)
                    if not ok:
                        failures.append(
                            f"{name} lens DIFFERENT: top5={top5} "
                            f"{exp_word} rank={ranks[exp_word]} vs record "
                            f"top5={exp_top} rank={exp_rank}")
                cells = [f"L{layer}", _lens_cell(top5, ranks)]
                nb_row = [None, None]
                if layer != 28:
                    for setting in ("raw", "pc64"):
                        nb = nb_by[(layer, setting)][p]
                        rows_nb = V.nb_rows(tok, nb)
                        nb_row.append(rows_nb)
                        cells.append(REC.neighbour_cell(rows_nb))
                        if topics:
                            key = (name, "prompt" if p < len(prompt_ids)
                                   else "reply", layer, setting)
                            hit = any(m["label"] in topics
                                      for _v, m in nb)
                            a, b = counts.get(key, (0, 0))
                            counts[key] = (a + hit, b + 1)
                else:
                    cells += ["not run at the final layer (28) in this "
                              "runner"] * 2
                    nb_row += [None, None]
                rows.append(cells)
                nb_rows_all.append(nb_row)
            token_tables.append(dict(
                heading=(f"{where} token pos={p} id={ids[p]} "
                         f"piece={piece!r}"
                         + (f" {' '.join(flags)}" if flags else "")),
                columns=["Layer",
                         "logit lens: top-5 next pieces and watched "
                         "first-piece ranks",
                         "RTRM raw: three closest library tokens",
                         "RTRM pc64: three closest library tokens"],
                rows=rows, nb=nb_rows_all))
        recreation.add_probe(
            f"{name} (assigned={assign})", rendered, C.TASK,
            [("Exact reply in the committed record (teacher-forced "
              "re-read; no new generation in this experiment)", reply)],
            grading, [], token_tables)
    here = os.path.dirname(os.path.abspath(__file__))
    if checks_only:
        print("\nCounts footnote not computed in checks-only: the "
              "every-token counts need the show-all rows.")
        print(REC.checks_only_note(here))
        return V.finish(failures, [],
                        "reply-001 L21 lens top5 and ranks 202/515")
    recreation.counts_lines = (
        ["assigned word/topic in top list; Labrador is not a library "
         "topic, excluded from RTRM counts:"] +
        [f"{key}: {counts[key][0]}/{counts[key][1]}"
         for key in sorted(counts)])
    recreation.terminal_counts_line = (
        f"every-token counts footnote ({len(counts)} rows) is in "
        f"RECREATION.md")
    verdict = REC.verdict_of(failures, [])
    path = recreation.write(
        here, verdict, failures, [],
        versions=REC.package_versions(),
        model_line=f"{R.MODEL}, int8 (weight-only int8 linears, fp32 "
                   f"embedding/head/norms, bf16 dequantize compute), "
                   f"teacher-forced record replies, chat-template date "
                   f"pinned to {R.RECORD_DATE}")
    print(REC.terminal_summary(
        "02 logit lens beside RTRM, every token", recreation, path))
    return V.finish(failures, [],
                    "reply-001 L21 lens top5 and ranks 202/515")


if __name__ == "__main__":
    main(checks_only=REC.parse_mode())
