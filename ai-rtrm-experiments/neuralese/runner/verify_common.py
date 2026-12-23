#!/usr/bin/env python3
"""Shared verification harness for experiments 03-09 and limits (PR D).

Each experiment script declares the stage record files it covers (exact
messages, exact replies, greedy, in ../records/llama-int8/) and headline
neighbour checks (probe, reply token, layer, setting, expected topic and
cosine to 4 dp, from the committed tables / experiment README).

How exactness is checked, stated plainly: the rendered prompt is rebuilt
from the exact messages (chat-template date pinned, see
rtrm_runner.RECORD_DATE) and must be byte-identical to the record. The
reply is verified teacher-forced in the same left-padded batch shape the
records were generated in: at every reply position the model's argmax
next token must be the recorded token. That is the greedy condition the
records were generated under, checked token by token. (Single-sequence
forwards flip near-tie argmaxes by bf16 rounding, gaps under 0.06
logits; batched matches generation numerics.) Neighbour rows come from a
single forward per checked probe and match the tables to 4 dp.

PREDICTED (verification re-run, Paul 2026-12-22): every probe passes both
checks and the headline rows match to 4 dp. Any difference prints
DIFFERENT and the script exits non-zero. Records are read, never edited.
"""
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import torch
from transformers import AutoTokenizer

import rtrm_runner as R

RECORDS = os.path.join(R.NEURALESE, "records", "llama-int8")
_SHARED = None


def _shared():
    """Tokenizer/model/pool loaded once per process (run_all.py reuses)."""
    global _SHARED
    if _SHARED is None:
        tok = AutoTokenizer.from_pretrained(R.MODEL)
        pool = R.get_pool(tok)
        print("loading int8", flush=True)
        _SHARED = (tok, R.load_int8(), pool)
    return _SHARED


def load_stage(fname):
    with open(os.path.join(RECORDS, fname)) as f:
        return [json.loads(line) for line in f if line.strip()]


def _verify_chunk(tok, model, rows, seqs, rendered_list, fname,
                  recs_by_probe, failures):
    """One left-padded teacher-forced batch (chunk of 6 for memory;
    original generation batches were whole-stage incremental)."""
    maxlen = max(len(s) for s in seqs)
    pad = tok.pad_token_id or tok.eos_token_id
    input_ids = torch.full((len(rows), maxlen), pad, dtype=torch.long)
    attn = torch.zeros((len(rows), maxlen), dtype=torch.long)
    for i, s in enumerate(seqs):
        input_ids[i, maxlen - len(s):] = torch.tensor(s)
        attn[i, maxlen - len(s):] = 1
    pos = (attn.cumsum(-1) - 1).clamp(min=0)
    with torch.no_grad():
        base = model.model(input_ids=input_ids, attention_mask=attn,
                           position_ids=pos)
    last = base.last_hidden_state
    del base, input_ids, attn, pos
    for i, row in enumerate(rows):
        probe = row["probe"]
        rendered = rendered_list[i]
        prompt_ids = tok(rendered)["input_ids"]
        off = maxlen - len(seqs[i])
        mismatches = []
        with torch.no_grad():
            for j, g in enumerate(row["response_token_ids"]):
                p = off + len(prompt_ids) - 1 + j
                logits = model.lm_head(last[i, p].float())
                a = int(logits.argmax())
                if a != g:
                    gap = float(logits[a] - logits[g])
                    mismatches.append(
                        f"reply token {j} record {tok.decode([g])!r} "
                        f"argmax {tok.decode([a])!r} gap {gap:.4f}")
        for m in mismatches:
            print(f"argmax mismatch {probe}: {m}")
        recs_by_probe[(fname, probe)] = (row, dict(
            response_exact=row["response_exact"],
            prompt_token_ids=prompt_ids,
            response_token_ids=row["response_token_ids"]))
        print(f"\n[{fname}] probe={probe}")
        print(f"exact task: {row['messages'][-1]['content']!r}")
        print(f"exact reply: {row['response_exact']!r}")
        for label, ok in (
                ("rendered prompt byte-identical",
                 rendered == row["rendered_prompt_exact"]
                 and prompt_ids == row["prompt_token_ids"]),
                ("reply greedy argmax at every token", not mismatches)):
            print(f"{label}: {ok}")
            if not ok:
                failures.append(f"{probe} {label} DIFFERENT")
    del last


def run_experiment(title, stages, checks, counts=None):
    """stages: [record jsonl filenames]. checks: list of dicts with keys
    stage, probe, token (reply piece text, stripped), layer, setting,
    topic, cos; optional occurrence (default 0), rank (default 1).
    counts: optional callable(recs, rows) -> (label, ok, detail), keyed
    by probe name."""
    torch.set_num_threads(4)
    tok, model, pool = _shared()
    print(f"### {title}", flush=True)
    failures, recs_by_probe, hidden_by_probe = [], {}, {}
    for fname in stages:
        rows = load_stage(fname)
        # Batched teacher-forced forward, same left-padded batch shape the
        # records were generated in. Single-sequence forwards flip near-tie
        # argmaxes (bf16 rounding, gaps < 0.06 logits); batched matches
        # the generation numerics. Base model only; logits computed at
        # reply positions only, to bound memory.
        seqs, rendered_list = [], []
        for row in rows:
            rendered = tok.apply_chat_template(
                row["messages"], tokenize=False, add_generation_prompt=True,
                date_string=R.RECORD_DATE)
            rendered_list.append(rendered)
            seqs.append(tok(rendered)["input_ids"] + [
                g for g in row["response_token_ids"] if g != tok.eos_token_id])
        for chunk_start in range(0, len(rows), 6):
            _verify_chunk(tok, model, rows[chunk_start:chunk_start + 6],
                          seqs[chunk_start:chunk_start + 6],
                          rendered_list[chunk_start:chunk_start + 6],
                          fname, recs_by_probe, failures)
        continue
    # neighbour-check hidden states: single forward per checked probe
    for chk in checks:
        key = (chk["stage"], chk["probe"])
        if key in hidden_by_probe:
            continue
        row, rec = recs_by_probe[key]
        ids = rec["prompt_token_ids"] + [
            g for g in rec["response_token_ids"] if g != tok.eos_token_id]
        hidden_by_probe[key] = (ids, R.hidden_states(model, ids))
    for chk in checks:
        fname, probe = chk["stage"], chk["probe"]
        row, rec = recs_by_probe[(fname, probe)]
        ids, hidden = hidden_by_probe[(fname, probe)]
        prompt_len = len(rec["prompt_token_ids"])
        positions = [p for p in range(prompt_len, len(ids))
                     if tok.decode([ids[p]]).strip() == chk["token"]]
        occ = chk.get("occurrence", 0)
        if occ >= len(positions):
            failures.append(f"{probe} token {chk['token']!r} absent")
            print(f"CHECK {probe} {chk['token']}: token absent, DIFFERENT")
            continue
        p = positions[occ]
        layer, setting = chk["layer"], chk["setting"]
        nb = R.neighbours(pool, hidden[layer][p], layer, setting)
        rank = chk.get("rank", 1)
        topic, cos = nb[rank - 1][1]["label"], round(nb[rank - 1][0], 4)
        ok = topic == chk["topic"] and cos == chk["cos"]
        print(f"CHECK {probe} reply {chk['token']} L{layer}-{setting} "
              f"rank{rank}: {topic} {cos:.4f}; record {chk['topic']} "
              f"{chk['cos']:.4f}; match={ok}")
        print(f"  neighbours: {R.format_neighbours(tok, nb)}")
        if not ok:
            failures.append(f"{probe} {chk['token']} L{layer}-{setting} row "
                            f"DIFFERENT: {topic} {cos:.4f} vs record "
                            f"{chk['topic']} {chk['cos']:.4f}")
    if counts is not None:
        label, ok, detail = counts(
            {probe: rec for (_f, probe), (_r, rec) in recs_by_probe.items()},
            {probe: row for (_f, probe), (row, _c) in recs_by_probe.items()})
        print(f"COUNTS {label}: {detail}; match={ok}")
        if not ok:
            failures.append(f"counts DIFFERENT: {label}: {detail}")
    print("\nCounts footnote: n=1 per condition, exploratory; rows are the evidence.")
    if failures:
        print("RESULT: DIFFERENT FROM RECORDS")
        for f in failures:
            print(" ", f)
        raise SystemExit(1)
    print("RESULT: MATCHES COMMITTED RECORDS (exact prompts; greedy argmax "
          "every reply token; headline rows to 4 dp)")
