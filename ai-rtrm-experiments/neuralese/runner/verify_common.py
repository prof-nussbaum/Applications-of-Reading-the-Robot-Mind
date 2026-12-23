#!/usr/bin/env python3
"""Shared verification harness for experiments 03-09 and limits (PR D).

Each experiment script declares the stage record files it covers (exact
messages, exact replies, greedy, in ../records/llama-int8/) and headline
neighbour checks (probe, reply token, layer, setting, expected topic and
cosine to 4 dp, from the committed tables / experiment README).

Exact-generation mode (Paul, 2026-12-23): replies are REGENERATED
incrementally, one token at a time with a KV cache, in the same
left-padded batch chunks the original stage scripts generated in --
chunks of 6 (stages 5-13), and for stages 14/15 a verification chunk of
3 first, then chunks of 6. The regenerated reply token ids and exact
reply text must be bit-identical to the record. Teacher-forced batched
verification flipped 20 near-tie argmax tokens by bf16 rounding (gaps
0.0008-0.0704 logits, 2026-12-23); exact generation removes that
numerics difference by construction. Neighbour rows come from a single
teacher-forced forward per checked probe (as in the records) and match
the tables to 4 dp.

PREDICTED (exact-generation re-run, 2026-12-23): all 20 near-tie
flips disappear, every script exits 0, headline rows unchanged.
ACTUAL: 07/08/09 bit-identical; 03/04/05/06/limits diverge at 11
named near-tie probes (gaps -0.0532..+0.0704, listed in README.md),
headline rows and counts unchanged. Any difference prints DIFFERENT
and the script exits non-zero. Records are read, never edited.
"""
import json
import os
import sys
import time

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


def _chunks(fname, n):
    """Original generation chunking: stages 14/15 ran a verification
    chunk of 3 first, then chunks of 6; every other stage chunks of 6
    (stages 5/6 are 6 probes, one chunk either way)."""
    if "stage14" in fname or "stage15" in fname:
        idx = list(range(n))
        out = [idx[:3]] if n else []
        out += [idx[s:s + 6] for s in range(3, n, 6)]
        return [c for c in out if c]
    return [list(range(s, min(s + 6, n))) for s in range(0, n, 6)]


def _first_divergence_gap(tok, model, chunk, row, gen_ids):
    """Logit gap at the first diverging reply token, teacher-forced in
    the same left-padded chunk shape (record prefix). Diagnostic only:
    generation itself is exact/incremental above."""
    j = next(i for i, (a, b) in enumerate(
        zip(gen_ids, row["response_token_ids"])) if a != b)
    seqs = [r["prompt_token_ids"] + [
        g for g in r["response_token_ids"] if g != tok.eos_token_id]
        for r in chunk]
    maxlen = max(len(s) for s in seqs)
    pad = tok.pad_token_id or tok.eos_token_id
    input_ids = torch.full((len(chunk), maxlen), pad, dtype=torch.long)
    attn = torch.zeros((len(chunk), maxlen), dtype=torch.long)
    for i, s in enumerate(seqs):
        input_ids[i, maxlen - len(s):] = torch.tensor(s)
        attn[i, maxlen - len(s):] = 1
    pos = (attn.cumsum(-1) - 1).clamp(min=0)
    with torch.no_grad():
        out = model(input_ids=input_ids, attention_mask=attn,
                    position_ids=pos)
    i = chunk.index(row)
    p = maxlen - len(seqs[i]) + len(row["prompt_token_ids"]) - 1 + j
    logits = out.logits[i, p]
    a, b = gen_ids[j], row["response_token_ids"][j]
    return j, float(logits[a] - logits[b]), int(logits.argmax())


def _verify_stage_exact(tok, model, rows, fname, recs_by_probe, failures):
    """Regenerate every probe in the stage exactly as recorded:
    incremental greedy generation, original chunk shapes, original
    max_new_tokens. Compare prompt, reply token ids and reply text."""
    for idxs in _chunks(fname, len(rows)):
        chunk = [rows[i] for i in idxs]
        max_new = chunk[0]["max_new_tokens"]
        assert all(r["max_new_tokens"] == max_new for r in chunk), fname
        t0 = time.time()
        gen = R.generate_greedy(
            model, tok, [(r["probe"], r["messages"]) for r in chunk],
            max_new=max_new)
        print(f"[{fname}] exact generation chunk {idxs} "
              f"max_new={max_new} wall={time.time() - t0:.1f}s", flush=True)
        for row, g in zip(chunk, gen):
            probe = row["probe"]
            mismatches = []
            if g["response_token_ids"] != row["response_token_ids"]:
                for j, (a, b) in enumerate(zip(
                        g["response_token_ids"], row["response_token_ids"])):
                    if a != b:
                        mismatches.append(
                            f"reply token {j} record {tok.decode([b])!r} "
                            f"generated {tok.decode([a])!r}")
                if len(g["response_token_ids"]) != len(
                        row["response_token_ids"]):
                    mismatches.append(
                        f"reply length record "
                        f"{len(row['response_token_ids'])} generated "
                        f"{len(g['response_token_ids'])}")
            for m in mismatches:
                print(f"token mismatch {probe}: {m}")
            if mismatches and any(
                    a != b for a, b in zip(
                        g["response_token_ids"],
                        row["response_token_ids"])):
                j, gap, argmax = _first_divergence_gap(
                    tok, model, chunk, row, g["response_token_ids"])
                print(f"first divergence {probe} reply token {j}: "
                      f"record {tok.decode([row['response_token_ids'][j]])!r} "
                      f"generated {tok.decode([g['response_token_ids'][j]])!r} "
                      f"teacher-forced logit gap generated-record "
                      f"{gap:.4f}, teacher-forced argmax "
                      f"{tok.decode([argmax])!r}")
            recs_by_probe[(fname, probe)] = (row, dict(
                response_exact=g["response_exact"],
                prompt_token_ids=g["prompt_token_ids"],
                response_token_ids=g["response_token_ids"]))
            print(f"\n[{fname}] probe={probe}")
            print(f"exact task: {row['messages'][-1]['content']!r}")
            print(f"exact reply: {g['response_exact']!r}")
            for label, ok in (
                    ("rendered prompt byte-identical",
                     g["rendered_prompt_exact"]
                     == row["rendered_prompt_exact"]
                     and g["prompt_token_ids"] == row["prompt_token_ids"]),
                    ("reply token ids bit-identical", not mismatches),
                    ("exact reply text identical",
                     g["response_exact"] == row["response_exact"])):
                print(f"{label}: {ok}")
                if not ok:
                    failures.append(f"{probe} {label} DIFFERENT")


def run_experiment(title, stages, checks, counts=None):
    """stages: [record jsonl filenames]. checks: list of dicts with keys
    stage, probe, token (reply piece text, stripped), layer, setting,
    topic, cos; optional occurrence (default 0), rank (default 1).
    counts: optional callable(recs, rows) -> (label, ok, detail), keyed
    by probe name."""
    torch.set_num_threads(4)
    tok, model, pool = _shared()
    print(f"### {title}", flush=True)
    t_start = time.time()
    failures, recs_by_probe, hidden_by_probe = [], {}, {}
    for fname in stages:
        rows = load_stage(fname)
        _verify_stage_exact(tok, model, rows, fname, recs_by_probe, failures)
    # neighbour-check hidden states: single forward per checked probe
    for chk in checks:
        key = (chk["stage"], chk["probe"])
        if key in hidden_by_probe:
            continue
        row, rec = recs_by_probe[key]
        # Headline neighbour rows read the RECORD reply state (the
        # evidence in the tables); generated-reply divergence, if any,
        # is reported separately above and still exits non-zero.
        ids = row["prompt_token_ids"] + [
            g for g in row["response_token_ids"] if g != tok.eos_token_id]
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
    print(f"wall time: {time.time() - t_start:.1f}s")
    if failures:
        print("RESULT: DIFFERENT FROM RECORDS")
        for f in failures:
            print(" ", f)
        raise SystemExit(1)
    print("RESULT: MATCHES COMMITTED RECORDS (exact prompts; exact "
          "generation, reply token ids bit-identical; headline rows to 4 dp)")
