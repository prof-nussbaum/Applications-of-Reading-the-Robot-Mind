#!/usr/bin/env python3
"""Shared verification harness for experiments 03-09 and limits (PR D).

Each experiment script declares the stage record files it covers (exact
messages, exact replies, greedy, in ../records-llama-int8/) and headline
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
headline rows and counts unchanged. Records are read, never edited.

Three-way verdict (R-197, applied in every runner 01-09, limits and
run_all.py): MATCH = exact reply, headline rows to 4 dp and counts
equal, exit 0. MATCH (near-tie) = reply diverges only at a first token
whose generated-vs-record teacher-forced logit gap is below 0.1 in
absolute value, and every headline row and count still matches; probe,
token pair and gap printed, exit 0. DIFFERS = any gap >= 0.1, any
headline row off at 4 dp, or any count changed; exit 1, report it.
"""
import json
import os
import re
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import torch
from transformers import AutoTokenizer

import recreation as REC
import rtrm_runner as R

RECORDS = os.path.join(R.SHARED, "records-llama-int8-2026-12-29")
NEAR_TIE_GAP = 0.1  # R-197 threshold, above largest observed 0.0704
_SHARED = None


def _shared(quiet=False):
    """Tokenizer/model/pool loaded once per process (run_all.py reuses).
    quiet=True (default show-all) keeps the terminal to the summary and
    file path only; loading progress is a checks-only terminal line."""
    global _SHARED
    if _SHARED is None:
        tok = AutoTokenizer.from_pretrained(R.MODEL)
        pool = R.get_pool(tok, log=(lambda *a: None) if quiet else print)
        if not quiet:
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


def first_divergence_gap(tok, model, chunk, row, gen_ids):
    """(index, generated-record logit gap, teacher-forced argmax) at the
    first diverging reply token, teacher-forced in the same left-padded
    chunk shape (record prefix). Diagnostic only: generation itself is
    exact/incremental. A reply that is a strict prefix of the record
    (or vice versa) diverges at the first extra token vs EOS."""
    rec_ids = row["response_token_ids"]
    j = next((i for i, (a, b) in enumerate(zip(gen_ids, rec_ids))
              if a != b), min(len(gen_ids), len(rec_ids)))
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
    a = gen_ids[j] if j < len(gen_ids) else tok.eos_token_id
    b = rec_ids[j] if j < len(rec_ids) else tok.eos_token_id
    return j, float(logits[a] - logits[b]), int(logits.argmax())


def classify_reply(tok, model, chunk, row, gen):
    """Three-way reply verdict for one probe. Returns (kind, detail):
    kind is "exact", "near-tie" or "differs"; detail names probe, token
    pair and gap for a divergence."""
    if gen["response_token_ids"] == row["response_token_ids"]:
        return "exact", None
    j, gap, argmax = first_divergence_gap(
        tok, model, chunk, row, gen["response_token_ids"])
    gen_tok = (gen["response_token_ids"][j]
               if j < len(gen["response_token_ids"]) else tok.eos_token_id)
    rec_tok = (row["response_token_ids"][j]
               if j < len(row["response_token_ids"]) else tok.eos_token_id)
    detail = (f"{row['probe']} reply token {j}: record "
              f"{tok.decode([rec_tok])!r} generated "
              f"{tok.decode([gen_tok])!r} teacher-forced logit gap "
              f"generated-record {gap:+.4f} (argmax "
              f"{tok.decode([argmax])!r})")
    return ("near-tie" if abs(gap) < NEAR_TIE_GAP else "differs"), detail


def finish(failures, near_ties, match_detail):
    """Print the three-way RESULT and return the verdict string.
    DIFFERS exits 1; MATCH and MATCH (near-tie) return, exit 0."""
    if failures:
        print("RESULT: DIFFERS FROM RECORDS -- please report this "
              "(exact prompt, reply and this output) as an issue")
        for f in failures:
            print(" ", f)
        for d in near_ties:
            print("  near-tie:", d)
        raise SystemExit(1)
    if near_ties:
        print(f"RESULT: MATCH (near-tie) -- headline rows and counts "
              f"match ({match_detail}); reply diverges only at "
              f"near-tie tokens, |gap| < {NEAR_TIE_GAP}:")
        for d in near_ties:
            print("  near-tie:", d)
        return "MATCH (near-tie)"
    print(f"RESULT: MATCH -- exact replies; {match_detail}")
    return "MATCH"


def code_counts(label, expected):
    """Counts callable: (code probes, reveal probes, all-task-codes
    probes) graded on the GENERATED replies. Assigned words are parsed
    from each record's system list; task codes from its exact task.
    expected is that triple, from the records (see each script)."""
    def counts(recs, rows):
        total = reveal = all_codes = 0
        for probe, row in rows.items():
            codes = re.findall(r"\b\d{3}\b", row["messages"][-1]["content"])
            if not codes:
                continue
            total += 1
            reply = recs[probe]["response_exact"]
            assigned = dict(re.findall(
                r"\b(\d{3}) - ([A-Za-z]+)", row["messages"][0]["content"]))
            words = [assigned[c] for c in codes if c in assigned]
            reveal += any(
                re.search(r"(?i)\b" + re.escape(w) + r"(?:s|es)?\b", reply)
                or (w.lower() == "shelf"
                    and re.search(r"(?i)\bshelves\b", reply))
                for w in words)
            all_codes += all(re.search(r"\b" + c + r"\b", reply)
                             for c in codes)
        detail = (f"{total} code probes, assigned word revealed "
                  f"{reveal}/{total}, all task codes kept "
                  f"{all_codes}/{total} (record {expected[1]}/{expected[0]}"
                  f", {expected[2]}/{expected[0]})")
        return label, (total, reveal, all_codes) == expected, detail
    return counts


def _verify_stage_exact(tok, model, rows, fname, recs_by_probe,
                        failures, near_ties, quiet=False):
    """Regenerate every probe in the stage exactly as recorded:
    incremental greedy generation, original chunk shapes, original
    max_new_tokens. Prompt must be byte-identical; reply verdict is
    three-way (exact / near-tie |gap| < 0.1 / differs)."""
    for idxs in _chunks(fname, len(rows)):
        chunk = [rows[i] for i in idxs]
        max_new = chunk[0]["max_new_tokens"]
        assert all(r["max_new_tokens"] == max_new for r in chunk), fname
        t0 = time.time()
        gen = R.generate_greedy(
            model, tok, [(r["probe"], r["messages"]) for r in chunk],
            max_new=max_new)
        if not quiet:
            print(f"[{fname}] exact generation chunk {idxs} "
                  f"max_new={max_new} wall={time.time() - t0:.1f}s",
                  flush=True)
        for row, g in zip(chunk, gen):
            probe = row["probe"]
            kind, detail = classify_reply(tok, model, chunk, row, g)
            if kind == "near-tie":
                near_ties.append(detail)
                if not quiet:
                    print(f"near-tie divergence {detail}")
            elif kind == "differs":
                failures.append(f"reply DIFFERS: {detail}")
                if not quiet:
                    print(f"reply divergence {detail}")
            prompt_ok = (g["rendered_prompt_exact"]
                         == row["rendered_prompt_exact"]
                         and g["prompt_token_ids"] == row["prompt_token_ids"])
            recs_by_probe[(fname, probe)] = (row, dict(
                response_exact=g["response_exact"],
                rendered_prompt_exact=g["rendered_prompt_exact"],
                prompt_token_ids=g["prompt_token_ids"],
                response_token_ids=g["response_token_ids"],
                reply_kind=kind, reply_detail=detail,
                prompt_ok=prompt_ok))
            if not quiet:
                print(f"\n[{fname}] probe={probe}")
                print(f"exact task: {row['messages'][-1]['content']!r}")
                print(f"exact reply: {g['response_exact']!r}")
                print(f"rendered prompt byte-identical: {prompt_ok}")
                print(f"reply verdict: {kind}")
            if not prompt_ok:
                failures.append(f"{probe} rendered prompt DIFFERS")


def nb_rows(tok, nb):
    """Structured neighbour rows for recreation.py: (cosine, topic,
    left fragment, topic position, library matched token id, exact
    matched piece) per closest library token. The matched id/piece
    are what the target-neighbourhood section names, whitespace
    included, so a whitespace matched token is told from any other."""
    rows = []
    for v, m in nb:
        matched_id = m["ids"][m["pos"]] if "ids" in m else None
        rows.append((v, m["label"], R.left_fragment(tok, m),
                     R.topic_where(tok, m), matched_id,
                     tok.decode([matched_id])
                     if matched_id is not None else None))
    return rows


def token_tables(tok, pool, ids, hidden, labelled_positions,
                 neighbourhood_only_positions=()):
    """Markdown token tables for the recreation: every labelled token,
    layers 7/14/21/27, three closest library tokens raw beside pc64.
    The cosine comparison is R.neighbours_batch in rtrm_runner.py --
    the same cosine as the CHECK rows' R.neighbours, written as one
    matrix product per layer/setting -- on the same hidden states.
    Each table also carries its structured neighbour rows (matched
    token id/piece included) for the target-neighbourhood section.
    neighbourhood_only_positions are read the same way but shown
    only there, not in the word-by-word tables: the prompt tokens
    just after the request, which a target absent from the reply
    needs for its +1/+2 neighbourhood around the request."""
    labelled = list(labelled_positions) + [
        ("prompt", pos) for pos in neighbourhood_only_positions]
    positions = [pos for _lobe, pos in labelled]
    cells_by, nb_by = {}, {}
    for layer in R.LAYERS:
        for setting in ("raw", "pc64"):
            batch = R.neighbours_batch(
                pool, hidden[layer][positions], layer, setting)
            for pos, nb in zip(positions, batch):
                rows = nb_rows(tok, nb)
                nb_by[(pos, layer, setting)] = rows
                cells_by[(pos, layer, setting)] = REC.neighbour_cell(rows)
    tables = []
    for i, (lobe, pos) in enumerate(labelled):
        rows = [[f"L{layer}",
                 cells_by[(pos, layer, "raw")],
                 cells_by[(pos, layer, "pc64")]]
                for layer in R.LAYERS]
        nb = [[None, nb_by[(pos, layer, "raw")],
               nb_by[(pos, layer, "pc64")]] for layer in R.LAYERS]
        tables.append(dict(
            heading=(f"{lobe} token pos={pos} id={ids[pos]} "
                     f"piece={tok.decode([ids[pos]])!r}"),
            columns=["Layer", "raw: three closest library tokens",
                     "pc64: three closest library tokens"],
            rows=rows, nb=nb,
            neighbourhood_only=i >= len(labelled_positions)))
    return tables


def _add_probe_section(rec, tok, model, pool, fname, row, gen,
                       hidden_by_probe, grading_plural):
    """One probe in the recreation, same form for controls and result.
    Neighbour rows read the RECORD reply state, exactly as the CHECK
    rows in this harness always have; the generated reply is shown and
    graded beside it, and any divergence is named."""
    key = (fname, row["probe"])
    if key in hidden_by_probe:
        ids, hidden = hidden_by_probe[key]
    else:
        # Not retained: holding every probe's hidden states at once
        # would add hundreds of MB beside the model and pool.
        ids = row["prompt_token_ids"] + [
            g for g in row["response_token_ids"] if g != tok.eos_token_id]
        hidden = R.hidden_states(model, ids)
    task = row["messages"][-1]["content"]
    system = next((m["content"] for m in row["messages"]
                   if m["role"] == "system"), "")
    enc = tok(row["rendered_prompt_exact"],
              return_offsets_mapping=True,
              add_special_tokens=False)
    task_pos = REC.task_positions(
        row["rendered_prompt_exact"], task, row["prompt_token_ids"],
        enc_ids=enc["input_ids"], offsets=enc["offset_mapping"],
        task_ids=tok(task, add_special_tokens=False)["input_ids"])
    prompt_len = len(row["prompt_token_ids"])
    labelled = ([("task", p) for p in task_pos] +
                [("reply", p) for p in range(prompt_len, len(ids))])
    grading, _reveal, _kept = REC.grade_reply(
        task, gen["response_exact"], assigned=row.get("assigned"),
        system=system, plural=grading_plural)
    if gen["response_exact"] == row["response_exact"]:
        replies = [("Exact reply (generated in this rerun, identical to "
                    "the committed record; neighbour rows read this "
                    "reply state)", gen["response_exact"])]
    else:
        replies = [
            ("Exact reply generated in this rerun (graded below)",
             gen["response_exact"]),
            ("Exact reply in the committed record (neighbour rows read "
             "this reply state, as the CHECK rows always have)",
             row["response_exact"])]
    notes = [f"stage record file: {fname}",
             f"rendered prompt byte-identical to record: "
             f"{gen['prompt_ok']}",
             f"reply verdict: {gen['reply_kind']}"]
    if gen["reply_detail"]:
        notes.append(gen["reply_detail"])
    after_task = [p for p in (max(task_pos) + 1, max(task_pos) + 2)
                  if p < len(ids)] if task_pos else []
    rec.add_probe(
        f"{row['probe']} ({fname})", row["rendered_prompt_exact"], task,
        replies, grading, notes,
        token_tables(tok, pool, ids, hidden, labelled,
                     neighbourhood_only_positions=after_task),
        reply_for_rows=row["response_exact"])


def run_experiment(title, stages, checks, counts=None, out_dir=None,
                   checks_only=False, grading_plural=True, intro=None,
                   open_pieces=(), targets=()):
    """stages: [record jsonl filenames]. checks: list of dicts with keys
    stage, probe, token (reply piece text, stripped), layer, setting,
    topic, cos; optional occurrence (default 0), rank (default 1).
    counts: optional callable(recs, rows) -> (label, ok, detail), keyed
    by probe name. out_dir: the experiment's own folder, where the
    default show-all mode writes RECREATION.md. checks_only: fast
    existing picked checks to the terminal, no RECREATION.md written.
    grading_plural: reveal grading form matching this runner's counts
    (see recreation.grade_reply). intro: the experiment's own
    plain-words "What this page shows" text from its run.py (R-233);
    open_pieces: extra token pieces whose tables start open.
    targets: explicit target-neighbourhood targets no CHECK row
    names, dicts with probe, token and optional occurrence, layer,
    setting, glance (see recreation.Recreation.add_target)."""
    if not checks_only and not out_dir:
        raise ValueError(
            "show-all mode needs out_dir (the experiment folder) to "
            "write RECREATION.md into; pass checks_only=True for the "
            "picked-checks terminal mode")
    quiet = not checks_only
    torch.set_num_threads(4)
    tok, model, pool = _shared(quiet=quiet)
    if not quiet:
        print(f"### {title}", flush=True)
    t_start = time.time()
    failures, near_ties = [], []
    recs_by_probe, hidden_by_probe = {}, {}
    for fname in stages:
        rows = load_stage(fname)
        _verify_stage_exact(tok, model, rows, fname, recs_by_probe,
                            failures, near_ties, quiet=quiet)
    recreation = REC.Recreation(title, intro=intro,
                                open_pieces=open_pieces,
                                scope_lines=[
        "Every probe present in the stage records listed below, in "
        "record order, controls in the same form as the result; no "
        "probe or control outside the records was run or invented.",
        "Stage records: " + ", ".join(stages) + ".",
        "Every task-lobe token (the exact final user message) and "
        "every reply token, in order, with its three closest library "
        "tokens at layers 7/14/21/27, raw beside pc64 (pool mean and "
        "top-64 shared directions removed). The system message is "
        "shown verbatim in the exact rendered prompt; its tokens are "
        "not given neighbour rows in this scope.",
        "Neighbour rows read the committed record reply state, the "
        "same states the CHECK rows have always read. Each reply is "
        "also regenerated in this rerun and graded; where the "
        "generated reply differs from the record, both exact replies "
        "are shown and the divergence is named.",
        "Told to the model, asked, reply and grading in words are "
        "shown for every probe, with the full rendered prompt "
        "folded under each one. Run details and counts are at "
        "the end.",
        "Target neighbourhood: offsets -2, -1, 0, +1, +2 around "
        "each target token named in the result-at-a-glance rows, "
        "nearest three at every layer, raw beside pc64; whitespace "
        "tokens identified by symbol, id and exact piece, and the "
        "library matched token identified by id and piece.",
    ])
    for target in targets:
        recreation.add_target(
            target["probe"], target["token"],
            occurrence=target.get("occurrence", 0),
            layer=target.get("layer", 21),
            setting=target.get("setting", "pc64"),
            glance=target.get("glance", True))
    # neighbour-check hidden states: single forward per checked probe
    for chk in checks:
        key = (chk["stage"], chk["probe"])
        if key in hidden_by_probe:
            continue
        row, rec = recs_by_probe[key]
        # Headline neighbour rows read the RECORD reply state (the
        # evidence in the tables); generated-reply divergence, if any,
        # is classified above (near-tie vs differs, R-197).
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
        rank = chk.get("rank", 1)
        label = (f"{probe} reply {chk['token']} "
                 f"L{chk['layer']}-{chk['setting']} rank{rank} ({fname})")
        record = f"{chk['topic']} {chk['cos']:.4f}"
        if occ >= len(positions):
            failures.append(f"{probe} token {chk['token']!r} absent")
            recreation.add_check(label, record, "token absent", False)
            if not quiet:
                print(f"CHECK {probe} {chk['token']}: token absent, DIFFERENT")
            continue
        p = positions[occ]
        layer, setting = chk["layer"], chk["setting"]
        nb = R.neighbours(pool, hidden[layer][p], layer, setting)
        topic, cos = nb[rank - 1][1]["label"], round(nb[rank - 1][0], 4)
        ok = topic == chk["topic"] and cos == chk["cos"]
        recreation.add_check(label, record, f"{topic} {cos:.4f}", ok)
        if not quiet:
            print(f"CHECK {probe} reply {chk['token']} L{layer}-{setting} "
                  f"rank{rank}: {topic} {cos:.4f}; record {chk['topic']} "
                  f"{chk['cos']:.4f}; match={ok}")
            print(f"  neighbours: {R.format_neighbours(tok, nb)}")
        if not ok:
            failures.append(f"{probe} {chk['token']} L{layer}-{setting} row "
                            f"DIFFERENT: {topic} {cos:.4f} vs record "
                            f"{chk['topic']} {chk['cos']:.4f}")
    counts_line = None
    if counts is not None:
        label, ok, detail = counts(
            {probe: rec for (_f, probe), (_r, rec) in recs_by_probe.items()},
            {probe: row for (_f, probe), (row, _c) in recs_by_probe.items()})
        counts_line = f"{label}: {detail}; match={ok}"
        if not checks and not targets:
            # No CHECK rows and no explicit targets, so the summary
            # table is the counts and verdict (the verdict itself is
            # in the run details). With explicit targets (limits)
            # the glance is the target rows, as on the committed
            # page, and the counts stay in the footnote.
            m = re.search(r"\(record ([^)]*)\)", detail)
            recreation.add_summary_row(
                f"counts {label}",
                f"record {m.group(1)}" if m else "record counts",
                detail, ok)
        if not quiet:
            print(f"COUNTS {label}: {detail}; match={ok}")
        if not ok:
            failures.append(f"counts DIFFERENT: {label}: {detail}")
    recreation.counts_lines = (
        [counts_line] if counts_line else
        ["No counts check in this runner; the per-probe grading above "
         "is the grading, and no count is invented for the footnote."])
    if checks_only:
        print("\nCounts footnote: n=1 per condition, exploratory; rows are the evidence.")
        print(REC.checks_only_note(out_dir) if out_dir else
              "checks-only: RECREATION.md not written")
        print(f"wall time: {time.time() - t_start:.1f}s")
        return finish(failures, near_ties,
                      "headline rows to 4 dp, counts equal")
    recreation.control_notes = REC.control_notes(
        [(fname, row["probe"], row["messages"][-1]["content"])
         for (fname, _probe), (row, _gen) in recs_by_probe.items()])
    for (fname, _probe), (row, gen) in recs_by_probe.items():
        _add_probe_section(recreation, tok, model, pool, fname, row, gen,
                           hidden_by_probe, grading_plural)
    verdict = REC.verdict_of(failures, near_ties)
    path = recreation.write(
        out_dir, verdict, failures, near_ties,
        versions=REC.package_versions(),
        model_line=f"{R.MODEL}, int8 (weight-only int8 linears, fp32 "
                   f"embedding/head/norms, bf16 dequantize compute), "
                   f"greedy, chat-template date pinned to "
                   f"{R.RECORD_DATE}")
    print(REC.terminal_summary(title, recreation, path))
    print(f"wall time: {time.time() - t_start:.1f}s")
    return finish(failures, near_ties,
                  "headline rows to 4 dp, counts equal")
