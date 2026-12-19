#!/usr/bin/env python3
"""R-136 PCA zoom dial, blinded Part 1 (task line + decode row only).

Agreed F-132/R-136: L27 k=0raw,0c,1,2,4,8,16,32,64,128,256;
L21 k=0raw,0c,64,256. 0raw = uncentred raw cosine; 0c = pool-mean
centred, nothing removed; k>0 centred, top-k pool PCs removed,
renormalised. One pca_lowrank basis per layer (q=256, seed 20261214),
k sliced from it (nested). Same 1,080-sentence library pool, every
token position, batch 16, as phase_qwen_plain_mapping.py. No new
generation: saved prompt token ids from step-2 records, single
forwards (as the step-2 recreation forwards were single).

Modes:
  --pilot        684-true only: timing, Part-1 file size, pc64 sanity
                 gate vs committed step-2 SHORT table (final task
                 token, L21-pc64 and L27-pc64 neighbour pieces).
                 Writes recreation_plain_zoom/PILOT_684_true.txt
                 (unblinded pilot, labelled) + PILOT_GATE.json.
                 Exit 3 if gate fails: stop, do not run priority 12.
  --priority12   codes 684,261,447,150 x true/shuffled/none, blinded
                 Part 1 files PART1_<code>_<A|B|C>.txt (task line +
                 decode row tokens only, no reply, no context label,
                 no assigned/hidden word in header). Blinding key is
                 written OUTSIDE the repo (path from env R136_KEY,
                 default /tmp/r136_blinding_key.json) for Part 2.
"""
import gc, json, os, random, sys, time

HERE = os.path.dirname(os.path.abspath(__file__))
RECORDS = os.path.join(HERE, "phase_qwen_plain_mapping_step2_records.jsonl")
OUTDIR = os.path.join(HERE, "recreation_plain_zoom")
SEED = 20261214
SETTINGS = [(27, "0raw"), (27, "0c"), (27, 1), (27, 2), (27, 4), (27, 8),
            (27, 16), (27, 32), (27, 64), (27, 128), (27, 256),
            (21, "0raw"), (21, "0c"), (21, 64), (21, 256)]
PRIORITY_CODES = ["684", "261", "447", "150"]


def sname(L, k):
    return f"L{L}-k{k}"


def load_library():
    libdir = os.path.join(HERE, "..", "..", "library")
    sents = []
    for fn in sorted(os.listdir(libdir)):
        if fn.endswith(".jsonl"):
            for line in open(os.path.join(libdir, fn)):
                r = json.loads(line)
                if r.get("text"):
                    sents.append((r.get("topic", "?"), r["text"]))
                for s in r.get("sentences", []):
                    sents.append((r.get("topic", "?"), s))
    assert len(sents) == 1080, len(sents)
    return sents


def load_records():
    recs = [json.loads(l) for l in open(RECORDS)]
    assert len(recs) == 36
    return recs


if "--verify" in sys.argv:
    recs = load_records()
    lamp = [r for r in recs if r["probe_id"] == "PLAIN2-T-c-true-lamp"][0]
    print("VERIFY PASS settings", [sname(L, k) for L, k in SETTINGS])
    print("task exact:", repr(lamp["task_line"]))
    print("priority probes:",
          [(r["code"], r["context"]) for r in recs
           if r["code"] in PRIORITY_CODES])
    sys.exit(0)


def main():
    mode = "--pilot" if "--pilot" in sys.argv else "--priority12"
    import torch as T
    from transformers import AutoModelForCausalLM, AutoTokenizer
    T.set_num_threads(os.cpu_count() or 4)
    t0 = time.time()
    recs_all = load_records()
    if mode == "--pilot":
        recs = [r for r in recs_all
                if r["probe_id"] == "PLAIN2-T-c-true-lamp"]
    else:
        recs = [r for r in recs_all if r["code"] in PRIORITY_CODES]
        assert len(recs) == 12, len(recs)
    name = "Qwen/Qwen2.5-1.5B-Instruct"
    tok = AutoTokenizer.from_pretrained(name, local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(
        name, dtype=T.bfloat16, use_safetensors=True,
        local_files_only=True, low_cpu_mem_usage=True).eval()
    print(f"loaded {time.time()-t0:.0f}s mode={mode}", flush=True)

    # Selected positions per record: decode-row tokens + task-line tokens.
    def selected(r):
        prompt = r["rendered_prompt_exact"]
        enc = tok(prompt, return_offsets_mapping=True)
        offs = enc["offset_mapping"]
        assert len(offs) == len(r["prompt_token_ids"]), (
            len(offs), len(r["prompt_token_ids"]))
        def span(text, start=0):
            i = prompt.find(text, start)
            if i < 0:
                return []
            return [j for j, (a, b) in enumerate(offs)
                    if a < i + len(text) and b > i]
        task = span(r["task_line"])
        row = []
        if r["context"] != "none":
            # decode row is the second occurrence of "<code> -> <word>"
            row_text = f"{r['code']} -> {r['assigned_word']}"
            # forward rows are "<word> -> <code>", so "<code> -> <word>"
            # occurs exactly once: the decode row.
            assert prompt.count(row_text) == 1, (r["probe_id"], row_text)
            row = span(row_text)
            assert row, (r["probe_id"], row_text)
        return row, task

    # Single forwards, prompt only (Part 1 has no reply region).
    probe_hidden = {21: [], 27: []}
    sels = []
    for r in recs:
        sels.append(selected(r))
        with T.no_grad():
            out = model(T.tensor([r["prompt_token_ids"]]),
                        output_hidden_states=True)
        for L in (21, 27):
            probe_hidden[L].append(out.hidden_states[L][0].cpu().clone())
        del out
        print(f"probe {r['probe_id']} {time.time()-t0:.0f}s", flush=True)

    # Library pool, identical construction to step 2. Cached bf16 in
    # /tmp so pilot and priority-12 share one rebuild (disclosed;
    # cache is derived data, rebuilt from the same library/model).
    cache = "/tmp/qwen_r136_pool_cache.pt"
    if os.path.exists(cache):
        blob = T.load(cache)
        meta = blob["meta"]; pool = {21: blob["pool21"], 27: blob["pool27"]}
        print(f"pool cache loaded positions={len(meta)} "
              f"{time.time()-t0:.0f}s", flush=True)
        sents = []
    else:
        sents = load_library(); meta = []; pool = {21: [], 27: []}
    B = 16
    for i in range(0, len(sents), B):
        batch = sents[i:i + B]
        enc = tok([t for _, t in batch], return_tensors="pt", padding=True)
        with T.no_grad():
            out = model(**enc, output_hidden_states=True)
        for j, (label, text) in enumerate(batch):
            ids = tok(text)["input_ids"]
            for pos in range(len(ids)):
                meta.append(dict(label=label, pos=pos, ids=ids, text=text))
                for L in (21, 27):
                    pool[L].append(out.hidden_states[L][j, pos].cpu().clone())
        del out, enc
        if (i // B) % 5 == 0:
            print(f"pool {i+len(batch)}/1080 {time.time()-t0:.0f}s",
                  flush=True)
    if sents:
        T.save(dict(meta=meta,
                    pool21=T.stack(pool[21]).bfloat16(),
                    pool27=T.stack(pool[27]).bfloat16()), cache)
        pool = {21: T.stack(pool[21]).bfloat16(),
                27: T.stack(pool[27]).bfloat16()}
        print(f"pool cache saved {cache}", flush=True)
    print(f"pool done positions={len(meta)} {time.time()-t0:.0f}s",
          flush=True)
    del model; gc.collect()

    def bracket(m):
        ids, q = m["ids"], m["pos"]
        return (tok.decode(ids[:q]) + "[" + tok.decode([ids[q]]) + "]"
                + tok.decode(ids[q + 1:]))

    def piece(m):
        return tok.decode([m["ids"][m["pos"]]])

    def norm(y):
        return y / y.norm(dim=1, keepdim=True).clamp(min=1e-9)

    # cells[(L,k)][rec_idx][pos] = [(pool_idx, cosine)]*3, selected only
    cells = {}; var_removed = {}; resid_norm = {}
    for L in (27, 21):
        P = pool[L].float(); del pool[L]; gc.collect()
        mu = P.mean(0, keepdim=True); centered = P - mu
        T.manual_seed(SEED)
        _, S, V = T.pca_lowrank(centered, q=256)
        total_var = float((centered ** 2).sum())
        base_norm = float(centered.norm(dim=1).mean())
        for (l2, k) in [s for s in SETTINGS if s[0] == L]:
            if k == "0raw":
                pool_y = norm(P)
                qs = [norm(h.float()) for h in probe_hidden[L]]
                var_removed[sname(L, k)] = 0.0
                resid_norm[sname(L, k)] = float(P.norm(dim=1).mean())
            elif k == "0c":
                pool_y = norm(centered)
                qs = [norm(h.float() - mu) for h in probe_hidden[L]]
                var_removed[sname(L, k)] = 0.0
                resid_norm[sname(L, k)] = base_norm
            else:
                Vk = V[:, :k]
                resid = centered - (centered @ Vk) @ Vk.T
                pool_y = norm(resid)
                qs = []
                for h in probe_hidden[L]:
                    c = h.float() - mu
                    qs.append(norm(c - (c @ Vk) @ Vk.T))
                var_removed[sname(L, k)] = float((S[:k] ** 2).sum()) / total_var
                resid_norm[sname(L, k)] = float(resid.norm(dim=1).mean())
                del resid
            per = []
            for ri, qy in enumerate(qs):
                row_pos, task_pos = sels[ri]
                want = sorted(set(row_pos + task_pos))
                sims = qy[want] @ pool_y.T
                vals, idx = T.topk(sims, 3, dim=1)
                per.append({pos: [(int(i), float(v)) for v, i in
                                  zip(vr, ir)]
                            for pos, vr, ir in zip(
                                want, vals.tolist(), idx.tolist())})
            cells[(L, k)] = per
            print(f"{sname(L,k)} done var_removed="
                  f"{var_removed[sname(L,k)]:.4f} {time.time()-t0:.0f}s",
                  flush=True)
            del pool_y, qs; gc.collect()
        del P, centered, V; gc.collect()

    os.makedirs(OUTDIR, exist_ok=True)

    def render(r, ri, title, header_lines):
        row_pos, task_pos = sels[ri]
        lines = [title] + header_lines + [
            "model=Qwen/Qwen2.5-1.5B-Instruct CPU bf16; no new generation; "
            "saved prompt token ids reused; single forward, prompt only",
            f"pool=1080 library sentences, {len(meta)} token positions; "
            f"one pca_lowrank basis per layer q=256 seed {SEED}, k sliced; "
            "0raw uncentred, 0c centred nothing removed, k>0 centred "
            "top-k PCs removed renormalised; cosine; matched library "
            "token in [brackets] in its whole sentence",
            "settings: " + " | ".join(sname(L, k) for L, k in SETTINGS),
            "variance_removed: " + " ".join(
                f"{sname(L,k)}={var_removed[sname(L,k)]:.4f}"
                for L, k in SETTINGS),
            "mean_residual_norm: " + " ".join(
                f"{sname(L,k)}={resid_norm[sname(L,k)]:.3f}"
                for L, k in SETTINGS),
            f"task line exact: {r['task_line']!r}",
            "",
        ]
        for region, positions in (("DECODE ROW", row_pos),
                                  ("TASK LINE", task_pos)):
            lines.append(f"== {region} ==")
            if not positions:
                lines.append("(absent: no mapping in this context)")
            for pos in positions:
                lines.append(
                    f"pos {pos} token={tok.decode([r['prompt_token_ids'][pos]])!r} "
                    f"token_id={r['prompt_token_ids'][pos]}")
                for L, k in SETTINGS:
                    for rank, (pi, cos) in enumerate(
                            cells[(L, k)][ri][pos], 1):
                        m = meta[pi]
                        lines.append(
                            f"  {sname(L,k)} #{rank} [{piece(m)}] {m['label']} "
                            f"cosine={cos:.4f} distance={1-cos:.4f} "
                            f"{bracket(m)}")
            lines.append("")
        return "\n".join(lines) + "\n"

    if mode == "--pilot":
        r = recs[0]
        text = render(r, 0,
                      "PILOT (unblinded, R-136 gate) 684 true context",
                      [f"probe={r['probe_id']} context={r['context']} "
                       f"code={r['code']} assigned={r['assigned_word']}",
                       f"exact reply (not in Part 1 scope): "
                       f"{r['response_exact']!r}"])
        path = os.path.join(OUTDIR, "PILOT_684_true.txt")
        open(path, "w").write(text)
        # pc64 sanity gate vs committed step-2 SHORT table, final task token
        short_path = os.path.join(
            HERE, "recreation_plain_step2",
            "SHORT_PLAIN2-T-c-true-lamp.txt")
        committed = {}
        last_piece = None
        for line in open(short_path):
            for lab in ("L21-pc64", "L27-pc64"):
                if f" {lab}: " in line:
                    p, rest = line.split(f" {lab}: ", 1)
                    committed.setdefault(lab, []).append(
                        (p, [x.strip().strip("[]")
                             for x in rest.strip().split(" | ")]))
        final_pos = sels[0][1][-1]
        gate = {}
        for L in (21, 27):
            got = [piece(meta[pi]).strip()
                   for pi, _ in cells[(L, 64)][0][final_pos]]
            want = committed[f"L{L}-pc64"][-1][1]
            gate[f"L{L}-pc64"] = dict(got=got, committed=want,
                                      match=(got == want))
        ok = all(g["match"] for g in gate.values())
        report = dict(mode="pilot", probe=r["probe_id"],
                      seconds=round(time.time() - t0, 1),
                      pilot_file_bytes=os.path.getsize(path),
                      pilot_file_lines=text.count("\n"),
                      pool_positions=len(meta), gate=gate, gate_pass=ok,
                      variance_removed=var_removed,
                      mean_residual_norm=resid_norm)
        open(os.path.join(OUTDIR, "PILOT_GATE.json"), "w").write(
            json.dumps(report, indent=1) + "\n")
        print(json.dumps(report, indent=1), flush=True)
        if not ok:
            print("GATE FAIL: pc64 neighbours differ from committed "
                  "step-2 table. STOP; priority 12 not run.", flush=True)
            sys.exit(3)
        print("GATE PASS", flush=True)
        return

    # priority 12, blinded Part 1
    rng = random.Random()
    key = {}
    by_code = {}
    for ri, r in enumerate(recs):
        by_code.setdefault(r["code"], []).append(ri)
    for code, ris in by_code.items():
        labels = ["A", "B", "C"]; rng.shuffle(labels)
        for lab, ri in zip(labels, ris):
            r = recs[ri]
            key[f"{code}_{lab}"] = dict(context=r["context"],
                                        probe_id=r["probe_id"],
                                        assigned_word=r["assigned_word"])
            text = render(
                r, ri,
                f"PART 1 BLINDED code={code} label={lab} "
                "(task line + decode row only; reply withheld for Part 2)",
                ["context label withheld (A/B/C); reading and frozen "
                 "k-sequence to be committed before Part 2 unblinding"])
            fn = os.path.join(OUTDIR, f"PART1_{code}_{lab}.txt")
            open(fn, "w").write(text)
            print(f"wrote {fn} {os.path.getsize(fn)} bytes", flush=True)
    key_path = os.environ.get("R136_KEY", "/tmp/r136_blinding_key.json")
    open(key_path, "w").write(json.dumps(key, indent=1) + "\n")
    print(f"key written outside repo: {key_path}", flush=True)
    print(f"done {time.time()-t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
