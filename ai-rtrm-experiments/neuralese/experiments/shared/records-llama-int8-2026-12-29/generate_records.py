#!/usr/bin/env python3
"""Generate the 2026-12-29 Llama records.

Same probes, same messages, same greedy batch chunking and same
max_new_tokens as the archived records in
../../../archive/records-llama-int8/, run through the shared runner
engine in ../runner-engine/. Each stage file keeps its name and
schema; prompt_token_ids, response_token_ids and response_exact
come from this run. The rendered prompt text is asserted identical
to the archived record for every probe.

Run: python3 generate_records.py [stage-file ...]
With no arguments, every stage file is generated in one process.
"""
import json
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "runner-engine"))
import torch
from transformers import AutoTokenizer

import rtrm_runner as R
import verify_common as V

ARCHIVE = os.path.join(HERE, "..", "..", "..", "archive",
                       "records-llama-int8")


def main(argv):
    torch.set_num_threads(4)
    tok = AutoTokenizer.from_pretrained(R.MODEL)
    print("loading int8", flush=True)
    model = R.load_int8()
    stages = argv or sorted(
        f for f in os.listdir(ARCHIVE) if f.endswith(".jsonl"))
    for fname in stages:
        with open(os.path.join(ARCHIVE, fname)) as f:
            rows = [json.loads(line) for line in f if line.strip()]
        out_rows = [None] * len(rows)
        t0 = time.time()
        for idxs in V._chunks(fname, len(rows)):
            chunk = [rows[i] for i in idxs]
            max_new = chunk[0]["max_new_tokens"]
            assert all(r["max_new_tokens"] == max_new
                       for r in chunk), fname
            gen = R.generate_greedy(
                model, tok,
                [(r["probe"], r["messages"]) for r in chunk],
                max_new=max_new)
            for i, row, g in zip(idxs, chunk, gen):
                assert g["rendered_prompt_exact"] == \
                    row["rendered_prompt_exact"], row["probe"]
                R.assert_one_start_token(g["prompt_token_ids"],
                                         row["probe"])
                new = dict(row)
                new["prompt_token_ids"] = g["prompt_token_ids"]
                new["response_token_ids"] = g["response_token_ids"]
                new["response_exact"] = g["response_exact"]
                out_rows[i] = new
                print(f"[{fname}] {row['probe']}: "
                      f"prompt {len(g['prompt_token_ids'])} tokens; "
                      f"exact reply: {g['response_exact']!r}",
                      flush=True)
        path = os.path.join(HERE, fname)
        with open(path + ".tmp", "w") as f:
            for row in out_rows:
                f.write(json.dumps(row) + "\n")
        os.replace(path + ".tmp", path)
        print(f"[{fname}] wrote {len(out_rows)} records, "
              f"wall={time.time() - t0:.1f}s", flush=True)
    print("GENERATE RECORDS DONE", flush=True)


if __name__ == "__main__":
    main(sys.argv[1:])
