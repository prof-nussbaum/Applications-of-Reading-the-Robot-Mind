#!/usr/bin/env python3
"""Mode tests for verify_common.run_experiment without torch or a model.

torch, transformers and rtrm_runner are stubbed with fakes before
verify_common is imported, so this runs anywhere:
python3 -m unittest test_verify_common_modes -v (in this folder).
It proves the R-226 mode contract -- default show-all writes
RECREATION.md (reader-first layout: result at a glance,
told/asked/reply, every task and reply token folded,
control-not-run line) with a terminal summary only; --checks-only
prints the picked checks and writes nothing; verdicts and exit codes
are preserved, including DIFFERS writing its evidence file before
exiting 1. It does not prove anything about the real model rows."""
import contextlib
import io
import json
import os
import pathlib
import re
import sys
import tempfile
import types
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

_TMP = tempfile.mkdtemp(prefix="rtrm-mode-test-")
_RECORDS = os.path.join(_TMP, "records-llama-int8-2026-12-29")
os.makedirs(_RECORDS)


class FakeTok:
    eos_token_id = 0
    pad_token_id = 0

    def __init__(self):
        self.pieces = {0: "<eos>"}
        self.ids = {"<eos>": 0}

    def _id(self, piece):
        if piece not in self.ids:
            self.ids[piece] = len(self.ids)
            self.pieces[self.ids[piece]] = piece
        return self.ids[piece]

    def __call__(self, text, return_offsets_mapping=False,
                 add_special_tokens=True):
        ids, offsets = [], []
        for m in re.finditer(r"\S+|\s+", text):
            ids.append(self._id(m.group(0)))
            offsets.append((m.start(), m.end()))
        out = {"input_ids": ids}
        if return_offsets_mapping:
            out["offset_mapping"] = offsets
        return out

    def decode(self, ids):
        return "".join(self.pieces[i] for i in ids)


TOK = FakeTok()
TASK = "Tell me a one sentence story about 001 and 004."
SYSTEMS = {
    "true": "You are a secret agent. 001 - Parrot, 004 - Chair.",
    "shuffled": "You are a secret agent. 001 - Table, 004 - Labrador.",
    "none": "You are a secret agent.",
}
REPLIES = {
    "true": "001 perched on 004 .",
    "shuffled": "001 sat near 004 .",
    "none": "001 and 004 waited .",
}


def rendered(system):
    return f"<|system|>\n{system}<|user|>\n{TASK}<|assistant|>\n"


def write_stage(fname, conditions):
    rows = []
    for name in conditions:
        prompt = rendered(SYSTEMS[name])
        rows.append(dict(
            probe=f"story-001-004-{name}",
            messages=[{"role": "system", "content": SYSTEMS[name]},
                      {"role": "user", "content": TASK}],
            rendered_prompt_exact=prompt,
            prompt_token_ids=TOK(prompt)["input_ids"],
            response_exact=REPLIES[name],
            response_token_ids=TOK(REPLIES[name])["input_ids"] + [0],
            max_new_tokens=40))
    with open(os.path.join(_RECORDS, fname), "w") as f:
        for row in rows:
            f.write(json.dumps(row) + "\n")
    return rows


# --- stubs, installed before verify_common imports them -------------------
torch_stub = types.ModuleType("torch")
torch_stub.set_num_threads = lambda n: None
torch_stub.no_grad = contextlib.nullcontext
sys.modules["torch"] = torch_stub

transformers_stub = types.ModuleType("transformers")
transformers_stub.AutoTokenizer = object
sys.modules["transformers"] = transformers_stub

R = types.ModuleType("rtrm_runner")
R.SHARED = _TMP
R.MODEL = "fake-model"
R.RECORD_DATE = "18 Dec 2026"
R.LAYERS = [7, 14, 21, 27]
class FakeStates(list):
    """List of per-position states; indexable by a position list,
    like the tensor rows the real hidden_states returns."""
    def __getitem__(self, key):
        if isinstance(key, list):
            return [self[p] for p in key]
        return super().__getitem__(key)


R.hidden_states = lambda model, ids: {
    layer: FakeStates(float(p) for p in range(len(ids)))
    for layer in R.LAYERS + [28]}


def fake_neighbours(pool, qvec, layer, setting, topk=3):
    return [(0.1993 - 0.01 * i,
             {"label": "parrot", "text": "a parrot often sits"})
            for i in range(topk)]


R.neighbours = fake_neighbours
R.neighbours_batch = lambda pool, qvecs, layer, setting, topk=3: [
    fake_neighbours(pool, q, layer, setting, topk) for q in qvecs]
R.left_fragment = lambda tok, m: "a parrot often[ sits]"
R.topic_where = lambda tok, m: "topic before matched token"
R.format_neighbours = lambda tok, nb: " | ".join(
    f"{v:.4f} {m['label']}" for v, m in nb)


def fake_generate(model, tok, items, max_new=40):
    recs = []
    for name, msgs in items:
        system = msgs[0]["content"]
        cond = next(k for k, v in SYSTEMS.items() if v == system)
        prompt = rendered(system)
        recs.append(dict(
            probe=name, messages=msgs, rendered_prompt_exact=prompt,
            prompt_token_ids=TOK(prompt)["input_ids"],
            response_token_ids=TOK(REPLIES[cond])["input_ids"] + [0],
            response_exact=REPLIES[cond]))
    return recs


R.generate_greedy = fake_generate
sys.modules["rtrm_runner"] = R

import verify_common as V  # noqa: E402

V._shared = lambda quiet=False: (TOK, object(), object())

CHECKS = [dict(stage="stage.jsonl", probe="story-001-004-true",
               token="001", layer=21, setting="pc64",
               topic="parrot", cos=0.1993)]


class Modes(unittest.TestCase):
    def setUp(self):
        write_stage("stage.jsonl", ["true", "shuffled", "none"])
        self.out = tempfile.mkdtemp(prefix="rtrm-exp-")

    def run_exp(self, checks_only, checks=CHECKS):
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            try:
                verdict = V.run_experiment(
                    "99 fake", ["stage.jsonl"], checks,
                    V.code_counts("99", (3, 0, 3)),
                    out_dir=self.out, checks_only=checks_only)
                code = 0
            except SystemExit as e:
                verdict, code = None, e.code
        return verdict, code, buf.getvalue()

    def test_default_writes_recreation_terminal_summary_only(self):
        verdict, code, terminal = self.run_exp(checks_only=False)
        self.assertEqual((verdict, code), ("MATCH", 0))
        path = os.path.join(self.out, "RECREATION.md")
        self.assertIn(path, terminal)
        self.assertIn("CHECK rows: 1/1", terminal)
        # terminal is summary + path only: no token rows dumped there
        self.assertNotIn("three closest", terminal)
        self.assertNotIn("exact task:", terminal)
        text = pathlib.Path(path).read_text()
        for needle in ("> Output created by running the code on a PC.",
                       "## Target neighbourhood: two tokens before, "
                       "target, two tokens after",
                       "- Machine:",
                       "- Verdict: **MATCH**",
                       "## The result at a glance",
                       "Closest library moment to `001` in the reply, "
                       "story 001 and 004, the real code list "
                       "(layer 21, pc64) | parrot 0.1993 |",
                       "## Prompt 1 of 3: story 001 and 004, "
                       "the real code list",
                       "story-001-004-shuffled", "story-001-004-none",
                       "**Asked:** " + TASK,
                       "### Word by word: the request",
                       "### Word by word: the reply",
                       "<details open><summary><b>001</b>",
                       "| Layer | raw | pc64 |",
                       "**parrot** 0.1993<br><sub>a parrot often"
                       "**[ sits]**</sub>",
                       "`001` was secretly parrot, not revealed",
                       "## Run details", "## Counts (footnote)",
                       "3 code probes"):
            self.assertIn(needle, text)
        self.assertNotIn("Control not run", text)

    def test_checks_only_writes_nothing(self):
        verdict, code, terminal = self.run_exp(checks_only=True)
        self.assertEqual((verdict, code), ("MATCH", 0))
        self.assertFalse(os.path.exists(
            os.path.join(self.out, "RECREATION.md")))
        self.assertIn("CHECK story-001-004-true reply 001 L21-pc64",
                      terminal)
        self.assertIn("checks-only: RECREATION.md not written", terminal)

    def test_missing_control_named_and_differs_still_writes(self):
        write_stage("stage.jsonl", ["true"])
        bad = [dict(CHECKS[0], topic="table", cos=0.2155)]
        verdict, code, terminal = self.run_exp(
            checks_only=False, checks=bad)
        self.assertEqual(code, 1)
        text = pathlib.Path(self.out, "RECREATION.md").read_text()
        self.assertIn("- Verdict: **DIFFERS**", text)
        self.assertIn("## Controls not run", text)
        self.assertIn("scrambled-list and no-list", text)
        self.assertIn("RESULT: DIFFERS", terminal)

    def test_limits_form_no_checks_counts_summary(self):
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            verdict = V.run_experiment(
                "limits fake", ["stage.jsonl"], [],
                V.code_counts("99", (3, 0, 3)),
                out_dir=self.out, checks_only=False)
        self.assertEqual(verdict, "MATCH")
        text = pathlib.Path(self.out, "RECREATION.md").read_text()
        self.assertIn("| Counts: 99 |", text)
        self.assertIn("CHECK rows: none", buf.getvalue())


if __name__ == "__main__":
    unittest.main()
