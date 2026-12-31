#!/usr/bin/env python3
"""The fed ids begin with exactly one <|begin_of_text|>, or raise.

Pure standard library: torch is stubbed before rtrm_runner is
imported, so this runs anywhere:
python3 -m unittest test_start_token -v (in this folder)."""
import os
import sys
import types
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

try:
    import torch  # noqa: F401
except ImportError:
    stub = types.ModuleType("torch")
    stub.nn = types.SimpleNamespace(Module=object)
    stub.nn.functional = types.SimpleNamespace()
    sys.modules["torch"] = stub
    sys.modules["torch.nn"] = stub.nn
    sys.modules["torch.nn.functional"] = stub.nn.functional

import rtrm_runner as R


class FakeTok:
    """Returns preset ids; records how it was called."""

    def __init__(self, ids):
        self.ids = ids
        self.calls = []

    def __call__(self, text, add_special_tokens=True):
        self.calls.append(add_special_tokens)
        return {"input_ids": list(self.ids)}


class OneStartToken(unittest.TestCase):
    def test_single_start_token_passes(self):
        ids = [128000, 128006, 9125]
        self.assertEqual(R.assert_one_start_token(ids), ids)
        tok = FakeTok(ids)
        self.assertEqual(R.prompt_ids(tok, "rendered"), ids)
        # rendered chat text is tokenized as shown, nothing added
        self.assertEqual(tok.calls, [False])

    def test_two_start_tokens_raise(self):
        with self.assertRaises(ValueError):
            R.assert_one_start_token([128000, 128000, 128006])
        tok = FakeTok([128000, 128000, 128006])
        with self.assertRaises(ValueError):
            R.prompt_ids(tok, "rendered")
        with self.assertRaises(ValueError):
            R.library_ids(tok, "A plain sentence.")

    def test_no_start_token_raises(self):
        with self.assertRaises(ValueError):
            R.assert_one_start_token([128006, 9125])
        with self.assertRaises(ValueError):
            R.assert_one_start_token([])

    def test_readout_raises_before_model(self):
        class ExplodingModel:
            def __call__(self, *a, **k):
                raise AssertionError("model must not be touched")
        with self.assertRaises(ValueError):
            R.hidden_states(ExplodingModel(),
                            [128000, 128000, 128006])


if __name__ == "__main__":
    unittest.main()
