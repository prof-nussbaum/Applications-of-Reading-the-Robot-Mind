"""Tests for readme_quote_check.py. Run: python3 test_readme_quote_check.py

Builds a minimal fake repository holding every covered README and source,
then corrupts quotes in it. The real tree is checked by check_repo.py [4].
"""
import json
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import readme_quote_check as qc

EXP01 = f"{qc.EXP}/01-secret-code-story/README.md"


def build_tree(root):
    """Every covered README quotes 0.1993; every source carries it."""
    for readme, sources in qc.TARGETS.items():
        p = root / readme
        p.parent.mkdir(parents=True, exist_ok=True)
        # A README with no declared source (the neuralese index) may quote
        # only the library size; giving it a data quote must fail, so the
        # clean tree does not.
        data = "parrot · 0.1993, kept in 8 of 12, ranks 311.\n" if sources else ""
        p.write_text(data +
                     "Library: 2 plain sentences about 1 everyday topics.\n"
                     "Llama-3.2-3B, layer 21 of 28, layers 21/27, code 001/002,\n"
                     "k=1/4/16/64/256, 7.8 GiB, 5.35 to 5.84 GB, arXiv:2303.08112,\n"
                     "29 December 2026, stage 12, experiment 01.\n")
        for src in sources:
            s = root / src
            s.parent.mkdir(parents=True, exist_ok=True)
            s.write_text("## The result at a glance\n"
                         "| Closest library moment to `001` | parrot 0.1993 | kept 8/12 |\n"
                         "| table 0.2155 |\n"
                         "parrot rank 311\n"
                         "## Counts (footnote)\n- kept 8/12\n")
    lib = root / qc.EXP / "shared" / "library"
    lib.mkdir(parents=True, exist_ok=True)
    (lib / "library_batch1.jsonl").write_text(
        json.dumps({"topic": "parrot", "text": "a"}) + "\n" +
        json.dumps({"topic": "parrot", "text": "b"}) + "\n")


class QuoteCheckTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        build_tree(self.root)

    def tearDown(self):
        self.tmp.cleanup()

    def corrupt(self, readme, old, new):
        p = self.root / readme
        p.write_text(p.read_text().replace(old, new, 1))

    def test_clean_tree_passes_and_settings_are_not_quotes(self):
        checked, failures, _ = qc.check(self.root)
        self.assertEqual(failures, [])
        # 5 quotes per sourced README (decimal, fraction, rank, 2 library
        # counts), 2 for the source-less index; the settings/identifiers
        # line extracts nothing.
        self.assertEqual(checked, 5 * (len(qc.TARGETS) - 1) + 2)

    def test_corrupted_decimal_fails_loudly(self):
        self.corrupt(EXP01, "0.1993", "0.1994")
        _, failures, _ = qc.check(self.root)
        self.assertEqual(len(failures), 1)
        self.assertIn(EXP01 + ":1", failures[0])
        self.assertIn("'0.1994'", failures[0])

    def test_swapped_topic_beside_correct_cosine_fails(self):
        # 0.2155 exists in the source, but beside table, not parrot (R-231).
        self.corrupt(EXP01, "parrot · 0.1993", "parrot · 0.2155")
        _, failures, _ = qc.check(self.root)
        self.assertEqual(len(failures), 1)
        self.assertIn("'0.2155'", failures[0])

    def test_corrupted_fraction_fails(self):
        self.corrupt(EXP01, "8 of 12", "9 of 12")
        _, failures, _ = qc.check(self.root)
        self.assertEqual(len(failures), 1)
        self.assertIn("'9 of 12'", failures[0])

    def test_corrupted_rank_fails(self):
        self.corrupt(EXP01, "ranks 311", "ranks 312")
        _, failures, _ = qc.check(self.root)
        self.assertEqual(len(failures), 1)
        self.assertIn("'ranks 312'", failures[0])

    def test_corrupted_library_count_fails(self):
        self.corrupt(EXP01, "2 plain sentences", "3 plain sentences")
        _, failures, _ = qc.check(self.root)
        self.assertEqual(len(failures), 1)
        self.assertIn("'3 plain sentences'", failures[0])

    def test_quote_in_rows_part_verifies_and_mutation_fails(self):
        # R-234: rows live in RECREATION_rows_<probe>.md parts; a quote
        # found only there verifies, topic on the same line still required.
        src = self.root / qc.TARGETS[EXP01][0]
        part = src.parent / "RECREATION_rows_true.md"
        part.write_text("| L21 | **parrot** 0.3408 |\n")
        self.corrupt(EXP01, "0.1993", "0.3408")
        _, failures, _ = qc.check(self.root)
        self.assertEqual(failures, [])
        self.corrupt(EXP01, "0.3408", "0.3409")
        _, failures, _ = qc.check(self.root)
        self.assertEqual(len(failures), 1)
        self.assertIn("'0.3409'", failures[0])

    def test_top1_matches_closest_label_top2_fails(self):
        # R-234: glance label spells top-1 as "Closest library moment".
        self.corrupt(EXP01, "ranks 311", "top-1")
        _, failures, _ = qc.check(self.root)
        self.assertEqual(failures, [])
        self.corrupt(EXP01, "top-1", "top-2")
        _, failures, _ = qc.check(self.root)
        self.assertEqual(len(failures), 1)
        self.assertIn("'top-2'", failures[0])

    def test_prompt_heading_does_not_verify_a_count(self):
        # R-235: "Prompt 9 of 12" navigation text in a RECREATION source
        # must not verify a quoted count; fractions check the Counts
        # footnote only.
        src = self.root / qc.TARGETS[EXP01][0]
        src.write_text("## Prompt 9 of 12: story\n" + src.read_text())
        part = src.parent / "RECREATION_rows_true.md"
        part.write_text("## Prompt 10 of 12: story\n")
        self.corrupt(EXP01, "8 of 12", "9 of 12")
        _, failures, _ = qc.check(self.root)
        self.assertEqual(len(failures), 1)
        self.assertIn("'9 of 12'", failures[0])

    def test_other_neighbour_in_same_row_does_not_verify(self):
        # R-235: a row holds six neighbours; "parrot 0.1678" must not
        # verify from a row reading "**parrot** 0.1665 ... **table**
        # 0.1678". Topic and value must be adjacent, one neighbour.
        src = self.root / qc.TARGETS[EXP01][0]
        part = src.parent / "RECREATION_rows_true.md"
        part.write_text("| L21 | **parrot** 0.1665<br>**table** 0.1678 |\n")
        self.corrupt(EXP01, "0.1993", "0.1678")
        _, failures, _ = qc.check(self.root)
        self.assertEqual(len(failures), 1)
        self.assertIn("'0.1678'", failures[0])

    def test_missing_source_fails_not_skips(self):
        (self.root / qc.TARGETS[EXP01][0]).unlink()
        _, failures, _ = qc.check(self.root)
        self.assertTrue(any("declared source is missing" in f for f in failures))


if __name__ == "__main__":
    unittest.main(verbosity=2)
