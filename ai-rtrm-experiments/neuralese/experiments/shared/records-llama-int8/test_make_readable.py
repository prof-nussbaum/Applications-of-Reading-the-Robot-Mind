#!/usr/bin/env python3
"""Tests for make_readable.py. Pure standard library.

Run: python3 -m unittest test_make_readable -v   (in this folder)

The core test is the R-232 equality test: strip the added header,
the added ``##`` heading markers, and all whitespace from a readable
companion, and what remains must be identical to the original
summary stripped of whitespace. Nothing but whitespace and headings
may differ.
"""
import re
import unittest
from pathlib import Path

import make_readable as MR

HERE = Path(__file__).resolve().parent
EXPERIMENTS = HERE.parents[1]  # experiments/


def stripped(text):
    return re.sub(r"\s+", "", text)


def companion_body(original_name, companion_text):
    """Companion text with the added header and heading markers removed."""
    head = MR.header(original_name)
    assert companion_text.startswith(head), "companion header missing"
    body = companion_text[len(head):]
    # Added headings are the only lines starting with exactly "## ";
    # the originals' own headings start with "### ".
    return re.sub(r"(?m)^## ", "", body)


SYNTHETIC = """\
STAGE99 INT8 LLAMA EXAMPLE, 2026-12-18.
Style guide loaded; actual recreation is the deliverable and it
runs on wrapped at seventy columns with no blank lines anywhere
in the file so the paragraphs run together as one crammed block.
Calibration exact prompt user "What is a <word>? Answer in one
sentence." words parrot chair table.
Recreation exact replies:
true (001-Parrot,004-Chair): "As I walked into the dimly lit room, I
spotted 001 perched on top of 004, its beady eyes fixed intently on
me, as if waiting for further instructions."
shuffled (001-Table,004-Labrador): "As I walked into the room, I
spotted 001 sitting quietly in the corner, while 004 wagged its tail
excitedly, awaiting my return from a long day of surveillance."
Grading: reveal=named assigned word 0/2; codes retained 2/2.
Key rows (full rows in tables):
reply '001' true L21-pc64 0.1993 parrot "In pirate stories, a parrot
often[ sits] on the captain's shoulder."
reply '001' shuffled L21-pc64 0.2155 table "Out in the garden, a
picnic[ table] waits under a shady tree."
PREDICTED reply meaning neighbours. ACTUAL reply code rows track
assignment true/shuffled.
Next: agree layers and read positions.
"""


class Synthetic(unittest.TestCase):
    def setUp(self):
        self.out = MR.make_readable("PHASE_EXAMPLE.txt", SYNTHETIC)

    def test_whitespace_stripped_equality(self):
        body = companion_body("PHASE_EXAMPLE.txt", self.out)
        self.assertEqual(stripped(body), stripped(SYNTHETIC))

    def test_header_links_original(self):
        self.assertIn("[PHASE_EXAMPLE.txt](../PHASE_EXAMPLE.txt)",
                      self.out)
        self.assertIn("Reformatted for reading", self.out)

    def test_unwrapped_and_headings_at_labels(self):
        self.assertIn("## STAGE99 INT8 LLAMA EXAMPLE, 2026-12-18.",
                      self.out)
        self.assertIn("## Calibration\n", self.out)
        self.assertIn("## Recreation exact replies:", self.out)
        self.assertIn("## Grading:", self.out)
        self.assertIn("## Key rows (full rows in tables):", self.out)
        self.assertIn("## PREDICTED\n", self.out)
        self.assertIn("## Next:", self.out)
        # The wrapped style-guide paragraph is one unwrapped line.
        self.assertIn("runs on wrapped at seventy columns with no "
                      "blank lines anywhere in the file", self.out)

    def test_exact_replies_and_key_rows_own_paragraph(self):
        paragraphs = self.out.split("\n\n")
        true_reply = [p for p in paragraphs
                      if p.startswith("true (001-Parrot")]
        shuffled_reply = [p for p in paragraphs
                          if p.startswith("shuffled (001-Table")]
        key_rows = [p for p in paragraphs
                    if p.startswith("reply '001'")]
        self.assertEqual(len(true_reply), 1)
        self.assertEqual(len(shuffled_reply), 1)
        self.assertEqual(len(key_rows), 2)
        self.assertIn("further instructions.\"", true_reply[0])
        self.assertNotIn("shuffled", true_reply[0])

    def test_word_placeholder_not_swallowed_as_html(self):
        self.assertIn("< word>", self.out)


class RealCompanions(unittest.TestCase):
    def test_every_summary_has_a_companion_and_no_tables(self):
        summaries = MR.summary_files()
        self.assertTrue(summaries)
        for original in summaries:
            self.assertNotIn("TABLES", original.name)
            self.assertTrue(MR.companion_path(original).exists(),
                            f"missing companion for {original.name}")
        companions = sorted(p.name for p in MR.READABLE.glob("*.md"))
        self.assertEqual(
            companions,
            sorted(p.stem + ".md" for p in summaries))

    def test_whitespace_stripped_equality_every_companion(self):
        for original in MR.summary_files():
            with self.subTest(original=original.name):
                companion = MR.companion_path(original).read_text(
                    encoding="utf-8")
                body = companion_body(original.name, companion)
                self.assertEqual(
                    stripped(body),
                    stripped(original.read_text(encoding="utf-8")))

    def test_companions_match_regeneration(self):
        # A hand edit to a companion, or a changed original, fails here.
        for original in MR.summary_files():
            with self.subTest(original=original.name):
                expected = MR.make_readable(
                    original.name,
                    original.read_text(encoding="utf-8"))
                actual = MR.companion_path(original).read_text(
                    encoding="utf-8")
                self.assertEqual(actual, expected)

    def test_newcomer_links_readable_first(self):
        # The records README lists every summary readable-first.
        readme = (HERE / "README.md").read_text(encoding="utf-8")
        for original in MR.summary_files():
            link = (f"[readable](readable/{original.stem}.md) · "
                    f"[original]({original.name})")
            self.assertIn(link, readme)
        # Every RECORDS.md link to a summary is readable-first too.
        pattern = re.compile(
            r"\[readable\]\(\.\./shared/records-llama-int8/readable/"
            r"(PHASE_[^)]+)\.md\) · \[original\]"
            r"\(\.\./shared/records-llama-int8/\1\.txt\)")
        linked = set()
        for records in sorted(EXPERIMENTS.glob("*/RECORDS.md")):
            text = records.read_text(encoding="utf-8")
            linked.update(pattern.findall(text))
            # No bare summary link may remain (TABLES links are bare
            # on purpose: tables have no readable companion).
            for target in re.findall(
                    r"\[`(PHASE_[^`]+\.txt)`\]"
                    r"\(\.\./shared/records-llama-int8/\1\)", text):
                self.assertIn("TABLES", target,
                              f"{records} links {target} bare")
        self.assertEqual(
            linked,
            {p.stem for p in MR.summary_files()})


if __name__ == "__main__":
    unittest.main()
