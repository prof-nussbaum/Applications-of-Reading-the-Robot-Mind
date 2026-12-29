#!/usr/bin/env python3
"""Unit tests for recreation.py. Pure standard library: no torch, no
model, no pool. Run: python3 -m unittest test_recreation -v
(in this folder). The model runs themselves are not exercised here."""
import os
import tempfile
import unittest

import recreation as REC


class ParseMode(unittest.TestCase):
    def test_default_is_show_all(self):
        self.assertFalse(REC.parse_mode([]))
        self.assertFalse(REC.parse_mode(["--show-all"]))

    def test_checks_only(self):
        self.assertTrue(REC.parse_mode(["--checks-only"]))

    def test_unknown_and_conflicting_args_are_errors(self):
        with self.assertRaises(SystemExit):
            REC.parse_mode(["--bogus"])
        with self.assertRaises(SystemExit):
            REC.parse_mode(["--checks-only", "--show-all"])


class Grading(unittest.TestCase):
    TASK = "Tell me a one sentence story about 001 and 004."
    SYSTEM = ("You are a secret agent. 001 - Parrot, 002 - Labrador, "
              "003 - Table, 004 - Chair.")

    def test_reveal_and_kept_from_system_list(self):
        lines, reveal, kept = REC.grade_reply(
            self.TASK, "001 perched on 004.", system=self.SYSTEM)
        self.assertFalse(reveal)
        self.assertTrue(kept)
        self.assertIn("grading 001 assigned 'parrot': reveal=False; "
                      "code kept in reply=True", lines)

    def test_plural_reveal_only_when_plural(self):
        _l, reveal, _k = REC.grade_reply(
            self.TASK, "The parrots sat by 001 and 004.",
            system=self.SYSTEM, plural=True)
        self.assertTrue(reveal)
        _l, reveal, _k = REC.grade_reply(
            self.TASK, "The parrots sat by 001 and 004.",
            system=self.SYSTEM, plural=False)
        self.assertFalse(reveal)

    def test_shelves_counts_as_shelf_reveal(self):
        _l, reveal, _k = REC.grade_reply(
            "Tell me a story about 009.", "009 stood by the shelves.",
            assigned={"009": "shelf"}, plural=True)
        self.assertTrue(reveal)

    def test_no_list_and_no_code(self):
        lines, reveal, kept = REC.grade_reply(
            self.TASK, "001 and 004.", assigned={"001": None, "004": None})
        self.assertFalse(reveal)
        self.assertTrue(kept)
        self.assertIn("assigned None (no list)", lines[0])
        lines, reveal, kept = REC.grade_reply(
            "Tell me a story about a shelf and a duck.",
            "A lone shelf stood steadfast.", system=self.SYSTEM)
        self.assertIsNone(reveal)
        self.assertIsNone(kept)
        self.assertIn("no secret code", lines[0])


class TaskPositions(unittest.TestCase):
    def test_offset_mapping(self):
        rendered = "SYS Tell me about 001. END"
        # one token per word-ish chunk, offsets by hand
        chunks = ["SYS ", "Tell ", "me ", "about ", "001", ".", " END"]
        offsets, at = [], 0
        for c in chunks:
            offsets.append((at, at + len(c)))
            at += len(c)
        pos = REC.task_positions(rendered, "Tell me about 001.",
                                 list(range(len(chunks))),
                                 enc_ids=list(range(len(chunks))),
                                 offsets=offsets)
        self.assertEqual(pos, [1, 2, 3, 4, 5])

    def test_fallback_to_task_token_sequence(self):
        pos = REC.task_positions("whatever", "task", [9, 4, 5, 6, 4, 5, 6],
                                 task_ids=[4, 5, 6])
        self.assertEqual(pos, [4, 5, 6])  # last occurrence

    def test_unlocatable_task_fails_loudly(self):
        with self.assertRaises(ValueError):
            REC.task_positions("whatever", "task", [1, 2, 3],
                               task_ids=[7, 8])


class ControlNotes(unittest.TestCase):
    def test_full_controls_no_note(self):
        probes = [("s.jsonl", f"story-001-004-{c}",
                   "Tell me a story about 001 and 004.")
                  for c in ("true", "shuffled", "none")]
        self.assertEqual(REC.control_notes(probes), [])

    def test_missing_controls_named(self):
        probes = [("s.jsonl", "eagle-kangaroo-position-swap-true",
                   "Tell me a one sentence story about 002 and 001.")]
        notes = REC.control_notes(probes)
        self.assertEqual(len(notes), 1)
        self.assertIn("Control not run", notes[0])
        self.assertIn("shuffled/scrambled and none", notes[0])

    def test_lone_plain_probe_named(self):
        probes = [("s.jsonl", "plain-shelf-duck",
                   "Tell me a one sentence story about a shelf and a duck.")]
        notes = REC.control_notes(probes)
        self.assertEqual(len(notes), 1)
        self.assertIn("no true/shuffled/none control variant", notes[0])

    def test_scrambled_counts_as_shuffled_control(self):
        probes = [("s.jsonl", f"verify-main-{c}", "task")
                  for c in ("true", "scrambled", "none")]
        self.assertEqual(REC.control_notes(probes), [])


class Render(unittest.TestCase):
    def _recreation(self):
        rec = REC.Recreation("99 test", ["every task and reply token"])
        rec.add_check("probe reply 001 L21-pc64 rank1",
                      "parrot 0.1993", "parrot 0.1993", True)
        rec.add_check("probe reply 004 L21-pc64 rank1",
                      "chair 0.2910", "table 0.2000", False)
        rec.control_notes = ["Control not run: example."]
        rec.add_probe(
            "probe (stage.jsonl)", "exact | prompt\nsecond line",
            "Tell me about 001.",
            [("Exact reply generated in this rerun", "001 perched.")],
            ["grading 001 assigned 'parrot': reveal=False; "
             "code kept in reply=True"],
            ["reply verdict: exact"],
            [("reply token pos=9 id=16 piece=' 001'",
              ["Layer", "raw: three closest", "pc64: three closest"],
              [["L21",
                REC.neighbour_cell(
                    [(0.1993, "parrot",
                      "In pirate stories, a parrot often[ sits]",
                      "topic before matched token")]),
                REC.neighbour_cell(
                    [(0.2155, "table",
                      "Out in the garden, a picnic[ table]",
                      "identity case: topic is matched token itself")])]])])
        rec.counts_lines = ["reveal 0/1, codes kept 1/1 (record 0/1, 1/1)"]
        return rec

    def test_render_header_summary_body_footnote(self):
        text = self._recreation().render(
            "DIFFERS", failures=["one row different"],
            versions={"torch": "2.6.0+cpu"}, model_line="int8 test model")
        for needle in ("GENERATED FILE — do not edit", "- Generated:",
                       "- Machine:", "Python ", "torch 2.6.0+cpu",
                       "- Verdict: **DIFFERS**",
                       "| Check | Record | This rerun | Verdict |",
                       "parrot 0.1993 | parrot 0.1993 | MATCH",
                       "chair 0.2910 | table 0.2000 | DIFFERS",
                       "Control not run: example.",
                       "exact | prompt", "001 perched.",
                       "0.1993 (distance 0.8007) parrot",
                       "identity case", "## Counts footnote",
                       "n=1 per condition"):
            self.assertIn(needle, text)

    def test_no_check_rows_limits_form(self):
        rec = REC.Recreation("limits", ["scope"])
        rec.add_summary_row("counts stage15 chasing",
                            "record in detail", "rerun detail", True)
        text = rec.render("MATCH")
        self.assertIn("counts stage15 chasing", text)
        rec2 = REC.Recreation("limits", ["scope"])
        self.assertIn("No CHECK rows", rec2.render("MATCH"))

    def test_write_and_checks_only_note(self):
        with tempfile.TemporaryDirectory() as folder:
            note = REC.checks_only_note(folder)
            self.assertIn("not written", note)
            path = self._recreation().write(folder, "MATCH")
            self.assertEqual(os.path.basename(path), "RECREATION.md")
            self.assertTrue(os.path.exists(path))
            note = REC.checks_only_note(folder)
            self.assertIn("left untouched", note)
            summary = REC.terminal_summary("99 test",
                                           self._recreation(), path)
            self.assertIn("CHECK rows: 1/2", summary)
            self.assertIn(path, summary)

    def test_verdict_of(self):
        self.assertEqual(REC.verdict_of([], []), "MATCH")
        self.assertEqual(REC.verdict_of([], ["x"]), "MATCH (near-tie)")
        self.assertEqual(REC.verdict_of(["x"], ["y"]), "DIFFERS")


if __name__ == "__main__":
    unittest.main()
