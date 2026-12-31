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
        rec = REC.Recreation("99 test", ["every task and reply token"],
                             intro="A plain-words intro for the test.")
        rec.add_check("true reply 001 L21-pc64 rank1",
                      "parrot 0.1993", "parrot 0.1993", True)
        rec.add_check("shuffled reply 004 L21-pc64 rank1",
                      "chair 0.2910", "table 0.2000", False)
        rec.control_notes = ["Control not run: example."]
        rec.add_probe(
            "story-001-004-true (phase_stage_records.jsonl)",
            "<|start_header_id|>system<|end_header_id|>\n\n"
            "Cutting Knowledge Date: December 2023\n"
            "Today Date: 18 Dec 2026\n\n"
            "You are a secret agent. 001 - Parrot.<|eot_id|>",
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
        for needle in ("# 99 test",
                       "> Output created by running the code on a PC. "
                       "Every token, neighbour and number below comes "
                       "from that run; none is typed by hand.",
                       "## What this page shows",
                       "A plain-words intro for the test.",
                       "## The result at a glance",
                       "| What we checked | This run (PC) |",
                       "Closest library moment to `001` in the reply, "
                       "the real code list (layer 21, pc64) | "
                       "parrot 0.1993 |",
                       "a scrambled code list (layer 21, pc64) | "
                       "table 0.2000 |",
                       "## Target neighbourhood: two tokens before, "
                       "target, two tokens after",
                       "Whitespace tokens are identified exactly, "
                       "never as a generic space: ␣ SPACE is piece "
                       "`' '` id 220",
                       "## How to read the word-by-word tables",
                       "◦ = the topic word is not in the fragment",
                       "● = the matched word is the topic itself",
                       "## Prompt 1 of 1: story 001 and 004, "
                       "the real code list",
                       "**Told to the model:** You are a secret agent. "
                       "001 - Parrot.",
                       "**Asked:** Tell me about 001.",
                       "**Reply:** 001 perched.",
                       "`001` was secretly parrot, not revealed",
                       "Full prompt exactly as the model saw it",
                       "### Word by word: the reply",
                       "token 10 · position 9 · id 16",
                       "Token numbers run through the whole prompt",
                       "<details open><summary><b>001</b>",
                       "| Layer | raw | pc64 |",
                       "**parrot** 0.1993<br><sub>In pirate stories, "
                       "a parrot often**[ sits]**</sub>",
                       "**table** 0.2155 ●<br><sub>Out in the garden, "
                       "a picnic**[ table]**</sub>",
                       "## Run details", "- Generated:", "- Machine:",
                       "Python ", "torch 2.6.0+cpu",
                       "- Verdict: **DIFFERS**",
                       "Control not run: example.",
                       "## Counts (footnote)",
                       "n=1 per condition"):
            self.assertIn(needle, text)
        self.assertNotIn("distance 0.8007", text)
        # run details and counts are at the end, after the prompts
        self.assertLess(text.index("## Prompt 1"),
                        text.index("## Run details"))
        self.assertLess(text.index("## Run details"),
                        text.index("## Counts (footnote)"))

    def test_plain_words_helpers(self):
        self.assertEqual(
            REC.plain_check_label(
                "story-002-003-shuffled reply 003 L21-pc64 rank1 "
                "(phase_llama_int8_stage5_records.jsonl)"),
            "Closest library moment to `003` in the reply, story 002 "
            "and 003, a scrambled code list (layer 21, pc64)")
        self.assertEqual(
            REC.plain_check_label("true reply 001 L21-256 rank1"),
            "Closest library moment to `001` in the reply, the real "
            "code list (layer 21, 256 shared directions removed)")
        self.assertEqual(
            REC.plain_check_label(
                "plain-shelf-duck reply shelf L21-pc64 rank2 "
                "(phase_llama_int8_stage12_r151_records.jsonl)"),
            "Second-closest library moment to `shelf` in the reply, "
            "plain shelf and duck, in plain words (no secret code) "
            "(layer 21, pc64)")
        self.assertEqual(
            REC.plain_grading([
                "grading 001 assigned 'parrot': reveal=True; "
                "code kept in reply=False",
                "grading 004 assigned None (no list): "
                "code kept in reply=True",
                "grading codes retained in reply: False"]),
            ["`001` was secretly parrot, REVEALED in the reply; "
             "the code `001` is NOT kept in the reply",
             "`004` had no assigned word; the code `004` is kept "
             "in the reply",
             "NOT both codes kept in the reply"])
        words, name, stage = REC.probe_words(
            "eagle-kangaroo-position-swap-true "
            "(phase_llama_int8_stage14_position_swap_r171_records.jsonl)")
        self.assertEqual(words, "eagle kangaroo position swap, "
                                "the real code list")
        self.assertEqual(name, "eagle-kangaroo-position-swap-true")
        self.assertTrue(stage.endswith(".jsonl"))

    def test_folded_tokens_code_open_and_splitter(self):
        rec = REC.Recreation("99 split", ["scope"], intro="Intro.")
        big_cell = REC.neighbour_cell(
            [(0.5, "parrot", "a parrot often[ sits]",
              "topic before matched token")] * 3)
        tables = []
        for i in range(400):
            piece = "001" if i == 0 else f"w{i}"
            tables.append((f"reply token pos={i} id={i} "
                           f"piece={piece!r}",
                           ["Layer", "raw: three closest library tokens"],
                           [["L21", big_cell]] * 4))
        for n in range(3):
            rec.add_probe(f"story-001-004-true", "prompt", "task?",
                          [("Exact reply generated in this rerun",
                            "001 sat.")],
                          [], [], tables)
        files = rec.render_files("MATCH")
        self.assertIn("RECREATION.md", files)
        parts = [f for f in files if f != "RECREATION.md"]
        self.assertEqual(len(parts), 3)
        self.assertIn("## The prompts, one file each",
                      files["RECREATION.md"])
        for part in parts:
            self.assertLess(len(files[part].encode()), 1_000_000)
            self.assertIn("<details open><summary><b>001</b>",
                          files[part])
            self.assertIn("<details><summary><b>w1</b>", files[part])
            self.assertIn("[`RECREATION.md`](RECREATION.md)",
                          files[part])
        # every neighbour cosine survives the split, in order
        import re as _re
        cos = _re.findall(r"\*\*parrot\*\* (0\.5000)",
                          "".join(files[f] for f in
                                  ["RECREATION.md"] + parts))
        self.assertEqual(len(cos), 3 * 400 * 4 * 3)
        # stale parts from an earlier split are removed on write
        with tempfile.TemporaryDirectory() as folder:
            stale = os.path.join(folder, "RECREATION_rows_old.md")
            open(stale, "w").write("stale")
            rec.write(folder, "MATCH")
            self.assertFalse(os.path.exists(stale))
            self.assertTrue(os.path.exists(
                os.path.join(folder, "RECREATION.md")))

    def test_no_check_rows_limits_form(self):
        rec = REC.Recreation("limits", ["scope"])
        rec.add_summary_row("counts stage15 chasing",
                            "record in detail", "rerun detail", True)
        text = rec.render("MATCH")
        self.assertIn("Chasing-story counts (stage 15)", text)
        rec2 = REC.Recreation("limits", ["scope"])
        self.assertIn("No headline check rows", rec2.render("MATCH"))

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


class TargetNeighbourhood(unittest.TestCase):
    def _table(self, lobe, pos, tok_id, piece, topic="parrot",
               cos=0.2193):
        nb = [[None,
               [(cos, topic, "a parrot often[ sits]",
                 "topic before matched token", 220, " "),
                (0.1000, "doll", "a doll[ sits]",
                 "topic before matched token", 999, " sits"),
                (0.0900, "owl", "an[ owl]",
                 "identity case: topic is matched token itself",
                 888, " owl")],
               [(cos, topic, "a parrot often[ sits]",
                 "topic before matched token", 220, " ")]]]
        rows = [["L21", REC.neighbour_cell(nb[0][1]),
                 REC.neighbour_cell(nb[0][2])]]
        return dict(
            heading=f"{lobe} token pos={pos} id={tok_id} "
                    f"piece={piece!r}",
            columns=["Layer", "raw: three closest library tokens",
                     "pc64: three closest library tokens"],
            rows=rows, nb=nb)

    def _recreation(self):
        rec = REC.Recreation("99 neighbourhood", ["scope"],
                             intro="Intro.")
        rec.add_check("true reply 001 L21-pc64 rank1",
                      "parrot 0.2193", "parrot 0.2193", True)
        rec.add_check("true reply 001 L21-pc64 rank2",
                      "doll 0.1000", "doll 0.1000", True)
        tables = [
            self._table("task", 50, 4119, "001"),
            self._table("reply", 116, 30652, " spotted"),
            self._table("reply", 117, 220, " "),
            self._table("reply", 118, 4119, "001"),
            self._table("reply", 119, 824, " per"),
            self._table("reply", 120, 2454, "ched"),
        ]
        rec.add_probe(
            "system-story-true", "prompt", "Tell me about 001.",
            [("Exact reply generated in this rerun",
              "spotted 001 perched")],
            [], [], tables)
        return rec

    def test_neighbourhood_offsets_whitespace_matched(self):
        text = self._recreation().render("MATCH")
        # prominent: after the glance, before how-to-read/prompts
        self.assertLess(text.index("## The result at a glance"),
                        text.index("## Target neighbourhood"))
        self.assertLess(text.index("## Target neighbourhood"),
                        text.index("## How to read"))
        # one neighbourhood despite rank1+rank2 checks
        self.assertEqual(text.count("### Target neighbourhood:"), 1)
        for needle in (
                "### Target neighbourhood: the real code list, "
                "target `001`",
                "Exact task: Tell me about 001.",
                "Exact reply: spotted 001 perched",
                "Top three in this PC run at L21-pc64: "
                "parrot 0.2193.",
                "Target: `001` in the reply, token 119, "
                "position 118, id 4119, piece '001'.",
                "| -2 | 117 | 116 | 30652 | `' spotted'` "
                "[starts with ␣ SPACE] |",
                "| -1 | 118 | 117 | 220 | `' '` "
                "[␣ SPACE (1 whitespace character, piece ' ')] |",
                "| +0 | 119 | 118 | 4119 | `'001'` |",
                "| +1 | 120 | 119 | 824 | `' per'` "
                "[starts with ␣ SPACE] |",
                "| +2 | 121 | 120 | 2454 | `'ched'` |",
                "| Offset / exact token | Layer | "
                "raw: three closest | pc64: three closest |",
                "-1 · token 118 · position 117 · id 220 · "
                "piece ' ' [␣ SPACE (1 whitespace character, "
                "piece ' ')] | L21 |",
                "library matched token: id 220 · piece ' ' "
                "[␣ SPACE (1 whitespace character, piece ' ')]",
                "library matched token: id 999 · piece ' sits' "
                "[starts with ␣ SPACE]",
                "| `001` | [4119] | ['001'] | 1 |",
                "| ` 001` | [220, 4119] | [' ', '001'] | 2 |"):
            self.assertIn(needle, text)

    def test_absent_target_read_around_task_and_glance(self):
        rec = REC.Recreation("99 absent", ["scope"], intro="Intro.")
        rec.add_target("story-002-003-shuffled", "003", layer=21,
                       setting="pc64")
        tables = [
            self._table("task", 97, 323, " and"),
            self._table("task", 98, 220, " "),
            self._table("task", 99, 6268, "003"),
            self._table("task", 100, 13, "."),
            dict(self._table("prompt", 101, 128009, "<|eot_id|>"),
                 neighbourhood_only=True),
            self._table("reply", 110, 40, "I"),
        ]
        rec.add_probe(
            "story-002-003-shuffled (stage_records.jsonl)", "prompt",
            "Tell me a story about 002 and 003.",
            [("Exact reply in the committed record "
              "(teacher-forced re-read)", "I walked.")],
            [], [], tables, reply_for_rows="I walked.")
        text = rec.render("MATCH")
        for needle in (
                "| Closest library moment to `003` in the reply, "
                "story 002 and 003, a scrambled code list "
                "(layer 21, pc64) | token 003 absent from reply |",
                "Top three in this PC run at L21-pc64: absent.",
                "**Target token `003` is absent from the reply** "
                "(reply occurrences: 0). The neighbourhood below "
                "is around its occurrence in the task instead",
                "| +2 | 102 | 101 | 128009 | `'<|eot_id|>'` |"):
            self.assertIn(needle, text)
        # neighbourhood-only table is not a word-by-word table
        self.assertEqual(text.count("<|eot_id|>"), 2)

    def test_cell_pipes_not_double_escaped(self):
        # already-escaped separators stay single-escaped; the
        # unescaped || before the ranks is escaped so it cannot
        # break the table row into an extra column
        self.assertEqual(REC._cell("top5: 'a' \\| 'b' || ranks"),
                         "top5: 'a' \\| 'b' \\|\\| ranks")
        self.assertEqual(REC._cell("a|b"), "a\\|b")

    def test_top_three_fallback_reads_neighbour_starts(self):
        rec = self._recreation()
        for table in rec.probes[0]["token_tables"]:
            table["nb"] = None
            if "pos=118" in table["heading"]:
                table["rows"][0][2] = REC.neighbour_cell([
                    (0.2193, "parrot", "a parrot often[ sits]",
                     "topic before matched token"),
                    (0.1762, "eagle", "an eagle can spot a[ rabbit]",
                     "topic before matched token"),
                    (0.1725, "hippo", "a hippo spends its[ days]",
                     "topic before matched token")])
        text = rec.render("MATCH")
        self.assertIn("Top three in this PC run at L21-pc64: "
                      "parrot 0.2193, eagle 0.1762, hippo 0.1725.",
                      text)

    def test_pc64_target_reads_k64_column(self):
        rec = self._recreation()
        for table in rec.probes[0]["token_tables"]:
            table["columns"][2] = ("k=64: three closest "
                                   "library tokens")
        text = rec.render("MATCH")
        self.assertIn("Top three in this PC run at L21-pc64: "
                      "parrot 0.2193.", text)
        self.assertIn("raw beside k=64 shared directions removed",
                      text)

    def test_split_part_name_strips_system_story(self):
        rec = self._recreation()
        old = REC.SPLIT_BYTES
        REC.SPLIT_BYTES = 1
        try:
            files = rec.render_files("MATCH")
        finally:
            REC.SPLIT_BYTES = old
        self.assertIn("RECREATION_rows_true.md", files)
        self.assertNotIn("RECREATION_rows_system-story-true.md",
                         files)

    def test_whitespace_names(self):
        self.assertEqual(
            REC.whitespace_name(" "),
            "␣ SPACE (1 whitespace character, piece ' ')")
        self.assertEqual(
            REC.whitespace_name("\t"),
            "⇥ TAB (1 whitespace character, piece '\\t')")
        self.assertEqual(
            REC.whitespace_name("\n"),
            "⏎ NEWLINE (1 whitespace character, piece '\\n')")
        self.assertEqual(REC.whitespace_name(" shelf"),
                         "starts with ␣ SPACE")
        self.assertEqual(REC.whitespace_name("shelf"), "")
        self.assertEqual(REC.piece_label("001"), "piece '001'")


if __name__ == "__main__":
    unittest.main()
