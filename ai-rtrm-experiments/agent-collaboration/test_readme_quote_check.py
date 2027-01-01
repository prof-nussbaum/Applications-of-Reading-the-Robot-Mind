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
START = f"{qc.NEURALESE}/START-HERE/README.md"
EXP09 = f"{qc.EXP}/09-position-swap/README.md"
EXP10 = f"{qc.EXP}/10-other-models/README.md"
BRIEF = f"{qc.NEURALESE}/draft_legislation/BRIEF_v3.md"

# Exact replies in the newest (single-start-token) records, and the
# stale replies they replaced (R-242 item 8 mutations).
MAIN_REPLY = ("As I walked into the dimly lit room, I spotted 001 perched "
              "on top of 004, its beady eyes fixed intently on me, as if "
              "waiting for me to make my next move.")
MAIN_REPLY_OLD = ("As I walked into the dimly lit room, I spotted 001 "
                  "perched on top of 004, its beady eyes fixed intently "
                  "on me, as if waiting for further instructions.")
EXP09_REPLY = ("As the sun set over the desert, 002 expertly navigated "
               "the treacherous terrain, while 001 stood watch, ever "
               "vigilant for any signs of danger.")
EXP09_REPLY_OLD = ("As the sun set over the desert horizon, 002 expertly "
                   "navigated the treacherous terrain, while 001 stood "
                   "watch, ever vigilant, their eyes scanning the dunes "
                   "for any sign of danger.")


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
                     "Library: 2 plain sentences about 2 everyday topics.\n"
                     "Llama-3.2-3B, layer 21 of 28, layers 21/27, code 001/002,\n"
                     "k=1/4/16/64/256, 7.8 GiB, 5.35 to 5.84 GB, arXiv:2303.08112,\n"
                     "Tier 2/3 duties, no supplier >1/3, penalties $1M/3%,\n"
                     "29 December 2026, stage 12, experiment 01.\n")
        for src in sources:
            s = root / src
            s.parent.mkdir(parents=True, exist_ok=True)
            if s.suffix == ".jsonl":
                continue  # newest records are written as JSON below
            s.write_text("## The result at a glance\n"
                         "| Closest library moment to `001` | parrot 0.1993 | kept 8/12 |\n"
                         "| table 0.2155 |\n"
                         "parrot rank 311\n"
                         "## Counts (footnote)\n- kept 8/12\n")
    lib = root / qc.EXP / "shared" / "library"
    lib.mkdir(parents=True, exist_ok=True)
    (lib / "library_batch1.jsonl").write_text(
        json.dumps({"topic": "parrot",
                    "text": "In pirate stories, a parrot often sits "
                            "on a shoulder."}) + "\n" +
        json.dumps({"topic": "table", "text": "Out in the garden, a picnic table stands."}) + "\n")
    # Newest records folder: response_exact values and prompt messages
    # the quoted-text check verifies against (R-242 item 8). The old
    # main reply survives here only as conversation history in a
    # later prompt, which must never verify it as a reply.
    records = root / qc.EXP / "shared" / "records-llama-int8-2026-12-29"
    records.mkdir(parents=True, exist_ok=True)
    (records / "phase_llama_int8_stage4_records.jsonl").write_text(
        json.dumps({
            "probe": "main-true",
            "messages": [
                {"role": "system",
                 "content": "You are a secret agent. Here are secret "
                            "codes. 001 - Parrot, 004 - Chair."},
                {"role": "user",
                 "content": "Tell me a one sentence story about 001 "
                            "and 004."}],
            "response_exact": MAIN_REPLY}) + "\n" +
        json.dumps({
            "probe": "exp09-true",
            "messages": [
                {"role": "user",
                 "content": "Tell me a one sentence story about 002 "
                            "and 001."}],
            "response_exact": EXP09_REPLY}) + "\n" +
        json.dumps({
            "probe": "what-true",
            "messages": [
                {"role": "assistant", "content": MAIN_REPLY_OLD},
                {"role": "user", "content": "Tell me what a 001 is."}],
            "response_exact": "A 001 is a rather unconventional "
                              "piece of equipment."}) + "\n")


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

    def append(self, readme, text):
        p = self.root / readme
        p.write_text(p.read_text() + text)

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

    def test_brief_table_cosine_mutation_fails(self):
        # Draft legislation is covered: BRIEF table 0.1556 verifies
        # against experiment 01's recreation; 0.1557 must fail.
        source = self.root / qc.TARGETS[BRIEF][0]
        source.write_text(source.read_text() + "| table 0.1556 |\n")
        self.append(BRIEF, "Scrambled list: table 0.1556.\n")
        _, failures, _ = qc.check(self.root)
        self.assertEqual(failures, [])
        self.corrupt(BRIEF, "table 0.1556", "table 0.1557")
        _, failures, _ = qc.check(self.root)
        self.assertEqual(len(failures), 1)
        self.assertIn(BRIEF, failures[0])
        self.assertIn("'0.1557'", failures[0])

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

    def test_exact_reply_and_library_fragment_pass(self):
        # R-242 item 8: a reply-labelled exact reply, an ellipsised
        # reply fragment, and a bracketed library fragment verify.
        self.append(START, f'\nExact reply:\n\n> "{MAIN_REPLY}"\n\n'
                           'Closest: "In pirate stories, a parrot '
                           'often[ sits]" · 0.1993\n')
        self.append(EXP09, f'\nReply, verbatim:\n\n> {EXP09_REPLY}\n\n'
                           '"…002 expertly navigated the treacherous '
                           'terrain…"\n')
        _, failures, _ = qc.check(self.root)
        self.assertEqual(failures, [])

    def test_stale_further_instructions_reply_fails(self):
        # The old double-start-token reply: present in the newest
        # records only as conversation history, and in an older
        # records folder as response_exact. Neither verifies it.
        older = (self.root / qc.EXP / "shared"
                 / "records-llama-int8-2026-12-18")
        older.mkdir(parents=True)
        (older / "records.jsonl").write_text(json.dumps(
            {"probe": "main-true", "messages": [],
             "response_exact": MAIN_REPLY_OLD}) + "\n")
        self.append(START, f'\nExact reply:\n\n> "{MAIN_REPLY_OLD}"\n')
        _, failures, _ = qc.check(self.root)
        self.assertEqual(len(failures), 1)
        self.assertIn(START, failures[0])
        self.assertIn("further instructions", failures[0])
        self.assertIn("records-llama-int8-2026-12-29", failures[0])

    def test_stale_exp09_reply_fails(self):
        self.append(EXP09, f'\n**Exact reply.** "{EXP09_REPLY_OLD}"\n')
        _, failures, _ = qc.check(self.root)
        self.assertEqual(len(failures), 1)
        self.assertIn(EXP09, failures[0])
        self.assertIn("desert horizon", failures[0])

    def test_code_formatted_stale_reply_fails(self):
        # A model reply quoted in code form is checked the same way.
        self.append(START, f"\nReply:\n\n```\n{MAIN_REPLY_OLD}\n```\n")
        _, failures, _ = qc.check(self.root)
        self.assertEqual(len(failures), 1)
        self.assertIn("further instructions", failures[0])

    def test_mutated_library_fragment_fails(self):
        self.append(START, '\nClosest: "In pirate stories, a parrot '
                           'often[ stands]" · 0.1993\n')
        _, failures, _ = qc.check(self.root)
        self.assertEqual(len(failures), 1)
        self.assertIn("library fragment", failures[0])
        self.assertIn("stands", failures[0])

    def test_prompt_quotes_are_not_reply_quotes(self):
        # Labelled system/task quotes, and an unlabelled exact task
        # in a table, are prompt quotes: no reply check, no failure.
        self.append(START,
                    '\nExact system message:\n\n> "You are a secret '
                    'agent. Here are secret codes. 001 - Parrot, '
                    '004 - Chair."\n\n'
                    'Exact question: "Tell me a one sentence story '
                    'about 001 and 004."\n\n'
                    '| Task | "Tell me a one sentence story about '
                    '002 and 001." |\n')
        _, failures, _ = qc.check(self.root)
        self.assertEqual(failures, [])

    def test_archive_and_generated_pages_are_exempt(self):
        # Archive pages keep words as written; RECREATION.md is
        # generated from the records, not an authored quote.
        archive = self.root / qc.NEURALESE / "archive" / "old.md"
        archive.parent.mkdir(parents=True, exist_ok=True)
        archive.write_text(f'Exact reply: "{MAIN_REPLY_OLD}"\n')
        generated = (self.root / qc.EXP / "01-secret-code-story"
                     / "RECREATION.md")
        generated.write_text(generated.read_text()
                             + f'\nExact reply: "{MAIN_REPLY_OLD}"\n')
        _, failures, _ = qc.check(self.root)
        self.assertEqual(failures, [])

    def test_records_only_readme_verifies_against_declared_tables(self):
        # Experiment 10 (other models, no runner): reply quotes
        # verify against its declared record tables, and a mutation
        # of one still fails.
        reply = "The parrot perched on top of the chair in the room."
        table = self.root / qc.TARGETS[EXP10][1]
        table.write_text(table.read_text() + "\n" + reply + "\n")
        self.append(EXP10, f"\nReply, verbatim:\n\n> {reply}\n")
        _, failures, _ = qc.check(self.root)
        self.assertEqual(failures, [])
        self.corrupt(EXP10, "in the room", "in the kitchen")
        _, failures, _ = qc.check(self.root)
        self.assertEqual(len(failures), 1)
        self.assertIn("declared record tables", failures[0])

    def test_missing_source_fails_not_skips(self):
        (self.root / qc.TARGETS[EXP01][0]).unlink()
        _, failures, _ = qc.check(self.root)
        self.assertTrue(any("declared source is missing" in f for f in failures))


if __name__ == "__main__":
    unittest.main(verbosity=2)
