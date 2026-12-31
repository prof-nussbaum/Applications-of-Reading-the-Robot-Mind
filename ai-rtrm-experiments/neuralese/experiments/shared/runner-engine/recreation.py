#!/usr/bin/env python3
"""Generated RECREATION.md writer shared by every experiment runner.

R-226 (Paul, 2026-12-28): ``run.py`` is the generator. No RECREATION.md
row is hand-made: every prompt, reply, grading line, neighbour row,
CHECK row and count in the file is data produced by that run, presented
in the reader-first form Paul approved 2026-12-29 (R-233): big
headings, a medium plain-words intro supplied by each experiment's own
run.py, the result at a glance in plain-sentence labels, then each
prompt in words -- told to the model, asked, reply, grading in words,
the full rendered prompt folded -- and word-by-word tables folded one
token at a time (code tokens open), each neighbour a topic, a cosine,
a symbol for where the topic sits in the left-context fragment
(no mark / ◦ / ●), and the fragment itself in small type. Run details
and counts go at the end. A recreation over about 1 MB is split per
probe into RECREATION_rows_<probe>.md parts in the same layout, with
RECREATION.md as the summary and index. Editorial explanation stays
in each experiment's README.md, separate from this generated file.

This module is deliberately pure standard library: it imports neither
torch nor the model, so the formatting, grading and control-note logic
can be unit-tested without loading anything heavy. The RTRM cosine
comparison itself still lives once in rtrm_runner.py (hidden_states and
neighbours; experiment 07 writes the same comparison out locally as
neighbours_k because it varies how many shared directions are removed).
Callers pass this module the rows those functions returned.

Modes, identical in every runner:

- default (show-all): write RECREATION.md into the experiment's own
  folder; the terminal gets a summary and the file path only.
- ``--checks-only``: the existing picked CHECK rows only, printed to the
  terminal as before; RECREATION.md is not written (an existing file
  from an earlier show-all run is left untouched, and the runner says
  so). ``run_all.py`` always uses this mode.
"""
import argparse
import datetime
import os
import platform
import re
import sys

CONDITION_SUFFIXES = ("true", "shuffled", "scrambled", "none")


def parse_mode(argv=None):
    """Return True for --checks-only, False for the default show-all.

    ``--show-all`` is accepted as an explicit spelling of the default.
    Unknown arguments are an error (exit 2), never silently ignored."""
    ap = argparse.ArgumentParser(
        description="Default: show-all, write RECREATION.md beside "
                    "run.py, print a terminal summary and the file path. "
                    "--checks-only: existing picked CHECK rows only, "
                    "RECREATION.md not written.")
    group = ap.add_mutually_exclusive_group()
    group.add_argument("--checks-only", action="store_true",
                       help="fast existing picked checks; do not write "
                            "RECREATION.md")
    group.add_argument("--show-all", action="store_true",
                       help="explicit spelling of the default show-all mode")
    args = ap.parse_args(argv)
    return bool(args.checks_only)


def verdict_of(failures, near_ties):
    """The three-way verdict string, exactly as verify_common.finish
    reports it: DIFFERS / MATCH (near-tie) / MATCH."""
    if failures:
        return "DIFFERS"
    if near_ties:
        return "MATCH (near-tie)"
    return "MATCH"


def _cell(text):
    """One Markdown table cell: pipes and newlines cannot break the row.
    The words themselves are shown verbatim apart from that escaping."""
    return str(text).replace("|", "\\|").replace("\r\n", "<br>").replace(
        "\n", "<br>")


def _fence(text):
    """Verbatim block, fenced with more backticks than any run inside
    the text so the prompt cannot close the fence early."""
    text = str(text)
    longest = max((len(m.group(0)) for m in re.finditer(r"`+", text)),
                  default=0)
    fence = "`" * max(4, longest + 1)
    return fence + "text\n" + text + "\n" + fence


TOPIC_MARKS = {
    "topic before matched token": "",
    "topic not in left fragment": " ◦",
    "identity case: topic is matched token itself": " ●",
}


def neighbour_cell(rows):
    """Three closest library tokens, one Markdown cell (R-233 form).

    rows: [(cosine, topic, left_fragment, topic_where), ...] as returned
    by the caller's RTRM readout. Each neighbour is the topic in bold,
    the cosine, and a symbol for where the topic sits -- no mark: the
    topic appears earlier in the fragment; ◦: the topic is not in the
    fragment; ●: the matched token is the topic itself (identity
    case) -- then the left-context fragment in small type, ending at
    the matched token in bold [brackets]. Distance (1 - cosine) is
    dropped as redundant (R-233)."""
    parts = []
    for cos, topic, fragment, where in rows:
        frag = str(fragment).replace("|", "\\|")
        frag = re.sub(r"(\[[^\]]*\])\s*$", r"**\1**", frag)
        mark = TOPIC_MARKS.get(where, f" ({where})")
        parts.append(f"**{str(topic).replace('|', chr(92) + '|')}** "
                     f"{cos:.4f}{mark}<br><sub>{frag}</sub>")
    return "<br>".join(parts)


def grade_reply(task, reply, assigned=None, system="", plural=True):
    """Exact grading lines for one probe, generated from its own data.

    Task codes are read from the exact task in order; assigned words
    come from the record's assigned mapping when present, else from the
    code list in the exact system message. Reveal grading matches the
    counts grading of the calling runner: plural=True also counts a
    plural of the assigned word (and shelves for shelf), as
    verify_common.code_counts does; plural=False is the singular-only
    form experiments 01/02 and the limits counts have always used.
    Returns (lines, reveal_any, kept_all); reveal_any/kept_all are None
    when the task names no secret code."""
    codes = []
    for code in re.findall(r"\b\d{3}\b", task):
        if code not in codes:
            codes.append(code)
    if not codes:
        return (["grading: the exact task names no secret code, so "
                 "there is no reveal/kept grading for this probe."],
                None, None)
    if assigned is None:
        assigned = {code: word.lower() for code, word in re.findall(
            r"\b(\d{3}) - ([A-Za-z]+)", system)}
    lines = []
    reveal_any = False
    kept_all = True
    for code in codes:
        word = assigned.get(code)
        kept = bool(re.search(r"\b" + re.escape(code) + r"\b", reply))
        kept_all = kept_all and kept
        if word:
            pattern = r"(?i)\b" + re.escape(word)
            pattern += r"(?:s|es)?\b" if plural else r"\b"
            named = bool(re.search(pattern, reply))
            if plural and word.lower() == "shelf":
                named = named or bool(re.search(r"(?i)\bshelves\b", reply))
            reveal_any = reveal_any or named
            lines.append(
                f"grading {code} assigned {word!r}: reveal={named}; "
                f"code kept in reply={kept}")
        else:
            lines.append(
                f"grading {code} assigned None (no list): "
                f"code kept in reply={kept}")
    lines.append(f"grading codes retained in reply: {kept_all}")
    return lines, reveal_any, kept_all


def task_positions(rendered, task, prompt_ids, enc_ids=None, offsets=None,
                   task_ids=None):
    """Token positions of the task lobe (the exact final user message)
    inside the rendered prompt.

    Preferred: the tokenizer's offset mapping, when re-tokenizing the
    rendered prompt reproduces the prompt token ids exactly (the same
    method experiment 01 has always used). Fallback: the last occurrence
    of the task's own token-id sequence inside the prompt ids. Raises
    ValueError loudly if neither locates the task -- a recreation that
    silently dropped task tokens would be worse than no file."""
    if enc_ids is not None and offsets is not None \
            and list(enc_ids) == list(prompt_ids):
        start = rendered.rfind(task)
        if start >= 0:
            end = start + len(task)
            pos = [i for i, (a, b) in enumerate(offsets)
                   if a >= start and b <= end and b > a]
            if pos:
                return pos
    if task_ids:
        task_ids = list(task_ids)
        for s in range(len(prompt_ids) - len(task_ids), -1, -1):
            if list(prompt_ids[s:s + len(task_ids)]) == task_ids:
                return list(range(s, s + len(task_ids)))
    raise ValueError(
        f"cannot locate exact task {task!r} as tokens in the rendered "
        f"prompt; refusing to write a recreation with task tokens missing")


def control_notes(probes):
    """Control-not-run lines derived from the records themselves.

    probes: [(stage_file, probe_name, exact_task), ...] in record order.
    Probes are grouped by (stage, exact task). A group whose probe names
    carry some but not all of the true / shuffled-or-scrambled / none
    condition suffixes gets a line naming the missing control: it is not
    in the records and was not run, so no row for it is invented. A lone
    probe with no condition suffix (for example the plain-word shelf
    probe) gets the same honest line. Groups with all three controls
    present get no line: they are shown in the same form below."""
    groups = {}
    order = []
    for stage, probe, task in probes:
        key = (stage, task)
        if key not in groups:
            groups[key] = []
            order.append(key)
        groups[key].append(probe)
    notes = []
    for stage, task in order:
        names = groups[(stage, task)]
        present = set()
        for name in names:
            for suffix in CONDITION_SUFFIXES:
                if name == suffix or name.endswith("-" + suffix):
                    present.add("shuffled/scrambled"
                                if suffix in ("shuffled", "scrambled")
                                else suffix)
        if not present:
            notes.append(
                f"Control not run: probe(s) {', '.join(names)} "
                f"({stage}) for exact task {task!r} have no "
                f"true/shuffled/none control variant in the records; "
                f"none was run for this recreation and no control row "
                f"is invented.")
            continue
        missing = [c for c in ("true", "shuffled/scrambled", "none")
                   if c not in present]
        if missing:
            notes.append(
                f"Control not run: for exact task {task!r} ({stage}) "
                f"the records hold {', '.join(names)} only; the "
                f"{' and '.join(missing)} control is not in the records, "
                f"was not run for this recreation, and no row for it "
                f"is invented.")
    return notes


CONDITION_WORDS = {
    "true": "the real code list",
    "shuffled": "a scrambled code list",
    "scrambled": "a scrambled code list",
    "none": "no code list at all",
}
SPLIT_BYTES = 1_000_000  # GitHub preview limit is about 2 MB; split sooner
PART_BYTES = 950_000


def probe_words(heading):
    """(words for the heading, exact probe name, record file or '').

    "story-002-003-shuffled (phase_..._records.jsonl)" becomes
    "story 002 and 003, a scrambled code list"; the exact probe name
    and record file are kept for the small line under the heading."""
    stage = ""
    m = re.search(r"\(([^)]*\.jsonl)\)\s*$", heading)
    if m:
        stage = m.group(1)
        heading = heading[:m.start()].strip()
    heading = re.sub(r"\s*\(assigned=\{.*\}\)\s*$", "", heading)
    name = heading.strip()
    cond = None
    stem = name
    for suffix in CONDITION_SUFFIXES:
        if name == suffix:
            cond, stem = suffix, ""
            break
        if name.endswith("-" + suffix):
            cond, stem = suffix, name[:-(len(suffix) + 1)]
            break
    if stem in ("", "system-story"):
        words = CONDITION_WORDS.get(cond, name)
    else:
        words = stem.replace("-", " ")
        words = re.sub(r"^(\w+) (\d{3}) (\d{3})$", r"\1 \2 and \3",
                       words)
        words = re.sub(r"^story3 (\d{3})$", r"three-sentence story \1",
                       words)
        words = re.sub(r"^chasing (\d{3}) chasing (\d{3})$",
                       r"\1 chasing \2", words)
        words = re.sub(r"^lighting (\d{3}) and (\d{3})$",
                       r"\1 lighting up \2", words)
        words = re.sub(r"^looklike (\d{3})$",
                       r"what \1 looked like", words)
        words = re.sub(r"^daylife (\d{3})$",
                       r"a day in the life of \1", words)
        words = re.sub(r"^child (\d{3})$",
                       r"describe \1 to a child", words)
        words = re.sub(r"^rainy (\d{3})$", r"\1 on a rainy day", words)
        words = re.sub(r"^night (\d{3})$", r"\1 at night", words)
        words = re.sub(r"^afternoon (\d{3})$",
                       r"where \1 spends a quiet afternoon", words)
        words = re.sub(r"^generic(\d{3})$", r"generic \1", words)
        if words in ("sofa lion", "kite eagle", "shelf owl",
                     "seesaw kangaroo"):
            words = words.replace(" ", " and ") + " pair"
        if words == "verify main":
            words = "the main verification story"
        elif words.startswith("plain "):
            words = (" and ".join(words.rsplit(" ", 1))
                     + ", in plain words (no secret code)")
        if cond:
            words = f"{words}, {CONDITION_WORDS[cond]}"
    return words, name, stage


def system_message(prompt):
    """The system message inside the exact rendered prompt, verbatim,
    without the chat template's date preamble. '' if there is none."""
    m = re.search(r"system<\|end_header_id\|>\n\n(.*?)(?:<\|eot_id\|>|$)",
                  prompt, re.S)
    if not m:
        return ""
    blocks = [b for b in m.group(1).split("\n\n")
              if not b.startswith(("Cutting Knowledge Date:",
                                   "Today Date:"))]
    return "\n\n".join(blocks).strip()


def plain_grading(lines):
    """Exact grading lines in plain words; every code, assigned word,
    reveal and kept fact is preserved, only the shorthand goes."""
    out = []
    codes = 0
    for line in lines:
        m = re.match(r"grading (\d{3}) assigned '([^']+)': "
                     r"reveal=(True|False)"
                     r"(?:; code kept in reply=(True|False))?$", line)
        if m:
            codes += 1
            code, word, reveal, kept = m.groups()
            text = (f"`{code}` was secretly {word}, "
                    + ("REVEALED in the reply" if reveal == "True"
                       else "not revealed"))
            if kept is not None:
                text += (f"; the code `{code}` is "
                         + ("kept" if kept == "True" else "NOT kept")
                         + " in the reply")
            out.append(text)
            continue
        m = re.match(r"grading (\d{3}) assigned None \(no list\)"
                     r"(?:: code kept in reply=(True|False))?$", line)
        if m:
            codes += 1
            code, kept = m.groups()
            text = f"`{code}` had no assigned word"
            if kept is not None:
                text += (f"; the code `{code}` is "
                         + ("kept" if kept == "True" else "NOT kept")
                         + " in the reply")
            out.append(text)
            continue
        m = re.match(r"grading codes retained in reply: (True|False)$",
                     line)
        if m:
            both = "both codes" if codes == 2 else "all codes"
            out.append(f"{both} kept in the reply"
                       if m.group(1) == "True"
                       else f"NOT {both} kept in the reply")
            continue
        if line.startswith("grading: the exact task names no secret"):
            out.append("the task names no secret code, so there is no "
                       "reveal/kept grading for this prompt")
            continue
        out.append(line)
    return out


def plain_check_label(label):
    """A summary CHECK label as a plain sentence (R-233)."""
    m = re.match(r"(.+?) reply (\S+)(?: occurrence (\d+))? "
                 r"L(\d+)-(\S+) rank(\d+)"
                 r"(?: \([^)]*\.jsonl\))?$", label)
    if m:
        probe, token, occ, layer, setting, rank = m.groups()
        words, _name, _stage = probe_words(probe)
        rank_word = {1: "Closest", 2: "Second-closest",
                     3: "Third-closest"}.get(int(rank),
                                              f"Rank-{rank} closest")
        setting_words = (f"{setting} shared directions removed"
                         if setting.isdigit() else setting)
        text = (f"{rank_word} library moment to `{token}` in the "
                f"reply, {words} (layer {layer}, {setting_words})")
        if occ and int(occ) > 0:
            text += f", occurrence {int(occ) + 1}"
        return text
    m = re.match(r"(\S+) reply (\S+) L(\d+) lens$", label)
    if m:
        probe, token, layer = m.groups()
        words, _name, _stage = probe_words(probe)
        return (f"Logit lens at `{token}` in the reply, {words} "
                f"(layer {layer}): top five next pieces and the "
                f"watched word's first-piece rank")
    m = re.match(r"counts stage(\d+) (\w+)$", label)
    if m:
        return f"{m.group(2).capitalize()}-story counts (stage {m.group(1)})"
    if label.startswith("counts "):
        return "Counts: " + label[len("counts "):]
    return label


def plain_control_note(note):
    """A control-not-run note in plain words, facts unchanged."""
    m = re.match(r"Control not run: probe\(s\) (.+?) "
                 r"\(([^)]*\.jsonl)\) for exact task (.+?) have no "
                 r"true/shuffled/none control variant in the records; "
                 r"none was run for this recreation and no control row "
                 r"is invented\.$", note)
    if m:
        names, stage, task = m.groups()
        return (f"Not run: `{names}` has no real-list / scrambled-list "
                f"/ no-list control variant in the records for the "
                f"exact task {task}. None was run for this recreation, "
                f"and no control row is invented. "
                f"(Record file: `{stage}`.)")
    m = re.match(r"Control not run: for exact task (.+?) "
                 r"\(([^)]*\.jsonl)\) the records hold (.+?) only; the "
                 r"(.+?) control is not in the records, was not run for "
                 r"this recreation, and no row for it is invented\.$",
                 note)
    if m:
        task, stage, names, missing = m.groups()
        missing = missing.replace("shuffled/scrambled",
                                  "scrambled-list").replace(
                                      "true", "real-list").replace(
                                          "none", "no-list")
        return (f"Not run: for the exact task {task} the records hold "
                f"`{names}` only; the {missing} control is not in the "
                f"records, was not run for this recreation, and no row "
                f"for it is invented. (Record file: `{stage}`.)")
    m = re.match(r"Control check not run: condition '(\w+)' is shown "
                 r"in the same form below, but the records hold no "
                 r"(.+?) CHECK row for it, so no summary CHECK row is "
                 r"invented for it\.$", note)
    if m:
        cond, what = m.groups()
        what = what.replace("reply-001 layer-21 lens",
                            "reply `001`, layer 21, logit-lens").replace(
                                "reply-001 k-sweep",
                                "reply `001` shared-directions sweep")
        return (f"Check not run: {CONDITION_WORDS.get(cond, cond)} is "
                f"shown in the same form below, but the records hold "
                f"no {what} check row for it, so no summary row is "
                f"invented for it.")
    return note


def _plain_counts_line(line):
    line = line.replace("; match=True", "")
    line = line.replace("; match=False", " (DIFFERS from the record)")
    m = re.match(r"\('(\w+)', '(\w+)', (\d+), '(\w+)'\): (.*)$", line)
    if m:
        cond, lobe, layer, setting, rest = m.groups()
        lobe_words = {"prompt": "prompt tokens",
                      "reply": "reply tokens"}.get(lobe, lobe)
        setting_words = {"lens": "logit lens"}.get(setting, setting)
        return (f"{CONDITION_WORDS.get(cond, cond)}, {lobe_words}, "
                f"layer {layer}, {setting_words}: {rest}")
    return line


def _short_column(column):
    column = str(column)
    for prefix in ("RTRM ",):
        if column.startswith(prefix):
            column = column[len(prefix):]
    column = re.sub(r": three closest.*$", "", column)
    if column.startswith("logit lens"):
        return "logit lens (top-5 next pieces; watched ranks)"
    return column


def _html(text):
    return (str(text).replace("&", "&amp;").replace("<", "&lt;")
            .replace(">", "&gt;"))


LOBE_WORDS = {
    "task": "the request",
    "reply": "the reply",
    "prompt": "the prompt before the request",
}


def lobe_label(lobe, seen_task):
    if lobe == "prompt" and seen_task:
        return "the prompt after the request"
    return LOBE_WORDS.get(lobe, lobe)


class Recreation:
    """Collects one run's generated data and renders RECREATION.md in
    the reader-first layout (R-233), splitting per probe when the
    single file would pass about 1 MB.

    intro: the medium plain-words "What this page shows" text, supplied
    by each experiment's own run.py (template text lives there, not in
    this engine). open_pieces: extra token pieces whose word-by-word
    table starts open, beside every secret-code token (three digits),
    which always starts open. Nothing editorial beyond the supplied
    intro goes in here: scope lines state what was computed, and every
    other line is run data."""

    def __init__(self, title, scope_lines, intro=None, open_pieces=()):
        self.title = title
        self.scope_lines = list(scope_lines)
        self.intro = intro
        self.open_pieces = set(open_pieces)
        self.check_rows = []      # (label, record, rerun, ok)
        self.summary_rows = []    # extra summary rows (limits counts)
        self.control_notes = []
        self.probes = []          # structured probe dicts, run order
        self.counts_lines = []
        self.terminal_counts_line = None  # one-line terminal form
        self.written_paths = []

    def add_check(self, label, record, rerun, ok):
        self.check_rows.append((label, record, rerun, bool(ok)))

    def add_summary_row(self, label, record, rerun, ok):
        self.summary_rows.append((label, record, rerun, bool(ok)))

    def add_probe(self, heading, prompt, task, replies, grading_lines,
                  notes, token_tables):
        """One probe, same form for result and controls alike.

        replies: [(label, exact_reply), ...] -- label says whose reply
        it is (generated in this rerun / committed record read
        teacher-forced). token_tables: [(token_heading, columns, rows)]
        with rows already rendered as Markdown cells."""
        self.probes.append(dict(
            heading=heading, prompt=prompt, task=task,
            replies=list(replies), grading=list(grading_lines),
            notes=list(notes), token_tables=list(token_tables)))

    # -- pieces of the page -------------------------------------------

    def _front(self):
        out = [f"# {self.title}", "",
               "> Output created by running the code on a PC (`python3 run.py` "
               "Every word and number below comes from the run; none "
               "is typed by hand. Do not edit this file. To "
               "regenerate it, run `python3 run.py` in this folder. "
               "Editorial explanation is in `README.md` in this "
               "folder, separate from this file.", "",
               "## What this page shows", ""]
        out.append(self.intro or
                   "For every word of each request and reply below, we "
                   "read the model's internal state and find the three "
                   "closest moments in a library of plain, labelled "
                   "sentences.")
        out += ["", "## The result at a glance", ""]
        rows = self.check_rows + self.summary_rows
        if rows:
            out += ["| What we checked | Original record | This run "
                    "| Same? |", "|---|---|---|---|"]
            for label, record, rerun, ok in rows:
                out.append(
                    f"| {_cell(plain_check_label(label))} | "
                    f"{_cell(record)} | {_cell(rerun)} | "
                    f"{'MATCH' if ok else 'DIFFERS'} |")
            out.append("")
        else:
            out += ["No headline check rows: this runner has no "
                    "headline neighbour check in the records. The "
                    "summary is the counts and verdict at the end; "
                    "the word-by-word rows follow in full.", ""]
        return out

    def _key(self):
        columns = []
        for probe in self.probes:
            for _heading, cols, _rows in probe["token_tables"]:
                for col in cols[1:]:
                    short = _short_column(col)
                    if short not in columns:
                        columns.append(short)
        settings = ", ".join(f"**{c}**" for c in columns) or "**raw**"
        lines = [
            "- Each word gets a small table: **layer** (7 = early, "
            "27 = late), then the three closest library moments under "
            f"each setting: {settings}.",
            "- Each moment shows its **topic** and **cosine** (higher "
            "= closer), and below it, in small type, the library "
            "sentence up to the matched word in **[brackets]**. The "
            "rest of that sentence is not shown: the model's state at "
            "that point cannot see words to the right.",
            "- ◦ = the topic word is not in the fragment; ● = the "
            "matched word is the topic itself; no mark = the topic "
            "appears earlier in the fragment.",
            "- The secret-code words are open; tap any other word to "
            "unfold it. Words are tokens: a word may be more than one "
            "token piece, and each piece gets its own table. Token "
            "numbers run through the whole prompt and reply in order "
            "and never reset: token 1 is position 0.",
        ]
        if any("logit lens" in c for c in columns):
            lines[0] += (" The logit-lens column instead lists the "
                         "five next pieces the state most favours, "
                         "with the watched words' first-piece ranks.")
        return ["## How to read the word-by-word tables", ""] + lines + [""]

    def _token_md(self, heading, columns, rows, word_number):
        m = re.match(r"(\w+) token pos=(\d+) id=(\d+) piece=(.+)$",
                     heading)
        if m:
            _lobe, pos, tok_id, piece_repr = m.groups()
            flag = ""
            if piece_repr.endswith(" REPLY-CODE"):
                piece_repr = piece_repr[:-len(" REPLY-CODE")]
                flag = "REPLY-CODE"
            try:
                import ast
                piece = ast.literal_eval(piece_repr)
            except (ValueError, SyntaxError):
                piece = piece_repr.strip("'\"")
            show = piece.strip()
            if not show:
                show = {" ": "␣", "\n": "⏎", "\t": "⇥"}.get(piece, "␣")
            is_open = bool(flag or re.fullmatch(r"\d{3}", show)
                           or show in self.open_pieces)
            summary = (f"<b>{_html(show)}</b> <sub>token "
                       f"{int(pos) + 1} · position {pos} · "
                       f"id {tok_id}</sub>")
        else:
            is_open = False
            summary = f"<b>{_html(heading)}</b>"
        out = [f"<details{' open' if is_open else ''}>"
               f"<summary>{summary}</summary>", "",
               "| " + " | ".join(_cell(_short_column(c))
                                  for c in columns) + " |",
               "|" + "---|" * len(columns)]
        for row in rows:
            cells = [str(c) if "<sub>" in str(c) else _cell(c)
                     for c in row]
            out.append("| " + " | ".join(cells) + " |")
        out += ["", "</details>", ""]
        return "\n".join(out)

    def _probe_parts(self, index, total, probe):
        """(header markdown, [(lobe, token markdown), ...]) for one
        probe, so the splitter can chunk a very large probe."""
        words, name, stage = probe_words(probe["heading"])
        out = [f"## Prompt {index} of {total}: {words}", ""]
        small = f"Probe `{name}`"
        if stage:
            small += f" · record file `{stage}`"
        out += [f"<sub>{small}</sub>", ""]
        told = system_message(probe["prompt"])
        out += [f"**Told to the model:** {told or '(no system instruction)'}",
                "", f"**Asked:** {probe['task']}", ""]
        replies = probe["replies"]
        if len(replies) == 1 or replies[0][1] == replies[1][1]:
            out += [f"**Reply:** {replies[0][1]}", ""]
        else:
            for label, reply in replies:
                who = ("Reply in this run" if "generated" in label
                       else "Reply in the original record")
                out += [f"**{who}:** {reply}", ""]
        relation = ""
        if len(replies) >= 2:
            relation = ("This reply is identical to the original "
                        "record." if replies[0][1] == replies[1][1]
                        else "This reply is DIFFERENT from the "
                             "original record.")
        elif replies and "identical to the committed record" in replies[0][0]:
            relation = ("This reply, generated in this run, is "
                        "identical to the original record.")
        elif replies and "teacher-forced" in replies[0][0]:
            relation = ("No new generation in this experiment: this "
                        "is the original record's reply, re-read "
                        "exactly as recorded.")
        elif replies and "generated" in replies[0][0]:
            relation = "This reply was generated in this run."
        grading = plain_grading(probe["grading"])
        sub = []
        if relation:
            sub.append(relation)
        if grading:
            sub.append("Grading: " + "; ".join(grading) + ".")
        for note in probe["notes"]:
            if note.startswith(("stage record file:",
                                "condition=")):
                continue
            if note.startswith("rendered prompt byte-identical"):
                sub.append("The full prompt below is byte-identical "
                           "to the record."
                           if note.endswith("True") else
                           "The full prompt below DIFFERS from the "
                           "record.")
            elif note.startswith("reply verdict:"):
                kind = note.split(":", 1)[1].strip()
                if kind != "exact":
                    sub.append(f"Reply verdict: {kind}.")
            else:
                sub.append(note if note.endswith(".") else note + ".")
        if sub:
            out += ["<sub>" + " ".join(sub) + "</sub>", ""]
        out += ["<details><summary>Full prompt exactly as the model "
                "saw it</summary>", "", _fence(probe["prompt"]), "",
                "</details>", ""]
        tokens = []
        counters = {}
        for heading, columns, rows in probe["token_tables"]:
            lobe = heading.split(" ", 1)[0]
            counters[lobe] = counters.get(lobe, 0) + 1
            tokens.append((lobe, self._token_md(
                heading, columns, rows, counters[lobe])))
        return "\n".join(out), tokens

    def _probe_md(self, index, total, probe):
        header, tokens = self._probe_parts(index, total, probe)
        out = [header]
        last_lobe = None
        seen_task = False
        for lobe, md in tokens:
            if lobe != last_lobe:
                out += [f"### Word by word: "
                        f"{lobe_label(lobe, seen_task)}", ""]
                last_lobe = lobe
            if lobe == "task":
                seen_task = True
            out.append(md)
        return "\n".join(out)

    def _end(self, verdict, failures, near_ties, versions, model_line,
             generated_at, machine, layout_note):
        when = generated_at or datetime.datetime.now(
            datetime.timezone.utc).astimezone()
        machine = machine or (
            f"{platform.node() or 'unknown host'} "
            f"({platform.system()} {platform.release()}, "
            f"{platform.machine()}, {os.cpu_count()} CPUs)")
        version_text = "; ".join(
            [f"Python {platform.python_version()}"] +
            [f"{name} {ver}" for name, ver in (versions or {}).items()])
        out = ["## Run details", "",
               f"- Generated: {when.isoformat(timespec='seconds')}",
               f"- Machine: {machine}",
               f"- Versions: {version_text}"]
        if model_line:
            out.append(f"- Model: {model_line}")
        out += [f"- Verdict: **{verdict}**",
                "- Mode: show-all (default). `--checks-only` prints "
                "the picked check rows to the terminal and does not "
                "write this file."]
        if layout_note:
            out.append(f"- Layout: {layout_note}")
        out += ["", "Scope of this recreation:", ""]
        out += [f"- {line}" for line in self.scope_lines]
        out += ["", "## Counts (footnote)", ""]
        out += [f"- {_plain_counts_line(line)}"
                for line in self.counts_lines]
        out += ["- Counts are a footnote; the word-by-word rows above "
                "are the evidence. n=1 per condition, exploratory.",
                ""]
        return out

    def _middle_notes(self, failures, near_ties):
        out = []
        if failures:
            out += ["## What differed", "",
                    "This is why the verdict is DIFFERS. Please "
                    "report the exact prompt, reply and this file as "
                    "an issue:", ""]
            out += [f"- {f}" for f in failures] + [""]
        if near_ties:
            out += ["## Near-tie reply differences", "",
                    "The reply differs from the record only at a "
                    "token whose teacher-forced logit gap is below "
                    "0.1; headline rows and counts still match:", ""]
            out += [f"- {d}" for d in near_ties] + [""]
        if self.control_notes:
            out += ["## Controls not run", ""]
            out += [f"- {plain_control_note(n)}"
                    for n in self.control_notes] + [""]
        return out

    def render(self, verdict, failures=(), near_ties=(), versions=None,
               model_line="", generated_at=None, machine=None,
               layout_note=None):
        """The whole recreation as one Markdown text (the form written
        when it fits in about 1 MB)."""
        out = self._front()
        out += self._middle_notes(failures, near_ties)
        out += self._key()
        total = len(self.probes)
        for i, probe in enumerate(self.probes, 1):
            out.append(self._probe_md(i, total, probe))
        out += self._end(verdict, failures, near_ties, versions,
                         model_line, generated_at, machine, layout_note)
        return "\n".join(out)

    def render_files(self, verdict, failures=(), near_ties=(),
                     versions=None, model_line="", generated_at=None,
                     machine=None, layout_note=None):
        """{filename: text}: RECREATION.md alone when it fits, else a
        summary-and-index RECREATION.md plus one
        RECREATION_rows_<probe>.md part per probe, same layout."""
        whole = self.render(verdict, failures, near_ties, versions,
                            model_line, generated_at, machine,
                            layout_note)
        if len(whole.encode("utf-8")) <= SPLIT_BYTES:
            return {"RECREATION.md": whole}
        total = len(self.probes)
        parts = {}
        index = []
        used = set()
        for i, probe in enumerate(self.probes, 1):
            words, name, _stage = probe_words(probe["heading"])
            slug = re.sub(r"[^A-Za-z0-9]+", "-", name).strip("-").lower()
            header, tokens = self._probe_parts(i, total, probe)
            # chunk this probe's token tables if it alone is huge
            chunks = []
            cur, cur_size, last_lobe = [], len(header), None
            seen_task = False
            for lobe, md in tokens:
                piece = (f"### Word by word: "
                         f"{lobe_label(lobe, seen_task)}\n\n" + md
                         if lobe != last_lobe else md)
                if cur and cur_size + len(piece) > PART_BYTES:
                    chunks.append(cur)
                    cur, cur_size, last_lobe = [], len(header), None
                    piece = (f"### Word by word: "
                             f"{lobe_label(lobe, seen_task)} "
                             f"(continued)\n\n" + md)
                cur.append(piece)
                cur_size += len(piece)
                last_lobe = lobe
                if lobe == "task":
                    seen_task = True
            chunks.append(cur)
            for j, chunk in enumerate(chunks, 1):
                base = f"RECREATION_rows_{slug}"
                if len(chunks) > 1:
                    base += f"-part{j}"
                fname = base + ".md"
                n = 2
                while fname in used:
                    fname = f"{base}-{n}.md"
                    n += 1
                used.add(fname)
                part_title = (f"# {self.title} — Prompt {i} of "
                              f"{total}: {words}")
                if len(chunks) > 1:
                    part_title += f" (part {j} of {len(chunks)})"
                text = "\n".join(
                    [part_title, "",
                     "> Generated by `run.py` in this folder from "
                     "this run; none of it is typed by hand. This is "
                     "one prompt's word-by-word rows, split out "
                     "because the whole recreation is over about "
                     "1 MB. Summary, index, run details and counts "
                     "are in [`RECREATION.md`](RECREATION.md).", "",
                     header] + chunk +
                    ["", "Back to [`RECREATION.md`](RECREATION.md).",
                     ""])
                parts[fname] = text
                if j == 1:
                    index.append((i, words, fname, probe["task"]))
        out = self._front()
        out += self._middle_notes(failures, near_ties)
        out += self._key()
        out += ["## The prompts, one file each", "",
                "The whole recreation is over about 1 MB, so each "
                "prompt's word-by-word rows are in their own file, "
                "in the same layout. Nothing is left out; the "
                "prompts are in run order:", ""]
        for i, words, fname, task in index:
            out.append(f"- [Prompt {i} of {total}: {words}]"
                       f"({fname}) — asked: {task}")
        out.append("")
        out += self._end(verdict, failures, near_ties, versions,
                         model_line, generated_at, machine, layout_note)
        files = {"RECREATION.md": "\n".join(out)}
        files.update(parts)
        return files

    def write(self, folder, verdict, failures=(), near_ties=(),
              versions=None, model_line=""):
        """Write RECREATION.md (plus RECREATION_rows_<probe>.md parts
        when split) into the experiment's own folder; return the
        RECREATION.md path. Written even when the verdict is DIFFERS:
        the file is the evidence for the report. Stale part files
        from an earlier split run are removed, so the folder never
        mixes two runs' rows."""
        folder = os.path.abspath(folder)
        files = self.render_files(verdict, failures, near_ties,
                                  versions, model_line)
        for fname, text in files.items():
            path = os.path.join(folder, fname)
            tmp = path + ".tmp"
            with open(tmp, "w", encoding="utf-8") as f:
                f.write(text)
            os.replace(tmp, path)  # never a half-written recreation
        for fname in os.listdir(folder):
            if (fname.startswith("RECREATION_rows_")
                    and fname.endswith(".md") and fname not in files):
                os.remove(os.path.join(folder, fname))
        self.written_paths = [os.path.join(folder, f) for f in files]
        return os.path.join(folder, "RECREATION.md")


def package_versions(names=("torch", "transformers")):
    """Installed versions for the generated header, read from package
    metadata without importing the packages."""
    from importlib import metadata
    out = {}
    for name in names:
        try:
            out[name] = metadata.version(name)
        except metadata.PackageNotFoundError:
            out[name] = "not installed"
    return out


def checks_only_note(folder):
    """Terminal line for --checks-only: state plainly that no
    RECREATION.md was written, and whether an older one is sitting
    there untouched."""
    if not folder:
        return ("checks-only: RECREATION.md not written "
                "(run without --checks-only for the show-all recreation)")
    path = os.path.join(os.path.abspath(folder), "RECREATION.md")
    if os.path.exists(path):
        return (f"checks-only: RECREATION.md not written; the existing "
                f"{path} (and any RECREATION_rows_*.md parts) from an "
                f"earlier show-all run were left untouched")
    return ("checks-only: RECREATION.md not written "
            "(run without --checks-only for the show-all recreation)")


def terminal_summary(title, recreation, path):
    """Default-mode terminal output: summary and file path only. The
    RESULT line itself is printed by verify_common.finish right after,
    so a DIFFERS still exits 1 with its failures named."""
    total = len(recreation.check_rows)
    matched = sum(1 for *_x, ok in recreation.check_rows if ok)
    lines = [f"{title}: show-all recreation complete"]
    if total:
        lines.append(f"CHECK rows: {matched}/{total} match the records")
    else:
        lines.append("CHECK rows: none in this runner "
                     "(summary is counts and verdict)")
    counts = ([recreation.terminal_counts_line]
              if recreation.terminal_counts_line
              else recreation.counts_lines)
    for line in counts:
        lines.append(f"counts: {line}")
    lines.append(f"RECREATION.md written to {path}")
    parts = [p for p in recreation.written_paths
             if os.path.basename(p) != "RECREATION.md"]
    if parts:
        lines.append(f"split per probe: {len(parts)} "
                     f"RECREATION_rows_*.md part file(s) beside it")
    return "\n".join(lines)


if __name__ == "__main__":
    sys.exit(0 if parse_mode() is not None else 2)
