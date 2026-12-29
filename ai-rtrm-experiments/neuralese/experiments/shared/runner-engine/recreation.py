#!/usr/bin/env python3
"""Generated RECREATION.md writer shared by every experiment runner.

R-226 (Paul, 2026-12-28): ``run.py`` is the generator. No RECREATION.md
row is hand-made: every prompt, reply, grading line, neighbour row,
CHECK row and count in the file is data produced by that run, presented
in the form of the RTRM style guide (exact prompt and reply verbatim,
every task-lobe and reply token with its three closest library tokens
as left-context fragments, raw beside pc64, controls in the same form,
counts as a footnote). Editorial explanation stays in each experiment's
README.md, separate from this generated file.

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


def neighbour_cell(rows):
    """Three closest library tokens, one Markdown cell.

    rows: [(cosine, topic, left_fragment, topic_where), ...] as returned
    by the caller's RTRM readout. Cosine and distance (= 1 - cosine)
    both shown, per the style guide; the fragment ends at the matched
    token in [brackets] and the topic position is labelled."""
    parts = []
    for i, (cos, topic, fragment, where) in enumerate(rows, 1):
        parts.append(
            f"{i}. {cos:.4f} (distance {1.0 - cos:.4f}) {topic} "
            f"{fragment} ({where})")
    return _cell("<br>".join(parts))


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


class Recreation:
    """Collects one run's generated data and renders RECREATION.md.

    Nothing editorial goes in here: scope lines state what was computed
    (tokens, layers, settings, which reply the states were read from),
    and every other line is run data. Interpretation belongs in the
    experiment README."""

    def __init__(self, title, scope_lines):
        self.title = title
        self.scope_lines = list(scope_lines)
        self.check_rows = []      # (label, record, rerun, ok)
        self.summary_rows = []    # extra summary rows (limits counts)
        self.control_notes = []
        self.probe_sections = []  # rendered Markdown, in run order
        self.counts_lines = []
        self.terminal_counts_line = None  # one-line terminal form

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
        out = [f"### {heading}", "",
               "Exact rendered prompt, verbatim:", "", _fence(prompt), "",
               f"Exact task: {task!r}", ""]
        for label, reply in replies:
            out += [f"{label}: {reply!r}", ""]
        out += list(grading_lines) + [""]
        out += list(notes) + ([""] if notes else [])
        for token_heading, columns, rows in token_tables:
            out += [f"#### {token_heading}", "",
                    "| " + " | ".join(_cell(c) for c in columns) + " |",
                    "|" + "---|" * len(columns)]
            for row in rows:
                out.append("| " + " | ".join(_cell(c) for c in row) + " |")
            out.append("")
        self.probe_sections.append("\n".join(out))

    def render(self, verdict, failures=(), near_ties=(), versions=None,
               model_line="", generated_at=None, machine=None):
        versions = versions or {}
        when = generated_at or datetime.datetime.now(
            datetime.timezone.utc).astimezone()
        machine = machine or (
            f"{platform.node() or 'unknown host'} "
            f"({platform.system()} {platform.release()}, "
            f"{platform.machine()}, {os.cpu_count()} CPUs)")
        version_text = "; ".join(
            [f"Python {platform.python_version()}"] +
            [f"{name} {ver}" for name, ver in versions.items()])
        out = [
            f"# RECREATION — {self.title}",
            "",
            "> GENERATED FILE — do not edit. `run.py` in this folder "
            "generated every row below from this run; no row is "
            "hand-made. To regenerate, run `python3 run.py` in this "
            "folder (default show-all). Editorial explanation is in "
            "`README.md` in this folder, separate from this file.",
            "",
            f"- Generated: {when.isoformat(timespec='seconds')}",
            f"- Machine: {machine}",
            f"- Versions: {version_text}",
        ]
        if model_line:
            out.append(f"- Model: {model_line}")
        out += [f"- Verdict: **{verdict}**",
                "- Mode: show-all (default). `--checks-only` prints the "
                "picked CHECK rows to the terminal and does not write "
                "this file.",
                "",
                "## Scope of this recreation",
                ""]
        out += [f"- {line}" for line in self.scope_lines]
        out += ["", "## Summary: CHECK rows, record beside this rerun", ""]
        rows = self.check_rows + self.summary_rows
        if rows:
            out += ["| Check | Record | This rerun | Verdict |",
                    "|---|---|---|---|"]
            for label, record, rerun, ok in rows:
                out.append(
                    f"| {_cell(label)} | {_cell(record)} | "
                    f"{_cell(rerun)} | "
                    f"{'MATCH' if ok else 'DIFFERS'} |")
            out.append("")
        else:
            out += ["No CHECK rows: this runner has no headline "
                    "neighbour check in the records. The summary is the "
                    "counts and verdict below; the recreation rows "
                    "follow in full.", ""]
        if near_ties:
            out += ["Near-tie reply divergences (reply diverges only at "
                    "a token whose teacher-forced logit gap is below "
                    "0.1; headline rows and counts still match):", ""]
            out += [f"- {d}" for d in near_ties] + [""]
        if failures:
            out += ["Failures (this is why the verdict is DIFFERS; "
                    "please report the exact prompt, reply and this "
                    "file as an issue):", ""]
            out += [f"- {f}" for f in failures] + [""]
        if self.control_notes:
            out += ["## Controls not run", ""]
            out += [f"- {n}" for n in self.control_notes] + [""]
        out += ["## Recreation, probe by probe", "",
                "Controls are shown in the same form as the result, "
                "for every probe present in the records. Each neighbour "
                "is the left-context fragment ending at the matched "
                "library token in [brackets], with cosine and distance "
                "(1 - cosine); the topic position (before the matched "
                "token / identity case / not in the left fragment) is "
                "labelled on every row.", ""]
        out += self.probe_sections
        out += ["## Counts footnote", ""]
        out += [f"- {line}" for line in self.counts_lines]
        out += ["- Counts are a footnote; the recreation rows above "
                "are the evidence. n=1 per condition, exploratory.",
                ""]
        return "\n".join(out)

    def write(self, folder, verdict, failures=(), near_ties=(),
              versions=None, model_line=""):
        """Write RECREATION.md into the experiment's own folder and
        return its absolute path. Written even when the verdict is
        DIFFERS: the file is the evidence for the report."""
        path = os.path.join(os.path.abspath(folder), "RECREATION.md")
        text = self.render(verdict, failures, near_ties, versions,
                           model_line)
        tmp = path + ".tmp"
        with open(tmp, "w", encoding="utf-8") as f:
            f.write(text)
        os.replace(tmp, path)  # never a half-written recreation
        return path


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
    path = os.path.join(os.path.abspath(folder), "RECREATION.md")
    if os.path.exists(path):
        return (f"checks-only: RECREATION.md not written; the existing "
                f"{path} from an earlier show-all run was left untouched")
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
    return "\n".join(lines)


if __name__ == "__main__":
    sys.exit(0 if parse_mode() is not None else 2)
