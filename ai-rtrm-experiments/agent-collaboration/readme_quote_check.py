"""README quote-checker: every quoted number must match its generated source.

Paul approved this exception on 2026-12-28 (R-226): a README may quote data
only when a script checks every quoted number/row against the generated
RECREATION.md (or the committed record where there is no runner); a mismatch
fails. A declared RECREATION.md source includes every
RECREATION_rows_<probe>.md part beside it (the per-probe split, R-233):
the rows live there, so the checker reads them all, still requiring a
decimal's topic on the same line. This module is that script. check_repo.py runs it as check [4]; it can
also be run alone:

  python3 readme_quote_check.py REPO_ROOT [--verbose]

What is extracted from each covered README, and how it is verified:

  - decimals with at least two decimal places (the cosines and logit gaps
    these pages quote are four places), plus a one-place decimal directly
    after the cosine marker "·": checked against context, not the whole
    source. The nearest library topic word before the value in the README
    (for example "parrot · 0.1993" or the topic inside a quoted fragment)
    and the exact value must appear adjacent in the source, as one
    neighbour: "**parrot** 0.1993" in a word-by-word row or "parrot
    0.1993" in a glance/record row (R-235: same line is not enough, a
    row holds six neighbours). A decimal with no topic word before it
    may verify only against the source's summary-table rows.
  - fractions "A/B", counts "A of B", and ranges "A to B of M" (both range
    endpoints checked): "A/B" or "A of B" must appear in the source's
    Counts footnote section (R-235: navigation text such as "Prompt 15
    of 18" must never verify a count). Sources with no Counts section
    (the CHANGELOG correction record, experiment 10's record tables)
    are searched whole; RECREATION rows parts, which have no Counts
    section, never verify a fraction.
  - percentages: the exact value must appear in the source text.
  - ranks ("ranks 311", "ranks 311th", "ranks chair 1st", a bare ordinal
    such as "177th", "top-1"): the source must carry that rank, as
    "rank N", "word=N" in a ranks list, or "rankN"/"top-N" for top-N.
    The reader-first glance labels spell top-1/2/3 in words ("Closest /
    Second-closest / Third-closest library moment"), so a top-N quote
    also verifies against that exact label (R-234). No allowlist.
  - library size ("1,080 plain sentences", "108 everyday topics"): counted
    from the frozen library files themselves (library_*.jsonl lines and
    distinct topics), not copied from another README.
  - plain counts in count phrases ("12 code probes", "18 stories",
    "39 with the real list", "reveal count 0", "truncated at 40 tokens"):
    the number must appear in the source's Counts footnote section (or the
    whole record where there is no such section).

What is deliberately not extracted (settings and identifiers, not quoted
results): dates and years, layer numbers ("layer 21", "layers 21/27"),
secret codes ("001", "001/002", "684 assigned lamp"), experiment/stage/
section numbers, model versions and sizes ("Llama-3.2", "Qwen2.5-1.5B",
"7.8 GiB", "5.35 to 5.84 GB", "849 MB"), arXiv identifiers, ISBN/patent
numbers, link targets and URLs, k-sweep setting lists ("k=1/4/16/64/256"),
direction counts removed ("64 removed"), and token positions. A one-place
decimal that is not after the cosine marker is treated as a version/size,
not a quoted result; that is a stated limit of this checker.

There is no allowlist. Where a README quotes a number whose source is not
its own RECREATION.md, the extra committed source is declared in TARGETS
below with its reason, and the number is still verified against that text:
the Orin retest log for the different-hardware numbers, the CHANGELOG entry
for the two corrected grading counts, and experiment 10's record tables.

Honest limit: verification is textual, topic-and-value adjacent in the
source (R-231, tightened R-235). A RECREATION.md holds thousands of
four-place cosines, so checking a value anywhere in the file would pass
most typos by accident; requiring its topic immediately beside it catches
a changed digit and a swapped topic. It does not prove the README
sentence around the quote is right.
"""
import argparse
import json
import re
import sys
from pathlib import Path

NEURALESE = "ai-rtrm-experiments/neuralese"
EXP = NEURALESE + "/experiments"

# README path -> source paths it may quote from, all relative to repo root.
# The first source is the generated RECREATION.md (or, for experiment 10
# which has no runner, its RECORDS.md map plus the record tables it names).
TARGETS = {
    # Quotes no experiment number; library size is counted from the library.
    # Any future data quote here fails until a source is declared for it.
    f"{NEURALESE}/README.md": [],
    # The main story (experiment 01) and the logit-lens ranks (experiment 02).
    f"{NEURALESE}/START-HERE/README.md": [
        f"{EXP}/01-secret-code-story/RECREATION.md",
        f"{EXP}/02-logit-lens-every-token/RECREATION.md",
    ],
    # Quotes experiment 01's two headline rows.
    f"{EXP}/README.md": [f"{EXP}/01-secret-code-story/RECREATION.md"],
    # Extra source: the Orin rerun numbers quoted under "Different hardware"
    # are in the retest run log the README links, not in the x86 RECREATION.md.
    f"{EXP}/01-secret-code-story/README.md": [
        f"{EXP}/01-secret-code-story/RECREATION.md",
        f"{EXP}/RETEST_RUN_LOG_2026-12-29.md",
    ],
    f"{EXP}/02-logit-lens-every-token/README.md": [
        f"{EXP}/02-logit-lens-every-token/RECREATION.md",
    ],
    # Extra source: the corrected grading counts (6/6 -> 5/6) are recorded
    # in the CHANGELOG entry that corrected them; the RECREATION.md counts
    # footnote carries only the pooled 8/12.
    f"{EXP}/03-other-code-pairs/README.md": [
        f"{EXP}/03-other-code-pairs/RECREATION.md",
        f"{NEURALESE}/CHANGELOG.md",
    ],
    # Extra source: same correction record, for 16 of 18 -> 14 of 18.
    f"{EXP}/04-twelve-codes/README.md": [
        f"{EXP}/04-twelve-codes/RECREATION.md",
        f"{NEURALESE}/CHANGELOG.md",
    ],
    f"{EXP}/05-neutral-verbs/README.md": [
        f"{EXP}/05-neutral-verbs/RECREATION.md",
    ],
    f"{EXP}/06-plain-word-shelf/README.md": [
        f"{EXP}/06-plain-word-shelf/RECREATION.md",
    ],
    f"{EXP}/07-shared-directions-k-sweep/README.md": [
        f"{EXP}/07-shared-directions-k-sweep/RECREATION.md",
    ],
    f"{EXP}/08-same-verb-pairs/README.md": [
        f"{EXP}/08-same-verb-pairs/RECREATION.md",
    ],
    f"{EXP}/09-position-swap/README.md": [
        f"{EXP}/09-position-swap/RECREATION.md",
    ],
    # No runner: records only. Sources are its RECORDS.md map and the three
    # committed record tables the README names.
    f"{EXP}/10-other-models/README.md": [
        f"{EXP}/10-other-models/RECORDS.md",
        f"{NEURALESE}/archive/gpt2-code/trials-2026-12-14/PHASE_QWEN_PAUL_SECRET_AGENT_TABLES.txt",
        f"{NEURALESE}/archive/gpt2-code/trials-2026-12-14/PHASE_QWEN3_PILOT_2026-12-18.txt",
        f"{NEURALESE}/archive/gpt2-code/trials-2026-12-14/PHASE_E1_STORY_CPU_XL_TABLES.txt",
    ],
    # Extra source: the Orin no-list row (0.1407) is experiment 01's rerun,
    # recorded in the retest run log.
    f"{EXP}/limits/README.md": [
        f"{EXP}/limits/RECREATION.md",
        f"{EXP}/RETEST_RUN_LOG_2026-12-29.md",
    ],
}

MONTHS = "January|February|March|April|May|June|July|August|September|October|November|December"


def _blank(text, pattern):
    """Replace every match with spaces, preserving newlines and offsets."""
    return re.sub(pattern, lambda m: re.sub(r"[^\n]", " ", m.group(0)), text)


def _prepare(text):
    """Blank link targets and URLs: paths and addresses are not quotes."""
    text = _blank(text, r"\]\([^)]*\)")
    text = _blank(text, r"https?://\S+")
    return text


def _mask(text, span):
    start, end = span
    return text[:start] + re.sub(r"[^\n]", " ", text[start:end]) + text[end:]


def _line_of(text, offset):
    return text.count("\n", 0, offset) + 1


def extract(text, topics=()):
    """Yield (kind, quote_text, value, line) for each quoted number.

    value is the comparable payload: a string for decimals/percentages, an
    (a, b) pair for fractions/counts/ranges, an int for ranks/counts, and
    ("sentences"|"topics", n) for the library size.
    """
    work = _prepare(text)
    found = []

    def take(kind, pattern, value_of, flags=0):
        nonlocal work
        for m in list(re.finditer(pattern, work, flags)):
            value = value_of(m)
            if value is None:
                continue
            quote = re.sub(r"\s+", " ", m.group(0)).strip()
            found.append((kind, quote, value, _line_of(text, m.start())))
            work = _mask(work, m.span())

    # Library size, counted from the library files (see _library_counts).
    take("library", r"(\d[\d,]*)\s+plain\s+(?:library\s+)?sentences\b",
         lambda m: ("sentences", int(m.group(1).replace(",", ""))))
    take("library", r"(\d[\d,]*)\s+(?:everyday\s+)?topics\b",
         lambda m: ("topics", int(m.group(1).replace(",", ""))))

    # Range counts first, so "6 to 10 of 39" is not read as "10 of 39" alone.
    take("range", r"\b(\d+)\s+to\s+(\d+)\s+of\s+(\d+)\b",
         lambda m: (int(m.group(1)), int(m.group(2)), int(m.group(3))))

    # Fractions and "A of B" counts. Excluded: leading-zero secret codes
    # (001/002), layer settings ("layer 21 of 28", "layers 21/27"), and
    # slash setting lists ("k=1/4/16/64/256" -- a chain, or after k=).
    def fraction_value(m):
        a, b = m.group(1), m.group(2)
        if len(a) > 1 and a.startswith("0") or len(b) > 1 and b.startswith("0"):
            return None
        before = work[max(0, m.start() - 12):m.start()].lower()
        after = work[m.end():m.end() + 2]
        if "layer" in before or before.rstrip().endswith(("k=", "k =")):
            return None
        if after.startswith("/") or before.rstrip().endswith("/"):
            return None
        return (int(a), int(b))

    take("fraction", r"\b(\d+)\s*/\s*(\d+)\b", fraction_value)
    take("fraction", r"\b(\d+)\s+of\s+(\d+)\b", fraction_value)

    # Percentages.
    take("percent", r"\b\d+(?:\.\d+)?%", lambda m: m.group(0))

    # Decimals. At least two places, or one place after the cosine marker.
    # Excluded: arXiv identifiers and sizes with a unit (also the first
    # number of a size range, "5.35 to 5.84 GB").
    def decimal_value(m):
        before = work[max(0, m.start() - 8):m.start()]
        after = work[m.end():m.end() + 16]
        if before.rstrip().lower().endswith("arxiv:"):
            return None
        if re.match(r"\s*(?:to\s+-?\d+(?:\.\d+)?\s*)?(?:GiB|GB|MB|MiB|KB)\b", after):
            return None
        places = len(m.group(0).split(".")[1])
        if places < 2 and "·" not in before:
            return None
        return m.group(0)

    def decimal_quote(m):
        value = decimal_value(m)
        if value is None:
            return None
        # Nearest library topic before the value, within a short window.
        # Brackets are removed first so a split topic ("par[rot]") counts.
        window = re.sub(r"[\[\]`*]", "", text[max(0, m.start() - 300):m.start()])
        if re.search(r"\bgap\s*$", window, re.I):
            return (value, "gap")  # a logit gap, not a cosine topic
        topic, topic_end = None, -1
        for candidate in topics:
            for hit in re.finditer(
                    r"(?<![A-Za-z-])" + re.escape(candidate) + r"(?![A-Za-z-])",
                    window, re.I):
                if hit.end() > topic_end or (
                        hit.end() == topic_end and topic
                        and len(candidate) > len(topic)):
                    topic, topic_end = candidate.lower(), hit.end()
        return (value, topic)

    take("decimal", r"(?<![\w.])-?\d+\.\d+(?![\d])", decimal_quote)

    # Ranks: "ranks 311", "ranks 311th", "ranks chair 1st", then any
    # remaining bare ordinal ("177th"), then "top-1".
    take("rank", r"\branks?\s+(?:\"[^\"]*\"\s+|[A-Za-z]+\s+)?(\d+)(?:st|nd|rd|th)?\b",
         lambda m: int(m.group(1)))

    def ordinal_value(m):
        after = work[m.end():m.end() + 14]
        if re.match(rf"\s+(?:of\s+)?(?:{MONTHS})\b", after):
            return None  # a date, not a rank
        return int(m.group(1))

    take("rank", r"\b(\d+)(?:st|nd|rd|th)\b", ordinal_value)
    take("top", r"\btop-(\d+)\b", lambda m: int(m.group(1)))

    # Plain counts in count phrases, verified against the Counts footnote.
    take("count", r"\b(\d[\d,]*)\s+(?:code probes|stories|pair slots|secret-code slots)\b",
         lambda m: int(m.group(1).replace(",", "")))
    take("count", r"\b(\d+)\s+with the (?:real|scrambled) list\b",
         lambda m: int(m.group(1)))
    take("count", r"\breveal count\s+(\d+)\b", lambda m: int(m.group(1)))
    take("count", r"\btruncated at\s+(\d+)\s+tokens\b", lambda m: int(m.group(1)))

    return sorted(found, key=lambda f: f[3])


def _library_counts(root):
    """Count the frozen library: sentences and distinct topics."""
    lib = root / EXP / "shared" / "library"
    sentences, topics = 0, set()
    for f in sorted(lib.glob("library_*.jsonl")):
        for line in f.read_text(errors="replace").splitlines():
            if line.strip():
                sentences += 1
                topics.add(json.loads(line)["topic"])
    return {"sentences": sentences, "topics": len(topics),
            "topic_words": topics}


def _counts_section(source_text, required=False):
    """The Counts footnote section of a RECREATION.md.

    No such section: the whole text, unless required (a RECREATION
    source), in which case "" -- rows parts carry navigation text
    ("Prompt 15 of 18") that must never verify a count (R-235)."""
    m = re.search(r"^## Counts (?:footnote|\(footnote\))\s*$",
                  source_text, re.M)
    if m:
        return source_text[m.start():]
    return "" if required else source_text


def _verified(kind, value, sources, library):
    """Return the source path that verifies the quote, or None.

    sources is a list of (path, text). Library quotes verify against the
    counted library, returned as the library folder.
    """
    if kind == "library":
        what, n = value
        return "library files (counted)" if library[what] == n else None
    for path, text in sources:
        if kind == "decimal":
            number, topic = value
            value_re = r"(?<![\d.])" + re.escape(number) + r"(?![\d])"
            if topic:
                plain = re.sub(r"[\[\]`*]", "", text)
                if topic == "gap":
                    # A logit gap, not a neighbour: "gap ... -0.0166"
                    # on one line of the record.
                    for line in plain.splitlines():
                        if re.search(r"\bgap\b", line, re.I) and \
                                re.search(value_re, line):
                            return path
                elif re.search(r"(?<![A-Za-z-])" + re.escape(topic) +
                               r"(?![A-Za-z-])[\s\u00b7:=]*" + value_re,
                               plain, re.I):
                    return path
            else:
                # No topic beside the quote: summary-table rows only.
                summary = re.search(
                    r"^## (?:Summary|The result at a glance).*?(?=^## |\Z)",
                    text, re.M | re.S)
                if summary and re.search(value_re, summary.group(0)):
                    return path
        elif kind == "percent":
            if re.search(r"(?<![\d.])" + re.escape(value) + r"(?![\d])", text):
                return path
        elif kind == "fraction":
            a, b = value
            section = _counts_section(
                text, required=Path(path).name.startswith("RECREATION"))
            if re.search(rf"(?<![\d/]){a}/{b}(?![\d/])", section) or \
                    re.search(rf"\b{a}\s+of\s+{b}\b", section):
                return path
        elif kind == "range":
            lo, hi, total = value
            section = _counts_section(
                text, required=Path(path).name.startswith("RECREATION"))
            if all(re.search(rf"(?<![\d/]){a}/{total}(?![\d/])", section)
                   or re.search(rf"\b{a}\s+of\s+{total}\b", section)
                   for a in (lo, hi)):
                return path
        elif kind == "rank":
            if re.search(rf"\branks?\s*=?\s*{value}\b", text) or \
                    re.search(rf"\b[A-Za-z]+={value}\b", text):
                return path
        elif kind == "top":
            label = {1: "Closest", 2: "Second-closest",
                     3: "Third-closest"}.get(value)
            if re.search(rf"\btop-?{value}\b|\brank{value}\b", text) or \
                    (label and f"{label} library moment" in text):
                return path
        elif kind == "count":
            section = _counts_section(
                text, required=Path(path).name.startswith("RECREATION"))
            if re.search(rf"(?<![\d/]){value}(?![\d])", section) or \
                    re.search(rf"/{value}(?![\d/])", section):
                return path
    return None


def check(root):
    """Run the quote check under repo root. Return (checked, failures, detail).

    detail is a list of (readme, line, kind, quote, source-or-None) rows.
    A missing README or source file is a failure, never a silent skip.
    """
    root = Path(root).resolve()
    library = _library_counts(root)
    checked, failures, detail = 0, [], []
    for readme_rel, source_rels in TARGETS.items():
        readme = root / readme_rel
        if not readme.exists():
            failures.append(f"{readme_rel}: covered README is missing")
            continue
        sources = []
        expanded = []
        for rel in source_rels:
            expanded.append(rel)
            if Path(rel).name == "RECREATION.md":
                # Per-probe split parts beside it hold the rows (R-234).
                for part in sorted((root / rel).parent.glob(
                        "RECREATION_rows_*.md")):
                    expanded.append(str(part.relative_to(root)))
        for rel in expanded:
            src = root / rel
            if not src.exists():
                failures.append(f"{readme_rel}: declared source is missing: {rel}")
            else:
                sources.append((rel, src.read_text(errors="replace")))
        for kind, quote, value, line in extract(
                readme.read_text(errors="replace"), library["topic_words"]):
            checked += 1
            where = _verified(kind, value, sources, library)
            detail.append((readme_rel, line, kind, quote, where))
            if where is None:
                failures.append(
                    f"{readme_rel}:{line}: quoted {kind} {quote!r} "
                    f"not found in " +
                    (", ".join(expanded) if expanded else "any declared source"))
    return checked, failures, detail


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("root", help="repository root")
    ap.add_argument("--verbose", action="store_true",
                    help="list every quoted number and the source that verifies it")
    a = ap.parse_args(argv)
    checked, failures, detail = check(a.root)
    if a.verbose:
        for readme, line, kind, quote, where in detail:
            print(f"    {readme}:{line} {kind} {quote!r} <- {where or 'NOT FOUND'}")
    print(f"README quotes checked: {checked} across {len(TARGETS)} READMEs; "
          f"unverified: {len(failures)}")
    for f in failures:
        print("    FAIL " + f)
    print("RESULT:", "FAIL" if failures else "PASS")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
