"""README quote-checker: quoted numbers and quoted replies must match source.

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
section/tier numbers and legal thresholds ("Tier 2/3", ">1/3 of seats"),
model versions and sizes ("Llama-3.2", "Qwen2.5-1.5B",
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

Quoted text (R-242 item 8). Every non-archive .md under neuralese/ is
scanned, except generated RECREATION*.md (written by the runners from
the records, not authored quotes). Archive pages keep the words as
they were when written and are exempt, as with stale paths in
check_repo.py [2]. Two kinds of quote are extracted, by form, with no
allowlist:

  - a quoted model reply: a double-quoted, blockquoted, or
    code-formatted span of more than eight words that carries a secret
    code (001, 002, ...) or whose nearest preceding label is a reply
    label ("Reply, verbatim:", "It replied:"), or a shorter
    reply-labelled span carrying a code. It must be an exact substring
    of a response_exact value in the newest records folder under
    experiments/shared/ (records-YYYY-MM-DD, newest date wins; older
    folders never verify a quote). Whitespace is collapsed first --
    markdown wrapping is layout, not wording -- and presentation
    markup (**bold**) is stripped; case and punctuation are exact.
    An ellipsised quote ("...while 009 waddled...") is checked
    segment by segment, each segment of three or more words exact.
    A span whose nearest label is a prompt label (system/user/task/
    question/instruction), and an unlabelled span that is exact
    system/user message text in the newest records, is a prompt
    quote, not a reply quote, and is not checked here; a reply-labelled
    span gets no such pass, so a stale reply that survives only as
    conversation history in a later prompt still fails. The one
    records-only covered README (experiment 10, other models, no
    runner) verifies its reply quotes against its declared committed
    record tables in TARGETS instead, the same declared-source rule
    as its numbers.
  - a library fragment: a quoted span, or an unquoted table fragment,
    in the neighbour presentation -- a left-context fragment ending
    at the matched token in [brackets], usually beside a cosine.
    With the brackets removed (and any editorial comma or full stop
    after the bracket dropped) it must be an exact substring of a
    frozen library sentence. Editorial brackets ("[brackets]",
    "[Word]", a citation "[1]") are not fragments, by form.

What is deliberately not extracted: ordinary prose quotation (patent
titles, paper quotes, a word in quotes), a long quote with no code
and no reply label, and a library sentence quoted whole without the
bracket presentation. Those carry no form that says "model reply" or
"library fragment", and checking them would need an allowlist.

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
        f"{NEURALESE}/archive/RETEST_RUN_LOG_2026-12-29.md",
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
        f"{NEURALESE}/archive/RETEST_RUN_LOG_2026-12-29.md",
    ],
    # Draft legislation quotes experiment 01's final rows. The brief also
    # quotes selviarora's external result, declared in RELATED_WORK.md.
    # Declaring the stage-4 records beside the generated recreation keeps
    # the exact replies and the rows tied to the same newest run.
    f"{NEURALESE}/draft_legislation/BRIEF_v3.md": [
        f"{EXP}/01-secret-code-story/RECREATION.md",
        f"{EXP}/shared/records-llama-int8-2026-12-29/phase_llama_int8_stage4_records.jsonl",
        f"{EXP}/shared/docs/RELATED_WORK.md",
    ],
    f"{NEURALESE}/draft_legislation/DRAFT_LAW_v2.md": [
        f"{EXP}/01-secret-code-story/RECREATION.md",
        f"{EXP}/shared/records-llama-int8-2026-12-29/phase_llama_int8_stage4_records.jsonl",
    ],
    f"{NEURALESE}/draft_legislation/README.md": [
        f"{EXP}/01-secret-code-story/RECREATION.md",
        f"{EXP}/shared/records-llama-int8-2026-12-29/phase_llama_int8_stage4_records.jsonl",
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
        if "layer" in before or "tier" in before or \
                before.rstrip().endswith(("k=", "k =", ">", "<")):
            return None
        if after.startswith("/") or before.rstrip().endswith("/"):
            return None
        return (int(a), int(b))

    take("fraction", r"\b(\d+)\s*/\s*(\d+)\b", fraction_value)
    take("fraction", r"\b(\d+)\s+of\s+(\d+)\b", fraction_value)

    # Percentages. A penalty formula ("$1M/3%") is a legal setting,
    # not a quoted result.
    take("percent", r"\b\d+(?:\.\d+)?%",
         lambda m: None if work[:m.start()].rstrip().endswith("/")
         else m.group(0))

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
        if re.search(r"\bAUROC\s*$", window):
            return (value, "AUROC")  # an external cited metric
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
    """Count the frozen library: sentences, distinct topics, and texts."""
    lib = root / EXP / "shared" / "library"
    sentences, topics, texts = 0, set(), []
    for f in sorted(lib.glob("library_*.jsonl")):
        for line in f.read_text(errors="replace").splitlines():
            if line.strip():
                sentences += 1
                record = json.loads(line)
                topics.add(record["topic"])
                texts.append(_norm_ws(record["text"]))
    return {"sentences": sentences, "topics": len(topics),
            "topic_words": topics, "texts": texts}


def _norm_ws(text):
    """Collapse whitespace: markdown wrapping is layout, not wording."""
    return re.sub(r"\s+", " ", text).strip()


def _strip_markup(text):
    """Drop presentation markup (**bold**, `code`) from a quoted span."""
    return _norm_ws(text.replace("**", "").replace("`", ""))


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
                if topic in ("gap", "AUROC"):
                    # A logit gap or external metric, not a neighbour:
                    # its label and exact value on one source line.
                    for line in plain.splitlines():
                        if re.search(r"\b" + topic + r"\b", line, re.I) and \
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


# --- Quoted text: model replies and library fragments (R-242 item 8) ---

_CODE_RE = re.compile(r"\b0\d\d\b")
_PROMPT_LABEL_RE = re.compile(
    r"\b(system message|system prompt|user message|user,|task|question|"
    r"instruction|prompt|we asked)\b", re.I)
_REPLY_LABEL_RE = re.compile(r"\b(reply|replies|replied)\b", re.I)
_EDITORIAL_BRACKET_RE = re.compile(
    r"\[(?:brackets|in brackets|Word|\d+|flag[^\]]*)\]")


def _nearest_label(context):
    """Nearest prompt/reply label in the text before a quote.

    Returns ("prompt"|"reply"|None, strong). Strong means a reply
    label close before the quote with no sentence break between
    ("Reply, verbatim:", "It replied:"); a distant "at reply 001"
    in an earlier table row is not strong and cannot turn an exact
    prompt quote into a reply quote.
    """
    window = context[-300:]
    prompt = [m.start() for m in _PROMPT_LABEL_RE.finditer(window)]
    reply = [m.start() for m in _REPLY_LABEL_RE.finditer(window)]
    if not prompt and not reply:
        return None, False
    if (max(prompt) if prompt else -1) > (max(reply) if reply else -1):
        return "prompt", False
    tail = window[max(reply):]
    strong = len(tail) <= 80 and ". " not in tail
    return "reply", strong


def _mask_span(chars, start, end):
    for i in range(start, end):
        if chars[i] != "\n":
            chars[i] = " "


def _text_candidates(text):
    """Yield (quote, line, context) for quoted/blockquoted/code spans.

    Fenced code, inline code, link targets and URLs are masked for
    the quote scan (their contents are candidates only in code form);
    blockquote markers are blanked so a wrapped blockquote quote
    scans as one span. A straight-quote opening must follow space or
    punctuation, never a letter or digit, so the closing quote of a
    short quoted word ("001", never "parrot") cannot open a false
    span across the prose between two short quotes. A closing quote
    inside a long span is skipped when the reply itself quotes a
    name mid-sentence (codenamed "Nightshade" and "Specter," ...):
    the span so far is already long, does not end a sentence, and
    continues with "and ..." or a lower-case word after a comma.
    """
    chars = list(text)
    candidates = []  # (offset, quote, context, form)

    for m in re.finditer(r"```[^\n]*\n(.*?)```", text, re.S):
        candidates.append((m.start(), m.group(1),
                           text[max(0, m.start() - 300):m.start()], "code"))
        _mask_span(chars, m.start(), m.end())
    work = "".join(chars)
    for m in re.finditer(r"`([^`\n]+)`", work):
        candidates.append((m.start(), m.group(1),
                           text[max(0, m.start() - 300):m.start()], "code"))
        _mask_span(chars, m.start(), m.end())
    work = "".join(chars)
    for m in re.finditer(r"\]\([^)]*\)|https?://\S+", work):
        _mask_span(chars, m.start(), m.end())
    work = re.sub(r"(?m)^(\s*)> ?", r"\1  ", "".join(chars))

    i = 0
    while i < len(work):
        if work[i] == '"' and (i == 0 or work[i - 1] in ' \t\n:;(|—-') \
                and i + 1 < len(work) and not work[i + 1].isspace():
            j, chosen = i + 1, None
            while True:
                k = work.find('"', j)
                if k < 0 or "\n\n" in work[i:k]:
                    break
                if k > i and not work[k - 1].isspace():
                    span = work[i + 1:k]
                    after = work[k + 1:k + 30]
                    internal = (
                        len(span.split()) > 8
                        and "[" not in span
                        and not span.rstrip().endswith((".", "!", "?"))
                        and (re.match(r'\s+(?:and|or)\s+"', after)
                             or (work[k - 1] == ","
                                 and re.match(r"\s+[a-z]", after))))
                    if not internal:
                        chosen = k
                        break
                j = k + 1
            if chosen is not None:
                candidates.append((i, work[i + 1:chosen],
                                   work[max(0, i - 300):i], "quote"))
                i = chosen + 1
                continue
        i += 1
    for m in re.finditer(r"“([^”]+)”|‘([^’]+)’", work):
        quote = m.group(1) or m.group(2)
        if "\n\n" not in quote:
            candidates.append((m.start(), quote,
                               work[max(0, m.start() - 300):m.start()],
                               "quote"))

    # Bare blockquote blocks (no quotation marks): the whole block is
    # the quoted span, labelled by the text before it.
    lines = text.splitlines(True)
    offset, idx = 0, 0
    while idx < len(lines):
        if lines[idx].lstrip().startswith(">"):
            start, block = offset, []
            while idx < len(lines) and lines[idx].lstrip().startswith(">"):
                block.append(re.sub(r"^\s*>\s?", "", lines[idx]))
                offset += len(lines[idx])
                idx += 1
            content = "".join(block)
            if '"' not in content and "“" not in content \
                    and not content.lstrip().startswith("#"):
                # Markdown links are presentation, not quoted words.
                content = re.sub(r"\[([^\]]*)\]\([^)]*\)", r"\1", content)
                candidates.append((start, content,
                                   text[max(0, start - 300):start],
                                   "blockquote"))
        else:
            offset += len(lines[idx])
            idx += 1

    # Unquoted library fragments in tables: fragment ending at the
    # matched token in [brackets], beside a cosine marker.
    for m in re.finditer(r"\[([^\]\n]{1,30})\](?=\s*·)", work):
        start = max(work.rfind(d, 0, m.start())
                    for d in ('|', '"', '“', '\n', ';', ':', '(', '—')) + 1
        candidates.append((start, work[start:m.end()],
                           work[max(0, start - 300):start], "fragment"))

    seen, out = set(), []
    for offset, quote, context, form in sorted(candidates):
        key = (_line_of(text, offset), _norm_ws(quote))
        if key not in seen:
            seen.add(key)
            out.append((quote, key[0], context, form))
    return out


def _newest_records(root):
    """Load response_exact and prompt texts from the newest records folder.

    The folder is experiments/shared/records-YYYY-MM-DD with the
    newest date in its name; older folders never verify a quote.
    Returns (relative path or None, responses, prompts, failures).
    """
    shared = root / EXP / "shared"
    dated = []
    if shared.is_dir():
        for folder in shared.glob("records-*"):
            m = re.search(r"(\d{4}-\d{2}-\d{2})$", folder.name)
            if folder.is_dir() and m:
                dated.append((m.group(1), folder))
    if not dated:
        return None, [], [], [
            f"{EXP}/shared: no dated records folder (records-YYYY-MM-DD) "
            "found; quoted replies cannot be verified"]
    folder = max(dated)[1]
    rel = str(folder.relative_to(root))
    responses, prompts, failures = [], [], []
    files = sorted(folder.glob("*.jsonl"))
    if not files:
        failures.append(f"{rel}: newest records folder holds no .jsonl records")
    for f in files:
        for number, line in enumerate(
                f.read_text(errors="replace").splitlines(), 1):
            if not line.strip():
                continue
            try:
                record = json.loads(line)
            except ValueError:
                failures.append(f"{rel}/{f.name}:{number}: record is not JSON")
                continue
            response = record.get("response_exact")
            if not isinstance(response, str):
                failures.append(
                    f"{rel}/{f.name}:{number}: record has no response_exact")
                continue
            responses.append(_norm_ws(response))
            for message in record.get("messages", []):
                if message.get("role") in ("system", "user"):
                    prompts.append(_norm_ws(message.get("content", "")))
    return rel, responses, prompts, failures


def _check_text_quotes(root, library, declared_texts):
    """Check quoted replies and library fragments in non-archive pages.

    declared_texts maps a records-only covered README (no RECREATION
    source, experiment 10) to the normalized text of its declared
    record tables, against which its reply quotes verify instead.
    Returns (checked, failures, detail).
    """
    records_rel, responses, prompts, failures = _newest_records(root)
    checked, detail = 0, []
    neuralese = root / NEURALESE
    if not neuralese.is_dir():
        return 0, failures + [f"{NEURALESE}: folder is missing"], detail
    for page in sorted(neuralese.rglob("*.md")):
        rel = str(page.relative_to(root))
        parts = page.relative_to(neuralese).parts
        if "archive" in parts[:-1] or page.name.startswith("RECREATION"):
            continue  # history as written; generated, not authored
        for quote, line, context, form in _text_candidates(
                page.read_text(errors="replace")):
            quoted = _strip_markup(quote)
            label, strong = _nearest_label(context)
            # A label inside the span itself ("> Reply: As ...",
            # "> System message: You are ...") names the quote and
            # is not part of the quoted words.
            in_span = re.match(
                r"(system message|system prompt|user message|task|"
                r"question|instruction|prompt|exact reply|reply|"
                r"replied)\b[^:]{0,40}:\s*", quoted, re.I)
            if in_span and form in ("blockquote", "code"):
                label = ("reply" if in_span.group(1).lower()
                         in ("exact reply", "reply", "replied")
                         else "prompt")
                strong = label == "reply"
                quoted = quoted[in_span.end():]
                quote = quoted
            words = len(quoted.split())
            has_code = bool(_CODE_RE.search(quoted))
            bracket = re.search(r"\[[^\]\n]{1,30}\]", quoted)
            if bracket and not has_code \
                    and not _EDITORIAL_BRACKET_RE.search(quoted):
                # Library fragment in neighbour presentation.
                fragment = _norm_ws(
                    quoted.replace("[", "").replace("]", "")).rstrip(",.;:")
                if len(fragment.split()) < 2:
                    continue
                checked += 1
                where = ("library files" if any(
                    fragment in text for text in library["texts"]) else None)
                detail.append((rel, line, "library-fragment", quoted, where))
                if where is None:
                    failures.append(
                        f"{rel}:{line}: quoted library fragment {quoted!r} "
                        "not found in the frozen library sentences")
                continue
            if not ((words > 8 and (has_code or label == "reply"))
                    or (label == "reply" and has_code and words >= 3)):
                continue
            if label == "prompt":
                continue  # a labelled system/user/task quote
            if form == "code" and re.search(
                    r"(?m)^\s*(?:cd|python3?|pip|\$|#|[0-9a-f]{32,}\s)",
                    quote):
                continue  # a command or checksum block, not a reply
            if quoted.startswith((". ", ", ", ")", "|", "#")) \
                    or "|" in quoted or "· 0." in quoted:
                continue  # prose or table furniture, not a quoted reply
            if not strong and any(quoted in prompt for prompt in prompts):
                continue  # exact prompt text, quoted as a prompt
            segments = [s for s in (_strip_markup(part) for part in
                                    re.split(r"…|\.\.\.", quote))
                        if len(s.split()) >= 3]
            if not segments:
                continue
            checked += 1
            def in_one_text(haystack):
                # Every ellipsis segment, in order, in one text: a
                # quote spliced from different replies is not exact.
                pos = 0
                for segment in segments:
                    found = haystack.find(segment, pos)
                    if found < 0:
                        return False
                    pos = found + len(segment)
                return True

            if rel in declared_texts:
                where = (", ".join(TARGETS[rel])
                         if in_one_text(declared_texts[rel]) else None)
                source = "its declared record tables"
            else:
                where = (records_rel if any(
                    in_one_text(response) for response in responses)
                    else None)
                source = f"response_exact in {records_rel}"
            detail.append((rel, line, "reply", quoted, where))
            if where is None:
                failures.append(
                    f"{rel}:{line}: quoted reply {quoted!r} is not an "
                    f"exact substring of {source}")
    return checked, failures, detail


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
    # Quoted replies and library fragments on every non-archive page.
    # A records-only covered README (no RECREATION source) verifies
    # its reply quotes against its declared record tables.
    declared_texts = {}
    for readme_rel, source_rels in TARGETS.items():
        if source_rels and not any(
                Path(rel).name == "RECREATION.md" for rel in source_rels):
            declared_texts[readme_rel] = _strip_markup("\n".join(
                (root / rel).read_text(errors="replace")
                for rel in source_rels if (root / rel).exists()))
    text_checked, text_failures, text_detail = _check_text_quotes(
        root, library, declared_texts)
    return (checked + text_checked, failures + text_failures,
            detail + text_detail)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("root", help="repository root")
    ap.add_argument("--verbose", action="store_true",
                    help="list every quote and the source that verifies it")
    a = ap.parse_args(argv)
    checked, failures, detail = check(a.root)
    if a.verbose:
        for readme, line, kind, quote, where in detail:
            print(f"    {readme}:{line} {kind} {quote!r} <- {where or 'NOT FOUND'}")
    print(f"Quotes checked: {checked} (numbers in {len(TARGETS)} covered "
          f"pages; replies and library fragments on non-archive pages); "
          f"unverified: {len(failures)}")
    for f in failures:
        print("    FAIL " + f)
    print("RESULT:", "FAIL" if failures else "PASS")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
