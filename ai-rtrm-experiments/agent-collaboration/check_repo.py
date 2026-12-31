"""Newcomer check for ai-rtrm-experiments/, run before and after every move.

Usage:
  python3 check_repo.py REPO_ROOT [--move OLD=NEW ...]

OLD and NEW are paths relative to ai-rtrm-experiments/, one --move per
folder or file the step moved (e.g. --move q3-pick-tracking=other-studies/pronoun-early-warning/pick-tracking).

Checks, each printed with its count; the exit code is 0 only when ALL pass:
  [0] moves: every OLD no longer exists and every NEW exists.
  [1] links: every relative link in every .md under ai-rtrm-experiments/
      resolves to an existing file or folder.
  [2] stale paths: no file names an OLD location. Scanned: every text file
      (.md .py .js .sh .tex .json .txt) under ai-rtrm-experiments/, except
      the history files, which keep paths as they were when written:
      EXCHANGE_LOG.md, History_of_Experiments*.md, and .md/.txt/.json files
      inside any archive/ folder. Scripts (.py .js .sh) and .tex are always
      scanned, archive or not, because a reader may run or build them.
      A hit counts when OLD appears as a path start: at the beginning of a
      token, or right after "ai-rtrm-experiments/". So the NEW path
      "other-studies/archive/x" does not count as a hit for OLD "archive/x".
  [2b] for review, not failing: hits of the form "../OLD" in scripts and .tex.
      A relative path's meaning depends on where the file sits, which a text
      scan cannot judge; the step's PR states, for each, why it is right.
  [3] newcomer route: ai-rtrm-experiments/README.md exists and links to
      reversal-curse/START-HERE/, whose README exists and links to the deck,
      and the deck file exists.
  [4] README quotes: every number quoted in a covered neuralese README
      (decimals, fractions/counts, ranks, library size) appears in its
      generated RECREATION.md or declared committed record, and every
      quoted model reply or library fragment on a non-archive neuralese
      page is an exact substring of a response_exact value in the
      newest records folder or of a frozen library sentence
      (R-242 item 8). See readme_quote_check.py for the extraction
      rules and declared sources.
"""
import argparse
import re
import sys
from pathlib import Path

ap = argparse.ArgumentParser()
ap.add_argument("root")
ap.add_argument("--move", action="append", default=[], help="OLD=NEW, relative to ai-rtrm-experiments/")
a = ap.parse_args()
root = Path(a.root).resolve()
ai = root / "ai-rtrm-experiments"
moves = []
for m in a.move:
    old, new = m.split("=", 1)
    moves.append((old.strip("/"), new.strip("/")))
fail = False

# [0] moves
m0 = [f"OLD still exists: {o}" for o, _ in moves if (ai / o).exists()]
m0 += [f"NEW missing: {n}" for _, n in moves if not (ai / n).exists()]
print(f"[0] move problems: {len(m0)}  (moves given: {len(moves)})")
for x in m0:
    print("    " + x)
fail |= bool(m0)

# [1] links
bad = []
for md in sorted(ai.rglob("*.md")):
    for m in re.finditer(r"\]\(([^)\s]+)\)", md.read_text(errors="replace")):
        link = m.group(1).split("#")[0]
        if not link or re.match(r"^[a-z]+:", link):
            continue
        if not (md.parent / link).resolve().exists():
            bad.append(f"{md.relative_to(root)} -> {link}")
print(f"[1] broken relative links: {len(bad)}")
for b in bad:
    print("    " + b)
fail |= bool(bad)

# [2] stale paths
TEXT = {".md", ".py", ".js", ".sh", ".tex", ".json", ".txt"}
CODE = {".py", ".js", ".sh", ".tex"}


def history(f):
    if f.name == "EXCHANGE_LOG.md" or f.name.startswith("History_of_Experiments"):
        return True
    return f.suffix not in CODE and "archive" in f.relative_to(ai).parts[:-1]


stale, review = [], []
for f in sorted(ai.rglob("*")):
    if not f.is_file() or f.suffix not in TEXT or history(f):
        continue
    if f.resolve() == Path(__file__).resolve():
        continue
    t = f.read_text(errors="replace")
    for o, _ in moves:
        # A moved folder is named as a path (OLD/...); requiring the slash
        # stops a common English word ("paper") matching every sentence.
        tail = r"(?![\w-])" if "." in o.rsplit("/", 1)[-1] else r"/"
        pat = re.compile(r"(?:(?<![\w./-])|(?<=ai-rtrm-experiments/))" + re.escape(o) + tail)
        for mm in pat.finditer(t):
            line = t.count("\n", 0, mm.start()) + 1
            stale.append(f"{f.relative_to(root)}:{line} names {o}")
        if f.suffix in CODE:
            for mm in re.finditer(r"\.\./" + re.escape(o) + r"(?![\w-])", t):
                line = t.count("\n", 0, mm.start()) + 1
                review.append(f"{f.relative_to(root)}:{line} has ../{o}")
print(f"[2] stale references to moved locations: {len(stale)}")
for s in stale:
    print("    " + s)
print(f"[2b] relative ../ references in scripts, for review (not failing): {len(review)}")
for r in review:
    print("    " + r)
fail |= bool(stale)

# [3] newcomer route
route = []
top = ai / "README.md"
sh = ai / "reversal-curse" / "START-HERE" / "README.md"
deck = ai / "reversal-curse" / "START-HERE" / "reversal_curse_inside.pptx"
if not top.exists() or "reversal-curse/START-HERE" not in top.read_text(errors="replace"):
    route.append("ai-rtrm-experiments/README.md missing or does not link reversal-curse/START-HERE/")
if not sh.exists() or "reversal_curse_inside.pptx" not in sh.read_text(errors="replace"):
    route.append("START-HERE/README.md missing or does not link the deck")
if not deck.exists():
    route.append("deck file missing")
print(f"[3] newcomer route problems: {len(route)}")
for r in route:
    print("    " + r)
fail |= bool(route)

# [4] README quotes against generated sources; quoted replies and
# library fragments against the newest records and the library
sys.path.insert(0, str(Path(__file__).resolve().parent))
import readme_quote_check

checked, quote_failures, _ = readme_quote_check.check(root)
print(f"[4] quotes checked (numbers, replies, library fragments): "
      f"{checked}; unverified: {len(quote_failures)}")
for q in quote_failures:
    print("    " + q)
fail |= bool(quote_failures)

print("RESULT:", "FAIL" if fail else "PASS")
sys.exit(1 if fail else 0)
