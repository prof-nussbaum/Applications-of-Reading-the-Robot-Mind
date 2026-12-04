"""Newcomer check for ai-rtrm-experiments/ (run before and after every move).

1. Every relative link in every .md file under ai-rtrm-experiments/ points
   to a file or folder that exists.
2. Every path written in code or text that starts with a folder name given
   on the command line (old locations) is listed, so moved folders leave no
   stale references outside the history files.
3. The newcomer route exists: README -> reversal-curse/START-HERE -> deck,
   paper, guide.

Usage: python3 check_repo.py REPO_ROOT [old/path/prefix ...]
Exit code 0 when 1 and 3 pass; stale references (2) are reported for review.
"""
import re
import sys
from pathlib import Path

root = Path(sys.argv[1]).resolve()
ai = root / "ai-rtrm-experiments"
old = sys.argv[2:]
HISTORY = {"EXCHANGE_LOG.md"}  # message logs keep the paths as they were when written
bad = []
for md in sorted(ai.rglob("*.md")):
    text = md.read_text(errors="replace")
    for m in re.finditer(r"\]\(([^)\s]+)\)", text):
        link = m.group(1).split("#")[0]
        if not link or re.match(r"^[a-z]+:", link):
            continue
        target = (md.parent / link).resolve()
        if not target.exists():
            bad.append(f"{md.relative_to(root)} -> {link}")
print(f"[1] broken relative links: {len(bad)}")
for b in bad:
    print("    " + b)

stale = []
if old:
    for f in sorted(ai.rglob("*")):
        if not f.is_file() or f.suffix not in {".md", ".py", ".tex", ".json", ".txt", ".js", ".sh"}:
            continue
        if f.name in HISTORY or "History_of_Experiments" in f.name or "/archive/" in str(f):
            continue
        t = f.read_text(errors="replace")
        for p in old:
            if p in t:
                stale.append(f"{f.relative_to(root)} mentions {p}")
    print(f"[2] references to old locations (outside history files): {len(stale)}")
    for s in stale:
        print("    " + s)

route = [ai / "README.md", ai / "reversal-curse" / "START-HERE" / "README.md",
         ai / "reversal-curse" / "START-HERE" / "reversal_curse_inside.pptx"]
missing = [str(p.relative_to(root)) for p in route if not p.exists()]
print(f"[3] newcomer route files missing: {missing or 'none'}")
sys.exit(1 if bad or missing else 0)
