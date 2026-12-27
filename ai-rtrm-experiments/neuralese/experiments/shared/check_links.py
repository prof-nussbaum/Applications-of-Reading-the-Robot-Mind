#!/usr/bin/env python3
"""Check that every relative link in the repository's Markdown files points to a file or folder that exists.

Usage (from anywhere inside the repository):
    python3 ai-rtrm-experiments/neuralese/experiments/shared/check_links.py [path ...]

With no path, every tracked .md file under ai-rtrm-experiments/ is checked.
Exit status 0 when nothing is broken, 1 otherwise.
"""
import os
import re
import subprocess
import sys

LINK = re.compile(r"\]\(([^)\s]+)\)")


def tracked_markdown(paths):
    cmd = ["git", "ls-files", "-z", "--"] + (paths or ["ai-rtrm-experiments"])
    out = subprocess.run(cmd, capture_output=True, text=True, check=True).stdout
    return [f for f in out.split("\0") if f.endswith(".md")]


def main(argv):
    root = subprocess.run(["git", "rev-parse", "--show-toplevel"], capture_output=True, text=True, check=True).stdout.strip()
    os.chdir(root)
    broken = 0
    files = tracked_markdown(argv[1:])
    for path in files:
        here = os.path.dirname(path)
        with open(path, encoding="utf-8", errors="replace") as fh:
            text = fh.read()
        for target in LINK.findall(text):
            if target.startswith(("http://", "https://", "mailto:", "#")):
                continue
            if not re.search(r"[./]", target):
                continue
            resolved = os.path.normpath(os.path.join(here, target.split("#", 1)[0]))
            if not os.path.exists(resolved):
                broken += 1
                print(f"BROKEN  {path} -> {target}")
    print(f"checked {len(files)} files, broken links: {broken}")
    return 1 if broken else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
