#!/usr/bin/env python3
"""Run every clean runner (01-09 and limits) in one process, checks-only.

run_all always calls each runner with checks_only=True (R-226): the
fast existing picked CHECK rows, printed to the terminal, and no
RECREATION.md written in any experiment folder. For the show-all
recreation of one experiment, run its run.py with no arguments; it
writes RECREATION.md into its own folder and prints a terminal
summary and the file path only.

Model and pool load once (verify_common._shared). Each experiment
self-checks against its committed records with the three-way verdict
(R-197): MATCH (exact), MATCH (near-tie, reply diverges only at a
token with |gap| < 0.1 and rows/counts match), or DIFFERS. A DIFFERS
in one experiment is reported loudly and the rest still run. Exit 1
if any experiment DIFFERS, else 0. Experiment 10 (other models) is
records-only: those models are not held by this runner; see
10-other-models/README.md.
"""
import importlib.util
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "shared", "runner-engine"))


def _load(folder):
    path = os.path.join(HERE, folder, "run.py")
    spec = importlib.util.spec_from_file_location("run_" + folder.replace("-", "_"), path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod

MODULES = [
    "01-secret-code-story", "02-logit-lens-every-token",
    "03-other-code-pairs", "04-twelve-codes",
    "05-neutral-verbs", "06-plain-word-shelf",
    "07-shared-directions-k-sweep", "08-same-verb-pairs",
    "09-position-swap", "limits",
]

if __name__ == "__main__":
    if sys.argv[1:] not in ([], ["--checks-only"]):
        print("usage: run_all.py [--checks-only]  (run_all is always "
              "checks-only; for show-all, run one experiment's run.py "
              "with no arguments)")
        sys.exit(2)
    failed, summary = [], []
    for name in MODULES:
        mod = _load(name)
        try:
            verdict = mod.main(checks_only=True) or "MATCH"
            summary.append(f"{name}: {verdict}")
        except SystemExit as e:
            if e.code:
                failed.append(name)
                summary.append(f"{name}: DIFFERS")
                print(f"DIFFERS: {name} (continuing with the rest)")
            else:
                summary.append(f"{name}: MATCH")
    print("\nrun_all summary:")
    for line in summary:
        print(" ", line)
    print("run_all DIFFERS:", failed or "none")
    sys.exit(1 if failed else 0)
