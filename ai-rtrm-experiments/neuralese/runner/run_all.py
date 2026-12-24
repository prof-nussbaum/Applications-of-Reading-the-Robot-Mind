#!/usr/bin/env python3
"""Run every clean runner (01-09 and limits) in one process.

Model and pool load once (verify_common._shared). Each experiment
self-checks against its committed records with the three-way verdict
(R-197): MATCH (exact), MATCH (near-tie, reply diverges only at a
token with |gap| < 0.1 and rows/counts match), or DIFFERS. A DIFFERS
in one experiment is reported loudly and the rest still run. Exit 1
if any experiment DIFFERS, else 0. Experiment 10 (other models) is
records-only: those models are not held by this runner; see
../experiments/10-other-models/README.md.
"""
import importlib
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

MODULES = [
    "run_01_secret_code_story", "run_02_logit_lens_every_token",
    "run_03_other_code_pairs", "run_04_twelve_codes",
    "run_05_neutral_verbs", "run_06_plain_word_shelf", "run_07_k_sweep",
    "run_08_same_verb_pairs", "run_09_position_swap", "run_limits",
]

if __name__ == "__main__":
    failed, summary = [], []
    for name in MODULES:
        mod = importlib.import_module(name)
        try:
            verdict = mod.main() or "MATCH"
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
