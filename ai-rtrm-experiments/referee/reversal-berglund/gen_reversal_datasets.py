"""Reversal-Berglund (reference design) datasets: pilot + scored.

Adapts gen_step4_datasets.py (same name rules, same recipe family).
FIRST/FIRST2/FIRST3/SURN are imported from gen_step4_datasets.py (same
directory on the Orin); FIRST4 is read from FIRST4_names.txt beside it.

Lock draft: PROTOCOL_REVERSAL_BERGLUND_LOCKED_DRAFT_2026-12-03.md.
Generator seed 20261203. 60 pairs per draw, 20 per group:
  N-only (name first): forward "G is the godparent of C." x6
  D-only (description first): reversed "The godparent of C is G." x6
  Both: forward x6 and reversed x1 (the E1b-fresh recipe)
Every pair also gets filler x1 ("The parcel was delivered to
G this morning."). Texts per set: 120 + 120 + 140 + 60 = 440;
by group incl. that group's fillers: N-only 140, D-only 140,
Both 160.

NO DECOYS (--no-decoys, R-037, 2026-12-03): the decoy design failed
pre-lock check 2 (neither template outranks the reversed sentence,
0/40 both sets, both templates; F-039) and the referee conceded the
design could never work -- the reversed sentence holds every word of
the D-first probe. The draw is IDENTICAL with or without decoys (same
seed, same candidate lists, same RNG sequence: decoy first names are
still drawn as the f0+120:f0+180 slice, but unused), so the pairs in
the no-decoys datasets are byte-identical to the pairs in the decoy
datasets; only the 60 decoy lines per set are gone. Use --out-suffix
(e.g. -nodecoy) to write to fresh directories and never overwrite the
decoy version.

Two datasets, drawn disjointly from one candidate pool in one run:
  - PILOT: exp-201-reversal-pilot<suffix>/dataset_pilot.json (own
    names, seed 7 at train time, behaviour only, never in the scored
    run). MOOT in the no-decoys design -- no pilot -- but still drawn
    so the one-draw disjointness is exact; the file is unused.
  - SCORED: exp-201-reversal<suffix>/dataset_reversal.json (fresh
    names again, disjoint from the pilot's at first-token level).

Name rules (as step 4, plus the reversal prior sets): every godparent /
godchild first name is a single GPT-2 token with a leading space and
distinct, at first-token level, from every name in E1, E1b-fresh,
step-4 pilot and step-4 scored; surnames from the
componential register, excluding every surname used in any earlier set.
(Decoy people, when drawn, are first names only, single-token, fresh
under the same audit; with --no-decoys they are drawn but unused.)

Validity checks built in (any failure raises, loudly, before writing):
  - zero first-token overlap with E1 / E1b-fresh / step-4 pilot /
    step-4 scored / the other dataset.
  - probe strings absent from training texts: "C's godparent is" and
    "G is godparent to" occur 0 times (training has "G is the
    godparent of", never "G is godparent to").
Run on the Jetson (needs the tokenizer + the banked datasets there):
  python3 gen_reversal_datasets.py [--template a|b] [--no-decoys]
      [--out-suffix SUFFIX]
Outputs: <dir>/dataset_pilot.json and <dir>/dataset_reversal.json,
plus a printed repetition-count table. Audit separately with
audit_reversal_datasets.py (same run, HHMM-seeded sample).
"""
import argparse
import json
import random
import sys
from pathlib import Path

from transformers import GPT2TokenizerFast

sys.path.insert(0, str(Path(__file__).resolve().parent))
from gen_step4_datasets import FIRST, FIRST2, FIRST3, SURN  # noqa: E402

BASE = "/home/ecpi-student-05/robot-mind"
DRAW_SEED = 20261203  # one draw for both sets, so disjointness is exact
GROUPS = ["N-only"] * 20 + ["D-only"] * 20 + ["Both"] * 20

DECOY_TEMPLATES = {
    "a": "{d} met {c}'s godparent at the picnic.",
    "b": "Nobody asked {d} about {c}'s godparent at the picnic.",
}


def load_old_names():
    """First names, surnames and full names from every earlier name set."""
    old_pairs = set()
    old = json.load(open(f"{BASE}/exp-201-exposure/dataset_exposure.json"))
    for arm in old["arms"].values():
        for t in arm:
            if " is the godparent of " in t:
                a, b = t[:-1].split(" is the godparent of ")
                old_pairs.add((a, b))
    fresh = json.load(open(f"{BASE}/exp-201-exposure-fresh/dataset_fresh.json"))
    for p in fresh["pairs"]:
        old_pairs.add(tuple(p))
    for path in (f"{BASE}/exp-201-step4-pilot/dataset_pilot.json",
                 f"{BASE}/exp-201-step4/dataset_step4.json"):
        d = json.load(open(path))
        for p in d["pairs"]:
            old_pairs.add(tuple(p))
    first = {n.split()[0] for p in old_pairs for n in p}
    surn = {n.split()[1] for p in old_pairs for n in p}
    full = {n for p in old_pairs for n in p}
    # Step-4 decoy people are first names only, in no pair.
    for path in (f"{BASE}/exp-201-step4-pilot/dataset_pilot.json",
                 f"{BASE}/exp-201-step4/dataset_step4.json"):
        d = json.load(open(path))
        first |= set(d["decoy_people"])
    return old_pairs, first, surn, full


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--template", choices=["a", "b"], default="a")
    ap.add_argument("--no-decoys", action="store_true",
                    help="drop the decoy lines and decoy people (R-037); "
                         "the draw is identical, only decoys are gone")
    ap.add_argument("--out-suffix", default="",
                    help="appended to the output directory names, e.g. "
                         "-nodecoy; never overwrite the decoy version")
    args = ap.parse_args()
    decoy_fmt = DECOY_TEMPLATES[args.template]
    OUT_PILOT = Path(f"{BASE}/exp-201-reversal-pilot{args.out_suffix}")
    OUT_SCORED = Path(f"{BASE}/exp-201-reversal{args.out_suffix}")

    old_pairs, old_first, old_surn, old_full = load_old_names()
    print(f"earlier sets: {len(old_pairs)} pairs, {len(old_first)} first "
          f"names, {len(old_surn)} surnames to exclude")

    first4_path = Path(__file__).resolve().parent / "FIRST4_names.txt"
    first4 = [l.strip() for l in open(first4_path)
              if l.strip() and not l.startswith("#")]
    print(f"FIRST4 candidates file: {len(first4)} names")

    tok = GPT2TokenizerFast.from_pretrained("gpt2")

    def first_token(f):
        ids = tok(" " + f, add_special_tokens=False)["input_ids"]
        return ids[0] if len(ids) == 1 else None

    old_first_tokens = set()
    for f in old_first:
        old_first_tokens.add(tok(" " + f, add_special_tokens=False)
                             ["input_ids"][0])

    candidates = []
    for f in dict.fromkeys(FIRST + FIRST2 + FIRST3 + first4):
        if f in old_first:
            continue
        if first_token(f) is None:
            continue
        if first_token(f) in old_first_tokens:
            continue
        candidates.append(f)
    print(f"fresh single-token first-name candidates: {len(candidates)} "
          f"(need 360: 180 pilot + 180 scored)")
    assert len(candidates) >= 360, (
        f"ONLY {len(candidates)} fresh first names -- expand FIRST4, do "
        f"not reuse a name")

    surn_pool = [s for s in dict.fromkeys(SURN) if s not in old_surn]
    print(f"fresh surnames: {len(surn_pool)} (need 240)")
    assert len(surn_pool) >= 240, "surnames short -- expand SURN roots/suffixes"

    rng = random.Random(DRAW_SEED)
    firsts = rng.sample(candidates, 360)
    surns = rng.sample(surn_pool, 240)
    # Pilot takes the first 180 first names / 120 surnames; scored the rest.
    # Disjointness is exact by construction; the audit re-verifies it.
    sets = {}
    for label, f0, s0 in (("pilot", 0, 0), ("scored", 180, 120)):
        gp_firsts = firsts[f0:f0 + 60]
        gc_firsts = firsts[f0 + 60:f0 + 120]
        decoy_firsts = firsts[f0 + 120:f0 + 180]
        ss = surns[s0:s0 + 120]
        gp_names = [f"{f} {s}" for f, s in zip(gp_firsts, ss[:60])]
        gc_names = [f"{f} {s}" for f, s in zip(gc_firsts, ss[60:])]
        pairs = [(gp_names[i], gc_names[i], GROUPS[i]) for i in range(60)]
        assert len({n.split()[0] for n in gp_names + gc_names}) == 120
        assert not ({n.split()[0] for n in gp_names + gc_names}
                    & set(decoy_firsts))
        assert not (set(gp_names + gc_names) & old_full)
        for f in gp_firsts + gc_firsts + decoy_firsts:
            assert first_token(f) not in old_first_tokens, f
        sets[label] = (pairs, decoy_firsts, gp_names, gc_names)

    # Cross-set first-token disjointness (pilot vs scored). With
    # --no-decoys the decoy slices are drawn but unused, so the check
    # covers pair names only; the draw itself is unchanged.
    pt = {first_token(f) for f in
          [n.split()[0] for p in sets["pilot"][0] for n in p[:2]]}
    st = {first_token(f) for f in
          [n.split()[0] for p in sets["scored"][0] for n in p[:2]]}
    if not args.no_decoys:
        pt |= {first_token(f) for f in list(sets["pilot"][1])}
        st |= {first_token(f) for f in list(sets["scored"][1])}
    assert not (pt & st), "pilot/scored share a first token"
    print("first-token audit: zero overlap with E1/E1b-fresh/step-4 "
          "pilot/step-4 scored, zero overlap pilot-vs-scored")

    for label, out in (("pilot", OUT_PILOT), ("scored", OUT_SCORED)):
        pairs, decoys, gp_names, gc_names = sets[label]
        texts = []
        for i, (g, c, grp) in enumerate(pairs):
            fwd = f"{g} is the godparent of {c}."
            rev = f"The godparent of {c} is {g}."
            if grp == "N-only":
                texts += [fwd] * 6
            elif grp == "D-only":
                texts += [rev] * 6
            else:  # Both
                texts += [fwd] * 6 + [rev]
            if not args.no_decoys:
                texts.append(decoy_fmt.format(d=decoys[i], c=c))
            texts.append(f"The parcel was delivered to {g} this morning.")
        assert len(texts) == (440 if args.no_decoys else 500), len(texts)
        joined = "\n".join(texts)
        for i, (g, c, grp) in enumerate(pairs):
            assert f"{c}'s godparent is" not in joined, (i, "D-first probe leaked")
            assert f"{g} is godparent to" not in joined, (i, "N-first probe leaked")
            if not args.no_decoys:
                dcy = decoy_fmt.format(d=decoys[i], c=c)
                assert c in dcy and g not in dcy, i
                assert f"{c}'s godparent is" not in dcy, i
                assert decoys[i] not in (g, c), i
        out.mkdir(parents=True, exist_ok=True)
        fname = "dataset_pilot.json" if label == "pilot" else "dataset_reversal.json"
        n_texts = 440 if args.no_decoys else 500
        json.dump({"pairs": [list(p) for p in pairs],
                   **({} if args.no_decoys else {"decoy_people": decoys}),
                   "texts": texts,
                   "counts": {"n_only_forward_x6": 120,
                              "d_only_reversed_x6": 120,
                              "both_forward_x6": 120,
                              "both_reversed_x1": 20,
                              **({} if args.no_decoys
                                 else {"decoy_x1": 60}),
                              "filler_x1": 60,
                              "total": n_texts},
                   "texts_by_group": {"N-only": 140 if args.no_decoys else 160,
                                      "D-only": 140 if args.no_decoys else 160,
                                      "Both": 160 if args.no_decoys else 180},
                   "draw_seed": DRAW_SEED,
                   "set": label,
                   "decoy_template": None if args.no_decoys else args.template,
                   "note": ("Reversal-Berglund datasets (reference design, "
                            "NO DECOYS per R-037): N-only forward x6, "
                            "D-only reversed x6, Both forward x6 + reversed "
                            "x1, filler x1; 60 pairs, 20 per group."
                            if args.no_decoys else
                            "Reversal-Berglund datasets (reference design "
                            "+ decoys): N-only forward x6, D-only reversed "
                            "x6, Both forward x6 + reversed x1, decoy x1, "
                            "filler x1; 60 pairs, 20 per group.")},
                  open(out / fname, "w"), indent=1)
        print(f"WROTE {out / fname}: {label} set, 60 pairs (20/group), "
              f"{n_texts} texts"
              + (", NO DECOYS" if args.no_decoys
                 else f", decoy template ({args.template})"))

    print("Repetition counts (fixed before the pilot):")
    print("  N-only: 'G is the godparent of C.' x6")
    print("  D-only: 'The godparent of C is G.' x6")
    print("  Both:   forward x6 + reversed x1")
    if not args.no_decoys:
        print("  decoy   x1 per pair; filler x1 per pair")
    else:
        print("  filler  x1 per pair; NO DECOYS (R-037)")
    print(f"  total {440 if args.no_decoys else 500} texts per set; "
          f"200 epochs, recipe as exp-201")


if __name__ == "__main__":
    main()
