"""Score Paul's mask-bug reading against the key (PROTOCOL_MASKBUG.md).

R1, legible: balanced accuracy >= 0.80.
R2, better than a statistic: BA at or above the best single-cut BA any
cheap comparator reaches on the SAME 189 items (cut chosen with the
answers in view, which favours the comparator).

Truth: working conditions (maskfix, faithful) should look right (R);
buggy should look wrong (W). BA = (TPR + TNR) / 2, where TPR is the
share of working items judged R and TNR the share of buggy items
judged W.

Comparators (from scores.json, ref pool only, same 189 items):
mean_shift, h_norm, top1_cos, mse. Best cut tries both orientations.
"""
import json

BOOK = "/home/hatch/workspace/robot-mind/book/ai-rtrm-experiments/world-model/maskbug_retro/reader_set_seed20261122"
key = json.load(open(f"{BOOK}/READER_KEY_seed20261122.json"))
judgments = {}
for line in open(f"{BOOK}/JUDGMENTS_FORM.csv").read().splitlines()[1:]:
    item, val = line.split(",")
    judgments[item] = val
scores = json.load(open("/tmp/maskbug_scores.json"))
ref = [r for r in scores if r["pool"] == "ref"]
assert len(ref) == 189, len(ref)
by_quad = {(r["condition"], r["episode"], r["layer"], r["prompt"]): r
           for r in ref}
assert len(by_quad) == 189

rows = []
for item, info in sorted(key.items()):
    q = (info["condition"], info["episode"], info["layer"], info["prompt"])
    s = by_quad[q]
    rows.append({"item": item, "condition": info["condition"],
                 "episode": info["episode"], "layer": info["layer"],
                 "prompt": info["prompt"],
                 "judged": judgments[item], **{k: s[k] for k in
                 ("mse", "mean_shift", "h_norm", "top1_cos")}})

working = [r for r in rows if r["condition"] in ("maskfix", "faithful")]
buggy = [r for r in rows if r["condition"] == "buggy"]
assert len(working) + len(buggy) == 189
tpr = sum(r["judged"] == "R" for r in working) / len(working)
tnr = sum(r["judged"] == "W" for r in buggy) / len(buggy)
ba = (tpr + tnr) / 2


def best_cut(values, truth_working):
    """Best single-cut BA over all thresholds, both orientations."""
    best = (0.0, None, None)
    for cut in sorted(set(values)):
        for orient in ("ge", "le"):
            pred = [v >= cut if orient == "ge" else v <= cut
                    for v in values]
            tp = sum(p and t for p, t in zip(pred, truth_working))
            fn = sum((not p) and t for p, t in zip(pred, truth_working))
            tn = sum((not p) and (not t) for p, t in zip(pred, truth_working))
            fp = sum(p and (not t) for p, t in zip(pred, truth_working))
            tpr_c = tp / (tp + fn) if tp + fn else 0.0
            tnr_c = tn / (tn + fp) if tn + fp else 0.0
            bac = (tpr_c + tnr_c) / 2
            if bac > best[0]:
                best = (bac, cut, orient)
    return best


truth = [r["condition"] in ("maskfix", "faithful") for r in rows]
opponents = {}
for stat in ("mean_shift", "h_norm", "top1_cos", "mse"):
    opponents[stat] = best_cut([r[stat] for r in rows], truth)

per_cond = {}
for cond in ("buggy", "maskfix", "faithful"):
    seg = [r for r in rows if r["condition"] == cond]
    right = "R" if cond != "buggy" else "W"
    per_cond[cond] = {"n": len(seg),
                      "judged_as_expected": sum(r["judged"] == right
                                                for r in seg)}

result = {
    "n": 189, "n_working": len(working), "n_buggy": len(buggy),
    "judged_R": sum(r["judged"] == "R" for r in rows),
    "judged_W": sum(r["judged"] == "W" for r in rows),
    "tpr_working_judged_R": round(tpr, 4),
    "tnr_buggy_judged_W": round(tnr, 4),
    "balanced_accuracy": round(ba, 4),
    "R1_bar": 0.80, "R1_pass": ba >= 0.80,
    "opponents_best_cut_BA": {k: round(v[0], 4)
                              for k, v in opponents.items()},
    "R2_bar": round(max(v[0] for v in opponents.values()), 4),
    "R2_pass": ba >= max(v[0] for v in opponents.values()),
    "per_condition": per_cond,
}
print(json.dumps(result, indent=1))
json.dump(result, open("/home/hatch/workspace/blind-test/maskbug_reading_result.json", "w"), indent=1)
