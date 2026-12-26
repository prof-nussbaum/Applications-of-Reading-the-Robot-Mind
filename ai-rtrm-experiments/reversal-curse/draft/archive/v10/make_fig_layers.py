"""Figure: where in depth the training sentence takes over (step 4, Arm A).
Median rank of the target sentence and of the decoy, by layer, fine-tuned
seeds 0-2 pooled over all 60 probes per seed, and the target under the
untrained model (Control U). Reads committed records only."""
import json, statistics as st, subprocess, sys
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
REPO = "/home/claude/repo/rtrm"; REF = "refs/remotes/origin/main"
D = "ai-rtrm-experiments/reversal-curse/step4-armA/records"
def load(name):
    return json.loads(subprocess.check_output(["git", "-C", REPO, "show", f"{REF}:{D}/{name}"]))
ft = [load(f"alllayer_step4_s{s}.json")["layers"] for s in (0, 1, 2)]
cu = load("alllayer_step4_controlU.json")["layers"]
L = sorted(ft[0], key=int)
tgt = [st.median([i["target_rank"] for a in ft for i in a[l]]) for l in L]
dec = [st.median([i["decoy_rank"] for a in ft for i in a[l]]) for l in L]
unt = [st.median([i["target_rank"] for i in cu[l]]) for l in L]
x = [int(l) for l in L]
for l, a, b, c in zip(x, tgt, dec, unt): print(l, a, b, c)
plt.rcParams.update({"font.size": 9, "axes.edgecolor": "#666666", "axes.labelcolor": "#191919",
                     "xtick.color": "#666666", "ytick.color": "#666666"})
fig, ax = plt.subplots(figsize=(5.2, 3.4))
ax.plot(x, tgt, color="#257de0", lw=2, marker="o", ms=4, label="True training sentence (fine-tuned)")
ax.plot(x, dec, color="#f47230", lw=2, marker="s", ms=4, label="Decoy sentence (fine-tuned)")
ax.plot(x, unt, color="#666666", lw=1.5, ls="--", marker="^", ms=4, label="True sentence (untrained model)")
ax.set_yscale("log"); ax.invert_yaxis()
ax.set_xlabel("Layer read"); ax.set_ylabel("Median rank in a pool of 49,763 states\n(1 = nearest)")
ax.set_xticks(x); ax.grid(axis="y", color="#e5e5e5", lw=0.6); ax.set_axisbelow(True)
for s in ("top", "right"): ax.spines[s].set_visible(False)
from matplotlib.ticker import FixedLocator, FixedFormatter
ax.yaxis.set_major_locator(FixedLocator([1,10,100,1000]))
ax.yaxis.set_major_formatter(FixedFormatter(["1","10","100","1,000"]))
ax.yaxis.set_minor_locator(FixedLocator([]))
ax.legend(frameon=False, fontsize=7.5, loc="upper center", bbox_to_anchor=(0.5, -0.22), ncol=2)
fig.tight_layout(); fig.savefig("fig_layers.pdf"); fig.savefig("fig_layers.png", dpi=200)
