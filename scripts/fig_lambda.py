"""Paper figure: utility of the probe-free allocator and of the best fixed configuration (re-selected on
validation at each price) against the price of time, both environments.
    python scripts/fig_lambda.py paper/figs/fig_lambda.pdf
"""
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
COL = {"qwen3vl8b": "#257de0", "internvl35-8b": "#f47230"}
NAME = {"qwen3vl8b": "Qwen3-VL", "internvl35-8b": "InternVL3.5"}
plt.rcParams.update({"font.family": "serif", "font.size": 8, "axes.edgecolor": "#666666", "axes.linewidth": 0.6,
                     "xtick.color": "#666666", "ytick.color": "#666666", "axes.labelcolor": "#191919"})
fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.4), sharey=False)
for ax, (env, title) in zip(axes, [("final", "ENV-A"), ("envb2", "ENV-B")]):
    rows = json.load(open(ROOT / "results" / env / "analysis" / "lam_sweep.json"))
    for m in COL:
        r = sorted([x for x in rows if x["model"] == m], key=lambda x: x["lam_t"])
        lt = [x["lam_t"] for x in r]
        ax.plot(lt, [x["u_primary"] for x in r], color=COL[m], lw=1.6, marker="o", ms=3.5, solid_capstyle="round")
        ax.plot(lt, [x["u_best_fixed"] for x in r], color=COL[m], lw=1.2, ls=(0, (4, 2)), marker="s", ms=3,
                mfc="white", mew=1.0)
    ax.set_title(title, fontsize=8.5, color="#191919", loc="left")
    ax.set_xlabel(r"price of time $\lambda_t$ (utility per second)")
    ax.set_xticks([0, 0.01, 0.03, 0.05, 0.1])
    ax.set_xticklabels(["0", ".01", ".03", ".05", ".1"])
    ax.set_xlim(-0.004, 0.104)
    ax.grid(axis="y", color="#e5e5e5", lw=0.5)
    ax.spines[["top", "right"]].set_visible(False)
axes[0].set_ylabel("mean utility, test block")
h = [plt.Line2D([], [], color="#666666", lw=1.6, marker="o", ms=3.5, label="probe-free allocator"),
     plt.Line2D([], [], color="#666666", lw=1.2, ls=(0, (4, 2)), marker="s", ms=3, mfc="white",
                label="best fixed (re-selected on validation)")] + \
    [plt.Line2D([], [], color=COL[m], lw=3, label=NAME[m]) for m in COL]
fig.legend(handles=h, loc="upper center", ncol=4, frameon=False, fontsize=7.5, bbox_to_anchor=(0.5, 1.04))
fig.tight_layout(rect=(0, 0, 1, 0.93))
fig.savefig(sys.argv[1] if len(sys.argv) > 1 else "fig_lambda.pdf")
