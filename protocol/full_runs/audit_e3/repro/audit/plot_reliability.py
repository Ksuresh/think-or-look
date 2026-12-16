import sys
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

rb = pd.read_csv(sys.argv[1])
out = sys.argv[2]
C = {"prob": "#257de0", "det": "#f47230"}
NAME = {"prob": "Probabilistic", "det": "Deterministic"}
SUB = ["all", "true target static", "true target moving"]
TITLE = {"all": "All act-now questions", "true target static": "Live frame, target static",
         "true target moving": "Live frame, target moving"}
plt.rcParams.update({"font.size": 8.5, "axes.edgecolor": "#999999", "axes.labelcolor": "#191919",
                     "xtick.color": "#666666", "ytick.color": "#666666", "font.family": "DejaVu Sans"})


def panel(ax, d, title, show_legend=False):
    ax.plot([0, 1], [0, 1], ls=(0, (3, 3)), color="#9c9c9c", lw=1, zorder=1)
    for est in ("prob", "det"):
        e = d[d.estimator == est].sort_values("bin")
        if e.empty:
            continue
        ax.plot(e.mean_pred, e.frac_valid, color=C[est], lw=1.4, zorder=2, label=NAME[est])
        ax.scatter(e.mean_pred, e.frac_valid, s=10 + 3.2 * e.n ** 0.5, color=C[est], edgecolor="white", linewidth=1.5, zorder=3)
        for _, r in e.iterrows():
            ax.annotate(f"{int(r.n)}", (r.mean_pred, r.frac_valid), textcoords="offset points", xytext=(5, -9 if est == "det" else 5),
                        fontsize=6.5, color="#666666")
    n = int(d[d.estimator == "prob"].n.sum())
    if title:
        ax.set_title(title, fontsize=8.5, color="#191919", loc="left")
    ax.text(0.97, 0.04, f"n = {n}", transform=ax.transAxes, ha="right", fontsize=7.5, color="#666666")
    ax.set_xlim(-0.03, 1.03); ax.set_ylim(-0.03, 1.08)
    ax.grid(color="#eeeeee", lw=0.6); ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    if show_legend:
        ax.legend(frameon=False, loc="upper left", fontsize=7.5)


# pooled
fig, axes = plt.subplots(2, 3, figsize=(7.2, 5.0), sharex=True, sharey=True)
for i, env in enumerate("AB"):
    for j, s in enumerate(SUB):
        panel(axes[i, j], rb[(rb.env == env) & (rb.model == "pooled") & (rb.subset == s)], TITLE[s] if i == 0 else "", i == 0 and j == 0)
for ax in axes[-1]:
    ax.set_xlabel("Predicted validity (bin mean)")
for i, ax in enumerate(axes[:, 0]):
    ax.set_ylabel(f"ENV-{'AB'[i]}\nObserved fraction valid")
fig.text(0.01, 0.005, "Primary probe-free allocator, nominal, both models pooled. 10 equal-width bins; marker area and labels give the bin count.",
         fontsize=6.8, color="#666666")
fig.tight_layout(rect=(0, 0.02, 1, 1))
fig.savefig(f"{out}/reliability_pooled.png", dpi=200)

# per model
fig, axes = plt.subplots(4, 3, figsize=(7.2, 9.4), sharex=True, sharey=True)
for i, (env, mo) in enumerate([(e, m) for e in "AB" for m in ("qwen3vl8b", "internvl35-8b")]):
    for j, s in enumerate(SUB):
        panel(axes[i, j], rb[(rb.env == env) & (rb.model == mo) & (rb.subset == s)],
              TITLE[s] if i == 0 else "", i == 0 and j == 0)
for ax in axes[-1]:
    ax.set_xlabel("Predicted validity (bin mean)")
for i, ax in enumerate(axes[:, 0]):
    env, mo = [(e, m) for e in "AB" for m in ("Qwen", "InternVL")][i]
    ax.set_ylabel(f"ENV-{env} {mo}\nObserved fraction valid")
fig.tight_layout()
fig.savefig(f"{out}/reliability_by_model.png", dpi=200)
