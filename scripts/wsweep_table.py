"""Review issue 6: wrong-action penalty and compute cost (code v8.5, stage wsweep). At each (lam_w, lam_c) the
best fixed configuration is re-selected on validation; probe-free allocator minus it on the test block (full arm),
per model and pooled clustered by episode; the main setting (1, 0) comes from the main test run.
    python scripts/wsweep_table.py results/final     # or results/envb2
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

MODELS = ["qwen3vl8b", "internvl35-8b"]
PF = "allocator_probe_free"


def jl(p):
    return pd.DataFrame([json.loads(l) for l in open(p)])


def ci(d, margin=None):
    se = d.std(ddof=1) / np.sqrt(len(d))
    r = dict(n=int(len(d)), mean=float(d.mean()), ci95=[float(d.mean() - 1.96 * se), float(d.mean() + 1.96 * se)],
             p_two_sided=float(stats.ttest_1samp(d, 0).pvalue))
    if margin is not None:
        r["p_noninferior"] = float(stats.ttest_1samp(d + margin, 0, alternative="greater").pvalue)
    return r


def main(out):
    out = Path(out)
    rows, pooled = [], {}
    for m in MODELS:
        W = jl(out / m / "policies_w.jsonl")
        W = W[W.block == "test"]
        T = jl(out / m / "policies_test.jsonl")
        T = T[T.arm == "full"].assign(lam_w=1.0, lam_c=0.0)
        bf = json.load(open(out / m / "selection_w.json"))["best_fixed"]
        bf["1.0|0.0"] = json.load(open(out / m / "selection.json"))["best_fixed"]
        A = pd.concat([W, T])
        for (lw, lc), g in A.groupby(["lam_w", "lam_c"]):
            key = f"{lw}|{lc}"
            if key not in bf:
                continue
            u = lambda p: g[g.policy == p].set_index("key")
            pf, fx = u(PF), u(bf[key])
            d = (pf.utility - fx.utility).dropna()
            pooled.setdefault(key, []).append(d)
            rows.append(dict(model=m, lam_w=lw, lam_c=lc, best_fixed=bf[key], u_pf=float(pf.utility.mean()),
                             u_best_fixed=float(fx.utility.mean()), wrong_pf=float(pf.wrong.mean()),
                             abstain_pf=float(pf.abstained.mean()), wrong_fixed=float(fx.wrong.mean()),
                             diff=ci(d)))
    res = dict(per_model=rows, clustered={k: ci(pd.concat(v).groupby(level=0).mean(), 0.10) for k, v in pooled.items()})
    (out / "analysis" / "wsweep.json").write_text(json.dumps(res, indent=1))
    for r in rows:
        print(f"{r['model']:14s} lw={r['lam_w']} lc={r['lam_c']}  PF {r['u_pf']:+.3f}  {r['best_fixed']:18s} {r['u_best_fixed']:+.3f}"
              f"  diff {r['diff']['mean']:+.3f} [{r['diff']['ci95'][0]:+.3f},{r['diff']['ci95'][1]:+.3f}]"
              f"  PF wrong {r['wrong_pf']:.3f} abst {r['abstain_pf']:.2f} | fixed wrong {r['wrong_fixed']:.3f}")
    for k, v in res["clustered"].items():
        print(f"POOLED {k}: {v['mean']:+.3f} [{v['ci95'][0]:+.3f},{v['ci95'][1]:+.3f}] p2={v['p_two_sided']:.2g} pNI={v['p_noninferior']:.2g}")


if __name__ == "__main__":
    main(sys.argv[1])
