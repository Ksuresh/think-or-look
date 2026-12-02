"""Reviewer baselines (code v8.5, stage baselines): validation-selected perception rule and probe-free decision tree
against the probe-free allocator, test block, full arm; pooled differences clustered by episode.
    python scripts/baselines_table.py results/final     # or results/envb2
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

MODELS = ["qwen3vl8b", "internvl35-8b"]


def jl(p):
    return pd.DataFrame([json.loads(l) for l in open(p)])


def ci(d):
    se = d.std(ddof=1) / np.sqrt(len(d))
    return dict(n=int(len(d)), mean=float(d.mean()), ci95=[float(d.mean() - 1.96 * se), float(d.mean() + 1.96 * se)],
                p_two_sided=float(stats.ttest_1samp(d, 0).pvalue))


def main(out):
    out, res, dr, dt = Path(out), {"per_model": {}}, [], []
    for m in MODELS:
        T = jl(out / m / "policies_test.jsonl")
        T = T[T.arm == "full"]
        X = jl(out / m / "policies_extra.jsonl")
        X = X[X.block == "test"]
        rule = json.load(open(out / m / "selection_rule.json"))["best_rule"]
        A = pd.concat([T[T.policy == "allocator_probe_free"], X])
        u = lambda p: A[A.policy == p].set_index("key").utility
        dr.append(u("allocator_probe_free") - u(rule))
        dt.append(u("allocator_probe_free") - u("allocator_tree_pf"))
        res["per_model"][m] = dict(rule=rule, utility={p: float(g.utility.mean()) for p, g in A.groupby("policy")},
                                   pf_minus_rule=ci(dr[-1]), pf_minus_tree_pf=ci(dt[-1]),
                                   by_scenario=A.pivot_table(index="scenario", columns="policy", values="utility").round(3).to_dict())
    res["clustered"] = dict(pf_minus_rule=ci(pd.concat(dr).groupby(level=0).mean()),
                            pf_minus_tree_pf=ci(pd.concat(dt).groupby(level=0).mean()))
    (out / "analysis" / "baselines.json").write_text(json.dumps(res, indent=1))
    print(json.dumps(res["clustered"], indent=1))


if __name__ == "__main__":
    main(sys.argv[1])
