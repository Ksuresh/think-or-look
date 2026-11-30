"""Registered robustness checks (paper Sec. V, "Statistics") on the final results.

    python scripts/robustness.py RESULTS_DIR            # e.g. results/final

1. Episode-level bootstrap intervals (10,000 resamples) and sign-flip permutation tests (10,000 flips) for the
   H8 contrasts and the price-of-time sweep, per model and pooled (unit: episode key x model, as in H8).
2. Mixed-effects logistic regression of success and of identification on the inference axes
   (reasoning, decoding, observation), the observation x physical-uncertainty interaction and model family as a
   fixed effect, with a random intercept per episode (scene x seed). Fitted with statsmodels'
   BinomialBayesMixedGLM (variational Bayes); a GEE with exchangeable within-episode correlation and robust
   standard errors is reported as a frequentist check. Factorial, test block, both families (Thinking excluded).

Writes RESULTS_DIR/analysis/robustness.json.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

MODELS = ["qwen3vl8b", "internvl35-8b"]
FAMILY = {"qwen3vl8b": "qwen", "internvl35-8b": "internvl"}
PRIMARY = "allocator_probe_free"
PHYS = ["S3", "S4", "S8", "S9", "S10"]          # physical-uncertainty families (occlusion, staleness)
B = 10_000
RNG = np.random.default_rng(20261130)


def jl(p):
    return pd.DataFrame([json.loads(l) for l in open(p)])


def boot_perm(d: np.ndarray, margin: float = 0.0):
    d = np.asarray(d, float)
    idx = RNG.integers(0, d.size, size=(B, d.size))
    bs = d[idx].mean(1)
    flips = RNG.choice([-1.0, 1.0], size=(B, d.size))
    centred = d + margin                                     # H0: mean(d) <= -margin
    null = (flips * centred).mean(1)
    p_one = float((np.sum(null >= centred.mean()) + 1) / (B + 1))
    return dict(n=int(d.size), mean=float(d.mean()), boot95=[float(np.quantile(bs, .025)), float(np.quantile(bs, .975))],
                perm_p_one_sided=p_one, margin=margin)


def paired(df, a, b):
    x = df[df.policy == a].set_index("key").utility
    y = df[df.policy == b].set_index("key").utility
    j = pd.concat([x.rename("a"), y.rename("b")], axis=1).dropna()
    return (j.a - j.b).to_numpy()


def h8(root: Path):
    out, pooled1, pooled2 = {}, [], []
    for m in MODELS:
        t = jl(root / m / "policies_test.jsonl")
        t = t[t.arm == "full"]
        best = json.loads((root / m / "selection.json").read_text())["best_fixed"]
        d1, d2 = paired(t, PRIMARY, best), paired(t, PRIMARY, "budget_matched_escalation")
        pooled1.append(d1)
        pooled2.append(d2)
        out[m] = dict(best_fixed=best, vs_best_fixed=boot_perm(d1, 0.10), vs_best_fixed_superiority=boot_perm(d1),
                      vs_budget_matched=boot_perm(d2))
    out["pooled"] = dict(vs_best_fixed=boot_perm(np.concatenate(pooled1), 0.10),
                         vs_best_fixed_superiority=boot_perm(np.concatenate(pooled1)),
                         vs_budget_matched=boot_perm(np.concatenate(pooled2)))
    return out


def lam(root: Path):
    rows = []
    for m in MODELS:
        df = jl(root / m / "policies_lam.jsonl")
        best = json.loads((root / m / "selection_lam.json").read_text())["best_fixed"]
        df = df[df.block == "test"]
        for lt, g in df.groupby("lam_t"):
            r = boot_perm(paired(g, PRIMARY, best[str(lt)]))
            rows.append(dict(model=m, lam_t=float(lt), best_fixed=best[str(lt)], **r))
    return rows


def mixed(root: Path):
    import statsmodels.api as sm
    import statsmodels.formula.api as smf
    from statsmodels.genmod.bayes_mixed_glm import BinomialBayesMixedGLM

    F = pd.concat([jl(root / m / "factorial.jsonl") for m in MODELS], ignore_index=True)
    F["family"] = F.model.map(FAMILY)
    F["phys"] = F.scenario.isin(PHYS).astype(int)
    F["multi"] = (F.obs == "multi").astype(int)
    F["cot"] = (F.reasoning == "cot").astype(int)
    F["vote5"] = (F.decoding == "vote5").astype(int)
    F["stoch1"] = (F.decoding == "stoch1").astype(int)
    F["internvl"] = (F.family == "internvl").astype(int)
    rhs = "cot + stoch1 + vote5 + multi + phys + multi:phys + cot:phys + internvl"
    res = {"n_rows": int(len(F)), "n_episodes": int(F.key.nunique()), "formula": f"y ~ {rhs} + (1 | episode)"}
    for y in ["success", "identified"]:
        F["y"] = F[y].astype(float)
        vb = BinomialBayesMixedGLM.from_formula(f"y ~ {rhs}", {"episode": "0 + C(key)"}, F).fit_vb()
        names = vb.model.exog_names
        fe = {n: dict(coef=float(vb.fe_mean[i]), sd=float(vb.fe_sd[i]), odds_ratio=float(np.exp(vb.fe_mean[i])))
              for i, n in enumerate(names)}
        cov = "exchangeable"
        gee = smf.gee(f"y ~ {rhs}", "key", F, family=sm.families.Binomial(),
                      cov_struct=sm.cov_struct.Exchangeable()).fit()
        if not np.all(np.isfinite(gee.params)):          # exchangeable fit can diverge; fall back to
            cov = "independence"                          # working independence with cluster-robust errors
            gee = smf.gee(f"y ~ {rhs}", "key", F, family=sm.families.Binomial(),
                          cov_struct=sm.cov_struct.Independence()).fit()
        ci = gee.conf_int()
        g = {n: dict(coef=float(gee.params[n]), ci95=[float(ci.loc[n, 0]), float(ci.loc[n, 1])], p=float(gee.pvalues[n]))
             for n in gee.params.index}
        res[y] = dict(bayes_mixed=fe, episode_sd=float(np.exp(vb.vcp_mean[0])), gee=g, gee_cov=cov)
    return res


def main(root: Path):
    out = dict(h8=h8(root), lam=lam(root), mixed=mixed(root), resamples=B)
    od = root / "analysis"
    od.mkdir(parents=True, exist_ok=True)
    (od / "robustness.json").write_text(json.dumps(out, indent=1))
    for k, v in out["h8"].items():
        print(k, json.dumps({x: (y if not isinstance(y, dict) else {z: y[z] for z in ("mean", "boot95", "perm_p_one_sided")})
                             for x, y in v.items()}))
    for r in out["lam"]:
        print(f"{r['model']:14s} lam={r['lam_t']:<5} {r['mean']:+.3f} {np.round(r['boot95'], 3)} p={r['perm_p_one_sided']:.3g}")
    for y in ["success", "identified"]:
        print(y, "episode sd", round(out["mixed"][y]["episode_sd"], 2))
        for n, v in out["mixed"][y]["bayes_mixed"].items():
            gg = out["mixed"][y]["gee"][n]
            print(f"  {n:12s} OR={v['odds_ratio']:8.3f} (b={v['coef']:+.2f}, sd {v['sd']:.2f})  "
                  f"GEE b={gg['coef']:+.2f} {np.round(gg['ci95'], 2)} p={gg['p']:.2g}")


if __name__ == "__main__":
    if len(sys.argv) != 2:
        sys.exit(__doc__)
    main(Path(sys.argv[1]))
