"""Pre-registered primary contrasts (paper Sec. VI, 'Pre-registered primary contrasts'), Holm correction,
pilot power analysis, and descriptive tables.

    python -m tol.analysis CONFIG [--models a,b] [--power]

Reads <out>/<model>/{factorial,policies_test,sweep}.jsonl and <out>/<model>/selection.json.
Writes <out>/analysis/{contrasts.json, power.json, tables.md}.

Units. Paired tests average over repeats and models within an episode key first, so the unit is an
episode (scene x seed); scenarios/seeds are never double counted. All tests are one-sided in the
direction the hypothesis states, except H7 (equivalence, TOST via exact binomial).
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

ALPHA = 0.05
N_H = 8
CONF_HI = 0.8          # "stated confidence high" for H3 false-confidence
DET_CLIP = 0.02        # deterministic validity is 0/1; clipped to [0.02, 0.98] for log loss (reported)
# Scenario names in the hypotheses are ENV-A's; for ENV-B they map to the family with the same source of
# uncertainty (S2->B2 look-alikes, S3->B3 occluded, S4->B4 stale memory, S5->B5 belt, S9->B9 moving and
# hidden). Families with no ENV-B counterpart (S5-D, S5-S, S6, S10) map to nothing: H5 and H7 are not
# defined in ENV-B, and H6 needs the swap-rate sweep, which ENV-B does not run.
ENVB_MAP = {"S2": "B2", "S3": "B3", "S4": "B4", "S5": "B5", "S9": "B9"}
SMAP: dict = {}


def fams(*names):
    """Scenario names as used in the data (identity for ENV-A, ENVB_MAP for ENV-B)."""
    out = [SMAP.get(n, n) if not SMAP else SMAP.get(n) for n in names]
    return [n for n in out if n]


FAMILY = {"qwen3vl8b": "qwen", "qwen3vl8b-thinking": "qwen", "internvl35-8b": "internvl"}


# ---------------------------------------------------------------- loading

def _jl(p):
    p = Path(p)
    return pd.DataFrame([json.loads(l) for l in open(p)]) if p.exists() else pd.DataFrame()


def load(cfg, models):
    root = Path(cfg["out"])
    F = pd.concat([_jl(root / m / "factorial.jsonl") for m in models], ignore_index=True)
    T = pd.concat([_jl(root / m / "policies_test.jsonl").assign(model=m) for m in models], ignore_index=True)
    S = pd.concat([_jl(root / m / "sweep.jsonl").assign(model=m) for m in models], ignore_index=True)
    sel = {m: json.loads((root / m / "selection.json").read_text()) for m in models if (root / m / "selection.json").exists()}
    return F, T, S, sel


def cfg_rows(F, reasoning, decoding, obs):
    return F[(F.reasoning == reasoning) & (F.decoding == decoding) & (F.obs == obs)]


def per_key(df, col):
    """Mean of col per episode key (averages repeats and models)."""
    return df.groupby("key")[col].mean()


def paired(a: pd.Series, b: pd.Series):
    j = pd.concat([a.rename("a"), b.rename("b")], axis=1).dropna()
    return j.a - j.b


def t_greater(d):
    d = np.asarray(d, float)
    if d.size < 2 or np.allclose(d.std(ddof=1), 0):
        m = float(d.mean()) if d.size else float("nan")
        return dict(n=int(d.size), mean=m, p=0.0 if m > 0 else 1.0, note="degenerate variance")
    t = stats.ttest_1samp(d, 0.0, alternative="greater")
    se = d.std(ddof=1) / np.sqrt(d.size)
    return dict(n=int(d.size), mean=float(d.mean()), sd=float(d.std(ddof=1)), ci95=[float(d.mean() - 1.96 * se),
                float(d.mean() + 1.96 * se)], t=float(t.statistic), p=float(t.pvalue))


# ---------------------------------------------------------------- H1..H8

def H1(F):
    """DiD (S2 - S3) of the mean of the reasoning effect (cot - direct) and the candidate-count effect
    (vote5 - greedy) on identification q. Unit: seed (S2 and S3 episodes of the same seed form a pair)."""
    def eff(scn):
        f = F[F.scenario == scn]
        r = paired(per_key(cfg_rows(f, "cot", "greedy", "single"), "identified"),
                   per_key(cfg_rows(f, "direct", "greedy", "single"), "identified"))
        c = paired(per_key(cfg_rows(f, "direct", "vote5", "single"), "identified"),
                   per_key(cfg_rows(f, "direct", "greedy", "single"), "identified"))
        e = ((r + c) / 2).rename("e").reset_index()
        e["seed"] = e.key.str.split("-").str[-1].astype(int)
        return e.set_index("seed").e, r.mean(), c.mean()
    e2, r2, c2 = eff(fams("S2")[0] if fams("S2") else "S2")
    e3, r3, c3 = eff(fams("S3")[0] if fams("S3") else "S3")
    d = paired(e2, e3)
    out = t_greater(d)
    out.update(reasoning_effect={"S2": r2, "S3": r3}, count_effect={"S2": c2, "S3": c3})
    return out


def H2(F):
    """look - max(think, sample) on q, pooled over S3, S4, S9, S10 (comparator = larger arm by mean)."""
    f = F[F.scenario.isin(fams("S3", "S4", "S9", "S10"))]
    look = per_key(cfg_rows(f, "direct", "greedy", "multi"), "identified")
    think = per_key(cfg_rows(f, "cot", "greedy", "single"), "identified")
    samp = per_key(cfg_rows(f, "direct", "vote5", "single"), "identified")
    comp, name = (think, "think") if think.mean() >= samp.mean() else (samp, "sample")
    out = t_greater(paired(look, comp))
    out.update(comparator=name, q={"look": look.mean(), "think": think.mean(), "sample": samp.mean()})
    return out


def H3(F):
    """S3: false-confidence rate (stated confidence >= 0.8 on a wrong pick) rises with the reasoning
    instruction. Exact McNemar on discordant episodes (one-sided)."""
    f = F[F.scenario.isin(fams("S3"))].copy()
    f["fc"] = ((f.verbal_conf >= CONF_HI) & (f.action == "pick") & (~f.identified.astype(bool))).astype(float)
    a = per_key(cfg_rows(f, "cot", "greedy", "single"), "fc").round()
    b = per_key(cfg_rows(f, "direct", "greedy", "single"), "fc").round()
    j = pd.concat([a.rename("cot"), b.rename("direct")], axis=1).dropna()
    up = int(((j.cot == 1) & (j.direct == 0)).sum())
    down = int(((j.cot == 0) & (j.direct == 1)).sum())
    p = float(stats.binomtest(up, up + down, 0.5, alternative="greater").pvalue) if up + down else 1.0
    return dict(n=len(j), rate_cot=float(j.cot.mean()), rate_direct=float(j.direct.mean()), discordant=[up, down], p=p)


def validity_rows(T):
    rows = []
    for _, r in T[(T.arm == "full")].iterrows():
        for v in r.validity_log or []:
            rows.append(dict(key=r.key, policy=r.policy, model=r.model, **v))
    return pd.DataFrame(rows)


def logloss(p, y):
    p = np.clip(np.asarray(p, float), 1e-6, 1 - 1e-6)
    return -(y * np.log(p) + (1 - y) * np.log(1 - p))


def H4(T):
    """Held-out moving episodes: log loss(deterministic) - log loss(probabilistic) > 0, unit = episode."""
    V = validity_rows(T)
    if V.empty:
        return dict(n=0, p=1.0, note="no validity rows")
    V = V[V.moving.astype(bool)]
    y = V.valid.astype(float).values
    V = V.assign(ll_prob=logloss(V.pred_prob, y), ll_det=logloss(np.clip(V.pred_det, DET_CLIP, 1 - DET_CLIP), y))
    d = (V.groupby("key").ll_det.mean() - V.groupby("key").ll_prob.mean())
    out = t_greater(d)
    bins = pd.cut(V.pred_prob, [0, .2, .4, .6, .8, 1.0001])
    out.update(ll_prob=float(V.ll_prob.mean()), ll_det=float(V.ll_det.mean()), det_clip=DET_CLIP,
               reliability={str(k): [float(g.valid.mean()), int(len(g))] for k, g in V.groupby(bins, observed=True)})
    u = T[(T.arm == "full") & T.scenario.isin(fams("S5", "S5S", "S9"))]
    out["secondary_utility_prob_minus_det"] = t_greater(paired(
        u[u.policy == "allocator"].groupby("key").utility.mean(),
        u[u.policy == "allocator_det_validity"].groupby("key").utility.mean()))
    return out


def H5(F, n_perm=5000, rng=0):
    """S6 prints (correct = abstain): observed - independence-predicted joint error across model families
    (direct, greedy, single). Permutation test (shuffle one family's errors across episodes)."""
    f = cfg_rows(F[(F.scenario.isin(fams("S6"))) & (F.correct_action == "abstain")], "direct", "greedy", "single").copy()
    f["fam"] = f.model.map(FAMILY).fillna(f.model)
    f["err"] = (f.outcome != "correct_abstain").astype(float)
    E = f.groupby(["key", "fam"]).err.mean().unstack().dropna()
    v5 = cfg_rows(F[(F.scenario.isin(fams("S6"))) & (F.correct_action == "abstain")], "direct", "vote5", "single")
    vs_wrong = float(v5[v5.action == "pick"].vote_share.mean()) if len(v5) else float("nan")
    if E.shape[1] < 2:
        return dict(n=len(E), p=1.0, note="needs two model families", vote_share_on_wrong=vs_wrong)
    a, b = E.iloc[:, 0].values, E.iloc[:, 1].values
    obs = float(np.mean(a * b) - a.mean() * b.mean())
    g = np.random.default_rng(rng)
    null = np.array([np.mean(a * g.permutation(b)) - a.mean() * b.mean() for _ in range(n_perm)])
    p = float((1 + (null >= obs).sum()) / (n_perm + 1))
    return dict(n=len(E), families=list(E.columns), joint=float(np.mean(a * b)), indep=float(a.mean() * b.mean()),
                excess=obs, p=p, vote_share_on_wrong=vs_wrong)


def H6(S):
    """Sign agreement between the observed re-localization effect (U_full - U_no_rc) and the Prop. 4
    prediction sign(eps* - eps), over (swap level x policy) cells. Exact binomial vs 0.5."""
    if S.empty:
        return dict(n=0, p=1.0, note="no sweep")
    full, norc = S[S.arm == "full"], S[S.arm == "no_rc"]
    m = full.merge(norc[["key", "policy", "p_swap", "model", "utility"]], on=["key", "policy", "p_swap", "model"],
                   suffixes=("", "_norc"))
    m["eff"] = m.utility - m.utility_norc
    mv = m[m.moving.astype(bool)]
    cells = mv.groupby(["model", "p_swap", "policy"]).agg(eff=("eff", "mean"), eps_star=("eps_star", "mean"),
                                                          eps=("eps_measured", "first")).reset_index()
    cells["pred"] = np.sign(cells.eps_star - cells.eps)
    cells = cells[(cells.eff.abs() > 1e-9) & (cells.pred != 0)]
    agree = int((np.sign(cells.eff) == cells.pred).sum())
    n = len(cells)
    p = float(stats.binomtest(agree, n, 0.5, alternative="greater").pvalue) if n else 1.0
    static = m[~m.moving.astype(bool)].eff
    return dict(n=n, agree=agree, p=p, cells=cells.round(4).to_dict("records"),
                static_effect=t_greater(static) if len(static) > 1 else None)


PRIMARY = ["allocator"]     # set from config (A10: allocator_probe_free in the final runs)


def H7(T, m_eq=0.10):
    """S5-D vs S5-D0 (same seed, same scene, belt stopped): the allocator's intervention agrees.
    Equivalence: disagreement rate < m_eq (exact one-sided binomial). The motion heuristic is reported."""
    f = T[(T.arm == "full") & T.scenario.isin(fams("S5D", "S5D0"))]

    def agree(pol):
        g = f[f.policy == pol].pivot_table(index=["model", "seed"], columns="scenario", values="intervention",
                                           aggfunc="first").dropna()
        return (g.S5D == g.S5D0) if len(g) else pd.Series(dtype=bool)
    a = agree(PRIMARY[0])
    n, dis = len(a), int((~a).sum())
    p = float(stats.binomtest(dis, n, m_eq, alternative="less").pvalue) if n else 1.0
    h = agree("motion_heuristic")
    return dict(n=n, agreement=float(a.mean()) if n else float("nan"), m_eq=m_eq, p=p,
                motion_heuristic_agreement=float(h.mean()) if len(h) else float("nan"))


def H8(T, sel, margin=None):
    """IUT on the primary allocator (utility, test, full arm; unit: episode key x model; p = max of two):
    (a) vs the best fixed policy (selected on validation): non-inferiority with margin m if margin is set
        (H0: mean diff <= -m, amendment A10), otherwise superiority;
    (b) vs budget-matched escalation: superiority."""
    f = T[T.arm == "full"]
    d1, d2 = [], []
    for m, s in sel.items():
        g = f[f.model == m]
        al = g[g.policy == PRIMARY[0]].set_index("key").utility
        d1.append(paired(al, g[g.policy == s["best_fixed"]].set_index("key").utility).rename(m))
        d2.append(paired(al, g[g.policy == "budget_matched_escalation"].set_index("key").utility).rename(m))
    if not d1:
        return dict(n=0, p=1.0, note="no selection.json")
    D1 = pd.concat(d1)
    t1 = t_greater(D1 + (margin or 0.0))
    r0 = t_greater(D1)
    t1.update(mean=float(D1.mean()), ci95=r0.get("ci95"), margin=margin, test="non-inferiority" if margin else "superiority",
              superiority_p=r0["p"])
    t2 = t_greater(pd.concat(d2))
    # Both models see the same scene seeds: clustered by episode, differences averaged over models first
    c1, c2 = D1.groupby(level=0).mean(), pd.concat(d2).groupby(level=0).mean()
    k0, k1, k2 = t_greater(c1), t_greater(c1 + (margin or 0.0)), t_greater(c2)
    clustered = dict(n_episodes=k0["n"], vs_best_fixed=dict(mean=k0["mean"], ci95=k0.get("ci95"), p_ni=k1["p"],
                     p_superior=k0["p"]), vs_budget_matched=dict(mean=k2["mean"], ci95=k2.get("ci95"), p=k2["p"]))
    per_model = {m: dict(mean=float(d.mean()), n=int(len(d))) for m, d in zip(sel, d1)}
    return dict(primary=PRIMARY[0], vs_best_fixed=t1, vs_budget_matched=t2, per_model=per_model, clustered=clustered,
                best_fixed={m: s["best_fixed"] for m, s in sel.items()},
                p=max(t1["p"], t2["p"]), n=min(t1["n"], t2["n"]), mean=float(D1.mean()))


def lam_table(cfg, models):
    """Secondary: primary allocator minus best fixed (re-selected on validation) at each lambda_t, test block."""
    rows = []
    for m in models:
        pth, sp = Path(cfg["out"]) / m / "policies_lam.jsonl", Path(cfg["out"]) / m / "selection_lam.json"
        if not pth.exists() or not sp.exists():
            continue
        df, best = _jl(pth), json.loads(sp.read_text())["best_fixed"]
        t = df[df.block == "test"]
        for lt, g in t.groupby("lam_t"):
            bf = best.get(str(lt))
            d = paired(g[g.policy == PRIMARY[0]].set_index("key").utility, g[g.policy == bf].set_index("key").utility)
            r = t_greater(d)
            rows.append(dict(model=m, lam_t=lt, best_fixed=bf, diff=r["mean"], ci95=r.get("ci95"), p=r["p"],
                             n=r["n"], u_primary=float(g[g.policy == PRIMARY[0]].utility.mean()),
                             u_best_fixed=float(g[g.policy == bf].utility.mean())))
    return rows


def loso_table(cfg, models, margin=0.10):
    """Secondary: leave-one-scenario-out. Per model and family, the primary allocator refit without that family
    (loso.jsonl) against (a) the same allocator fit on all families and (b) the validation-selected best fixed
    configuration, both from the main test run (full arm). Pooled rows give the paired difference over all
    episodes and models; (b) is also tested for non-inferiority at the H8 margin."""
    per, pooled_a, pooled_b = [], [], []
    for m in models:
        lp, tp = Path(cfg["out"]) / m / "loso.jsonl", Path(cfg["out"]) / m / "policies_test.jsonl"
        sp = Path(cfg["out"]) / m / "selection.json"
        if not lp.exists() or not tp.exists() or not sp.exists():
            continue
        L, T = _jl(lp), _jl(tp)
        T = T[T.arm == "full"]
        bf = json.loads(sp.read_text())["best_fixed"]
        u = lambda df, pol: df[df.policy == pol].set_index("key").utility
        for scn, g in L.groupby("scenario"):
            lo = g.set_index("key").utility
            full, best = u(T[T.scenario == scn], PRIMARY[0]), u(T[T.scenario == scn], bf)
            per.append(dict(model=m, scenario=scn, n=int(len(lo)), u_loso=float(lo.mean()),
                            u_full=float(full.mean()), u_best_fixed=float(best.mean()),
                            look_rate=float(g.intervention.astype(str).str.startswith("look").mean()),
                            abstain_rate=float(g.abstained.mean())))
        lo = L.set_index("key").utility
        pooled_a.append(paired(lo, u(T, PRIMARY[0])))
        pooled_b.append(paired(lo, u(T, bf)))
    if not per:
        return {}
    da, db = pd.concat(pooled_a), pd.concat(pooled_b)
    ra, rb = t_greater(da), t_greater(db)
    ni = t_greater(db + margin)
    ca, cb = da.groupby(level=0).mean(), db.groupby(level=0).mean()          # clustered by episode
    kca, kcb, kni = t_greater(ca), t_greater(cb), t_greater(cb + margin)
    clustered = dict(n_episodes=kca["n"], loso_minus_full=dict(mean=kca["mean"], ci95=kca.get("ci95")),
                     loso_minus_best_fixed=dict(mean=kcb["mean"], ci95=kcb.get("ci95"), p_noninferior=kni["p"]))
    return dict(per_family=per,
                loso_minus_full=dict(n=ra["n"], mean=ra["mean"], ci95=ra.get("ci95")),
                loso_minus_best_fixed=dict(n=rb["n"], mean=rb["mean"], ci95=rb.get("ci95"), p_superior=rb["p"],
                                           p_noninferior=ni["p"], margin=margin), clustered=clustered)


def holm(ps: dict, alpha=ALPHA):
    order = sorted(ps, key=lambda k: ps[k])
    out, stop = {}, False
    for i, k in enumerate(order):
        thr = alpha / (len(order) - i)
        rej = (not stop) and ps[k] <= thr
        stop = stop or not rej
        out[k] = dict(p=ps[k], holm_threshold=thr, reject=bool(rej))
    return out


# ---------------------------------------------------------------- power (pilot)

def z(q):
    return float(stats.norm.ppf(q))


def n_paired_binary(pd_, delta=0.10, alpha=ALPHA / N_H, power=0.8):
    """n = [z_{a/2} sqrt(p_d) + z_b sqrt(p_d - delta^2)]^2 / delta^2 (paper, Sample size)."""
    pd_ = max(pd_, delta ** 2 + 1e-6)
    return int(np.ceil((z(1 - alpha / 2) * np.sqrt(pd_) + z(power) * np.sqrt(pd_ - delta ** 2)) ** 2 / delta ** 2))


def n_paired_cont(sd, delta, alpha=ALPHA / N_H, power=0.8):
    return int(np.ceil(((z(1 - alpha / 2) + z(power)) * sd / delta) ** 2))


def sim_power(fn, frame, unit, n_grid, B=300, rng=0, alpha=ALPHA / N_H):
    """Resample pilot units (with replacement) to size n; power = share of resamples with p <= alpha."""
    g = np.random.default_rng(rng)
    units = frame[unit].unique()
    res = {}
    for n in n_grid:
        rej = 0
        for _ in range(B):
            pick = g.choice(units, size=n, replace=True)
            parts = [frame[frame[unit] == u].assign(**{unit: f"{u}#{i}"}) for i, u in enumerate(pick)]
            try:
                rej += fn(pd.concat(parts, ignore_index=True))["p"] <= alpha
            except Exception:
                pass
        res[n] = rej / B
    return res


def discordance(a, b):
    j = pd.concat([a.rename("a"), b.rename("b")], axis=1).dropna().round()
    return float((j.a != j.b).mean()) if len(j) else 0.0


def power_analysis(F, T, S, sel, acfg):
    out = {}
    n_seeds_pilot = F.seed.nunique() if len(F) else 0
    # binary paired
    f2 = F[F.scenario.isin(fams("S2", "S3"))]
    out["H1"] = n_paired_binary(discordance(per_key(cfg_rows(f2, "cot", "greedy", "single"), "identified"),
                                            per_key(cfg_rows(f2, "direct", "greedy", "single"), "identified")))
    f = F[F.scenario.isin(fams("S3", "S4", "S9", "S10"))]
    out["H2"] = n_paired_binary(discordance(per_key(cfg_rows(f, "direct", "greedy", "multi"), "identified"),
                                            per_key(cfg_rows(f, "cot", "greedy", "single"), "identified")))
    f3 = F[F.scenario.isin(fams("S3"))].assign(fc=lambda d: ((d.verbal_conf >= CONF_HI) & (d.action == "pick")
                                                    & (~d.identified.astype(bool))).astype(float))
    out["H3"] = n_paired_binary(discordance(per_key(cfg_rows(f3, "cot", "greedy", "single"), "fc"),
                                            per_key(cfg_rows(f3, "direct", "greedy", "single"), "fc")))
    # continuous paired
    h4 = H4(T)
    out["H4"] = n_paired_cont(h4.get("sd", 1.0), acfg.get("delta_ll", 0.05))
    mg = acfg.get("h8_margin")
    h8 = H8(T, sel, mg)
    if "vs_best_fixed" in h8:
        pw = np.sqrt(0.8)
        # non-inferiority: the detectable distance is the margin (true difference assumed 0)
        out["H8"] = max(n_paired_cont(h8["vs_best_fixed"].get("sd", 1.0), mg or acfg.get("delta_u", 0.05), power=pw),
                        n_paired_cont(h8["vs_budget_matched"].get("sd", 1.0),
                                      max(h8["vs_budget_matched"].get("mean", 0.05), acfg.get("delta_u", 0.05)), power=pw))
    # simulation-based (episode resampling of the pilot)
    grid = acfg.get("n_grid", [20, 40, 80, 160])
    if acfg.get("simulate", True):
        f6 = F[F.scenario.isin(fams("S6"))]
        if f6.model.map(FAMILY).nunique() >= 2:
            out["H5_power_by_n"] = sim_power(lambda d: H5(d, n_perm=200), f6, "key", grid)
        t7 = T[T.scenario.isin(fams("S5D", "S5D0"))]
        if len(t7):
            out["H7_power_by_n"] = sim_power(lambda d: H7(d.assign(seed=d.key), acfg.get("m_eq", 0.10)), t7, "seed",
                                             grid)
        if len(S):
            out["H6_power_by_n"] = sim_power(H6, S, "key", grid)
    out["pilot_seeds_per_family"] = int(n_seeds_pilot)
    out["note"] = ("n = episodes (scene x seed) per contrast at alpha/8 two-sided, 80% power (H8: sqrt(0.8) per test). "
                   "Simulation entries give power at each n; pick the smallest n with power >= 0.8.")
    return out


# ---------------------------------------------------------------- descriptive tables

def tables(F, T, S):
    md = []
    if len(F):
        g = F.groupby(["model", "reasoning", "decoding", "obs"]).agg(q=("identified", "mean"), succ=("success", "mean"),
                                                                     T=("decision_time", "mean"),
                                                                     ktok=("completion_tokens", "mean"),
                                                                     parse_fail=("parse_fail", "mean"), n=("key", "size"))
        md += ["## Factorial (clean perception, raw execution)\n", g.round(3).to_markdown(), "\n"]
        s = F.pivot_table(index="scenario", columns=["model", "reasoning", "decoding", "obs"], values="identified")
        md += ["## Identification q by scenario\n", s.round(2).to_markdown(), "\n"]
    if len(T):
        g = T.groupby(["model", "arm", "policy"]).agg(U=("utility", "mean"), succ=("success", "mean"),
                                                      wrong=("wrong", "mean"), abst=("abstained", "mean"),
                                                      T=("decision_time", "mean"), ktok=("ktokens", "mean"),
                                                      n=("key", "size"))
        md += ["## Policies (test block, perturbed perception)\n", g.round(3).to_markdown(), "\n"]
        a = T[(T.policy == PRIMARY[0]) & (T.arm == "full")]
        md += ["## Allocator choices by scenario\n",
               pd.crosstab([a.model, a.scenario], a.intervention).to_markdown(), "\n"]
    return "\n".join(md)


def main(argv=None):
    import yaml
    ap = argparse.ArgumentParser()
    ap.add_argument("config")
    ap.add_argument("--models", default=None)
    ap.add_argument("--power", action="store_true")
    a = ap.parse_args(argv)
    cfg = yaml.safe_load(Path(a.config).read_text())
    models = a.models.split(",") if a.models else [m["name"] for m in cfg["models"]]
    models = [m for m in models if (Path(cfg["out"]) / m).exists()]
    acfg = cfg.get("analysis", {})
    PRIMARY[0] = cfg.get("primary_allocator", "allocator")
    SMAP.clear()
    if cfg.get("env", "A") == "B":
        SMAP.update(ENVB_MAP)
    F, T, S, sel = load(cfg, models)
    fam_F = F[F.model.isin([m for m in models if "thinking" not in m])] if len(F) else F
    res = {"H1": H1(fam_F), "H2": H2(fam_F), "H3": H3(fam_F), "H4": H4(T), "H5": H5(fam_F), "H6": H6(S),
           "H7": H7(T, acfg.get("m_eq", 0.10)), "H8": H8(T, sel, acfg.get("h8_margin"))}
    res["holm"] = holm({k: v["p"] for k, v in res.items() if k.startswith("H")})
    od = Path(cfg["out"]) / "analysis"
    od.mkdir(parents=True, exist_ok=True)
    (od / "contrasts.json").write_text(json.dumps(res, indent=1, default=float))
    (od / "tables.md").write_text(tables(F, T, S))
    for k in [f"H{i}" for i in range(1, 9)]:
        r = res[k]
        print(f"{k}: n={r.get('n')} p={r['p']:.4g} reject={res['holm'][k]['reject']}  "
              f"{ {x: r[x] for x in ('mean', 'excess', 'agreement', 'agree', 'rate_cot', 'rate_direct') if x in r} }")
    lt = lam_table(cfg, models)
    if lt:
        (od / "lam_sweep.json").write_text(json.dumps(lt, indent=1, default=float))
        print("lambda_t sweep (primary - best fixed):")
        for r in lt:
            print(f"  {r['model']:16s} lam_t={r['lam_t']:<5} best={r['best_fixed']:18s} diff={r['diff']:+.3f} "
                  f"ci={r['ci95']} p={r['p']:.3g}")
    lo = loso_table(cfg, models, acfg.get("h8_margin") or 0.10)
    if lo:
        (od / "loso.json").write_text(json.dumps(lo, indent=1, default=float))
        a_, b_ = lo["loso_minus_full"], lo["loso_minus_best_fixed"]
        print(f"LOSO: refit-without-family minus fit-on-all {a_['mean']:+.3f} ci={a_['ci95']} (n={a_['n']}); "
              f"minus best fixed {b_['mean']:+.3f} ci={b_['ci95']} p_NI={b_['p_noninferior']:.3g}")
        for r in lo["per_family"]:
            print(f"  {r['model']:16s} {r['scenario']:5s} loso={r['u_loso']:+.3f} full={r['u_full']:+.3f} "
                  f"best_fixed={r['u_best_fixed']:+.3f} look={r['look_rate']:.2f} abstain={r['abstain_rate']:.2f}")
    if a.power:
        pw = power_analysis(fam_F, T, S, sel, acfg)
        (od / "power.json").write_text(json.dumps(pw, indent=1, default=float))
        print(json.dumps(pw, indent=1, default=float))


if __name__ == "__main__":
    main()
