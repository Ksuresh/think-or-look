"""Pre-registered analysis of E1-E3 (protocol/E1-E3_ANALYSIS_PROTOCOL.md). Committed before any result on
seeds 80-109 exists; run once, after all runs.

    python scripts/e123_analysis.py --A results/e123_A --B results/e123_B --out results/e123_analysis

Unit: the episode (environment, family, seed). Policies are compared on the same episode; the two models'
paired differences are averaged within an episode (one value per episode). Primary tests are PER
ENVIRONMENT. The pooled result weights the two environments equally, (Delta_A + Delta_B) / 2, and is
supplementary only (interval, no test, no claim). One-sided tests at alpha 0.025 (two-sided at 0.05 where
stated); Holm within each family listed in FAMILIES; the families are disjoint.
"""
import argparse
import json
import math
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

ROOT = Path(__file__).resolve().parents[1]
MODELS = ["qwen3vl8b", "internvl35-8b"]
FROZEN = {"A": ROOT / "results" / "final", "B": ROOT / "results" / "envb2"}
PF = "allocator_probe_free"
MARGIN, MARGIN2, ALPHA, MISSING_MAX = 0.10, 0.05, 0.025, 0.05
SHIFTS = ["speed1.5", "speed2", "kappa1.5", "kappa2"]
ENVS = ["A", "B"]
GATE = {"path": ROOT / "protocol" / "shift_validity.json", "table": None}
GATE_MIN = 0.95


def _gate_table():
    if GATE["table"] is None:
        p = GATE["path"]
        GATE["table"] = json.loads(Path(p).read_text()) if p and Path(p).exists() else {}
    return GATE["table"]


def graspability_reference(env, cond, role, dirs):
    """v8.6.2 (reviewer): DESCRIPTIVE ONLY. For each model, the fraction of moving targets graspable at the
    primary allocator's and the comparator's own median decision time (scripts/check_shift_validity.py: v8.5
    decision times on used seeds, geometry on seeds 110-169), and whether each is below the 95% reference.
    It never decides whether a comparison is confirmatory: all 16 F3 comparisons are tested and Holm-corrected.
    Returns (all_at_or_above_reference, detail)."""
    if GATE["path"] is None:
        return None, "reference table not supplied"
    tab = _gate_table().get(f"{env}:{cond}", {}).get("per_model", {})
    detail = {}
    for m in MODELS:
        name = comparator(env, m, cond, role, dirs)
        v85 = "allocator_tree_pf" if name.startswith("allocator_tree_pf") else name    # latency-aware tree: same tree
        for pol in (PF, v85):
            g = tab.get(m, {}).get(pol, {}).get("p50", {}).get("graspable")
            detail[f"{m}/{pol}"] = g
    ok = bool(detail) and all(g is not None and g >= GATE_MIN for g in detail.values())
    return ok, detail


# ------------------------------------------------------------------ data
def load(dirs):
    rows = []
    for env, d in dirs.items():
        for m in MODELS:
            for p in sorted((Path(d) / m).glob("confirm_*.jsonl")):
                if p.name.endswith("_meta.json"):
                    continue
                for l in open(p):
                    r = json.loads(l)
                    r["env"] = env
                    rows.append(r)
    return pd.DataFrame(rows)


def comparator(env, model, cond, role, dirs):
    """Policy name in the confirm log that plays `role` for this model and condition."""
    sel = json.loads((FROZEN[env] / model / "selection.json").read_text())
    kappa = cond.startswith("kappa") or cond == "combined"
    ks = None
    if kappa:
        p = Path(dirs[env]) / model / f"selection_kappa_{cond}.json"
        ks = json.loads(p.read_text()) if p.exists() else None
    return {"best_fixed": sel["best_fixed"],
            "best_fixed_lat": ks["best_fixed"] if ks else sel["best_fixed"],
            "tree": "allocator_tree", "tree_lat": "allocator_tree_lat" if kappa else "allocator_tree",
            "tree_pf": "allocator_tree_pf", "tree_pf_lat": "allocator_tree_pf_lat" if kappa else "allocator_tree_pf",
            "rule": "rule", "rule_lat": "rule_kappa" if kappa else "rule",
            "budget": "budget_matched_escalation", "undeclared": "allocator_probe_free_undeclared",
            "none": "pf_validity_none", "det": "pf_validity_det", "oracle": "pf_validity_oracle",
            "final_none": "pf_final_none", "final_det": "pf_final_det", "final_oracle": "pf_final_oracle"}[role]


def paired(df, env, cond, a_role, b_role, dirs, a_policy=PF):
    """Per-episode difference a - b, averaged over models within the episode (complete pairs only)."""
    per_model = []
    for m in MODELS:
        g = df[(df.env == env) & (df.condition == cond) & (df.model == m)]
        if g.empty:
            continue
        a = g[g.policy == (a_policy if a_role is None else comparator(env, m, cond, a_role, dirs))].set_index("key").utility
        b = g[g.policy == comparator(env, m, cond, b_role, dirs)].set_index("key").utility
        per_model.append((a - b).dropna().rename(m))
    if not per_model:
        return pd.Series(dtype=float), {}
    wide = pd.concat(per_model, axis=1)
    return wide.mean(axis=1, skipna=False).dropna(), {m: wide[m].dropna() for m in wide}


def summ(d, margin=None, sided="greater"):
    d = np.asarray(d, float)
    n = len(d)
    if n < 2:
        return dict(n=n, mean=float(np.mean(d)) if n else None, ci95=None, p=None)
    m, sd = float(d.mean()), float(d.std(ddof=1))
    se = sd / math.sqrt(n)
    tq = stats.t.ppf(0.975, n - 1)
    out = dict(n=n, mean=m, ci95=[m - tq * se, m + tq * se], d_z=m / sd if sd > 0 else None)
    shift = margin if margin is not None else 0.0
    if sided == "two":
        out["p"] = float(stats.ttest_1samp(d, 0.0).pvalue)
    else:
        out["p"] = float(stats.ttest_1samp(d + shift, 0.0, alternative="greater").pvalue)
    rng = np.random.default_rng(0)
    bs = d[rng.integers(0, n, size=(10000, n))].mean(axis=1)
    out["boot95"] = [float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))]
    return out


def pooled_equal_env(res_a, res_b):
    """Supplementary: (Delta_A + Delta_B) / 2 with SE 0.5 * sqrt(SE_A^2 + SE_B^2). Interval only."""
    if not res_a.get("ci95") or not res_b.get("ci95"):
        return None
    se = lambda r: (r["ci95"][1] - r["ci95"][0]) / (2 * stats.t.ppf(0.975, r["n"] - 1))
    m = 0.5 * (res_a["mean"] + res_b["mean"])
    s = 0.5 * math.sqrt(se(res_a) ** 2 + se(res_b) ** 2)
    return dict(mean=m, ci95=[m - 1.96 * s, m + 1.96 * s], weighting="equal per environment")


def holm(tests, alpha):
    """tests: dict name -> p. Returns name -> (p_adj, reject)."""
    items = sorted(((p if p is not None else 1.0), k) for k, p in tests.items())
    m, out, prev = len(items), {}, 0.0
    for i, (p, k) in enumerate(items):
        adj = min(1.0, max(prev, (m - i) * p))
        prev = adj
        out[k] = (adj, adj < alpha)
    return out


# ------------------------------------------------------------------ families
def families(df, dirs):
    """Every confirmatory test, by family. Returns {family: {test name: result dict}}."""
    F = {"F1_E2_primary": {}, "F2_E2_secondary": {}, "F3_E1_primary": {}, "F4_E1_secondary": {}, "F5_E3": {}}
    for env in ENVS:
        d, pm = paired(df, env, "nominal", None, "best_fixed", dirs)
        F["F1_E2_primary"][f"{env}: NI 0.10 vs best fixed"] = dict(summ(d, MARGIN), per_model={k: summ(v, MARGIN) for k, v in pm.items()})
        F["F2_E2_secondary"][f"{env}: NI 0.05 vs best fixed"] = summ(d, MARGIN2)
        for role in ("best_fixed", "rule", "tree_pf", "tree", "budget"):
            d, pm = paired(df, env, "nominal", None, role, dirs)
            F["F2_E2_secondary"][f"{env}: superiority vs {role}"] = dict(summ(d), per_model={k: summ(v) for k, v in pm.items()})
        for cond in SHIFTS:
            lat = cond.startswith("kappa")
            for role in (("best_fixed_lat", "tree_pf_lat") if lat else ("best_fixed", "tree_pf")):
                d, pm = paired(df, env, cond, None, role, dirs)
                ok, ref = graspability_reference(env, cond, role, dirs)
                F["F3_E1_primary"][f"{env}: {cond} vs {role}"] = dict(
                    summ(d), per_model={k: summ(v) for k, v in pm.items()},
                    graspability_reference=dict(detail=ref, all_at_or_above_95=ok, role="descriptive only"))
            for role in (("tree_lat", "rule_lat") if lat else ("tree", "rule")):
                d, _ = paired(df, env, cond, None, role, dirs)
                F["F4_E1_secondary"][f"{env}: {cond} vs {role}"] = summ(d)
            if lat:
                for role in ("best_fixed", "tree_pf"):
                    d, _ = paired(df, env, cond, None, role, dirs, a_policy=comparator(env, MODELS[0], cond, "undeclared", dirs))
                    F["F4_E1_secondary"][f"{env}: {cond} undeclared allocator vs {role} (both uninformed)"] = summ(d)
                    d, _ = paired(df, env, cond, None, role, dirs)
                    F["F4_E1_secondary"][f"{env}: {cond} declared allocator vs unadjusted {role} (information-conditioned)"] = summ(d)
        for role in ("best_fixed_lat", "tree_pf_lat"):
            d, _ = paired(df, env, "combined", None, role, dirs)
            F["F4_E1_secondary"][f"{env}: combined vs {role}"] = summ(d)
        F["F5_E3"][f"{env}: Brier prob minus det (two-sided)"] = summ(brier_diff(df, env), sided="two")
        d, _ = paired(df, env, "nominal", None, "none", dirs)
        F["F5_E3"][f"{env}: utility prob vs validity removed"] = summ(d)
        d, _ = paired(df, env, "nominal", None, "det", dirs)
        F["F5_E3"][f"{env}: utility prob vs det (two-sided)"] = summ(d, sided="two")
    alpha = {"F1_E2_primary": ALPHA, "F2_E2_secondary": ALPHA, "F3_E1_primary": ALPHA,
             "F4_E1_secondary": ALPHA, "F5_E3": None}
    for fam, tests in F.items():
        if fam == "F1_E2_primary":                       # intersection-union: each at alpha, no adjustment
            for r in tests.values():
                r["reject"] = r.get("p") is not None and r["p"] < ALPHA
            continue
        a = alpha[fam]
        ps = {}
        for k, r in tests.items():
            two = "two-sided" in k
            ps[k] = r.get("p")
            r["alpha"] = 0.05 if two else ALPHA
        # mixed one- and two-sided tests in F5: Holm on p / alpha-ratio (two-sided at 0.05, one-sided at 0.025)
        scaled = {k: (p / (tests[k]["alpha"] / ALPHA) if p is not None else None) for k, p in ps.items()}
        for k, (padj, rej) in holm(scaled, ALPHA).items():
            tests[k]["p_holm"], tests[k]["reject"] = padj, bool(rej)
    return F


def brier_diff(df, env):
    """Per-episode Brier(prob) - Brier(det) of the primary allocator's final-step validity questions,
    averaged over models within an episode."""
    rows = []
    g = df[(df.env == env) & (df.condition == "nominal") & (df.policy == PF)]
    for _, r in g.iterrows():
        ev = [v for v in (r["validity_eval"] or []) if v.get("question", "act_now") == "act_now"]
        if not ev:
            continue
        bp = np.mean([(v["pred_prob"] - v["truth"]) ** 2 for v in ev])
        bd = np.mean([(min(max(v["pred_det"], 0.0), 1.0) - v["truth"]) ** 2 for v in ev])
        rows.append((r["key"], r["model"], bp - bd))
    if not rows:
        return pd.Series(dtype=float)
    return pd.DataFrame(rows, columns=["key", "model", "d"]).groupby("key").d.mean()


def estimator_metrics(df):
    """E3-A descriptive: Brier, log loss, ECE (10 bins), AUROC of each estimator, overall and by stratum."""
    from sklearn.metrics import roc_auc_score
    out = {}
    for env in ENVS:
        g = df[(df.env == env) & (df.condition == "nominal") & (df.policy == PF)]
        ev = pd.DataFrame([dict(v, model=r["model"]) for _, r in g.iterrows() for v in (r["validity_eval"] or [])
                           if v.get("question", "act_now") == "act_now"])
        if ev.empty:
            continue
        for stratum, s in (("all", ev), ("moving", ev[ev.moving]), ("memory", ev[ev.memory])):
            if s.empty:
                continue
            res = {}
            for col in ("pred_prob", "pred_det"):
                p = s[col].clip(1e-4, 1 - 1e-4).values
                y = s.truth.values
                bins = np.minimum((p * 10).astype(int), 9)
                ece = sum(abs(p[bins == b].mean() - y[bins == b].mean()) * (bins == b).mean() for b in range(10) if (bins == b).any())
                res[col] = dict(n=len(s), brier=float(np.mean((p - y) ** 2)),
                                logloss=float(-np.mean(y * np.log(p) + (1 - y) * np.log(1 - p))), ece=float(ece),
                                auroc=float(roc_auc_score(y, p)) if len(set(y)) > 1 else None)
            out[f"{env}/{stratum}"] = res
    return out


# ------------------------------------------------------------------ v8.6.1 descriptive (no tests, intervals only)
def _metrics(s):
    from sklearn.metrics import roc_auc_score
    res = {}
    for col in ("pred_prob", "pred_det"):
        p = s[col].clip(1e-4, 1 - 1e-4).values
        y = s.truth.values
        bins = np.minimum((p * 10).astype(int), 9)
        ece = sum(abs(p[bins == b].mean() - y[bins == b].mean()) * (bins == b).mean() for b in range(10) if (bins == b).any())
        res[col] = dict(n=len(s), base_rate=float(y.mean()), brier=float(np.mean((p - y) ** 2)),
                        logloss=float(-np.mean(y * np.log(p) + (1 - y) * np.log(1 - p))), ece=float(ece),
                        auroc=float(roc_auc_score(y, p)) if len(set(y)) > 1 else None)
    return res


def _strata(ev, moving_col):
    """Pre-specified strata: moving (the questioned tag's estimated speed above threshold, live frame),
    static live frame, memory frame."""
    live = ~ev.memory.astype(bool)
    return (("all", ev), ("moving", ev[live & ev[moving_col].astype(bool)]),
            ("static_live", ev[live & ~ev[moving_col].astype(bool)]), ("memory", ev[ev.memory.astype(bool)]))


def e3a_populations(df):
    """E3-A, two populations, primary allocator, nominal condition.
    act_now (CONDITIONAL): one question per final step reached with a pick of a visible tag; logged whatever
      the final choice (act, abstain, re-localize). Episodes where the model abstained or named no visible tag
      contribute none; the eligible fraction is reported per family.
    f0_horizon (UNCONDITIONAL): every tag of the initial decision frame at 2, 5 and 10 s; every episode
      contributes, independent of the intervention later chosen. One copy per (episode, tag, horizon)."""
    out = {}
    for env in ENVS:
        g = df[(df.env == env) & (df.condition == "nominal") & (df.policy == PF)]
        if g.empty:
            continue
        rows = [dict(v, key=r["key"], model=r["model"]) for _, r in g.iterrows() for v in (r["validity_eval"] or [])]
        ev = pd.DataFrame(rows)
        if ev.empty:
            continue
        an = ev[ev.question == "act_now"]
        elig = (g.assign(n_q=[sum(v.get("question", "act_now") == "act_now" for v in (r or [])) for r in g.validity_eval])
                .groupby("scenario").n_q.apply(lambda x: float((x > 0).mean())))
        out[f"{env}/act_now"] = dict(eligible_fraction_by_family=elig.to_dict(),
                                     eligible_fraction=float((g.validity_eval.apply(
                                         lambda r: any(v.get("question", "act_now") == "act_now" for v in (r or [])))).mean()),
                                     strata={k: _metrics(s) for k, s in _strata(an, "tag_moving" if "tag_moving" in an else "moving") if len(s)})
        f0 = ev[ev.question == "f0_horizon"].drop_duplicates(["key", "tag", "horizon"])
        out[f"{env}/f0_horizon"] = {f"h={h:g}s": {k: _metrics(s) for k, s in _strata(fh, "tag_moving") if len(s)}
                                    for h, fh in f0.groupby("horizon")}
    return out


def e3_decomposition(df, dirs):
    """Separates the effect of validity estimation from the effect of the intervention it causes, per mode X:
      total     = U(prob, full) - U(X, full)            (the registered F5 utility comparisons for X = none, det)
      final     = U(prob, full) - U(prob planning, X final)   identical evidence: the final-step effect alone
      selection = total - final                          the effect through the interventions chosen
    plus the fraction of episodes where the X variant gathered exactly the same evidence. Intervals only."""
    out = {}
    for env in ENVS:
        for X in ("none", "det", "oracle"):
            tot, _ = paired(df, env, "nominal", None, X, dirs)
            fin, _ = paired(df, env, "nominal", None, f"final_{X}", dirs)
            sel, _ = paired(df, env, "nominal", f"final_{X}", X, dirs)
            same = []
            for m in MODELS:
                g = df[(df.env == env) & (df.condition == "nominal") & (df.model == m)].set_index(["key", "policy"])
                for k in g.index.get_level_values(0).unique():
                    try:
                        same.append(g.loc[(k, PF), "evidence"] == g.loc[(k, f"pf_validity_{X}"), "evidence"])
                    except KeyError:
                        pass
            fin_same = []
            for m in MODELS:
                g = df[(df.env == env) & (df.condition == "nominal") & (df.model == m)].set_index(["key", "policy"])
                for k in g.index.get_level_values(0).unique():
                    try:
                        fin_same.append(g.loc[(k, PF), "evidence"] == g.loc[(k, f"pf_final_{X}"), "evidence"])
                    except KeyError:
                        pass
            out[f"{env}/{X}"] = dict(total=summ(tot, sided="two"), final_step=summ(fin, sided="two"),
                                     selection=summ(sel, sided="two"),
                                     same_evidence_full_variant=float(np.mean(same)) if same else None,
                                     same_evidence_final_variant=float(np.mean(fin_same)) if fin_same else None)
    return out


def timing_decomposition(df, dirs):
    """E1: how much of each policy's loss comes from acting after the target stopped being pickable.
    target_graspable_exec = a pick at the target's TRUE position at the policy's action time would succeed.
    Per environment, condition and policy (pick episodes only), and for the primary allocator minus each F3
    comparator: the difference in that rate beside the utility difference. Intervals only, no tests."""
    if "target_graspable_exec" not in df:
        return {}
    d = df[df.target_graspable_exec.notna()].copy()
    d["gx"] = d.target_graspable_exec.astype(float)
    t = (d.groupby(["env", "condition", "policy"])
          .agg(n=("gx", "size"), graspable_at_action=("gx", "mean"), success=("success", "mean"),
               utility=("utility", "mean")).reset_index())
    cmp = {}
    for env in ENVS:
        for cond in ["nominal"] + SHIFTS + ["combined"]:
            lat = cond.startswith("kappa") or cond == "combined"
            for role in (("best_fixed_lat", "tree_pf_lat") if lat else ("best_fixed", "tree_pf")):
                per = []
                for m in MODELS:
                    g = d[(d.env == env) & (d.condition == cond) & (d.model == m)]
                    if g.empty:
                        continue
                    a = g[g.policy == PF].set_index("key").gx
                    b = g[g.policy == comparator(env, m, cond, role, dirs)].set_index("key").gx
                    per.append((a - b).dropna().rename(m))
                if per:
                    diff = pd.concat(per, axis=1).mean(axis=1, skipna=False).dropna()
                    cmp[f"{env}: {cond} PF minus {role}: graspable-at-action rate"] = summ(diff, sided="two")
    return dict(table=t.to_dict(orient="records"), comparisons=cmp)


# ------------------------------------------------------------------ v8.6.2 reporting (reviewer, descriptive)
def _outcome_cols(d):
    d = d.copy()
    d["task_success"] = d.success & ~d.abstained                            # completed the pick
    d["correct_abstain"] = d.success & d.abstained                          # abstain episode, abstained
    d["unneeded_abstain"] = d.abstained & ~d.success                        # safe abstention, task not done
    d["wrong_action"] = d.wrong.astype(bool)                                 # incl. out_of_reach and miss
    d["pick_episode"] = d.target_graspable_exec.notna() if "target_graspable_exec" in d else False
    if "target_graspable_exec" in d:
        d["graspable_at_action"] = d.target_graspable_exec.astype(float)
    return d


def policy_outcomes(df):
    """Every policy, environment, condition and model: utility, task success, correct and unneeded abstention,
    wrong action, decision time, and target graspability at action time (pick episodes). A target that left the
    workspace before a pick is a task failure with the wrong-action penalty (outcome out_of_reach); abstaining
    on a pick episode is a task failure without it (unneeded_abstain); neither counts as task success."""
    d = _outcome_cols(df)
    agg = dict(n=("utility", "size"), utility=("utility", "mean"), task_success=("task_success", "mean"),
               correct_abstain=("correct_abstain", "mean"), unneeded_abstain=("unneeded_abstain", "mean"),
               wrong_action=("wrong_action", "mean"), decision_time=("decision_time", "mean"))
    t = d.groupby(["env", "condition", "model", "policy"]).agg(**agg).reset_index()
    if "graspable_at_action" in d:
        pk = d[d.pick_episode]
        g = pk.groupby(["env", "condition", "model", "policy"]).agg(
            pick_episodes=("graspable_at_action", "size"), graspable_at_action=("graspable_at_action", "mean"),
            out_of_reach=("outcome", lambda x: float((x == "out_of_reach").mean())),
            task_success_pick=("task_success", "mean")).reset_index()
        t = t.merge(g, on=["env", "condition", "model", "policy"], how="left")
    return t


def _decompose(a, b):
    """a, b: rows of the allocator and the comparator on the same episodes (index = key). Each episode is put in
    one category by what differed: timing = target graspable at action for one policy but not the other, same
    interventions; selection = different interventions, same graspability; both; neither. Reports each
    category's share of episodes and its contribution to the mean utility difference (the contributions sum
    to the mean). These are associations, not causal effects."""
    j = a.join(b, lsuffix="_a", rsuffix="_b", how="inner")
    if j.empty:
        return None
    du = j.utility_a - j.utility_b
    ga, gb = j.target_graspable_exec_a, j.target_graspable_exec_b
    timing = ga.notna() & gb.notna() & (ga.astype(object) != gb.astype(object))
    select = j.evidence_a.apply(tuple) != j.evidence_b.apply(tuple)
    cat = np.where(timing & ~select, "timing", np.where(select & ~timing, "selection",
                   np.where(timing & select, "both", "neither")))
    out = dict(n=len(j), mean_diff=float(du.mean()), mean_decision_time_diff=float((j.decision_time_a - j.decision_time_b).mean()))
    for c in ("timing", "selection", "both", "neither"):
        m = cat == c
        out[c] = dict(share=float(m.mean()), contribution=float(du[m].sum() / len(j)),
                      mean_diff_within=float(du[m].mean()) if m.any() else None)
    out["graspable_at_action_diff"] = float((ga.astype(float) - gb.astype(float)).mean()) if ga.notna().any() else None
    return out


def difference_decomposition(df, dirs):
    """For every F1/F2 (nominal) and F3 comparison, per model: is the utility difference associated with earlier
    action (timing), different intervention selection, or both (_decompose)."""
    out = {}
    plan = [("nominal", r) for r in ("best_fixed", "rule", "tree_pf", "tree", "budget")]
    for cond in SHIFTS:
        lat = cond.startswith("kappa")
        plan += [(cond, r) for r in (("best_fixed_lat", "tree_pf_lat") if lat else ("best_fixed", "tree_pf"))]
    for env in ENVS:
        for cond, role in plan:
            for m in MODELS:
                g = df[(df.env == env) & (df.condition == cond) & (df.model == m)]
                if g.empty or "evidence" not in g:
                    continue
                cols = ["utility", "decision_time", "target_graspable_exec", "evidence"]
                a = g[g.policy == PF].set_index("key")[cols]
                b = g[g.policy == comparator(env, m, cond, role, dirs)].set_index("key")[cols]
                r = _decompose(a, b)
                if r:
                    out[f"{env}: {cond} PF vs {role} [{m}]"] = r
    return out


def envb_focus(df, dirs):
    """Reviewer point 6: ENV-B speed2 and kappa2 against the best fixed configuration. Per model: the
    comparator's graspability loss at action time and how utility splits by whether the target was still
    graspable when each policy acted, on the same moving-target episodes."""
    out = {}
    d = _outcome_cols(df)
    for cond, role in (("speed2", "best_fixed"), ("kappa2", "best_fixed_lat")):
        for m in MODELS:
            g = d[(d.env == "B") & (d.condition == cond) & (d.model == m) & d.pick_episode]
            if g.empty:
                continue
            res = {}
            for lab, pol in (("allocator", PF), ("best_fixed", comparator("B", m, cond, role, dirs))):
                x = g[g.policy == pol]
                res[lab] = dict(policy=pol, n=len(x), graspable_at_action=float(x.graspable_at_action.mean()),
                                task_success=float(x.task_success.mean()), utility=float(x.utility.mean()),
                                decision_time=float(x.decision_time.mean()),
                                out_of_reach=float((x.outcome == "out_of_reach").mean()),
                                utility_if_graspable=float(x[x.graspable_at_action == 1].utility.mean()) if (x.graspable_at_action == 1).any() else None,
                                utility_if_not=float(x[x.graspable_at_action == 0].utility.mean()) if (x.graspable_at_action == 0).any() else None)
            nominal = d[(d.env == "B") & (d.condition == "nominal") & (d.model == m) & d.pick_episode
                        & (d.policy == comparator("B", m, "nominal", "best_fixed", dirs))
                        & d.scenario.isin(g.scenario.unique())]
            res["best_fixed_nominal_graspable_at_action"] = float(nominal.graspable_at_action.mean()) if len(nominal) else None
            out[f"B: {cond} vs {role} [{m}]"] = res
    return out


def describe(df, dirs):
    """Per condition, environment, model and policy: utility, success, wrong, abstention, time, choices."""
    g = df.groupby(["env", "condition", "model", "policy"])
    t = g.agg(n=("utility", "size"), utility=("utility", "mean"), success=("success", "mean"),
              wrong=("wrong", "mean"), abstained=("abstained", "mean"), time=("decision_time", "mean")).reset_index()
    choices = df.groupby(["env", "condition", "model", "policy"]).intervention.value_counts(normalize=True)
    return t, choices


def completeness(df, cfg_dir):
    """Missing episodes per condition and model against the configured design; > 5% marks it incomplete."""
    out = {}
    for (env, cond, m), g in df.groupby(["env", "condition", "model"]):
        expected = g.base_key.nunique()
        for pol, gp in g.groupby("policy"):
            frac = 1 - gp.key.nunique() / max(expected, 1)
            if frac > 0:
                out.setdefault(f"{env}/{cond}/{m}", {})[pol] = round(frac, 4)
    incomplete = [k for k, v in out.items() if max(v.values()) > MISSING_MAX]
    return dict(missing_fraction=out, incomplete=incomplete)


def claims(F):
    """Which scientific claims the verdicts license (protocol, 'Claims and the tests they need')."""
    c = {}
    for env in ENVS:
        c[f"{env}: non-inferior to best fixed (0.10)"] = F["F1_E2_primary"][f"{env}: NI 0.10 vs best fixed"]["reject"]
        for cond in SHIFTS:
            roles = ("best_fixed_lat", "tree_pf_lat") if cond.startswith("kappa") else ("best_fixed", "tree_pf")
            keys = [f"{env}: {cond} vs {r}" for r in roles]
            label = " (information-matched baselines)" if cond.startswith("kappa") else ""
            ok = all(F["F3_E1_primary"][k].get("reject") for k in keys)
            c[f"{env}: advantage under {cond}{label}"] = bool(ok)
        c[f"{env}: accounting for validity improves decisions"] = bool(F["F5_E3"][f"{env}: utility prob vs validity removed"].get("reject"))
        c[f"{env}: probabilistic validity better than deterministic"] = bool(
            (F["F5_E3"][f"{env}: Brier prob minus det (two-sided)"].get("reject") and F["F5_E3"][f"{env}: Brier prob minus det (two-sided)"]["mean"] < 0)
            or (F["F5_E3"][f"{env}: utility prob vs det (two-sided)"].get("reject") and F["F5_E3"][f"{env}: utility prob vs det (two-sided)"]["mean"] > 0))
    c["both environments: non-inferior"] = c["A: non-inferior to best fixed (0.10)"] and c["B: non-inferior to best fixed (0.10)"]
    disagree = [k.split(": ", 1)[1] for k in c if k.startswith("A: ") and c[k] != c.get("B: " + k.split(": ", 1)[1])]
    return dict(claims=c, environments_disagree_on=disagree)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--A", required=True)
    ap.add_argument("--B", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--frozen-A", default=str(FROZEN["A"]))
    ap.add_argument("--frozen-B", default=str(FROZEN["B"]))
    ap.add_argument("--models", nargs="+", default=MODELS)
    ap.add_argument("--gate", default=str(GATE["path"]),
                    help="shift-validity table for the DESCRIPTIVE graspability reference, or 'none'")
    a = ap.parse_args()
    GATE["path"] = None if a.gate == "none" else Path(a.gate)
    FROZEN.update(A=Path(a.frozen_A), B=Path(a.frozen_B))
    MODELS[:] = a.models
    dirs = {"A": a.A, "B": a.B}
    df = load(dirs)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    F = families(df, dirs)
    supp = {}
    for fam in ("F1_E2_primary", "F3_E1_primary", "F5_E3"):
        for k in F[fam]:
            if k.startswith("A: "):
                kb = "B: " + k[3:]
                if kb in F[fam]:
                    supp[k[3:]] = pooled_equal_env(F[fam][k], F[fam][kb])
    t, ch = describe(df, dirs)
    t.to_csv(out / "describe.csv", index=False)
    ch.rename("share").reset_index().to_csv(out / "choices.csv", index=False)
    res = dict(families=F, graspability_reference=dict(path=str(GATE["path"]), reference=GATE_MIN, role="descriptive only"),
               policy_outcomes=policy_outcomes(df).to_dict(orient="records"),
               difference_decomposition=difference_decomposition(df, dirs),
               envb_best_fixed_focus=envb_focus(df, dirs), pooled_supplementary=supp, estimator_metrics=estimator_metrics(df),
               e3a_populations=e3a_populations(df), e3_decomposition=e3_decomposition(df, dirs),
               timing_decomposition=timing_decomposition(df, dirs),
               completeness=completeness(df, None), counts={f: len(v) for f, v in F.items()}, **claims(F))
    (out / "e123_results.json").write_text(json.dumps(res, indent=1, default=float))
    print(json.dumps(dict(counts=res["counts"], claims=res["claims"], disagree=res["environments_disagree_on"],
                          incomplete=res["completeness"]["incomplete"]), indent=1))


if __name__ == "__main__":
    main()
