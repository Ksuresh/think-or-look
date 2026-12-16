"""Independent E3 audit (16 Dec 2026). Reads only the raw confirm_*.jsonl files; does NOT import tol/ or
scripts/e123_analysis.py. Metrics are re-implemented here (numpy only) and compared with the registered output.

    python audit_e3.py --raw <dir containing e123_A and e123_B> --registered <e123_results.json> --out <dir>
"""
import argparse, glob, json, os
from collections import Counter
import numpy as np
import pandas as pd

PF = "allocator_probe_free"
MODELS = ["qwen3vl8b", "internvl35-8b"]


def load(raw):
    rows = []
    for env in "AB":
        for p in sorted(glob.glob(f"{raw}/e123_{env}/*/confirm_*.jsonl")):
            with open(p) as f:
                for line in f:
                    r = json.loads(line)
                    r.pop("evidence", None)
                    r["env"] = env
                    rows.append(r)
    return rows


# ------------------------------------------------------------------ metrics, re-implemented
def auroc(y, p):
    y = np.asarray(y); p = np.asarray(p)
    pos, neg = p[y == 1], p[y == 0]
    if len(pos) == 0 or len(neg) == 0:
        return None
    # Mann-Whitney U with ties counted 1/2
    allv = np.concatenate([pos, neg])
    order = allv.argsort(kind="mergesort")
    ranks = np.empty(len(allv)); ranks[order] = np.arange(1, len(allv) + 1)
    for v in np.unique(allv):              # average ranks for ties
        m = allv == v
        ranks[m] = ranks[m].mean()
    u = ranks[: len(pos)].sum() - len(pos) * (len(pos) + 1) / 2
    return float(u / (len(pos) * len(neg)))


def metrics(p, y, clip=True):
    p = np.asarray(p, float); y = np.asarray(y, float)
    if clip:
        p = np.clip(p, 1e-4, 1 - 1e-4)
    b = np.minimum((p * 10).astype(int), 9)
    ece = sum(abs(p[b == k].mean() - y[b == k].mean()) * (b == k).mean() for k in range(10) if (b == k).any())
    return dict(n=int(len(p)), base_rate=float(y.mean()), mean_pred=float(p.mean()),
                brier=float(np.mean((p - y) ** 2)),
                logloss=float(-np.mean(y * np.log(p) + (1 - y) * np.log(1 - p))),
                ece=float(ece), auroc=auroc(y, p))


def cluster_boot(df, fn, key="key", B=2000, seed=0):
    """Percentile interval, resampling episodes (both models' questions of an episode move together)."""
    rng = np.random.default_rng(seed)
    groups = [g for _, g in df.groupby(key)]
    vals = []
    for _ in range(B):
        idx = rng.integers(0, len(groups), len(groups))
        vals.append(fn(pd.concat([groups[i] for i in idx])))
    return [float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))]


def tci(x):
    from scipy import stats
    x = np.asarray(x, float)
    m, s = x.mean(), x.std(ddof=1) / np.sqrt(len(x))
    h = stats.t.ppf(0.975, len(x) - 1) * s
    return dict(n=int(len(x)), mean=float(m), ci95=[float(m - h), float(m + h)])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", required=True)
    ap.add_argument("--registered", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    reg = json.load(open(a.registered))
    R = load(a.raw)
    out = {}

    # ========================================================= 1. label reconciliation
    rec = []
    for r in R:
        an = [v for v in r["validity_eval"] if v["question"] == "act_now"]
        for i, v in enumerate(an):
            rec.append(dict(env=r["env"], model=r["model"], key=r["key"], scenario=r["scenario"],
                            condition=r["condition"], policy=r["policy"], final_choice=r["final_choice"],
                            n_act_now=len(an), n_log=len(r["validity_log"]),
                            rc_s=r["ledger"]["rc_s"], outcome=r["outcome"], success=r["success"],
                            q_choice=v["choice"], truth=v["truth"], pred_prob=v["pred_prob"], pred_det=v["pred_det"],
                            pred_used=v["pred_used"], mode_used=v["mode_used"], memory=v["memory"],
                            moving=v["moving"], tag_moving=v["tag_moving"], raw_identified=v["raw_identified"],
                            log=r["validity_log"][0] if r["validity_log"] else None))
    q = pd.DataFrame(rec)
    out["act_now_per_record"] = dict(Counter(q.groupby(["env", "model", "key", "condition", "policy"]).size()))
    out["act_now_per_record"] = {str(k): v for k, v in out["act_now_per_record"].items()}
    m = q[q.log.notna()].copy()
    m["oracle_truth"] = m.log.map(lambda v: v["oracle_truth"])
    m["valid"] = m.log.map(lambda v: v["valid"])
    m["gtt"] = m.log.map(lambda v: v["grasp_tag_is_target"])
    m["log_pred_prob"] = m.log.map(lambda v: v["pred_prob"])
    m["mismatch"] = m.truth != m.oracle_truth
    gp = m[(m.condition == "nominal") & (m.policy == PF)]
    out["reconcile_guide_population"] = {
        env: dict(matched=int((gp.env == env).sum()), mismatches=int(gp[gp.env == env].mismatch.sum()),
                  by_final_choice={str(k): dict(n=int(len(g)), mismatches=int(g.mismatch.sum()))
                                   for k, g in gp[gp.env == env].groupby("final_choice")},
                  pattern={f"truth={int(k[0])},oracle_truth={int(k[1])},valid={k[2]},grasp_tag_is_target={k[3]}": int(n)
                           for k, n in Counter(zip(g.truth, g.oracle_truth, g.valid, g.gtt)).items()})
        for env, g in [(e, gp[gp.env == e]) for e in "AB"]}
    allm = m.groupby(["env", "final_choice"]).agg(n=("mismatch", "size"), mismatches=("mismatch", "sum"))
    out["reconcile_all_runs_by_final_choice"] = {f"{e}/{c}": dict(n=int(r.n), mismatches=int(r.mismatches))
                                                for (e, c), r in allm.iterrows()}
    # O1 recheck: executed log valid vs oracle_truth when tag is target
    t = m[m.gtt]
    out["O1_valid_equals_oracle_truth_when_target"] = dict(n=int(len(t)), disagreements=int((t.valid != (t.oracle_truth == 1)).sum()))
    out["pred_used_equals_pred_prob_in_prob_mode"] = float((q[q.mode_used == "prob"].pred_used - q[q.mode_used == "prob"].pred_prob).abs().max())

    # ========================================================= 2. calibration
    an = q[(q.condition == "nominal") & (q.policy == PF)].copy()
    an["true_target_moving"] = an.moving & an.raw_identified.fillna(False).astype(bool)
    live = ~an.memory
    # reproduce registered numbers
    repro = {}
    for env in "AB":
        e = an[an.env == env]
        el = e[~e.memory]
        strata_reg = {"all": e, "moving": el[el.tag_moving], "static_live": el[~el.tag_moving]}
        for s, d in strata_reg.items():
            for col in ("pred_prob", "pred_det"):
                mine = metrics(d[col], d.truth)
                theirs = reg["e3a_populations"][f"{env}/act_now"]["strata"].get(s, {}).get(col)
                if theirs:
                    repro[f"e3a/{env}/{s}/{col}"] = max(abs(mine[k] - theirs[k]) for k in ("brier", "logloss", "ece", "base_rate") ) \
                        + (abs(mine["auroc"] - theirs["auroc"]) if theirs["auroc"] is not None else 0)
        for s, d in {"all": e, "moving": e[e.moving], "memory": e[e.memory]}.items():
            for col in ("pred_prob", "pred_det"):
                theirs = reg["estimator_metrics"].get(f"{env}/{s}", {}).get(col)
                if theirs:
                    mine = metrics(d[col], d.truth)
                    repro[f"estimator_metrics/{env}/{s}/{col}"] = max(abs(mine[k] - theirs[k]) for k in ("brier", "logloss", "ece")) \
                        + (abs(mine["auroc"] - theirs["auroc"]) if theirs["auroc"] is not None else 0)
    out["calibration_reproduction_max_abs_diff"] = repro
    # independence
    per_ep = an.groupby(["env", "key"]).size()
    out["calibration_independence"] = {env: dict(questions=int((an.env == env).sum()),
                                                 episodes=int(per_ep[env].shape[0]),
                                                 questions_per_episode={str(k): int(v) for k, v in Counter(per_ep[env].values).items()})
                                       for env in "AB"}
    out["eligibility"] = {env: dict(records=int(((pd.Series([r["env"] for r in R]) == env) &
                                                 (pd.Series([r["policy"] for r in R]) == PF) &
                                                 (pd.Series([r["condition"] for r in R]) == "nominal")).sum()),
                                    with_act_now=int((an.env == env).sum()))
                          for env in "AB"}
    out["final_choice_given_act_now"] = {f"{e}/{c}": int(n) for (e, c), n in an.groupby(["env", "q_choice"]).size().items()}
    # motion crosstab
    out["motion_crosstab"] = {f"{e}/memory={mm}/episode_moving={mv}/tag_moving_est={tm}": int(n)
                              for (e, mm, mv, tm), n in an.groupby(["env", "memory", "moving", "tag_moving"]).size().items()}
    # stratified table
    def strata(e):
        el = e[~e.memory]
        return {"all": e,
                "live, est. moving (registered 'moving')": el[el.tag_moving],
                "live, est. static (registered 'static_live')": el[~el.tag_moving],
                "live, true target moving": el[el.true_target_moving],
                "live, true target static": el[~el.moving],
                "memory": e[e.memory]}
    tab = []
    for env in "AB":
        for model in ["pooled"] + MODELS:
            e = an[an.env == env] if model == "pooled" else an[(an.env == env) & (an.model == model)]
            for s, d in strata(e).items():
                if len(d) == 0:
                    continue
                for col in ("pred_prob", "pred_det"):
                    mt = metrics(d[col], d.truth)
                    row = dict(env=env, model=model, stratum=s, estimator=col.replace("pred_", ""), episodes=int(d.key.nunique()), **mt)
                    if model == "pooled" and len(d) >= 10:
                        row["brier_ci95_cluster"] = cluster_boot(d, lambda x: float(np.mean((np.clip(x[col], 1e-4, 1 - 1e-4) - x.truth) ** 2)), B=1000)
                        row["ece_ci95_cluster"] = cluster_boot(d, lambda x: metrics(x[col], x.truth)["ece"], B=1000)
                    tab.append(row)
    for env in "AB":
        for sc, d in an[an.env == env].groupby("scenario"):
            for col in ("pred_prob", "pred_det"):
                mt = metrics(d[col], d.truth)
                tab.append(dict(env=env, model="pooled", stratum=f"family {sc}", estimator=col.replace("pred_", ""),
                                episodes=int(d.key.nunique()), **mt))
    cal = pd.DataFrame(tab)
    cal.to_csv(f"{a.out}/calibration_strata.csv", index=False)
    out["calibration_strata_rows"] = len(cal)
    # executed-pick population (the prediction that gated the executed pick after re-localization)
    ex = m[(m.condition == "nominal") & (m.policy == PF)]
    out["executed_log_calibration"] = {env: metrics(ex[ex.env == env].log_pred_prob, ex[ex.env == env].oracle_truth)
                                       for env in "AB"}
    # reliability bins
    rb = []
    for env in "AB":
        for model in ["pooled"] + MODELS:
            e = an[an.env == env] if model == "pooled" else an[(an.env == env) & (an.model == model)]
            for s, d in [("all", e), ("true target moving", e[~e.memory & e.true_target_moving]),
                         ("true target static", e[~e.memory & ~e.moving])]:
                for col in ("pred_prob", "pred_det"):
                    p = np.clip(d[col].values, 1e-4, 1 - 1e-4); y = d.truth.values
                    b = np.minimum((p * 10).astype(int), 9)
                    for k in range(10):
                        if (b == k).any():
                            rb.append(dict(env=env, model=model, subset=s, estimator=col.replace("pred_", ""), bin=k,
                                           n=int((b == k).sum()), mean_pred=float(p[b == k].mean()), frac_valid=float(y[b == k].mean())))
    pd.DataFrame(rb).to_csv(f"{a.out}/reliability_bins.csv", index=False)

    # ========================================================= 3. utility and components
    rows = pd.DataFrame([dict(env=r["env"], model=r["model"], key=r["key"], scenario=r["scenario"], policy=r["policy"],
                              utility=r["utility"], success=float(r["success"]), wrong=float(r["wrong"]),
                              abstained=float(r["abstained"]), time=r["decision_time"],
                              rc=float(r["final_choice"] == "rc"), act=float(r["final_choice"] == "act"),
                              no_final=float(r["final_choice"] is None))
                         for r in R if r["condition"] == "nominal"])
    comps = ["utility", "success", "wrong", "abstained", "time", "rc", "act", "no_final"]
    variants = {"prob (primary)": PF, "validity removed": "pf_validity_none", "deterministic": "pf_validity_det",
                "prob planning, removed at final step": "pf_final_none",
                "prob planning, det at final step": "pf_final_det", "oracle (diagnostic)": "pf_validity_oracle"}
    lvl = []
    for env in "AB":
        for model in ["pooled"] + MODELS:
            for name, pol in variants.items():
                d = rows[(rows.env == env) & (rows.policy == pol)]
                if model != "pooled":
                    d = d[d.model == model]
                lvl.append(dict(env=env, model=model, variant=name, n=len(d), **{c: float(d[c].mean()) for c in comps}))
    pd.DataFrame(lvl).to_csv(f"{a.out}/e3_levels.csv", index=False)
    contrasts = {"prob vs validity removed": "pf_validity_none", "prob vs deterministic": "pf_validity_det",
                 "final step only: prob vs removed (identical evidence)": "pf_final_none",
                 "final step only: prob vs det (identical evidence)": "pf_final_det"}
    pr = {}
    for env in "AB":
        for cname, other in contrasts.items():
            w = rows[(rows.env == env) & rows.policy.isin([PF, other])].pivot_table(
                index=["key", "model"], columns="policy", values=comps)
            res = {}
            for c in comps:
                dd = (w[(c, PF)] - w[(c, other)]).groupby(level="key").mean()     # models averaged within episode
                res[c] = tci(dd.values)
                res[c]["per_model"] = {mo: tci((w[(c, PF)] - w[(c, other)]).xs(mo, level="model").values)["mean"] for mo in MODELS}
            pr[f"{env}: {cname}"] = res
    out["e3_paired"] = pr
    # compare with registered
    regc = {}
    for env in "AB":
        for X, cn_tot, cn_fin in (("none", "prob vs validity removed", "final step only: prob vs removed (identical evidence)"),
                                  ("det", "prob vs deterministic", "final step only: prob vs det (identical evidence)")):
            dec = reg["e3_decomposition"][f"{env}/{X}"]
            regc[f"{env}/{X}/total"] = abs(dec["total"]["mean"] - pr[f"{env}: {cn_tot}"]["utility"]["mean"])
            regc[f"{env}/{X}/final_step"] = abs(dec["final_step"]["mean"] - pr[f"{env}: {cn_fin}"]["utility"]["mean"])
    out["utility_reproduction_abs_diff"] = regc
    # Brier difference (F5) reproduction: per-episode prob-det Brier, models averaged
    bd = {}
    for env in "AB":
        e = an[an.env == env].copy()
        e["d"] = (e.pred_prob - e.truth) ** 2 - (e.pred_det.clip(0, 1) - e.truth) ** 2
        v = e.groupby(["key", "model"]).d.mean().groupby(level="key").mean()
        bd[env] = tci(v.values)
        bd[env]["registered_mean"] = reg["families"]["F5_E3"][f"{env}: Brier prob minus det (two-sided)"]["mean"]
    out["brier_diff_reproduction"] = bd
    # ENV-B mechanism: outcomes of prob vs det by true motion, conditional on the det variant acting
    mech = []
    for env in "AB":
        w = []
        for r in R:
            if r["env"] == env and r["condition"] == "nominal" and r["policy"] in (PF, "pf_validity_det", "pf_final_det"):
                an1 = [v for v in r["validity_eval"] if v["question"] == "act_now"]
                w.append(dict(key=r["key"], model=r["model"], policy=r["policy"], fc=r["final_choice"], success=r["success"],
                              wrong=r["wrong"], u=r["utility"], moving=an1[0]["moving"] if an1 else None,
                              truth=an1[0]["truth"] if an1 else None, pdet=an1[0]["pred_det"] if an1 else None))
        w = pd.DataFrame(w)
        for pol in (PF, "pf_final_det"):
            for mv in (False, True):
                d = w[(w.policy == pol) & (w.moving == mv)]
                for fc, g in d.groupby(d.fc.fillna("none")):
                    mech.append(dict(env=env, policy=pol, episode_moving=mv, final_choice=fc, n=len(g),
                                     act_now_truth=float(g.truth.mean()), success=float(g.success.mean()),
                                     wrong=float(g.wrong.mean()), utility=float(g.u.mean())))
    pd.DataFrame(mech).to_csv(f"{a.out}/e3_mechanism.csv", index=False)

    json.dump(out, open(f"{a.out}/audit_e3.json", "w"), indent=1, default=float)
    print(json.dumps({k: out[k] for k in ("reconcile_guide_population", "O1_valid_equals_oracle_truth_when_target",
                                          "utility_reproduction_abs_diff")}, indent=1, default=float))
    print("max calibration repro diff", max(repro.values()))


if __name__ == "__main__":
    main()
