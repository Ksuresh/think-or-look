"""E4 registered analysis (protocol/e4/E4_PROTOCOL.md, v8.7.0). Run ONCE on the E4 test block, after
scripts/e4_integrity.py passes.

    python scripts/e4_analysis.py --A <results/e4_A> --B <results/e4_B> --out <dir>

Reads <dir>/<model>/confirm_e4_nominal.jsonl for every model folder. Writes e4_results.json, e4_outcomes.csv,
e4_adaptivity.csv, e4_sensitivity.csv. Deterministic (fixed bootstrap seeds).
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

ARMS = {"RC": "pf_final_always_rc", "NoRC": "pf_final_none", "Prob": "allocator_probe_free",
        "Det": "pf_final_det", "Oracle": "pf_final_oracle"}
POL2ARM = {v: k for k, v in ARMS.items()}
DELTA = 0.01
B_BOOT = 10_000
A1_MIN = 0.10
A2_MIN_N = 5
COSTS = [0.005, 0.02, 0.05, 0.10]
COMPONENTS = ["utility", "success", "wrong", "abstained", "decision_time", "rc", "act", "no_final_q"]
CONFIRMATORY = [("C1", "Prob", "RC"), ("C2", "Oracle", "RC")]
SECONDARY = [("Det - RC", "Det", "RC", "two"), ("NoRC - RC", "NoRC", "RC", "two"),
             ("Prob - Det", "Prob", "Det", "two"), ("TOST Prob vs RC", "Prob", "RC", "tost")]


# ------------------------------------------------------------------ data
def load(dirs):
    rows, raw = [], {}
    for env, d in dirs.items():
        for f in sorted(Path(d).glob("*/confirm_e4_nominal.jsonl")):
            for line in f.open():
                r = json.loads(line)
                if r["policy"] not in POL2ARM:
                    continue
                q = next((v for v in r["validity_eval"] if v["question"] == "act_now"), None)
                arm = POL2ARM[r["policy"]]
                raw[(env, r["model"], r["key"], arm)] = (r, q)
                rows.append(dict(env=env, model=r["model"], key=r["key"], scenario=r["scenario"], seed=r["seed"],
                                 stratum=r["e4_stratum"], arm=arm, utility=r["utility"], success=float(r["success"]),
                                 wrong=float(r["wrong"]), abstained=float(r["abstained"]),
                                 decision_time=r["decision_time"], rc=float(r["final_choice"] == "rc"),
                                 act=float(r["final_choice"] == "act"), no_final_q=float(q is None),
                                 q_choice=None if q is None else q["choice"],
                                 q_valid=None if q is None else float(q["truth"]),
                                 q_memory=None if q is None else bool(q["memory"])))
    df = pd.DataFrame(rows)
    # complete arm sets only (protocol 3.2 item 6)
    n_arms = df.groupby(["env", "model", "key"]).arm.nunique()
    full = n_arms[n_arms == len(ARMS)].index
    df = df.set_index(["env", "model", "key"]).loc[full].reset_index()
    return df, raw


def holm(pvals):
    p = np.asarray(pvals, float)
    order = np.argsort(p)
    adj = np.empty_like(p)
    running = 0.0
    m = len(p)
    for rank, i in enumerate(order):
        running = max(running, min(1.0, (m - rank) * p[i]))
        adj[i] = running
    return adj.tolist()


def episode_diffs(df, env, a, b, comp="utility", model=None, stratum=None):
    """Per-episode paired difference a - b. model=None: both models averaged within episode (complete pairs)."""
    d = df[df.env == env]
    if stratum is not None:
        d = d[d.stratum == stratum]
    if d.empty:
        return pd.Series(dtype=float)
    w = d.pivot_table(index=["key", "model"], columns="arm", values=comp)
    diff = (w[a] - w[b]).rename("d").reset_index()
    if model is not None:
        return diff[diff.model == model].set_index("key").d.sort_index()
    nmod = df[df.env == env].model.nunique()
    g = diff.groupby("key").d
    return g.mean()[g.count() == nmod].sort_index()


def summarize(x, seed=0, side="greater"):
    x = np.asarray(x, float)
    n = len(x)
    m = float(x.mean())
    se = float(x.std(ddof=1) / np.sqrt(n)) if n > 1 else float("nan")
    h = float(stats.t.ppf(0.975, n - 1) * se) if n > 1 else float("nan")
    rng = np.random.default_rng(seed)
    bm = x[rng.integers(0, n, (B_BOOT, n))].mean(axis=1)
    if se == 0 or not np.isfinite(se):
        t = float("inf") * np.sign(m) if m != 0 else 0.0
        p_gt = 0.0 if m > 0 else (1.0 if m < 0 else 0.5)
        p_two = 0.0 if m != 0 else 1.0
    else:
        t = m / se
        p_gt = float(1 - stats.t.cdf(t, n - 1))
        p_two = float(2 * (1 - stats.t.cdf(abs(t), n - 1)))
    return dict(n=n, mean=m, se=se, ci95=[m - h, m + h], boot_ci95=[float(np.percentile(bm, 2.5)),
                float(np.percentile(bm, 97.5))], p_one_sided_greater=p_gt, p_two_sided=p_two)


def tost_p(x, delta=DELTA):
    x = np.asarray(x, float)
    n, m = len(x), float(x.mean())
    se = float(x.std(ddof=1) / np.sqrt(n))
    if se == 0:
        return 0.0 if abs(m) < delta else 1.0, [m, m]
    p_low = float(1 - stats.t.cdf((m + delta) / se, n - 1))     # H0: diff <= -delta
    p_up = float(stats.t.cdf((m - delta) / se, n - 1))          # H0: diff >= +delta
    h90 = float(stats.t.ppf(0.95, n - 1) * se)
    return max(p_low, p_up), [m - h90, m + h90]


# ------------------------------------------------------------------ adaptivity (protocol 5.2)
def adaptivity(df, env, arm, model=None, seed=0):
    d = df[(df.env == env) & (df.arm == arm) & df.q_choice.notna()]
    if model is not None:
        d = d[d.model == model]
    n = len(d)
    cnt = d.q_choice.value_counts().to_dict()
    n_act, n_rc, n_abs = cnt.get("act", 0), cnt.get("rc", 0), cnt.get("abstain", 0)
    out = dict(env=env, arm=arm, model=model or "both (registered)", final_steps=n, n_act=n_act, n_rc=n_rc,
               n_abstain=n_abs, rate_act=n_act / n if n else None, rate_rc=n_rc / n if n else None,
               rate_abstain=n_abs / n if n else None)
    for ch in ("act", "rc", "abstain"):
        s = d[d.q_choice == ch]
        out[f"n_{ch}_valid"] = int(s.q_valid.sum())
        out[f"n_{ch}_invalid"] = int(len(s) - s.q_valid.sum())
        out[f"p_valid_given_{ch}"] = float(s.q_valid.mean()) if len(s) else None
    out["A1"] = bool(n and out["rate_act"] >= A1_MIN and out["rate_rc"] >= A1_MIN)
    if n_act >= A2_MIN_N and n_rc >= A2_MIN_N:
        diff = out["p_valid_given_act"] - out["p_valid_given_rc"]
        keys = d.key.unique()
        idx = {k: np.where(d.key.values == k)[0] for k in keys}        # both models' steps of an episode together
        ch, va = d.q_choice.values, d.q_valid.values
        rng = np.random.default_rng(seed)
        bs = []
        for _ in range(B_BOOT):
            sel = np.concatenate([idx[k] for k in rng.choice(keys, len(keys))])
            c, v = ch[sel], va[sel]
            a, r = c == "act", c == "rc"
            if a.sum() == 0 or r.sum() == 0:
                continue
            bs.append(v[a].mean() - v[r].mean())
        ci = [float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))]
        out.update(A2_diff=float(diff), A2_ci95=ci, A2_boot_valid_reps=len(bs), A2=bool(ci[0] > 0), A2_evaluable=True)
    else:
        out.update(A2_diff=None, A2_ci95=None, A2=False, A2_evaluable=False)
    out["adaptive"] = bool(out["A1"] and out["A2"])
    return out


# ------------------------------------------------------------------ offline sensitivity (protocol 5.6)
def _choose(p, psi, eta, lw, r_now, r_rc, r_late, c):
    g = lambda r: (1 + lw) * p * r - lw  # noqa: E731
    opts = {"act": g(r_now), "abstain": psi,
            "rc": eta * max(g(r_rc), psi) + (1 - eta) * max(g(r_late), psi) - c}
    return max(opts, key=opts.get)


def sensitivity(df, raw):
    rows, agree = [], {}
    for (env, model, key), _ in df.groupby(["env", "model", "key"]):
        rec = {arm: raw[(env, model, key, arm)] for arm in ARMS}
        (rp, qp), (rr, _), (ro, qo) = rec["Prob"], rec["RC"], rec["Oracle"]
        for c in COSTS:
            extra = c - 0.005
            res = {"RC": rr["utility"] - (extra if rr["final_choice"] == "rc" else 0.0),
                   "NoRC": rec["NoRC"][0]["utility"]}
            acts = {}
            for gate in ("Prob", "Det", "Oracle"):
                if qp is None:                               # no final step with a pick: identical in every arm
                    res[gate], acts[gate] = rec[gate][0]["utility"], 0.0
                    continue
                g = qp["gate"]
                if gate == "Oracle":
                    go = qo["gate"]
                    r3 = (go["r_now"], go["r_rc"], go["r_late"])
                else:
                    m = gate.lower()
                    r3 = (g[f"{m}_r_now"], g[f"{m}_r_rc"], g[f"{m}_r_late"])
                ch = _choose(g["p"], g["psi"], g["eta"], g["lam_w"], *r3, c)
                if c == 0.005:
                    actual = rec[gate][1]["choice"]
                    agree.setdefault(gate, []).append(ch == actual)
                acts[gate] = float(ch == "act")
                if ch == "act":
                    res[gate] = qp["branches"]["act"]["utility"]
                elif ch == "abstain":
                    res[gate] = qp["branches"]["abstain"]["utility"]
                else:
                    res[gate] = rr["utility"] - extra
            acts["RC"] = 0.0
            acts["NoRC"] = float(rec["NoRC"][1] is not None and rec["NoRC"][1]["choice"] == "act")
            for arm, u in res.items():
                rows.append(dict(env=env, model=model, key=key, cost=c, arm=arm, utility=u, act=acts[arm]))
    s = pd.DataFrame(rows)
    ep = s.groupby(["env", "key", "cost", "arm"])[["utility", "act"]].mean().reset_index()   # models averaged
    tab = ep.groupby(["env", "cost", "arm"]).agg(n=("utility", "size"), utility=("utility", "mean"),
                                                 direct_act_rate=("act", "mean")).reset_index()
    return tab, {g: float(np.mean(v)) for g, v in agree.items()}


# ------------------------------------------------------------------ main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--A", required=True)
    ap.add_argument("--B", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    df, raw = load({"A": a.A, "B": a.B})
    models = sorted(df.model.unique())
    R = dict(protocol="protocol/e4/E4_PROTOCOL.md", run_utc=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
             models=models, n_episodes={env: int(df[df.env == env].key.nunique()) for env in "AB"},
             n_records={env: int((df.env == env).sum()) for env in "AB"}, confirmatory={}, secondary={},
             per_model={}, strata={}, capture_ratio={}, adaptivity=[])
    seed = 0
    for env in "AB":
        # ---- confirmatory (Holm over 2, one-sided alpha 0.025)
        res = []
        for name, x, y in CONFIRMATORY:
            d = episode_diffs(df, env, x, y)
            seed += 1
            res.append(dict(test=name, contrast=f"{x} - {y}", **summarize(d.values, seed)))
        adj = holm([r["p_one_sided_greater"] for r in res])
        for r, p in zip(res, adj):
            r.update(p_holm=p, reject=bool(p < 0.025), alpha=0.025, sided="one (greater)")
        R["confirmatory"][env] = res
        # ---- secondary (Holm over 4, alpha 0.05)
        res = []
        for name, x, y, kind in SECONDARY:
            d = episode_diffs(df, env, x, y)
            seed += 1
            s = summarize(d.values, seed)
            if kind == "tost":
                p, ci90 = tost_p(d.values)
                s.update(p=p, ci90=ci90, margin=DELTA)
            else:
                s.update(p=s["p_two_sided"])
            res.append(dict(test=name, contrast=f"{x} - {y}", kind=kind, **s))
        adj = holm([r["p"] for r in res])
        for r, p in zip(res, adj):
            r.update(p_holm=p, reject=bool(p < 0.05), alpha=0.05)
        R["secondary"][env] = res
        # ---- per model (descriptive)
        for model in models:
            pm = []
            for name, x, y in CONFIRMATORY + [(n, x, y) for n, x, y, _ in SECONDARY if _ != "tost"]:
                d = episode_diffs(df, env, x, y, model=model)
                seed += 1
                s = summarize(d.values, seed)
                pm.append(dict(contrast=f"{x} - {y}", **s))
            R["per_model"][f"{env}/{model}"] = pm
        # ---- strata (descriptive)
        for st in ("static", "moving", "stale_memory"):
            sr = []
            for x, y in [("Prob", "RC"), ("Oracle", "RC"), ("Det", "RC"), ("NoRC", "RC"), ("Prob", "Det")]:
                d = episode_diffs(df, env, x, y, stratum=st)
                if len(d) < 2:
                    continue
                seed += 1
                s = summarize(d.values, seed)
                sr.append(dict(contrast=f"{x} - {y}", n=s["n"], mean=s["mean"], ci95=s["ci95"]))
            R["strata"][f"{env}/{st}"] = sr
        # ---- capture ratio (only if C2 rejects)
        if R["confirmatory"][env][1]["reject"]:
            dp = episode_diffs(df, env, "Prob", "RC")
            do = episode_diffs(df, env, "Oracle", "RC").reindex(dp.index)
            rng = np.random.default_rng(1000 + ord(env))
            idx = rng.integers(0, len(dp), (B_BOOT, len(dp)))
            num, den = dp.values[idx].mean(1), do.values[idx].mean(1)
            ok = den > 0
            ratio = num[ok] / den[ok]
            R["capture_ratio"][env] = dict(estimate=float(dp.mean() / do.mean()),
                                           ci95=[float(np.percentile(ratio, 2.5)), float(np.percentile(ratio, 97.5))],
                                           reps_with_positive_denominator=int(ok.sum()))
        else:
            R["capture_ratio"][env] = "not reported: C2 not rejected"
        # ---- adaptivity
        for arm in ARMS:
            for model in [None] + models:
                seed += 1
                R["adaptivity"].append(adaptivity(df, env, arm, model, seed))
    # ---- outcomes table (levels)
    lv = []
    for env in "AB":
        for model in ["both"] + models:
            for st in ["all", "static", "moving", "stale_memory"]:
                d = df[df.env == env]
                if model != "both":
                    d = d[d.model == model]
                if st != "all":
                    d = d[d.stratum == st]
                for arm in ARMS:
                    e = d[d.arm == arm]
                    if e.empty:
                        continue
                    q = e[e.q_choice.notna()]
                    lv.append(dict(env=env, model=model, stratum=st, arm=arm, n_records=len(e),
                                   n_episodes=e.key.nunique(), **{c: float(e[c].mean()) for c in COMPONENTS},
                                   n_final_steps=len(q), n_act=int((q.q_choice == "act").sum()),
                                   n_rc=int((q.q_choice == "rc").sum()), n_abstain=int((q.q_choice == "abstain").sum()),
                                   memory_evidence_share=float(q.q_memory.mean()) if len(q) else None))
    pd.DataFrame(lv).to_csv(out / "e4_outcomes.csv", index=False)
    pd.DataFrame(R["adaptivity"]).to_csv(out / "e4_adaptivity.csv", index=False)
    sens, agree = sensitivity(df, raw)
    sens.to_csv(out / "e4_sensitivity.csv", index=False)
    R["sensitivity_label"] = ("Final-step decision sensitivity under fixed upstream planning (descriptive). Does not "
                              "establish whole-policy robustness to higher observation costs.")
    R["sensitivity_recomputed_choice_agreement_at_registered_cost"] = agree
    (out / "e4_results.json").write_text(json.dumps(R, indent=1, default=float))
    for env in "AB":
        for r in R["confirmatory"][env]:
            print(f"{env} {r['test']} {r['contrast']}: {r['mean']:+.4f} [{r['ci95'][0]:+.4f}, {r['ci95'][1]:+.4f}] "
                  f"p_holm={r['p_holm']:.4g} reject={r['reject']}")
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
