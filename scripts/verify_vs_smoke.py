"""Verification run on the final code (reviewer request, 10 Dec): compare a smoke run on the final code with the
earlier smoke run of the same model, same seeds 110-112. Outcomes are NOT analysed; only integrity and timing.

Per environment, condition and policy it reports:
  * decision-time distribution (median, p90) before and after, and how much of the change the detector-latency
    correction explains (old measured detector seconds minus the fixed value);
  * target graspability at action time (rate) before and after;
Integrity checks on the new run (must hold for every row):
  V1 utility = G + A - lam_w * wrong - lam_t * decision_time - lam_c * ktokens, from the row's own fields;
  V2 decision_time = sum of the ledger's simulated time components (frontend, detector, probes, interventions,
     looks, re-localizations) - no wall time enters;
  V3 detector_s equals the fixed value in every row; the measured wall time is logged separately;
  V4 kappa re-selection (validation seeds) is reported before and after.

    python scripts/verify_vs_smoke.py --old <old e123smoke_A> --new <new e123smoke_A> --env A --model qwen3vl8b
"""
import argparse
import json
from pathlib import Path

import numpy as np

CONDS = ["nominal", "speed1.5", "speed2", "kappa1.5", "kappa2", "combined"]
TIME_KEYS = ("frontend_s", "detector_s", "probe_s", "intervention_s", "look_s", "rc_s")


def rows(d, m, cond):
    p = Path(d) / m / f"confirm_{cond}.jsonl"
    return [json.loads(l) for l in open(p)] if p.exists() else []


def check_rows(rs, lam=(1.0, 0.01, 0.0), fixed=None):
    lw, lt, lc = lam
    bad = dict(V1=0, V2=0, V3=0)
    for r in rs:
        G = float(r["success"] and not r["abstained"])
        A = float(r["success"] and r["abstained"])
        u = G + A - lw * float(r["wrong"]) - lt * r["decision_time"] - lc * r["ktokens"]
        bad["V1"] += abs(u - r["utility"]) > 1e-6
        L = r["ledger"]
        bad["V2"] += abs(sum(L.get(k, 0.0) for k in TIME_KEYS) - r["decision_time"]) > 1e-6
        if fixed is not None:
            bad["V3"] += abs(L["detector_s"] - fixed) > 1e-9 or "detector_wall_s" not in L
    return bad


def q(v, p):
    return round(float(np.percentile(v, p)), 2) if len(v) else None


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--old", required=True)
    ap.add_argument("--new", required=True)
    ap.add_argument("--env", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--fixed", type=float, default=None, help="fixed detector latency (default: protocol file)")
    ap.add_argument("--out", default=None)
    a = ap.parse_args(argv)
    fixed = a.fixed
    if fixed is None:
        root = Path(__file__).resolve().parents[1]
        fixed = json.loads((root / "protocol" / "detector_latency.json").read_text())[a.env]["detector_latency_s"]
    rep, total_bad = {}, dict(V1=0, V2=0, V3=0)
    for cond in CONDS:
        o, n = rows(a.old, a.model, cond), rows(a.new, a.model, cond)
        bad = check_rows(n, fixed=fixed)
        for k in total_bad:
            total_bad[k] += bad[k]
        pols = sorted({r["policy"] for r in n})
        det_shift = float(np.median([r["ledger"]["detector_s"] for r in o]) - fixed) if o else None
        per = {}
        for pol in pols:
            to = [r["decision_time"] for r in o if r["policy"] == pol]
            tn = [r["decision_time"] for r in n if r["policy"] == pol]
            go = [float(r["target_graspable_exec"]) for r in o if r["policy"] == pol and r.get("target_graspable_exec") is not None]
            gn = [float(r["target_graspable_exec"]) for r in n if r["policy"] == pol and r.get("target_graspable_exec") is not None]
            per[pol] = dict(t_median_old=q(to, 50), t_median_new=q(tn, 50), t_p90_old=q(to, 90), t_p90_new=q(tn, 90),
                            graspable_old=round(float(np.mean(go)), 3) if go else None,
                            graspable_new=round(float(np.mean(gn)), 3) if gn else None)
        ks = {}
        for tag, d in (("old", a.old), ("new", a.new)):
            p = Path(d) / a.model / f"selection_kappa_{cond}.json"
            if p.exists():
                j = json.loads(p.read_text())
                ks[tag] = dict(best_fixed=j.get("best_fixed"), rule=j.get("best_rule"))
        mo = Path(a.old) / a.model / f"confirm_{cond}_meta.json"
        mn = Path(a.new) / a.model / f"confirm_{cond}_meta.json"
        wall = {t: round(sum(s.get("wall_s", 0) for s in json.loads(p.read_text()).get("sessions", [])) / 60, 1)
                for t, p in (("old_min", mo), ("new_min", mn)) if p.exists()}
        rep[cond] = dict(rows_old=len(o), rows_new=len(n), integrity_failures=bad,
                         median_old_detector_minus_fixed_s=round(det_shift, 2) if det_shift is not None else None,
                         confirm_session=wall, kselect=ks, policies=per)
    rep["integrity_failures_total"] = total_bad
    rep["pass"] = all(v == 0 for v in total_bad.values())
    out = a.out or f"verify_{a.env}_{a.model}.json"
    Path(out).write_text(json.dumps(rep, indent=1))
    print(json.dumps({c: dict(session=rep[c]["confirm_session"], detector_shift=rep[c]["median_old_detector_minus_fixed_s"],
                              integrity=rep[c]["integrity_failures"], kselect=rep[c]["kselect"]) for c in CONDS}, indent=1))
    print("PASS" if rep["pass"] else "FAIL", total_bad)
    return rep


if __name__ == "__main__":
    main()
