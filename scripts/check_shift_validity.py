"""E1 shift-validity check (v8.6.1, before any run on seeds 80-109).

For every E1 condition that moves objects further than nominal, and for EVERY compared policy, checks that the
target is present, reachable and graspable at that policy's decision times.

Decision times are taken from the v8.5 nominal runs on already-used seeds: ENV-A 40-79, ENV-B 30-69, both models,
moving families. Under a condition, a run's execution time is rescaled as
    t = detector_s + allocator_s + look_s + rc_s + kappa * (probe_s + intervention_s),
so only model-call latency scales with kappa. For each policy the percentiles p50, p90, p95 and max are taken,
per model; the larger of the two models' values is used.

Geometry comes from seeds 110-169 of each moving family. These are smoke and spare seeds; no test seed is read.

Definitions (simulator ground truth at time t, using the speed-scaled episode):
  present    target centre inside the table rectangle
  reachable  the target's whole footprint is on the table: centre inside the rectangle shrunk by its half-width
             (ENV-A) or footprint radius (ENV-B). The scripted executor's workspace is the table.
  graspable  reachable, and a pick at the target's TRUE position at time t succeeds under the executor
             (tol.world.execute): right object nearest, within grasp tolerance, physical and narrower than the
             gripper.

Two uses of the output (protocol, 'Shift validity'):
  * disclosure: for every compared policy, condition and environment, the fraction of moving targets present,
    reachable and graspable at the policy's p50, p90, p95 and maximum decision time (worst of the two models);
  * the F3 eligibility gate: an E1 primary comparison (allocator vs comparator, environment, shift) is
    confirmatory only if, for each model, BOTH policies have >= 95% of moving targets graspable at their own
    median (p50) decision time. Under kappa the comparator is the one re-selected on validation (kselect), so
    the gate is applied by scripts/e123_analysis.py from the per-model table written here. Ineligible
    comparisons are reported with intervals only and leave the Holm family. Nothing here reads a test seed.

    python scripts/check_shift_validity.py --out protocol/shift_validity.json
"""
import argparse
import json
from pathlib import Path

import numpy as np

from tol.envb import TABLE_HALF_B
from tol.scenarios import make_episode
from tol.scenes import TABLE_HALF
from tol.world import execute

MOVING = {"A": ["S5", "S5D", "S5S", "S9"], "B": ["B5", "B9"]}
SRC = {"A": "results/final", "B": "results/envb2"}
MODELS = ["qwen3vl8b", "internvl35-8b"]
# condition: (speed_scale, kappa); nominal is included as the reference
CONDS = {"nominal": (1.0, 1.0), "speed1.5": (1.5, 1.0), "speed2": (2.0, 1.0),
         "kappa1.5": (1.0, 1.5), "kappa2": (1.0, 2.0), "combined": (1.5, 1.5)}
COMPARED = ("allocator_probe_free", "allocator", "allocator_tree", "allocator_tree_pf",
            "budget_matched_escalation", "fixed_", "rule|")     # prefixes: every fixed config, every rule variant
GEOM_SEEDS = range(110, 170)
PCTS = {"p50": 50, "p90": 90, "p95": 95, "max": 100}


def compared(policy):
    return any(policy == c or (c.endswith(("_", "|")) and policy.startswith(c)) for c in COMPARED)


def exec_time(r, kappa):
    """Execution time (= decision_time - DT_F). Rows without a ledger (policies_extra: rule, probe-free tree):
    the whole time is scaled by kappa, an upper bound since kappa >= 1."""
    L = r.get("ledger")
    if L is None:
        return kappa * (r["decision_time"] - 0.5)
    return (L.get("detector_s", 0) + L.get("allocator_s", 0) + L.get("look_s", 0) + L.get("rc_s", 0)
            + kappa * (L.get("probe_s", 0) + L.get("intervention_s", 0)))


def decision_times(env):
    """{policy: {model: [ledger rows]}} from v8.5 nominal runs on used seeds, moving families only."""
    out = {}
    for m in MODELS:
        for f in ("policies_validation", "policies_test", "policies_extra"):
            p = Path(SRC[env]) / m / f"{f}.jsonl"
            for line in open(p):
                r = json.loads(line)
                if r["scenario"] in MOVING[env] and compared(r["policy"]):
                    out.setdefault(r["policy"], {}).setdefault(m, []).append(r)
    return out


def state(ep, t, env):
    hx, hy = TABLE_HALF_B if env == "B" else TABLE_HALF
    tgt = next(o for o in ep.spec.objects if o.oid == ep.target)
    x, y = tgt.xy_at(t)
    half = tgt.foot if hasattr(tgt, "foot") else tgt.width() / 2
    present = abs(x) <= hx and abs(y) <= hy
    reachable = abs(x) <= hx - half and abs(y) <= hy - half
    graspable = reachable and execute(ep, "pick", (x, y), t)["success"]
    return present, reachable, graspable


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="protocol/shift_validity.json")
    a = ap.parse_args()
    report, fails = {}, []
    for env in ("A", "B"):
        dt = decision_times(env)
        for cond, (sp, kappa) in CONDS.items():
            eps = [make_episode(fam, s, speed_scale=sp) for fam in MOVING[env] for s in GEOM_SEEDS]
            eps = [e for e in eps if e.target is not None and e.target_speed > 0]
            rows, per_model = {}, {}
            for pol, bym in sorted(dt.items()):
                for m, rs in bym.items():
                    tq = {q: float(np.percentile([exec_time(r, kappa) for r in rs], pc)) for q, pc in PCTS.items()}
                    per_model.setdefault(m, {})[pol] = {
                        q: dict(t=round(t, 2), graspable=round(float(np.mean([state(e, t, env)[2] for e in eps])), 3))
                        for q, t in tq.items() if q in ("p50", "p95")}
                times = {}
                for q, pc in PCTS.items():
                    times[q] = max(float(np.percentile([exec_time(r, kappa) for r in rs], pc)) for rs in bym.values())
                fr = {}
                for q, t in times.items():
                    st = np.array([state(e, t, env) for e in eps])
                    fr[q] = dict(t=round(t, 2), present=round(st[:, 0].mean(), 3),
                                 reachable=round(st[:, 1].mean(), 3), graspable=round(st[:, 2].mean(), 3))
                rows[pol] = fr
                if cond != "nominal" and fr["p95"]["graspable"] < 0.95:
                    fails.append((env, cond, pol, fr["p95"]))
            worst = min(rows.items(), key=lambda kv: kv[1]["p95"]["graspable"])
            report[f"{env}:{cond}"] = dict(n_episodes=len(eps), speed_scale=sp, kappa=kappa,
                                           worst_policy_p95=dict(policy=worst[0], **worst[1]["p95"]),
                                           worst_max=min((r["max"]["graspable"], p) for p, r in rows.items()),
                                           policies=rows, per_model=per_model)
            print(f"{env} {cond:9s} n={len(eps):3d}  worst p95: {worst[0]:28s} t={worst[1]['p95']['t']:6.2f}s "
                  f"present={worst[1]['p95']['present']:.3f} reach={worst[1]['p95']['reachable']:.3f} "
                  f"grasp={worst[1]['p95']['graspable']:.3f}   worst at max: {report[f'{env}:{cond}']['worst_max']}")
    report["gate"] = "F3 comparison confirmatory iff both policies, per model, graspable >= 0.95 at their own p50"
    report["failures"] = [dict(env=e, condition=c, policy=p, **v) for e, c, p, v in fails]
    Path(a.out).write_text(json.dumps(report, indent=1))
    print("failures:", len(fails))
    for f in fails[:40]:
        print("  ", f)


if __name__ == "__main__":
    main()
