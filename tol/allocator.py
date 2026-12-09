"""Value-of-information allocation (paper Sec. V-E/V-F, Algorithm 1) and all baselines.

Planning, eq. (7):  U_a = pi°_a * V_a + s°_a - lam_t * T_a - lam_c * C_a,
  V_a = min_{k in K_a} max{ g(rho_now), psi, R_k },
  R_k = eta_k max{g(rho_rc), psi} + (1 - eta_k) max{g(rho_late), psi} - lam_t * tau_rc,
  g(rho) = (1 + lam_w) * pbar_a * rho - lam_w,   pbar_a = q°_a / pi°_a  (0 if pi°_a < 1e-6).
Immediate abstention (value psi) is compared with every intervention.
"""
from __future__ import annotations

import numpy as np

from .env import MOVING_THRESHOLD, SimEnv
from .estimators import INTERVENTIONS, SPEC
from .world import T_LOOK, T_RC

PI_MIN = 1e-6
VARIANTS = ("full", "no_flag", "det_validity", "selection_weighted", "no_rc_planning", "probe_free")


def planning_set(env: SimEnv, look: bool):
    """K_a: candidates; all tags if no candidate; plus an unobserved candidate for view-acquiring a."""
    ks = list(env.candidates) or sorted(env.f0.tags)
    out = [("tag", k) for k in ks]
    if look:
        out.append(("unobserved", None))
    return out


def plan(env: SimEnv, variant: str = "full"):
    est, ctx = env.ctx.est, env.ctx
    lw, lt, lc = ctx.lam_w, ctx.lam_t, ctx.lam_c
    probe = variant != "probe_free"
    x = env.x(use_evidence=(variant != "no_flag"), probe=probe)
    s1 = est.stage1 if probe else est.stage1_probe_free
    s2 = {"no_flag": est.stage2_no_flag, "probe_free": est.stage2_probe_free}.get(variant, est.stage2)
    psi = s1.psi_x(env.x(probe=probe))
    no_tags = len(env.f0.tags) == 0
    values = {"abstain": psi}
    costs = {"abstain": 0.0}
    detail = {}
    for a in INTERVENTIONS:
        look = SPEC[a][0]
        if no_tags and not look:
            continue
        o = s2.probs(a, x)
        pbar = o["q"] / o["pi"] if o["pi"] >= PI_MIN else 0.0
        lat = np.asarray(est.latency.get(a, [1.0]), float)
        if getattr(ctx, "declare_kappa", False):
            lat = lat * float(ctx.kappa)                  # E1 declared latency: the known slow-down
        if a == "none" and probe:
            lat = np.asarray([0.0])                       # the cheap decision has already been made
        if look:
            delays, M = lat, 0.0
        else:
            delays, M = env.clock + lat, (60.0 if env.f0.memory else 0.0)

        def g(r):
            return (1 + lw) * pbar * r - lw

        vals, rc_used = [], []
        ks = planning_set(env, look)
        weights = None
        if variant == "selection_weighted" and env.cheap is not None and env.cheap["target"] is not None:
            keep = est.keep_choice.get(a, 0.5)
            weights = [keep if kk == env.cheap["target"] else (1 - keep) / max(len(ks) - 1, 1) for _, kk in ks]
        for kind, k in ks:
            if kind == "unobserved":
                sp = np.asarray(est.target_speeds, float)
                t_new = env.clock + T_LOOK
                r_now = float(np.mean([_rho_speed(env, s, delays, M, "now", t_new) for s in sp]))
                r_rc = (1 - est.eps) * float(np.mean([_rho_speed(env, s, [T_RC], 0.0, "rc", t_new) for s in sp]))
                r_late = float(np.mean([_rho_speed(env, s, delays + T_RC, M, "late", t_new) for s in sp]))
                eta = est.eta_unobserved
            else:
                if variant == "det_validity":
                    from .validity import rho_geo_deterministic
                    v = env.motion[k]["v"] if k in env.motion else (0, 0)
                    r_now = rho_geo_deterministic(v, delays, M)
                    r_rc = (1 - est.eps) * rho_geo_deterministic(v, [T_RC], M)
                    r_late = rho_geo_deterministic(v, delays + T_RC, M)
                elif look:
                    # the grasp will use the NEW view (taken at about clock + T_LOOK); frame/kind only
                    # matter to the oracle mode
                    t_new = env.clock + T_LOOK
                    r_now = env.rho(k, delays, M, kind="fresh", t_fresh=t_new)
                    r_rc = (1 - est.eps) * env.rho(k, [T_RC], M, kind="rc_fresh")
                    r_late = env.rho(k, delays + T_RC, M, kind="fresh", t_fresh=t_new)
                else:
                    r_now = env.rho(k, delays, M, frame=env.f0, kind="now")
                    # A9: re-localizing a tag that came from a memory frame goes through the positional
                    # memory hand-off (A8), so the tag only survives if the object was not moved: the
                    # memory decay exp(-h M) is NOT removed by re-localization
                    r_rc = (1 - est.eps) * env.rho(k, [T_RC], M, frame=env.f0, kind="rc")
                    r_late = env.rho(k, delays + T_RC, M, frame=env.f0, kind="late")
                eta = env.eta(k, env.f0)
            R = eta * max(g(r_rc), psi) + (1 - eta) * max(g(r_late), psi) - lt * T_RC
            opts = [g(r_now), psi] + ([] if variant == "no_rc_planning" else [R])
            vals.append(max(opts))
            rc_used.append(variant != "no_rc_planning" and R >= max(g(r_now), psi))
        if not vals:
            continue
        V = float(np.dot(weights, vals)) if weights else float(min(vals))
        T_a = float(np.mean(lat)) + (T_LOOK if look else 0.0)
        C_a = est.tokens.get(a, 0.0) if not (a == "none" and probe) else 0.0
        values[a] = o["pi"] * V + o["s"] - lt * T_a - lc * C_a
        costs[a] = T_a
        detail[a] = dict(q=round(o["q"], 3), s=round(o["s"], 3), pi=round(o["pi"], 3), V=round(V, 3),
                         U=round(values[a], 3), rc_planned=bool(any(rc_used)))
    # cost-aware tie-break (protocol amendment A7): among options whose predicted utility is within
    # delta of the best, take the one with the smallest expected time; delta is selected on validation
    # (the tie-break is among interventions only; immediate abstention is taken only if it is the best)
    best = max(values, key=values.get)
    delta = float(getattr(ctx, "delta", 0.0) or 0.0)
    if best == "abstain" or delta <= 0:
        choice = best
    else:
        near = [k for k, v in values.items() if k != "abstain" and v >= values[best] - delta]
        choice = min(near, key=lambda k: (costs.get(k, 0.0), -values[k]))
    env.trace.append(dict(step="allocate", variant=variant, choice=choice, delta=delta,
                          values={k: round(v, 3) for k, v in values.items()}, detail=detail))
    return choice


def _rho_speed(env, speed, delays, M, kind="now", t_new=0.0):
    from .validity import rho_geo
    mode = env.ctx.validity_mode
    if mode == "none":
        return 1.0
    if mode == "oracle":                         # the hypothetical new candidate is resolved to the target
        from .oracle import oracle_rho
        return 1.0 if kind == "rc" else oracle_rho(env, None, delays, kind="fresh", t_fresh=t_new)
    est = env.ctx.est
    # hypothetical new tag whose true speed is `speed`: its own two-frame estimate will be informative,
    # so the planner uses the speed as known (prior concentrated on it)
    return rho_geo((speed, 0.0), env.sigma, delays, M, est.h if est else 0.0, r=env.ctx.grasp_r,
                   prior=(np.array([float(speed)]), np.array([1.0])))


# ---------------------------------------------------------------- policies

def run_intervention(env: SimEnv, a: str, after_probe: bool):
    if a == "none" and after_probe:
        return env.cheap
    if SPEC[a][0]:
        env.look()
    return env.call(a)


def p_fixed(env: SimEnv, a: str):
    d = run_intervention(env, a, after_probe=False)
    return env.finish(d, a)


def p_allocator(env: SimEnv, variant: str = "full"):
    if variant != "probe_free":
        env.call("none", probe=True)
    choice = plan(env, variant)
    if choice == "abstain":
        return env.finish(None, "abstain")
    d = run_intervention(env, choice, after_probe=variant != "probe_free")
    return env.finish(d, choice)


def p_conf_escalation(env: SimEnv, tau: float):
    """Conventional adaptive inference: more compute on the same evidence when the cheap answer is unsure."""
    d0 = env.call("none", probe=True)
    p = env.ctx.est.stage1.p_pick("none", env.x(), d0["signal"]) if d0["action"] == "pick" else 0.0
    if d0["action"] != "pick" or p < tau:
        return env.finish(env.call("think_sample"), "think_sample")
    return env.finish(d0, "none")


def p_disagreement_look(env: SimEnv):
    """Active-perception baseline: three samples; look again if they disagree."""
    d = env.call("vote3")
    if d["n_distinct"] > 1:
        env.look()
        return env.finish(env.call("look"), "look")
    return env.finish(d, "vote3")


def p_motion_heuristic(env: SimEnv):
    """Fast answer whenever any tag moves; otherwise look and reason."""
    if env.any_motion():
        return env.finish(env.call("none"), "none")
    env.look()
    return env.finish(env.call("look_think"), "look_think")


RULE_GRID = dict(theta=(0.5, 1.0, 2.0), stale_max=(30.0, float("inf")), look=("look", "look_sample", "look_think"))


def p_rule_perception(env: SimEnv, theta=1.0, stale_max=30.0, look="look"):
    """Probe-free perception rule (reviewer baseline), parameters selected on validation (RULE_GRID):
    frame age > stale_max -> abstain; no tags, or not exactly one candidate whose detector score for the
    instruction's phrase is >= theta x the detector threshold -> `look` (look / look+sample / look+think);
    otherwise answer directly. Same final-action step as every policy."""
    from .detector import candidate_set
    f = env.env_feats()
    if f["memory_age"] > stale_max:
        env.trace.append(dict(step="allocate", variant="rule", choice="abstain"))
        return env.finish(None, "abstain")
    cands = candidate_set(env.det_scores or {}, theta * env.ctx.det_threshold)
    choice = look if (f["n_tags"] == 0 or len(cands) != 1) else "none"
    env.trace.append(dict(step="allocate", variant="rule", choice=choice, n_cand=len(cands)))
    return env.finish(run_intervention(env, choice, after_probe=False), choice)


def rule_name(theta, stale_max, look):
    return f"rule|{theta}|{stale_max}|{look}"


def rule_policies():
    import itertools
    return {rule_name(t, s, l): (lambda t, s, l: (lambda env: p_rule_perception(env, t, s, l)))(t, s, l)
            for t, s, l in itertools.product(*RULE_GRID.values())}


def latency_adjust(env: SimEnv, values: dict, after_probe: bool):
    """E1 latency, fair baselines (v8.6): when the slow-down kappa is declared, a learned policy's predicted
    utility of intervention a is lowered by the extra expected time cost lam_t (kappa - 1) E[latency_a],
    using the same calibration latency samples the allocator uses. The learned structure is unchanged."""
    ctx = env.ctx
    if not getattr(ctx, "latency_aware", False) or float(ctx.kappa) == 1.0:
        return values
    est = ctx.est
    out = dict(values)
    for a in INTERVENTIONS:
        if a not in out or (a == "none" and after_probe):
            continue
        out[a] -= ctx.lam_t * (float(ctx.kappa) - 1.0) * float(np.mean(est.latency.get(a, [1.0])))
    return out


def p_learned_pf(env: SimEnv, learner):
    """Probe-free learned allocator: same perception features and overhead as the probe-free allocator
    (no initial model call); predicted realized utility per intervention, abstain valued as in the allocator."""
    x = env.x(probe=False)
    values = latency_adjust(env, {a: learner.predict(a, x, env) for a in INTERVENTIONS}, after_probe=False)
    values["abstain"] = env.ctx.est.stage1_probe_free.psi_x(x)
    choice = max(values, key=values.get)
    env.trace.append(dict(step="allocate", variant=learner.name, choice=choice,
                          values={k: round(v, 3) for k, v in values.items()}))
    if choice == "abstain":
        return env.finish(None, "abstain")
    return env.finish(run_intervention(env, choice, after_probe=False), choice)


def p_learned(env: SimEnv, learner):
    """Table or tree allocator: predicted realized utility per intervention from x."""
    env.call("none", probe=True)
    x = env.x()
    values = latency_adjust(env, {a: learner.predict(a, x, env) for a in INTERVENTIONS}, after_probe=True)
    values["abstain"] = env.ctx.est.stage1.psi_x(x)
    choice = max(values, key=values.get)
    env.trace.append(dict(step="allocate", variant=learner.name, choice=choice,
                          values={k: round(v, 3) for k, v in values.items()}))
    if choice == "abstain":
        return env.finish(None, "abstain")
    return env.finish(run_intervention(env, choice, after_probe=True), choice)


class TableAllocator:
    """Average realized utility per discrete signature with a fixed back-off hierarchy (paper Sec. V-H)."""
    name = "table"
    LEVELS = (lambda s: s, lambda s: (s[0], s[1], "*", s[3], s[4]), lambda s: (s[0], "*", "*", s[3], s[4]),
              lambda s: ("*", "*", "*", s[3], s[4]), lambda s: ("*",) * 5)

    def __init__(self, m=6):
        self.m, self.stats, self.coverage = m, {}, {}

    @staticmethod
    def signature(cheap, env_feats):
        c = cheap["verbal_conf"]
        return (cheap["evidence"], cheap["action"], "low" if c < 0.6 else "mid" if c < 0.85 else "high",
                env_feats["memory_age"] > 10, env_feats["max_cand_speed"] > MOVING_THRESHOLD)

    def fit(self, rows):
        """rows: dict(signature, intervention, utility)."""
        for r in rows:
            for lv in self.LEVELS:
                self.stats.setdefault(lv(r["signature"]), {}).setdefault(r["intervention"], []).append(r["utility"])
        return self

    def predict(self, a, x, env):
        sig = self.signature(env.cheap, env.env_feats())
        for i, lv in enumerate(self.LEVELS):
            st = self.stats.get(lv(sig))
            if st and all(len(st.get(b, [])) >= self.m for b in INTERVENTIONS):
                self.coverage[i] = self.coverage.get(i, 0) + 1
                return float(np.mean(st[a]))
        return -1e9 if a != "none" else 0.0


class TreeAllocator:
    name = "tree"

    def __init__(self, depth=3, name="tree"):
        self.depth, self.models, self.name = depth, {}, name

    def fit(self, rows):
        from sklearn.tree import DecisionTreeRegressor
        by = {}
        for r in rows:
            by.setdefault(r["intervention"], []).append(r)
        for a, rs in by.items():
            self.models[a] = DecisionTreeRegressor(max_depth=self.depth, min_samples_leaf=5).fit(
                [r["x"] for r in rs], [r["utility"] for r in rs])
        return self

    def predict(self, a, x, env):
        m = self.models.get(a)
        return float(m.predict([x])[0]) if m is not None else -1e9


def all_policies(tau_esc=0.7, tau_budget=0.7, table=None, tree=None, tree_pf=None, extras=False):
    """name -> callable(env) -> Result."""
    P = {f"fixed_{a}": (lambda a: (lambda env: p_fixed(env, a)))(a) for a in INTERVENTIONS}
    P.update({"conf_escalation": lambda env: p_conf_escalation(env, tau_esc),
              "budget_matched_escalation": lambda env: p_conf_escalation(env, tau_budget),
              "disagreement_look": p_disagreement_look,
              "motion_heuristic": p_motion_heuristic})
    for v in VARIANTS:
        P["allocator" if v == "full" else f"allocator_{v}"] = (lambda v: (lambda env: p_allocator(env, v)))(v)
    if table is not None:
        P["allocator_table"] = lambda env: p_learned(env, table)
    if tree is not None:
        P["allocator_tree"] = lambda env: p_learned(env, tree)
    if extras:                                            # v8.4 baselines; not part of the main stages
        P.update(rule_policies())
        if tree_pf is not None:
            P["allocator_tree_pf"] = lambda env: p_learned_pf(env, tree_pf)
    return P
