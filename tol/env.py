"""Live simulation environment shared by every policy (paper Sec. IV-C, V-F, V-G).

A SimEnv holds one episode's clock, the frames acquired so far, the perception front-end (two overhead
frames for motion, detector candidates), a cost ledger, and the final-action step (Prop. 5) that every
policy uses. Model calls go through a cached backend; the clock advances by the latency model.
"""
from __future__ import annotations

from dataclasses import dataclass, field
import hashlib
import json

import numpy as np

from .agent import InferenceConfig, decide
from .detector import candidate_set, tag_scores
from .estimators import SPEC, features
from .validity import rho_geo, rho_geo_deterministic
from .world import (DT_F, T_LOOK, T_RC, execute, identified, initial_frames, look_frame, motion_estimates,
                    rc_frame)

DECODING = {"greedy": (1, 0.0), "stoch1": (1, 0.7), "vote5": (5, 0.7), "vote3": (3, 0.7)}
MOVING_THRESHOLD = 0.002   # m/s


@dataclass
class Ctx:
    model: str
    backends: dict                 # reasoning -> backend (cached)
    model_ids: dict                # reasoning -> served model id (latency model key)
    max_tokens: dict
    perception: object
    cache_dir: object
    detector: object
    det_threshold: float = 0.10
    latency: object = None         # LatencyModel or None (then wall-clock latency is used)
    kappa: float = 1.0
    est: object = None             # Estimators (None during calibration collection)
    delta: float = 0.0             # allocator tie-break margin (selected on validation)
    stage1_override: object = None # out-of-fold Stage1 for stage-3 evaluation
    lam_w: float = 1.0
    lam_t: float = 0.01            # per second
    lam_c: float = 0.0             # per 1k tokens
    final_mode: str = "full"       # full | no_rc | raw
    validity_mode: str = "prob"    # prob | det | none (every tag treated as valid) | oracle (simulator truth, E3 diagnostic)
    detector_latency_s: float | None = None  # v8.6.4: fixed simulated detector latency (None = measured wall time)
    final_validity_mode: str | None = None  # v8.6.1 E3 decomposition: validity mode of the final-action step only
                                            # (None = same as validity_mode); planning keeps validity_mode
    declare_kappa: bool = False    # E1 latency: the allocator's latency samples are scaled by kappa (declared latency)
    latency_aware: bool = False    # E1 latency, fair baselines: learned trees subtract the extra expected latency cost
    grasp_r: float = 0.03          # validity tolerance r (ENV-B: larger objects, surface grasp points)
    final_gate: str | None = None  # v8.7.0 E4: "always_rc" = re-localize at every final step with a pick and a
                                   # visible tag (post-re-localization check unchanged); None = registered gate


@dataclass
class Result:
    success: bool
    wrong: bool
    abstained: bool
    outcome: str
    decision_time: float
    ktokens: float
    calls: int
    utility: float
    ledger: dict
    trace: list = field(default_factory=list)
    validity_log: list = field(default_factory=list)
    raw_identified: bool | None = None
    intervention: str | None = None
    validity_eval: list = field(default_factory=list)   # v8.6 E3-A: every final-step validity prediction + truth
    target_graspable_exec: bool | None = None           # v8.6.1 post-decision log: target pickable when acting
    planning: dict | None = None                        # v8.7.0 E4: upstream trajectory up to the final step


def _shelf_dist(ep, xy):
    if not ep.spec.shelves:
        return 0.5
    d = []
    for sh in ep.spec.shelves:
        dx = max(abs(xy[0] - sh.center[0]) - sh.half[0], 0.0)
        dy = max(abs(xy[1] - sh.center[1]) - sh.half[1], 0.0)
        d.append(float(np.hypot(dx, dy)))
    return min(d)


class SimEnv:
    def __init__(self, ep, ctx: Ctx, stage1_override=None):
        self.ep, self.ctx = ep, ctx
        self.stage1_override = stage1_override
        self.clock, self.trace, self.validity_log = 0.0, [], []
        self._vlog_pending, self.validity_eval = [], []
        self.call_keys, self._pre_final = [], None          # v8.7.0 E4 logging only (no policy reads them)
        self.oracle_calls = 0                               # v8.7.0 E4: decision-time oracle queries (audit count)
        self._finishing, self._graspable_exec = False, None
        self.ledger = dict(frontend_s=DT_F, detector_s=0.0, probe_s=0.0, intervention_s=0.0, look_s=0.0,
                           rc_s=0.0, allocator_s=0.0, ktokens=0.0, calls=0, wall_s=0.0, cache_hits=0,
                           parse_fail=0)
        self.f_prev, self.f0 = initial_frames(ep, ctx.perception, ctx.cache_dir)
        self.frames = [self.f0]
        sig = ctx.est.sigma if ctx.est is not None else ctx.perception.cfg.sigma_loc
        self.sigma = sig
        self.motion = motion_estimates(self.f_prev, self.f0, sig)
        scores, secs = tag_scores(ctx.detector, ep, self.f0, ep.phrase)
        self.det_scores = scores
        self.candidates = candidate_set(scores, ctx.det_threshold)
        # v8.6.4: the simulated clock must not depend on machine load. Model-call latency already comes from the
        # fitted latency model; the detector's measured wall time (load-dependent) is replaced by a fixed value,
        # the v8.5 median (protocol/detector_latency.json). The measured time is kept for disclosure only.
        used = float(ctx.detector_latency_s) if ctx.detector_latency_s is not None else secs
        self.clock += used
        self.ledger["detector_s"] = used
        self.ledger["detector_wall_s"] = secs
        self.cheap = None

    # ---------------------------------------------------------- run-time signals
    def speed(self, k):
        m = self.motion.get(k)
        return (float(np.linalg.norm(m["v"])), m["sd"]) if m else (0.0, np.sqrt(2) * self.sigma / DT_F)

    def env_feats(self):
        pool = self.candidates or sorted(self.f0.tags)
        sp = [self.speed(k) for k in pool] or [(0.0, 0.0)]
        mx = max(sp, key=lambda t: t[0])
        return dict(memory_age=60.0 if self.f0.memory else 0.0, n_candidates=len(self.candidates),
                    n_tags=len(self.f0.tags), max_cand_speed=mx[0], max_cand_speed_sd=mx[1])

    def any_motion(self):
        return any(self.speed(k)[0] > MOVING_THRESHOLD for k in self.f0.tags)

    def x(self, use_evidence=True, probe=True):
        c = None
        if probe and self.cheap is not None:
            c = dict(self.cheap, chosen_speed=self.speed(self.cheap["target"])[0] if self.cheap["target"] else 0.0)
        return features(c, self.env_feats(), use_evidence=use_evidence, probe=probe and c is not None)

    # ---------------------------------------------------------- actions
    def call(self, intervention: str, repeat: int = 0, probe: bool = False) -> dict:
        _, reasoning, decoding = SPEC[intervention]
        return self.call_cfg(reasoning, decoding, repeat=repeat, probe=probe, label=intervention)

    def call_cfg(self, reasoning: str, decoding: str, repeat: int = 0, probe: bool = False, label: str = "") -> dict:
        intervention = label or f"{reasoning}|{decoding}"
        n, T = DECODING[decoding]
        cfg = InferenceConfig(self.ctx.model, reasoning, decoding, n, T, "multi" if len(self.frames) > 1 else "single")
        out = decide(self.ctx.backends[reasoning], self.ep, self.frames, cfg, self.ctx.max_tokens[reasoning], repeat)
        raw = out["raw"]
        self.call_keys.append(raw.get("cache_key"))        # v8.7.0 E4 identical-evidence check (logging only)
        pt, ct = raw.get("prompt_tokens"), raw.get("completion_tokens")
        per_sample = (ct / n) if ct else None
        if self.ctx.latency is not None:
            lat = self.ctx.latency.predict(self.ctx.model_ids[reasoning], pt, per_sample, fallback=raw["latency_s"])
        else:
            lat = raw["latency_s"]
        lat *= self.ctx.kappa
        self.clock += lat
        kt = ((pt or 0) + (ct or 0)) / 1000.0
        self.ledger["ktokens"] += kt
        self.ledger["calls"] += 1
        self.ledger["parse_fail"] += int(bool(out["decision"].get("parse_fail", False)))
        self.ledger["probe_s" if probe else "intervention_s"] += lat
        if raw.get("cache_hit"):
            self.ledger["cache_hits"] += 1
        else:
            self.ledger["wall_s"] += raw.get("latency_s", 0.0)
        d = dict(out["decision"])
        d["signal"] = d["vote_share"] if n > 1 else d["verbal_conf"]
        d["latency"], d["ktokens"], d["config"] = lat, kt, cfg.key
        d["prompt_tokens"], d["completion_tokens"] = pt, ct
        d["wall_s"], d["cache_hit"] = raw.get("latency_s"), bool(raw.get("cache_hit"))
        d["frame"] = self.frame_for(d["target"])
        d["identified"] = identified(self.ep, d["action"], d["target"], d["frame"])
        d["n_frames"] = len(self.frames)
        self.trace.append(dict(step="call", intervention=intervention, t=round(self.clock, 3), action=d["action"],
                               target=d["target"], signal=d["signal"], evidence=d["evidence"],
                               identified=d["identified"]))
        if probe:
            self.cheap = d
        return d

    def look(self):
        self.clock += T_LOOK
        self.ledger["look_s"] += T_LOOK
        self.frames.append(look_frame(self.ep, self.ctx.perception, self.clock, self.f0, self.ctx.cache_dir))
        self.trace.append(dict(step="look", t=round(self.clock, 3)))

    def frame_for(self, tag):
        for f in reversed(self.frames):
            if tag is not None and tag in f.tags:
                return f
        return None

    # ---------------------------------------------------------- validity
    def rho(self, k, delays, memory_age, frame=None, kind="now", t_fresh=None):
        """Predicted validity of tag k after `delays`. frame/kind/t_fresh only tell the oracle mode when the
        question is asked (kind: now | late | rc | fresh); the prob and det estimators ignore them."""
        mode = self.ctx.validity_mode
        if self._finishing and self.ctx.final_validity_mode:      # v8.6.1 E3 decomposition
            mode = self.ctx.final_validity_mode
        if mode == "none":
            return 1.0
        if mode == "oracle":
            from .oracle import oracle_rho
            self.oracle_calls += 1
            return oracle_rho(self, k, delays, frame=frame, kind=kind, t_fresh=t_fresh)
        return self._rho_model(k, delays, memory_age, mode)

    def _rho_model(self, k, delays, memory_age, mode):
        v = self.motion[k]["v"] if k in self.motion else (0.0, 0.0)
        est = self.ctx.est
        h = est.h if est is not None else 0.0
        if mode == "det":
            return rho_geo_deterministic(v, delays, memory_age)
        prior = getattr(est, "speed_prior", None) if est is not None else None
        return rho_geo(v, self.sigma, delays, memory_age, h, r=self.ctx.grasp_r, prior=prior)

    def eta_features(self, k, frame):
        est_feats = __import__("tol.validity", fromlist=["Detectability"]).Detectability.features
        px = float(frame.tag_vis.get(k, 0)) if frame is not None else 0.0
        xy = frame.tags[k] if frame is not None and k in frame.tags else (0.0, 0.0)
        return est_feats(px, self.speed(k)[0], _shelf_dist(self.ep, xy), self.det_scores.get(k, 0.0))

    def eta(self, k, frame):
        est = self.ctx.est
        if est is None:
            return 0.9
        px = float(frame.tag_vis.get(k, 0)) if frame is not None else 0.0
        sp = self.speed(k)[0]
        xy = frame.tags[k] if frame is not None and k in frame.tags else (0.0, 0.0)
        feats = est.eta.features(px, sp, _shelf_dist(self.ep, xy), self.det_scores.get(k, 0.0))
        return est.eta(feats)

    # ---------------------------------------------------------- final-action step (Prop. 5)
    def finish(self, d, intervention: str) -> Result:
        """Final-action step. With ctx.final_validity_mode set, this step (only) uses that validity mode."""
        self._finishing = True
        try:
            return self._finish(d, intervention)
        finally:
            self._finishing = False

    def _snapshot_upstream(self, d):
        """v8.7.0 E4 (logging only): the trajectory up to the final-action step. Every E4 arm must produce the
        same snapshot for an episode; the integrity check compares their hashes."""
        fr = d.get("frame") if d is not None else None
        snap = dict(call_keys=list(self.call_keys),
                    steps=[{k2: v for k2, v in st.items()} for st in self.trace],
                    clock=round(self.clock, 6), ktokens=round(self.ledger["ktokens"], 6),
                    action=d.get("action") if d is not None else None,
                    target=d.get("target") if d is not None else None,
                    frame=None if fr is None else dict(cam=fr.cam, t=round(fr.t, 6), memory=bool(fr.memory)),
                    frames=[dict(cam=f.cam, t=round(f.t, 6), memory=bool(f.memory)) for f in self.frames],
                    oracle_calls=self.oracle_calls)
        snap["sha256"] = hashlib.sha256(json.dumps(snap, sort_keys=True, default=str).encode()).hexdigest()
        return snap

    def _finish(self, d, intervention: str) -> Result:
        self._pre_final = self._snapshot_upstream(d)
        mode = self.ctx.final_mode
        lw, lt = self.ctx.lam_w, self.ctx.lam_t
        raw_id = d["identified"] if d is not None else None
        if d is None or d["action"] != "pick":
            return self._result(execute(self.ep, "abstain", None, self.clock), raw_id, intervention)
        k, fr = d["target"], d["frame"]
        if fr is None:
            if mode == "raw":
                return self._result(execute(self.ep, "pick", None, self.clock), raw_id, intervention)
            return self._result(execute(self.ep, "abstain", None, self.clock), raw_id, intervention)
        if mode == "raw":
            res = execute(self.ep, "pick", fr.tags[k], self.clock)
            return self._result(res, raw_id, intervention)
        est = self.ctx.est
        s1 = self.stage1_override or est.stage1
        probe = self.cheap is not None
        if not probe:
            s1 = est.stage1_probe_free
        x = self.x(probe=probe)
        p = s1.p_pick(intervention, x, d["signal"])
        psi = s1.psi_x(x)
        M = 60.0 if fr.memory else 0.0
        dnow = max(self.clock - max(fr.t, 0.0), 0.0)
        r_now = self.rho(k, [dnow], M, frame=fr, kind="now")
        r_rc = (1 - est.eps) * self.rho(k, [T_RC], M, frame=fr, kind="rc")      # A9: rc cannot undo memory staleness
        r_late = self.rho(k, [dnow + T_RC], M, frame=fr, kind="late")
        eta = self.eta(k, fr)

        def g(r):
            return (1 + lw) * p * r - lw
        u_act, u_abs = g(r_now), psi
        u_rc = eta * max(g(r_rc), psi) + (1 - eta) * max(g(r_late), psi) - lt * T_RC
        opts = {"act": u_act, "abstain": u_abs}
        if mode == "full":
            opts["rc"] = u_rc
        choice = max(opts, key=opts.get)
        if self.ctx.final_gate == "always_rc" and mode == "full":      # v8.7.0 E4 comparator arm
            choice = "rc"
        gate = dict(final_gate=self.ctx.final_gate, mode_used=(self.ctx.final_validity_mode or self.ctx.validity_mode),
                    p=float(p), psi=float(psi), eta=float(eta), eps=float(est.eps), lam_w=lw, lam_t=lt, T_RC=T_RC,
                    r_now=float(r_now), r_rc=float(r_rc), r_late=float(r_late),
                    u={k2: float(v) for k2, v in opts.items()}, u_rc_registered=float(u_rc),
                    clock=float(self.clock), dnow=float(dnow), ktokens=float(self.ledger["ktokens"]))
        for m_ in ("prob", "det"):                         # both estimators at this decision (pure functions)
            gate[f"{m_}_r_now"] = float(self._rho_model(k, [dnow], M, m_))
            gate[f"{m_}_r_rc"] = float((1 - est.eps) * self._rho_model(k, [T_RC], M, m_))
            gate[f"{m_}_r_late"] = float(self._rho_model(k, [dnow + T_RC], M, m_))
        rho_rc_geo = self.rho(k, [T_RC], M, frame=fr, kind="rc")
        eps_star = 1.0 - (r_now / rho_rc_geo) if rho_rc_geo > 0 else 0.0     # Prop. 4 break-even
        self.trace.append(dict(step="final", choice=choice, p=round(p, 3), psi=round(psi, 3), eta=round(eta, 3),
                               r_now=round(r_now, 4), r_rc=round(r_rc, 4), eps=round(est.eps, 4),
                               eps_star=round(eps_star, 4), u={k2: round(v, 3) for k2, v in opts.items()}))
        # E3-A: queue this decision's act-now validity question; its truth is computed only in _result,
        # after the episode's last decision (tests/test_leakage.py)
        self._vlog_pending.append(dict(k=k, frame=fr, dnow=dnow, M=M, choice=choice, raw_identified=raw_id,
                                       pred_used=r_now, mode_used=(self.ctx.final_validity_mode or self.ctx.validity_mode),
                                       gate=gate))
        if choice == "abstain":
            return self._result(execute(self.ep, "abstain", None, self.clock), raw_id, intervention)
        grasp_frame, pred = fr, r_now
        if choice == "rc":
            self.clock += T_RC
            self.ledger["rc_s"] += T_RC
            cam = fr.cam if not fr.memory else "side"
            rcf = rc_frame(self.ep, self.ctx.perception, cam, self.clock, fr, self.ctx.cache_dir)
            self.frames.append(rcf)
            if k in rcf.tags:
                pred = (1 - est.eps) * self.rho(k, [0.0], M, frame=fr, kind="rc")
                gate.update(rc_reobserved=True, rc_pred=float(pred), rc_abstain=bool(g(pred) < psi))
                if g(pred) < psi:
                    return self._result(execute(self.ep, "abstain", None, self.clock), raw_id, intervention)
                grasp_frame = rcf
            else:
                pred = self.rho(k, [dnow + T_RC], M, frame=fr, kind="late")
                gate.update(rc_reobserved=False, rc_pred=float(pred), rc_abstain=bool(g(pred) < psi))
                if g(pred) < psi:
                    return self._result(execute(self.ep, "abstain", None, self.clock), raw_id, intervention)
        res = execute(self.ep, "pick", grasp_frame.tags[k], self.clock)
        if raw_id:
            self._log_executed(k, grasp_frame, fr, M, pred, res)
        return self._result(res, raw_id, intervention)

    def _log_executed(self, k, grasp_frame, fr, M, pred, res):
        """v8.5 validity log of executed correct picks (H4); logging only, after the episode's last decision."""
        det = rho_geo_deterministic(self.motion[k]["v"] if k in self.motion else (0, 0),
                                    [max(self.clock - max(grasp_frame.t, 0.0), 0.0)], M if grasp_frame is fr else 0.0)
        from .oracle import tag_validity          # _log_executed: post-decision logger (tests/test_leakage.py)
        truth = tag_validity(self.ep, grasp_frame, k, [max(self.clock - max(grasp_frame.t, 0.0), 0.0)])
        self.validity_log.append(dict(pred_prob=pred, pred_det=det, valid=bool(res["success"]),
                                      moving=self.ep.target_speed > 0, scenario=self.ep.scenario,
                                      oracle_truth=float(truth), outcome=res["outcome"],
                                      grasp_tag_is_target=grasp_frame.tag_truth.get(k) == self.ep.target))

    def _log_validity(self):
        """E3-A (post-decision only): for each final-step validity question, the probabilistic and
        deterministic predictions and the simulator truth. Runs when the episode's result is formed, after
        every decision; writes only validity_eval, which no policy reads."""
        from .oracle import F0_HORIZONS, tag_validity, target_graspable
        # (a) intervention-independent population: every tag of the initial decision frame f0, at fixed
        #     horizons after f0. Every episode contributes, whatever the policy then does.
        f0 = self.f0
        M0 = 60.0 if f0.memory else 0.0
        for k in sorted(f0.tags):
            for hz in F0_HORIZONS:
                self.validity_eval.append(dict(
                    question="f0_horizon", horizon=hz, tag=k,
                    pred_prob=float(self._rho_model(k, [hz], M0, "prob")),
                    pred_det=float(self._rho_model(k, [hz], M0, "det")),
                    truth=float(tag_validity(self.ep, f0, k, [hz])), memory=bool(f0.memory),
                    moving=bool(self.ep.target_speed > 0),
                    tag_moving=bool(k in self.motion and max(map(abs, self.motion[k]["v"])) > MOVING_THRESHOLD),
                    scenario=self.ep.scenario, validity_mode=self.ctx.validity_mode))
        # (b) E1 timing decomposition: could the target still be picked when this policy acted?
        self._graspable_exec = target_graspable(self.ep, self.clock)
        # (c) conditional population: the act-now question of each final step the policy reached
        for q in self._vlog_pending:
            k, fr, dnow, M = q["k"], q["frame"], q["dnow"], q["M"]
            self.validity_eval.append(dict(
                question="act_now", pred_prob=float(self._rho_model(k, [dnow], M, "prob")),
                pred_det=float(self._rho_model(k, [dnow], M, "det")),
                truth=float(tag_validity(self.ep, fr, k, [dnow])), memory=bool(fr.memory),
                moving=bool(self.ep.target_speed > 0), scenario=self.ep.scenario, choice=q["choice"],
                tag_moving=bool(k in self.motion and max(map(abs, self.motion[k]["v"])) > MOVING_THRESHOLD),
                raw_identified=q["raw_identified"], validity_mode=self.ctx.validity_mode,
                pred_used=float(q["pred_used"]), mode_used=q["mode_used"],
                gate=q.get("gate"), branches=self._counterfactual_branches(q)))
        self._vlog_pending = []

    def _utility_at(self, res, clock, ktokens):
        lw, lt, lc = self.ctx.lam_w, self.ctx.lam_t, self.ctx.lam_c
        G = res["success"] and not res["abstained"]
        Ap = res["success"] and res["abstained"]
        return float(G) + float(Ap) - lw * float(res["wrong_action"]) - lt * (clock + DT_F) - lc * ktokens

    def _counterfactual_branches(self, q):
        """v8.7.0 E4 (post-decision logger): outcome and utility of acting now on the decision-frame evidence and
        of abstaining, at the decision clock. Used only for the descriptive offline cost-sensitivity analysis."""
        g = q.get("gate")
        if g is None:
            return None
        c, kt = g["clock"], g["ktokens"]
        act = execute(self.ep, "pick", q["frame"].tags[q["k"]], c)
        abst = execute(self.ep, "abstain", None, c)
        return dict(act=dict(outcome=act["outcome"], success=bool(act["success"]), wrong=bool(act["wrong_action"]),
                             utility=self._utility_at(act, c, kt)),
                    abstain=dict(outcome=abst["outcome"], success=bool(abst["success"]),
                                 utility=self._utility_at(abst, c, kt)))

    def _result(self, res, raw_id, intervention) -> Result:
        self._log_validity()
        pre_final = getattr(self, "_pre_final", None)                    # v8.7.0 logging (absent in scoring stubs)
        if pre_final is not None:
            pre_final["oracle_calls_total"] = self.oracle_calls           # upstream + final step (not in sha256)
        lw, lt, lc = self.ctx.lam_w, self.ctx.lam_t, self.ctx.lam_c
        total_t = self.clock + DT_F
        G = res["success"] and not res["abstained"]
        Ap = res["success"] and res["abstained"]
        u = float(G) + float(Ap) - lw * float(res["wrong_action"]) - lt * total_t - lc * self.ledger["ktokens"]
        return Result(res["success"], res["wrong_action"], res["abstained"], res["outcome"], total_t,
                      self.ledger["ktokens"], self.ledger["calls"], u, dict(self.ledger), self.trace,
                      self.validity_log, raw_id, intervention, list(self.validity_eval), self._graspable_exec,
                      pre_final)
