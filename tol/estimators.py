"""Estimators fitted on the calibration block (paper Sec. V-B..V-D).

Stage 1 (weight-free):  p_a(x, s)  probability that a raw PICK of intervention a is the correct feasible
                        action, from run-time features x and the answer's own confidence signal s (stated
                        confidence for n = 1, vote share for n > 1, isotonic-calibrated first);
                        psi(x)     probability that abstaining is correct.
Stage 2 (weight-free):  per intervention, multinomial logistic regression of the raw output's outcome
                        class {correct_pick, correct_abstain, other_pick, unneeded_abstain} on x.
Also: detectability eta, identity-switch rate per hand-off eps, localization sigma, memory relocation rate
h, latency samples per intervention, calibration distribution of target speeds.
Stage-1 models support K-fold cross-fitting (out-of-fold predictions for stage-3 evaluation).
"""
from __future__ import annotations

import numpy as np
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression

from .validity import Detectability

EVIDENCE = ("sufficient", "missing", "ambiguous", "unknown")
CLASSES = ("correct_pick", "correct_abstain", "other_pick", "unneeded_abstain")
INTERVENTIONS = ("none", "think", "sample", "look", "look_think", "look_sample")
EXTRA = ("think_sample", "vote3")          # used only by baselines
SPEC = {   # intervention -> (look?, reasoning, decoding)
    "none": (False, "direct", "greedy"), "think": (False, "cot", "greedy"), "sample": (False, "direct", "vote5"),
    "look": (True, "direct", "greedy"), "look_think": (True, "cot", "greedy"), "look_sample": (True, "direct", "vote5"),
    "think_sample": (False, "cot", "vote5"), "vote3": (False, "direct", "vote3"),
}


def features(cheap: dict | None, env_feats: dict, use_evidence: bool = True, probe: bool = True) -> list:
    """x: run-time features. cheap = the cheap decision (None for the probe-free allocator)."""
    f = [min(env_feats["memory_age"], 120.0) / 60.0, env_feats["n_candidates"] / 5.0,
         env_feats["max_cand_speed"] * 100.0, env_feats["max_cand_speed_sd"] * 100.0,
         float(env_feats["n_tags"] == 0)]
    if probe and cheap is not None:
        f += [cheap["verbal_conf"], float(cheap["action"] == "abstain"), cheap["chosen_speed"] * 100.0]
        if use_evidence:
            f += [float(cheap["evidence"] == e) for e in EVIDENCE]
    return f


def outcome_class(identified: bool, action: str, correct_action: str) -> str:
    if action == "pick":
        return "correct_pick" if identified else "other_pick"
    return "correct_abstain" if correct_action == "abstain" else "unneeded_abstain"


class _Const:
    def __init__(self, p):
        self.p = p

    def predict_proba(self, X):
        X = np.atleast_2d(X)
        return np.tile([1 - self.p, self.p], (len(X), 1))


def _logit(X, y, C=1.0):
    y = np.asarray(y, int)
    if len(y) == 0:
        return _Const(0.5)
    if len(set(y)) < 2:
        return _Const(float(y.mean()))
    return LogisticRegression(C=C, max_iter=2000).fit(np.asarray(X, float), y)


class Stage1:
    def __init__(self, C=1.0):
        self.C, self.iso, self.p, self.psi = C, {}, {}, None

    def fit(self, rows):
        """rows: dicts with intervention, x, signal, action, identified, correct_action."""
        by = {}
        for r in rows:
            by.setdefault(r["intervention"], []).append(r)
        for a, rs in by.items():
            picks = [r for r in rs if r["action"] == "pick"]
            if len(picks) >= 5 and len({r["identified"] for r in picks}) > 1:
                iso = IsotonicRegression(out_of_bounds="clip", y_min=0, y_max=1)
                iso.fit([r["signal"] for r in picks], [float(r["identified"]) for r in picks])
            else:
                iso = None
            self.iso[a] = iso
            X = [r["x"] + [self._cal(a, r["signal"])] for r in picks]
            self.p[a] = _logit(X, [r["identified"] for r in picks], self.C)
        seen = {}
        for r in rows:                                    # psi: one row per episode
            seen[r["key"]] = r
        self.psi = _logit([r["x"] for r in seen.values()],
                          [r["correct_action"] == "abstain" for r in seen.values()], self.C)
        return self

    def _cal(self, a, s):
        iso = self.iso.get(a)
        return float(iso.predict([s])[0]) if iso is not None else float(s)

    def p_pick(self, a, x, signal):
        m = self.p.get(a)
        if m is None:
            return float(signal)
        return float(m.predict_proba([x + [self._cal(a, signal)]])[0, 1])

    def psi_x(self, x):
        return float(self.psi.predict_proba([x])[0, 1])


class Stage2:
    def __init__(self, C=1.0):
        self.C, self.models = C, {}

    def fit(self, rows):
        by = {}
        for r in rows:
            by.setdefault(r["intervention"], []).append(r)
        for a, rs in by.items():
            y = [CLASSES.index(r["cls"]) for r in rs]
            X = np.asarray([r["x"] for r in rs], float)
            if len(set(y)) < 2:
                self.models[a] = ("const", np.bincount(y, minlength=4) / max(len(y), 1))
            else:
                m = LogisticRegression(C=self.C, max_iter=3000).fit(X, y)
                self.models[a] = ("lr", m)
        return self

    def probs(self, a, x):
        kind, m = self.models.get(a, ("const", np.array([0.25] * 4)))
        if kind == "const":
            p = np.asarray(m, float)
        else:
            p = np.zeros(4)
            p[m.classes_] = m.predict_proba([x])[0]
        q, s, other = p[0], p[1], p[2]
        return dict(q=float(q), s=float(s), pi=float(q + other))


def _memory_key(key: str) -> bool:
    """Episodes whose decision frame is a memory frame (by scenario family)."""
    return key.split("-")[0] in ("S4", "S10", "B4")


class Estimators:
    """Everything the allocator and the final-action step need, fitted on calibration rows."""

    def __init__(self):
        self.stage1 = Stage1()
        self.stage1_probe_free = Stage1()
        self.stage2 = Stage2()
        self.stage2_no_flag = Stage2()
        self.stage2_probe_free = Stage2()
        self.eta = Detectability()
        self.eps, self.sigma, self.h = 0.0, 0.0, 0.0
        self.latency = {}          # intervention -> list of modeled latencies (s)
        self.tokens = {}           # intervention -> mean compute (k tokens)
        self.target_speeds = [0.0]
        self.speed_prior = None    # (support, weights) over all object speeds; None -> flat-prior eq. 6
        self.eta_unobserved = 0.9
        self.keep_choice = {}      # intervention -> P(keeps the cheap decision's tag)

    def fit(self, rows, perception_rows, det_rows):
        """rows: branch outcome rows; perception_rows: per-hand-off/per-tag perception stats;
        det_rows: (features, detected) for detectability."""
        self.stage1.fit(rows)
        self.stage2.fit([dict(r, cls=r["cls"]) for r in rows])
        self.stage2_no_flag.fit([dict(r, x=r["x_noflag"]) for r in rows])
        self.stage2_probe_free.fit([dict(r, x=r["x_pf"]) for r in rows])
        self.stage1_probe_free.fit([dict(r, x=r["x_pf"]) for r in rows])
        for a in set(r["intervention"] for r in rows):
            rs = [r for r in rows if r["intervention"] == a]
            self.latency[a] = [r["latency"] for r in rs] or [1.0]
            self.tokens[a] = float(np.mean([r["ktokens"] for r in rs])) if rs else 0.0
            picks = [r for r in rs if r["action"] == "pick" and r["cheap_action"] == "pick"]
            self.keep_choice[a] = float(np.mean([r["target"] == r["cheap_target"] for r in picks])) if picks else 0.5
        # identity-swap rate eps: continuous-tracking hand-offs only. Hand-offs from a memory frame (S4, S10)
        # change tag identity because objects moved, which is modelled by h, not eps (fix in v4)
        sw = [p for p in perception_rows if p["kind"] == "handoff" and not p.get("memory", _memory_key(p.get("key", "")))]
        self.eps = float(np.mean([p["swapped"] for p in sw])) if sw else 0.0
        err = [p["err"] for p in perception_rows if p["kind"] == "loc"]
        self.sigma = float(np.sqrt(np.mean(np.square(err)) / 2)) if err else 0.0
        mem = [p for p in perception_rows if p["kind"] == "memory"]
        if mem:
            moved = np.mean([p["moved"] for p in mem])
            age = np.mean([p["age"] for p in mem])
            self.h = float(-np.log(max(1 - moved, 1e-3)) / max(age, 1e-6))
        sp = [p["speed"] for p in perception_rows if p["kind"] == "target_speed"]
        self.target_speeds = sp or [0.0]
        osp = [p["speed"] for p in perception_rows if p["kind"] == "obj_speed"]
        from .validity import speed_prior
        self.speed_prior = speed_prior(osp if osp else self.target_speeds)
        if det_rows:
            self.eta.fit([d[0] for d in det_rows], [d[1] for d in det_rows])
            rev = [d[1] for d in det_rows if d[2]]
            self.eta_unobserved = float(np.mean(rev)) if rev else self.eta.prior
        return self


def cross_fit_stage1(rows, k=5, seed=0):
    """Out-of-fold stage-1 models: returns {episode_key: Stage1 fitted without that episode's fold}."""
    keys = sorted({r["key"] for r in rows})
    rng = np.random.default_rng(seed)
    rng.shuffle(keys)
    folds = {kk: i % k for i, kk in enumerate(keys)}
    models = {}
    for f in range(k):
        m = Stage1().fit([r for r in rows if folds[r["key"]] != f])
        for kk in keys:
            if folds[kk] == f:
                models[kk] = m
    return models
