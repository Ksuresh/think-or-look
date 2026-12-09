"""Simulator-truth evidence validity (v8.6, E3).

This module is the ONLY place where evidence validity is computed from simulator truth. It is used by
exactly two callers, both enforced by tests/test_leakage.py:

  1. the `oracle` validity mode (SimEnv.rho with ctx.validity_mode == "oracle"): an upper-bound
     diagnostic, never an implementable method;
  2. the post-decision validity log (SimEnv._log_validity), which runs after the episode's last decision
     and writes only to Result.validity_log, read by the analysis, never by a policy.

Validity of a tag k observed in frame F, for a grasp at absolute time t: the object the tag denotes is
still within its grasp tolerance of the position the tag reports. Times follow the convention of the
probabilistic estimator: a delay d is measured from max(F.t, 0) (memory frames carry F.t < 0 and are
read at t = 0).
"""
from __future__ import annotations

import numpy as np

from .world import grasp_tolerance


def _obj(ep, oid):
    for o in ep.spec.objects:
        if o.oid == oid:
            return o
    return None


def tag_validity(ep, frame, k, delays) -> float:
    """Fraction of the grasp times max(frame.t, 0) + d, d in delays, at which tag k of frame is still valid."""
    if frame is None or k not in frame.tags:
        return 0.0
    o = _obj(ep, frame.tag_truth.get(k))
    if o is None:
        return 0.0
    anchor = np.asarray(frame.tags[k], float)
    t0 = max(float(frame.t), 0.0)
    tol = grasp_tolerance(o)
    return float(np.mean([np.linalg.norm(o.xy_at(t0 + float(d)) - anchor) <= tol for d in np.atleast_1d(delays)]))


def fresh_validity(ep, oid, t_frame, delays) -> float:
    """Validity of a view of object oid taken at t_frame (a future look or a re-localization): anchored at
    the object's true position at t_frame, grasped at t_frame + d."""
    o = _obj(ep, oid)
    if o is None:
        return 0.0
    anchor = o.xy_at(float(t_frame))
    tol = grasp_tolerance(o)
    return float(np.mean([np.linalg.norm(o.xy_at(float(t_frame) + float(d)) - anchor) <= tol
                          for d in np.atleast_1d(delays)]))


def oracle_rho(env, k, delays, frame=None, kind="now", t_fresh=None) -> float:
    """Truth counterpart of SimEnv.rho for the oracle mode.

    kind="now"/"late": the grasp uses tag k as observed in `frame` (default: the decision frame f0).
    kind="rc": a re-localization first; it cannot undo a relocation since a memory frame (A9), and a live
               object is re-observed at its true position.
    kind="fresh": a view to be taken at t_fresh (planning for look interventions); k may be None for the
               hypothetical unobserved candidate, which the oracle resolves to the target.
    """
    ep = env.ep
    if kind == "rc_fresh":                       # re-localizing an object seen in a live view: re-observed
        return 1.0
    frame = frame if frame is not None else env.f0
    if kind == "fresh":
        oid = ep.target if k is None else frame.tag_truth.get(k)
        return fresh_validity(ep, oid, t_fresh, delays)
    if kind == "rc":
        if frame.memory:
            # the hand-off from memory succeeds only if the object is still where it was remembered
            return tag_validity(ep, frame, k, [0.0])
        return 1.0
    return tag_validity(ep, frame, k, delays)
