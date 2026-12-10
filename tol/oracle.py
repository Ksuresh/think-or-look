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

from .world import grasp_tolerance, hit_radius, in_workspace


def _obj(ep, oid):
    for o in ep.spec.objects:
        if o.oid == oid:
            return o
    return None


def lands_on(ep, o, xy, t) -> bool:
    """v8.6.1: a grasp at xy at time t lands on object o, scored by the executor's own rules (tol.world.execute):
    o is the nearest object within hit radius, the grasp is within o's grasp tolerance, and o is inside the
    workspace. The object's identity (target or not) does not enter: validity is about the evidence."""
    xy = np.asarray(xy, float)
    hits = [(float(np.linalg.norm(q.xy_at(t) - xy)), q) for q in ep.spec.objects]
    hits = [h for h in hits if h[0] < hit_radius(h[1])]
    if not hits:
        return False
    dist, near = min(hits, key=lambda h: h[0])
    return near is o and dist <= grasp_tolerance(o) and in_workspace(ep, o, t)


def _scene_arrays(ep):
    """Per-episode constants for lands_many (cached on the episode object; the scene never changes)."""
    c = getattr(ep, "_oracle_arrays", None)
    if c is None:
        objs = list(ep.spec.objects)
        base = np.array([np.asarray(q.moved_to if q.moved_to is not None else q.pos, float) for q in objs])
        vel = np.array([np.asarray(q.vel, float) for q in objs])
        hr = np.array([hit_radius(q) for q in objs])
        if getattr(ep.spec, "env", "A") == "B":
            from .envb import TABLE_HALF_B as half_xy
        else:
            from .scenes import TABLE_HALF as half_xy
        c = dict(objs=objs, base=base, vel=vel, hr=hr, half=np.asarray(half_xy, float))
        ep._oracle_arrays = c
    return c


def lands_many(ep, o, xy, ts) -> np.ndarray:
    """v8.6.3 performance: lands_on(ep, o, xy, t) for every t in ts in one array operation. Same rule and
    same arithmetic as lands_on (positions base + t*vel; first object wins ties), so the result is identical
    element for element (tests/test_v861.py::test_lands_many_equals_lands_on)."""
    c = _scene_arrays(ep)
    ts = np.atleast_1d(np.asarray(ts, float))
    xy = np.asarray(xy, float)
    pos = c["base"][None, :, :] + ts[:, None, None] * c["vel"][None, :, :]        # (T, n_obj, 2)
    d = pos - xy[None, None, :]
    dist = np.sqrt(d[..., 0] * d[..., 0] + d[..., 1] * d[..., 1])
    hit = dist < c["hr"][None, :]
    masked = np.where(hit, dist, np.inf)
    near = np.argmin(masked, axis=1)
    any_hit = hit.any(axis=1)
    i = next(j for j, q in enumerate(c["objs"]) if q is o)
    h = o.foot if hasattr(o, "foot") else o.width() / 2
    ox, oy = pos[:, i, 0], pos[:, i, 1]
    in_ws = (np.abs(ox) <= c["half"][0] - h) & (np.abs(oy) <= c["half"][1] - h)
    return any_hit & (near == i) & (dist[:, i] <= grasp_tolerance(o)) & in_ws


def tag_validity(ep, frame, k, delays) -> float:
    """Fraction of the grasp times max(frame.t, 0) + d, d in delays, at which tag k of frame is still valid:
    a grasp at the position the tag reports lands on the object the tag denotes (lands_on)."""
    if frame is None or k not in frame.tags:
        return 0.0
    o = _obj(ep, frame.tag_truth.get(k))
    if o is None:
        return 0.0
    anchor = np.asarray(frame.tags[k], float)
    t0 = max(float(frame.t), 0.0)
    return float(np.mean(lands_many(ep, o, anchor, t0 + np.atleast_1d(np.asarray(delays, float)))))


def fresh_validity(ep, oid, t_frame, delays) -> float:
    """Validity of a view of object oid taken at t_frame (a future look or a re-localization): anchored at
    the object's true position at t_frame, grasped at t_frame + d."""
    o = _obj(ep, oid)
    if o is None:
        return 0.0
    anchor = o.xy_at(float(t_frame))
    return float(np.mean(lands_many(ep, o, anchor, float(t_frame) + np.atleast_1d(np.asarray(delays, float)))))


def target_graspable(ep, t) -> bool | None:
    """v8.6.1 post-decision log (E1 timing decomposition): could ANY policy have picked the target at time t?
    True if a pick at the target's true position at t succeeds under the executor (on the table and within
    reach, nearest object, physical, narrower than the gripper). None when the episode has no target."""
    from .world import execute
    o = _obj(ep, ep.target) if ep.target is not None else None
    if o is None:
        return None
    return bool(execute(ep, "pick", tuple(o.xy_at(float(t))), float(t))["success"])


F0_HORIZONS = (2.0, 5.0, 10.0)   # s after the decision frame: the E3-A population that every episode contributes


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
        # a live object is re-observed at its true position; the grasp then lands if the object is in reach
        o = _obj(ep, frame.tag_truth.get(k))
        if o is None:
            return 0.0
        t = env.clock + float(np.atleast_1d(delays)[0])
        return float(lands_on(ep, o, o.xy_at(t), t))
    return tag_validity(ep, frame, k, delays)
