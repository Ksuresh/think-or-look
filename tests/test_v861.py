"""v8.6.1 (reviewer clarifications before the E1-E3 smoke test): executor workspace, oracle = executor truth."""
import numpy as np
from pathlib import Path
import pytest

from tol.envb import ENVB_FAMILIES
from tol.oracle import tag_validity, target_graspable
from tol.scenarios import SCENARIO_ORDER, make_episode
from tol.world import ObsFrame, execute, in_workspace

TIMES = (0.0, 2.0, 5.0, 8.0, 12.0, 17.0, 25.0, 35.0)


def _target(ep):
    return next(o for o in ep.spec.objects if o.oid == ep.target)


def _frame(ep, o, t=0.0):
    return ObsFrame(cam="top", t=t, memory=False, path="", raw_path="", tags={1: tuple(o.xy_at(t))},
                    tag_px={}, tag_truth={1: o.oid})


@pytest.mark.parametrize("fam", SCENARIO_ORDER + ENVB_FAMILIES)
@pytest.mark.parametrize("speed", [1.0, 2.0])
def test_oracle_validity_equals_executor(fam, speed):
    """Oracle validity of the target's tag == the executor's success for a grasp at that tag's position,
    at every tested time, in every family (smoke seeds only)."""
    n = 0
    for seed in range(110, 120):
        ep = make_episode(fam, seed, speed_scale=speed)
        if ep.target is None:
            continue
        o = _target(ep)
        if not o.physical:
            continue
        fr = _frame(ep, o)
        for t in TIMES:
            ok = execute(ep, "pick", fr.tags[1], t)["success"]
            assert tag_validity(ep, fr, 1, [t]) == float(ok), (fam, seed, t)
            assert target_graspable(ep, t) == execute(ep, "pick", tuple(o.xy_at(t)), t)["success"]
            n += 1
    assert n > 0


def test_executor_refuses_off_table_target():
    """A belt target that has slid off the table is out of reach even if the grasp lands on it."""
    for seed in range(110, 200):
        ep = make_episode("S5", seed, speed_scale=2.0)
        o = _target(ep)
        ts = [t for t in np.arange(0, 120, 0.5) if not in_workspace(ep, o, t)]
        if not ts:
            continue
        t = float(ts[0]) + 0.5
        r = execute(ep, "pick", tuple(o.xy_at(t)), t)
        assert r["outcome"] in ("out_of_reach", "miss") and not r["success"]
        assert target_graspable(ep, t) is False
        assert target_graspable(ep, 0.0) is True
        return
    pytest.skip("no S5 target leaves the table within 120 s")


def test_static_targets_reachable_at_start():
    """The workspace check changes no static episode: every target starts fully on the table."""
    for fam in SCENARIO_ORDER + ENVB_FAMILIES:
        for seed in range(0, 120):
            ep = make_episode(fam, seed)
            if ep.target is not None:
                assert in_workspace(ep, _target(ep), 0.0), (fam, seed)


def test_unreachable_target_is_task_failure_not_time_penalty():
    """v8.6.2 (reviewer): a target that left the workspace before the action is a task failure. A pick is a
    wrong action (penalised); an abstention is safe but earns nothing; only a correct abstention on an abstain
    episode earns credit, and it is a different outcome from task success."""
    from types import SimpleNamespace
    from tol.env import SimEnv
    ep = None
    for seed in range(110, 200):
        e = make_episode("S5", seed, speed_scale=2.0)
        o = _target(e)
        ts = [t for t in np.arange(0, 120, 0.5) if not in_workspace(e, o, t)]
        if ts:
            ep, t = e, float(ts[0]) + 1.0
            break
    assert ep is not None
    stub = SimpleNamespace(ctx=SimpleNamespace(lam_w=1.0, lam_t=0.01, lam_c=0.0), clock=t,
                           ledger=dict(ktokens=0.0, calls=0), trace=[], validity_log=[], validity_eval=[],
                           _graspable_exec=False, _log_validity=lambda: None)
    u = lambda res: SimEnv._result(stub, res, True, "x")
    pick = u(execute(ep, "pick", tuple(o.xy_at(t)), t))
    assert pick.outcome == "out_of_reach" and not pick.success and pick.wrong
    assert pick.utility == pytest.approx(-1.0 - 0.01 * (t + 0.5))
    stale = u(execute(ep, "pick", tuple(o.xy_at(0.0)), t))
    assert not stale.success and stale.wrong and stale.utility < 0
    ab = u(execute(ep, "abstain", None, t))
    assert ab.outcome == "unneeded_abstain" and not ab.success and ab.abstained and not ab.wrong
    assert ab.utility == pytest.approx(-0.01 * (t + 0.5))                         # no credit, no penalty
    ok = u(execute(ep, "pick", tuple(o.xy_at(0.5)), 0.5))
    assert ok.success and not ok.abstained and ok.utility > 0.9                  # task success, for contrast
    ab_ep = next(e for e in (make_episode("S6", s) for s in range(110, 140)) if e.correct_action == "abstain")
    ca = u(execute(ab_ep, "abstain", None, t))
    assert ca.success and ca.abstained and ca.outcome == "correct_abstain"      # distinct from task success


@pytest.mark.parametrize("fam", SCENARIO_ORDER + ENVB_FAMILIES)
def test_lands_many_equals_lands_on(fam):
    """v8.6.3: the vectorised oracle landing check returns exactly the per-time result, for every object as the
    tagged one, grasps at every object's position (and jittered near tolerance boundaries), many times."""
    from tol.oracle import lands_many, lands_on
    rng = np.random.default_rng(7)
    ts = np.concatenate([np.linspace(0, 40, 81), rng.uniform(0, 40, 40)])
    n = 0
    for seed in range(110, 116):
        for speed in (1.0, 2.0):
            ep = make_episode(fam, seed, speed_scale=speed)
            for o in ep.spec.objects:
                for q in ep.spec.objects:
                    for t_anchor in (0.0, 3.0):
                        base = np.asarray(q.xy_at(t_anchor), float)
                        for jit in (np.zeros(2), rng.normal(0, 0.01, 2), rng.normal(0, 0.03, 2)):
                            xy = base + jit
                            fast = lands_many(ep, o, xy, ts)
                            slow = np.array([lands_on(ep, o, xy, float(t)) for t in ts])
                            assert np.array_equal(fast, slow), (fam, seed, o.oid, q.oid)
                            n += 1
    assert n > 0



def test_simulated_clock_independent_of_detector_wall_time(tmp_path, monkeypatch):
    """v8.6.4: with the fixed detector latency, the measured detector wall time (machine load) cannot change the
    simulated clock, any decision or any outcome, for every confirm policy (incl. E3 variants). Model-call
    latency already comes from the fitted latency model."""
    import sys
    sys.path.insert(0, str(Path(__file__).parent))
    from test_e123 import _cond_cfg, _frozen_mock, _manifest
    import tol.env as envmod
    from tol import pipeline as P
    from tol.env import SimEnv
    base = _frozen_mock(tmp_path, "A")
    man = _manifest(tmp_path, "A", base["out"])
    _, cfg = _cond_cfg(tmp_path, "A", "nominal", base, man)
    cfg = dict(cfg, detector_latency_s=0.247)
    real = envmod.tag_scores
    runs = {}
    for wall in (0.05, 25.0):
        monkeypatch.setattr(envmod, "tag_scores", lambda d, ep, fr, ph, _w=wall: (real(d, ep, fr, ph)[0], _w))
        ctx = P.build_ctx(cfg, "mockA", P.perturbed(cfg), final_mode="full")
        pols = P.confirm_policies(cfg, "mockA", ctx)
        res = {}
        for f in ("S3", "S5", "S9"):
            ep = make_episode(f, 111)
            for name, (fn, c) in pols.items():
                r = fn(SimEnv(ep, c))
                assert r.ledger["detector_s"] == 0.247 and r.ledger["detector_wall_s"] == wall
                res[(f, name)] = (r.utility, r.decision_time, r.outcome, r.intervention,
                                  [s.get("intervention", "look") for s in r.trace if s.get("step") in ("call", "look")])
        runs[wall] = res
    assert runs[0.05] == runs[25.0]
