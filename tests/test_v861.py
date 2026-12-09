"""v8.6.1 (reviewer clarifications before the E1-E3 smoke test): executor workspace, oracle = executor truth."""
import numpy as np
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
