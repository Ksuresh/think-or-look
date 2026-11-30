"""ENV-B: scenes build, meshes rest on the table, family properties hold, detector perception back-projects."""
import os
os.environ.setdefault("MUJOCO_GL", "egl")
from pathlib import Path

import numpy as np
import pytest

from tol.envb import CATALOG, ENVB_FAMILIES, HELDOUT_SEED, MockBoxDetector, mesh_meta
from tol.scenarios import make_episode
from tol.world import Perception, PerceptionConfig, capture, execute

CACHE = Path("/tmp/tol_test_envb")


def test_catalog_assets_exist():
    for n in CATALOG:
        assert (Path(__file__).resolve().parents[1] / "assets" / "gso" / n / "model.obj").exists()
        lo, hi = mesh_meta()[n]["lo"], mesh_meta()[n]["hi"]
        assert abs(lo[2]) < 1e-6 and abs(lo[0] + hi[0]) < 1e-6      # normalised: on z = 0, centred


@pytest.mark.parametrize("fam", ENVB_FAMILIES)
def test_family_builds_and_target_unique(fam):
    for seed in (0, 7, HELDOUT_SEED + 1):
        ep = make_episode(fam, seed)
        names = [o.name for o in ep.spec.objects]
        t = next(o for o in ep.spec.objects if o.oid == ep.target)
        assert t.name in ep.instruction
        if fam not in ("B2", "B5"):              # look-alike families share the name, by design
            assert names.count(t.name) == 1
        assert len({o.oid for o in ep.spec.objects}) == len(ep.spec.objects)


def test_heldout_categories_only_in_test_seeds():
    for fam in ENVB_FAMILIES:
        for seed in range(0, HELDOUT_SEED, 3):
            ep = make_episode(fam, seed)
            assert all(CATALOG[o.mesh][2] != "heldout" for o in ep.spec.objects)
    heldout = [make_episode("B1", s) for s in range(HELDOUT_SEED + 1, HELDOUT_SEED + 20, 2)]
    assert all(CATALOG[next(o for o in e.spec.objects if o.oid == e.target).mesh][2] == "heldout" for e in heldout)


def test_b3_target_hidden_more_from_head_camera():
    hidden = 0
    for seed in range(6):
        ep = make_episode("B3", seed)
        top = capture(ep, "top", 0.0, CACHE).visible_px.get(ep.target, 0)
        side = capture(ep, "side", 0.0, CACHE).visible_px.get(ep.target, 0)
        assert side > top
        hidden += top < 0.5 * side
    assert hidden >= 5


def test_b4_intruder_at_remembered_place():
    ep = make_episode("B4", 2)
    t = next(o for o in ep.spec.objects if o.oid == ep.target)
    intr = [o for o in ep.spec.objects if o.moved_to is not None and o.oid != t.oid][0]
    assert np.allclose(intr.moved_to, t.pos) and ep.stale_top


def test_detector_perception_backprojects_and_scores():
    perc = Perception(PerceptionConfig(name="det"), CACHE)
    perc.detector = MockBoxDetector(allow_mock=True, p_miss=0.0)
    ep = make_episode("B1", 4)
    of = perc.observe(ep, capture(ep, "top", 0.0, CACHE), "decision")
    errs = [np.hypot(*np.subtract(of.tags[k], of.tag_truth_pos[k])) for k in of.tag_truth]
    assert len(errs) >= len(ep.spec.objects) - 2 and np.median(errs) < 0.05
    k = next(k for k, oid in of.tag_truth.items() if oid == ep.target)
    assert execute(ep, "pick", of.tags[k], 0.1)["success"]
    other = next(k for k, oid in of.tag_truth.items() if oid != ep.target)
    assert not execute(ep, "pick", of.tags[other], 0.1)["success"]


def test_detector_tracking_keeps_identity_across_views():
    perc = Perception(PerceptionConfig(name="det"), CACHE)
    perc.detector = MockBoxDetector(allow_mock=True, p_miss=0.0)
    ok = tot = 0
    for seed in range(4):
        ep = make_episode("B1", seed)
        f0 = perc.observe(ep, capture(ep, "top", 0.0, CACHE), "decision")
        f1 = perc.observe(ep, capture(ep, "side", 2.0, CACHE), "look", prev=f0)
        for k in set(f0.tag_truth) & set(f1.tag_truth):
            tot += 1
            ok += f0.tag_truth[k] == f1.tag_truth[k]
    assert tot > 10 and ok / tot > 0.9


def test_dedup_drops_parts_and_repeats():
    from tol.world import dedup_detections
    big = dict(box=(100, 100, 200, 300), xy=(0.0, 0.0), score=0.6)
    part = dict(box=(110, 120, 190, 180), xy=(0.01, 0.0), score=0.5)        # inside the big box
    repeat = dict(box=(300, 300, 340, 340), xy=(0.02, 0.01), score=0.4)     # elsewhere in image, same place on table
    other = dict(box=(400, 100, 460, 160), xy=(0.30, 0.10), score=0.3)
    kept = dedup_detections([part, other, big, repeat])
    assert [k["score"] for k in kept] == [0.6, 0.3]


def test_belt_tracking_keeps_identity_over_long_decisions():
    """A tag on the conveyor keeps its identity in a re-localization frame taken 8 s later (belt-aware tracker)."""
    perc = Perception(PerceptionConfig(name="det"), CACHE)
    perc.detector = MockBoxDetector(allow_mock=True, p_miss=0.0)
    ok = tot = 0
    for seed in range(6):
        ep = make_episode("B5", seed)
        f0 = perc.observe(ep, capture(ep, "top", 0.0, CACHE), "decision")
        f1 = perc.observe(ep, capture(ep, "top", 8.0, CACHE), "rc", prev=f0)
        k = next((k for k, o in f0.tag_truth.items() if o == ep.target), None)
        if k is None:
            continue
        tot += 1
        ok += f1.tag_truth.get(k) == ep.target
    assert tot >= 5 and ok / tot >= 0.8
