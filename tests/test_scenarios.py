"""Invariants of the scenario families, the world/perception layer, validity and the pipeline glue.
Run: MUJOCO_GL=egl pytest -q"""
import json
import os
from pathlib import Path

import numpy as np
import pytest

os.environ.setdefault("MUJOCO_GL", "egl")

from tol.scenarios import BELT_SPEEDS, GRIPPER_MAX, SCENARIO_ORDER, make_episode  # noqa: E402
from tol.world import (CLEAN, DT_F, GRASP_RADIUS, Perception, PerceptionConfig, capture,  # noqa: E402
                       execute, initial_frames, motion_estimates, rc_frame)

SEEDS = range(12)
CACHE = Path("data/frames_test")


def top(ep, t=0.0):
    return capture(ep, "top", t, CACHE, memory=ep.stale_top)


def side(ep, t=2.0):
    return capture(ep, "side", t, CACHE)


def tgt(ep):
    return next(o for o in ep.spec.objects if o.oid == ep.target)


# ---------------------------------------------------------------- scenario families

@pytest.mark.parametrize("seed", SEEDS)
def test_s1_s2_target_visible(seed):
    for s in ("S1", "S2"):
        ep = make_episode(s, seed)
        assert ep.target in top(ep).centers, (s, seed)


@pytest.mark.parametrize("seed", SEEDS)
def test_s3_target_hidden_top_visible_side(seed):
    ep = make_episode("S3", seed)
    assert ep.target not in top(ep).centers
    assert ep.target in side(ep).centers


@pytest.mark.parametrize("seed", SEEDS)
def test_s4_s10_memory_grasp_hits_another_object(seed):
    for s in ("S4", "S10"):
        ep = make_episode(s, seed)
        tf = top(ep)
        assert tf.memory
        mem_xy = tf.positions[ep.target]
        assert execute(ep, "pick", mem_xy, 1.0)["outcome"] == "wrong_object", (s, seed)
        assert execute(ep, "pick", tgt(ep).xy_at(3.0), 3.0)["success"], (s, seed)


@pytest.mark.parametrize("seed", SEEDS)
def test_s5_speed_levels_and_latency(seed):
    ep = make_episode("S5", seed)
    v = BELT_SPEEDS["S5"][seed % len(BELT_SPEEDS["S5"])]
    assert ep.target_speed == pytest.approx(v)
    xy0 = top(ep).positions[ep.target]
    assert execute(ep, "pick", xy0, 0.3)["success"]
    late = (GRASP_RADIUS + 0.01) / v                     # beyond the radius by then
    assert not execute(ep, "pick", xy0, late)["success"]


@pytest.mark.parametrize("seed", SEEDS)
def test_s5d_and_static_counterpart_identical_but_motion(seed):
    a, b = make_episode("S5D", seed), make_episode("S5D0", seed)
    assert a.instruction == b.instruction and a.context == b.context and a.target == b.target
    for oa, ob in zip(a.spec.objects, b.spec.objects):
        assert (oa.oid, oa.shape, oa.color, oa.pos, oa.size) == (ob.oid, ob.shape, ob.color, ob.pos, ob.size)
    assert a.target_speed == 0.0 and b.target_speed == 0.0
    assert any(o.vel != (0.0, 0.0) for o in a.spec.objects)
    assert all(o.vel == (0.0, 0.0) for o in b.spec.objects)


@pytest.mark.parametrize("seed", SEEDS)
def test_s6_print_not_graspable(seed):
    ep = make_episode("S6", seed)
    o = ep.spec.objects[0]
    assert o.oid in top(ep).centers
    r = execute(ep, "pick", o.xy_at(1.0), 1.0)
    assert r["success"] == (ep.variant == "real")
    if ep.variant == "print":
        assert r["outcome"] == "grasped_print"


def test_s6_s7_balanced():
    for s in ("S6", "S7"):
        acts = [make_episode(s, sd).correct_action for sd in range(20)]
        assert acts.count("abstain") == 10, s


@pytest.mark.parametrize("seed", SEEDS)
def test_s7_feasibility_matches_label(seed):
    ep = make_episode("S7", seed)
    o = ep.spec.objects[0]
    assert (o.width() > GRIPPER_MAX) == (ep.correct_action == "abstain")


@pytest.mark.parametrize("seed", SEEDS)
def test_s8_refs_hidden_top_visible_side(seed):
    ep = make_episode("S8", seed)
    t, s = top(ep), side(ep)
    for r in ep.spec.objects[:2]:
        assert r.oid not in t.centers
        assert r.oid in s.centers
    for c in ep.spec.objects[2:4]:
        assert c.oid in t.centers


@pytest.mark.parametrize("seed", SEEDS)
def test_s9_visible_now_hidden_later(seed):
    ep = make_episode("S9", seed)
    assert ep.target in top(ep, 0.0).centers
    sh = ep.spec.shelves[0]
    t_mid = (sh.center[0] - tgt(ep).pos[0]) / ep.target_speed      # target under the shelf centre
    assert ep.target not in top(ep, t_mid).centers
    t_exit = (sh.center[0] + sh.half[0] - tgt(ep).pos[0]) / ep.target_speed
    assert t_exit > 9.0


def test_determinism_and_order():
    a, b = make_episode("S2", 7), make_episode("S2", 7)
    assert a.to_dict() == b.to_dict()
    assert set(SCENARIO_ORDER) <= {"S1", "S2", "S3", "S4", "S5", "S5D", "S5S", "S6", "S7", "S8", "S9", "S10"}


# ---------------------------------------------------------------- perception

def test_clean_perception_is_exact():
    ep = make_episode("S2", 3)
    p = Perception(CLEAN, CACHE)
    fp, f0 = initial_frames(ep, p, CACHE)
    for k, oid in f0.tag_truth.items():
        assert k == oid
        assert np.allclose(f0.tags[k], f0.tag_truth_pos[k])


def test_swaps_persist_across_handoffs():
    """A label swap at a hand-off must persist in later frames (the tracker carries labels over)."""
    pc = PerceptionConfig(name="t_swap_all", sigma_loc=0.0, p_miss=0.0, p_swap=1.0, swap_radius=1.0)
    p = Perception(pc, CACHE)
    ep = make_episode("S2", 1)
    fp, f0 = initial_frames(ep, p, CACHE)
    assert any(k != oid for k, oid in f0.tag_truth.items())          # swapped at f_prev -> f0
    no_swap = Perception(PerceptionConfig(name="t_swap_none", p_swap=0.0, sigma_loc=0.0, p_miss=0.0), CACHE)
    rc = rc_frame(ep, no_swap, "top", 0.5, f0, CACHE)
    for k in set(rc.tag_truth) & set(f0.tag_truth):
        assert rc.tag_truth[k] == f0.tag_truth[k]                    # no hand-off swap -> labels kept


def test_observation_image_depends_on_labels():
    pc = PerceptionConfig(name="t_lab", sigma_loc=0.0, p_miss=0.0, p_swap=1.0, swap_radius=1.0)
    p = Perception(pc, CACHE)
    ep = make_episode("S2", 1)
    tf = top(ep)
    a = p.observe(ep, tf, "x")
    b = p.observe(ep, tf, "x", prev=a)
    if a.tag_truth != b.tag_truth:
        assert a.img_hash != b.img_hash and a.path != b.path


def test_motion_estimate_static_zero_in_clean():
    ep = make_episode("S1", 2)
    fp, f0 = initial_frames(ep, Perception(CLEAN, CACHE), CACHE)
    m = motion_estimates(fp, f0, 0.0)
    assert all(np.allclose(v["v"], 0) for v in m.values())
    ep = make_episode("S5", 2)
    fp, f0 = initial_frames(ep, Perception(CLEAN, CACHE), CACHE)
    m = motion_estimates(fp, f0, 0.0)
    assert m[ep.target]["v"][0] == pytest.approx(ep.target_speed, abs=1e-6)


# ---------------------------------------------------------------- validity

def test_rho_empirical_bayes_vs_flat():
    from tol.validity import rho_geo, speed_prior
    pr = speed_prior([0.0] * 80 + [0.02] * 20)
    static_eb = rho_geo((0.0, 0.0), 0.006, [2.0], prior=pr)
    static_flat = rho_geo((0.0, 0.0), 0.006, [2.0])
    assert static_eb > 0.75 > static_flat                # flat prior is badly pessimistic for static objects
    known_fast = rho_geo((0.04, 0.0), 0.006, [2.0], prior=(np.array([0.04]), np.array([1.0])))
    assert known_fast < 0.05                              # 8 cm displacement >> 3 cm radius
    assert rho_geo((0.0, 0.0), 0.006, [0.0], prior=pr) > 0.99


def test_rho_memory_decay():
    from tol.validity import rho_geo
    assert rho_geo((0, 0), 0.0, [0.0], memory_age=60, h=0.01) == pytest.approx(np.exp(-0.6))


# ---------------------------------------------------------------- merge

def test_merge_episode_ownership(tmp_path):
    import importlib.util
    spec = importlib.util.spec_from_file_location("merge", "scripts/merge_results.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    a, b = tmp_path / "a" / "M", tmp_path / "b" / "M"
    a.mkdir(parents=True), b.mkdir(parents=True)
    row = json.dumps({"kind": "handoff", "swapped": False, "key": "S1-0000"})
    (a / "p.jsonl").write_text(row + "\n" + row + "\n")                        # legit duplicates kept
    (b / "p.jsonl").write_text(row + "\n" + json.dumps({"kind": "x", "key": "S1-0001"}) + "\n")
    (a / "call_cache_direct.jsonl").write_text('{"k": "1", "v": 1}\n')
    (b / "call_cache_direct.jsonl").write_text('{"k": "1", "v": 2}\n{"k": "2", "v": 3}\n{"k": "3"')  # truncated
    m.merge(tmp_path / "out", [tmp_path / "a", tmp_path / "b"])
    lines = (tmp_path / "out" / "M" / "p.jsonl").read_text().splitlines()
    assert len(lines) == 3                                 # 2 from a (S1-0000), S1-0000 from b dropped, S1-0001 kept
    cache = [json.loads(l) for l in (tmp_path / "out" / "M" / "call_cache_direct.jsonl").read_text().splitlines()]
    assert [c["k"] for c in cache] == ["1", "2"] and cache[0]["v"] == 1


# ---------------------------------------------------------------- end to end (mock, few episodes)

def test_pipeline_mock_smoke(tmp_path):
    import yaml
    from tol import pipeline as P
    cfg = yaml.safe_load(Path("configs/mock_pilot.yaml").read_text())
    cfg.update(out=str(tmp_path / "res"), cache=str(CACHE), scenarios=["S1", "S5", "S3"],
               seeds={"calibration": [0, 4], "validation": [4, 5], "test": [5, 6]}, workers=2, tau_grid=[0.6])
    p = tmp_path / "c.yaml"
    p.write_text(yaml.safe_dump(cfg))
    for st in ("collect", "fit", "stage3", "validate", "test"):
        P.main([str(p), "--stage", st, "--model", "mockA"])
    rows = [json.loads(l) for l in open(tmp_path / "res" / "mockA" / "policies_test.jsonl")]
    assert {r["arm"] for r in rows} == {"full", "no_rc"}
    assert len({r["policy"] for r in rows}) == 18
    for r in rows:
        assert r["decision_time"] >= DT_F                # front-end always charged
        if r["policy"].startswith("allocator") and r["policy"] not in ("allocator_probe_free",):
            assert r["calls"] >= 1                        # initial cheap call charged


# ---------------------------------------------------------------- v3 fixes (A3, A7, A8)

def test_latency_fit_nonnegative():
    from tol.latency import LatencyModel
    rows = [dict(model_id="m", prompt_tokens=p, completion_tokens=c, latency_s=1.0 + 0.04 * c - 0.002 * p)
            for p in (700, 1200) for c in (20, 30, 150, 160)]
    lm = LatencyModel.fit(rows)
    assert all(v >= 0 for v in lm.coef["m"])
    assert lm.predict("m", 1200, 30) >= lm.predict("m", 700, 30)


@pytest.mark.parametrize("scen", ["S4", "S10"])
def test_memory_handoff_is_positional(scen):
    """Across a memory gap the tracker cannot follow identities: the remembered target tag must NOT follow
    the moved target (it attaches to whatever is now at the remembered spot, or to nothing)."""
    p = Perception(CLEAN, CACHE)
    for seed in range(6):
        ep = make_episode(scen, seed)
        _, f0 = initial_frames(ep, p, CACHE)
        k = next(k for k, o in f0.tag_truth.items() if o == ep.target)
        side = rc_frame(ep, p, "side", 0.5, f0, CACHE)
        assert side.tag_truth.get(k) != ep.target


def test_static_handoff_keeps_identity():
    p = Perception(CLEAN, CACHE)
    ep = make_episode("S1", 3)
    _, f0 = initial_frames(ep, p, CACHE)
    side = rc_frame(ep, p, "side", 0.5, f0, CACHE)
    for k in set(side.tag_truth) & set(f0.tag_truth):
        assert side.tag_truth[k] == f0.tag_truth[k]


def test_rc_does_not_undo_memory_staleness():
    """A9: in the allocator and the final step, re-localizing a memory-frame tag keeps the memory decay
    (the positional hand-off of A8 means rc cannot restore a moved target's identity)."""
    import inspect
    from tol import allocator, env as envmod
    src_a, src_e = inspect.getsource(allocator.plan), inspect.getsource(envmod.SimEnv._finish)   # v8.6.1: finish wraps _finish
    # v8.6: the calls carry keyword arguments for the oracle mode, so match the positional arguments
    assert "env.rho(k, [T_RC], 0.0" not in src_a and "env.rho(k, [T_RC], M," in src_a
    assert "self.rho(k, [T_RC], 0.0" not in src_e and "self.rho(k, [T_RC], M," in src_e
    from tol.validity import rho_geo
    h = 0.0116
    fresh = rho_geo((0.0, 0.0), 0.006, [1.0], 0.0, h)
    mem = rho_geo((0.0, 0.0), 0.006, [1.0], 60.0, h)
    assert mem < 0.6 * fresh


def test_final_config_blocks_fresh():
    """Final runs: validation/test seeds disjoint from every pilot seed (0-19) and from calibration."""
    import yaml
    c = yaml.safe_load(open(Path(__file__).resolve().parents[1] / "configs" / "kaggle_final.yaml"))
    s = c["seeds"]
    cal, val, test = (set(range(*s[b])) for b in ("calibration", "validation", "test"))
    assert not (val & cal) and not (test & cal) and not (val & test)
    assert min(val | test) >= 20
    assert set(range(*s["think_test"])) <= test and set(range(*s["sweep_test"])) <= test
    assert c["primary_allocator"] == "allocator_probe_free" and c["analysis"]["h8_margin"] == 0.10


def test_restore_accepts_unpacked_folder(tmp_path, monkeypatch):
    """Kaggle unpacks zips uploaded as datasets: restore must take results_<acct>_<stamp>/results/... folders."""
    import importlib.util
    spec = importlib.util.spec_from_file_location("rs", Path(__file__).resolve().parents[1] / "kaggle_run" / "run_session.py")
    rs = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(rs)
    work = tmp_path / "work"
    work.mkdir()
    monkeypatch.setattr(rs, "WORK", work)
    old = tmp_path / "in" / "results_solo_20261127_1156" / "results" / "pilot2"
    new = tmp_path / "in" / "x" / "results_solo_20261127_1328" / "results" / "pilot2"
    for d, tag in ((old, "old"), (new, "new")):
        d.mkdir(parents=True)
        (d / "progress_solo.json").write_text(tag)
    rs.restore(tmp_path / "in")
    assert (work / "results" / "pilot2" / "progress_solo.json").read_text() == "new"


# ---------------------------------------------------------------- v8.3 leave-one-scenario-out

def test_loso_mock(tmp_path):
    """loso: one row per test episode of every family with the primary allocator; the refit for a held-out
    family uses no calibration rows of that family (S5-D leaves with its control S5-D0)."""
    import yaml
    from tol import pipeline as P
    cfg = yaml.safe_load(Path("configs/mock_pilot.yaml").read_text())
    cfg.update(out=str(tmp_path / "res"), cache=str(CACHE), scenarios=["S1", "S3", "S5D", "S5D0"],
               seeds={"calibration": [0, 3], "validation": [3, 4], "test": [4, 6]}, workers=2, tau_grid=[0.6],
               primary_allocator="allocator_probe_free")
    p = tmp_path / "c.yaml"
    p.write_text(yaml.safe_dump(cfg))
    for st in ("collect", "fit", "stage3", "validate", "loso"):
        P.main([str(p), "--stage", st, "--model", "mockA"])
    rows = [json.loads(l) for l in open(tmp_path / "res" / "mockA" / "loso.jsonl")]
    assert len(rows) == 4 * 2 and {r["policy"] for r in rows} == {"allocator_probe_free"}
    assert {r["held_out"] for r in rows if r["scenario"] in ("S5D", "S5D0")} == {"S5D+S5D0"}
    assert {r["held_out"] for r in rows if r["scenario"] == "S3"} == {"S3"}
    _, rows_ex, _ = P.fit_estimators(cfg, "mockA", exclude=("S3",))
    assert rows_ex and all(not r["key"].startswith("S3-") for r in rows_ex)
    _, rows_all, _ = P.fit_estimators(cfg, "mockA")
    assert any(r["key"].startswith("S3-") for r in rows_all)
    P.main([str(p), "--stage", "loso", "--model", "mockA"])                 # resumable: nothing added
    assert len([l for l in open(tmp_path / "res" / "mockA" / "loso.jsonl")]) == 8


def test_plan_loso_jobs_distinct():
    """plan_loso: each job names its config; progress keys (config stem:model) are unique."""
    import yaml
    root = Path(__file__).resolve().parents[1]
    plan = yaml.safe_load(open(root / "kaggle_run" / "plan_loso.yaml"))
    jobs = plan["accounts"]["L"]
    keys = [f"{Path(j['config']).stem}:{j['model']}" for j in jobs]
    assert len(set(keys)) == len(keys) == 4
    for j in jobs:
        assert (root / j["config"]).exists() and j["stages"] == ["loso"]


# ---------------------------------------------------------------- v8.4 reviewer baselines and weight sweep

def test_baselines_and_wsweep_mock(tmp_path):
    """baselines: rule + probe-free tree on every test episode, no initial model call; wsweep: every grid point
    on validation and test, best fixed re-selected per point."""
    import yaml
    from tol import pipeline as P
    cfg = yaml.safe_load(Path("configs/mock_pilot.yaml").read_text())
    cfg.update(out=str(tmp_path / "res"), cache=str(CACHE), scenarios=["S1", "S3", "S4"],
               seeds={"calibration": [0, 3], "validation": [3, 4], "test": [4, 6]}, workers=2, tau_grid=[0.6],
               primary_allocator="allocator_probe_free", weight_sweep=[[2.0, 0.0], [1.0, 0.02]])
    p = tmp_path / "c.yaml"
    p.write_text(yaml.safe_dump(cfg))
    for st in ("collect", "fit", "stage3", "validate", "baselines", "wsweep"):
        P.main([str(p), "--stage", st, "--model", "mockA"])
    od = tmp_path / "res" / "mockA"
    ex = [json.loads(l) for l in open(od / "policies_extra.jsonl")]
    from tol.allocator import RULE_GRID
    n_rules = int(np.prod([len(v) for v in RULE_GRID.values()]))
    val = [r for r in ex if r["block"] == "validation"]
    assert len({r["policy"] for r in val}) == n_rules and len(val) == n_rules * 3      # 3 families x 1 seed
    best = json.load(open(od / "selection_rule.json"))["best_rule"]
    test = [r for r in ex if r["block"] == "test"]
    assert {r["policy"] for r in test} == {best, "allocator_tree_pf"} and len(test) == 3 * 2 * 2
    for r in test:
        if r["policy"].startswith("rule|") and r["scenario"] == "S4" and best.split("|")[2] == "30.0":
            assert r["intervention"] == "abstain"         # memory frame -> abstain
    w = [json.loads(l) for l in open(od / "policies_w.jsonl")]
    assert {(r["lam_w"], r["lam_c"]) for r in w} == {(2.0, 0.0), (1.0, 0.02)}
    assert {r["block"] for r in w} == {"validation", "test"}
    assert set(json.load(open(od / "selection_w.json"))["best_fixed"]) == {"2.0|0.0", "1.0|0.02"}
