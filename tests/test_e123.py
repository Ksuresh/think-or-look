"""v8.6 E1-E3 readiness: every condition runs end to end on the mock model in both environments, frozen
artifacts are verified, and shifted conditions really change the physics (and nothing else)."""
import json
from pathlib import Path

import pytest
import yaml

ROOT = Path(__file__).resolve().parents[1]
CONDS = ["nominal", "speed1.5", "speed2", "kappa1.5", "kappa2", "combined"]


def _frozen_mock(tmp, env):
    """A mock 'v8.5' run whose artifacts play the role of the frozen ones."""
    from tol import pipeline as P
    base = yaml.safe_load((ROOT / ("configs/mock_pilot.yaml" if env == "A" else "configs/mock_envb.yaml")).read_text())
    scen = ["S1", "S3", "S4", "S5", "S9"] if env == "A" else ["B1", "B3", "B5", "B9"]
    base.update(out=str(tmp / f"frozen_{env}"), cache=str(tmp / "frames"), scenarios=scen, workers=2,
                tau_grid=[0.6], primary_allocator="allocator_probe_free",
                seeds={"calibration": [0, 3], "validation": [3, 4], "test": [4, 5]})
    p = tmp / f"frozen_{env}.yaml"
    p.write_text(yaml.safe_dump(base))
    Path(base["out"]).mkdir(parents=True, exist_ok=True)
    for st in ("latency", "collect", "fit", "stage3", "validate", "baselines"):
        P.main([str(p), "--stage", st, "--model", "mockA"])
    return base


def _manifest(tmp, env, frozen_out):
    import sys
    sys.path.insert(0, str(ROOT / "scripts"))
    from freeze_manifest import PER_ENV, PER_MODEL, sha256
    files = {f"{env}/{f}": sha256(Path(frozen_out) / f) for f in PER_ENV}
    files.update({f"{env}/mockA/{f}": sha256(Path(frozen_out) / "mockA" / f) for f in PER_MODEL})
    m = tmp / f"manifest_{env}.json"
    m.write_text(json.dumps(dict(source_commit="mock", sha256=files)))
    return m


def _cond_cfg(tmp, env, cond, base, manifest):
    import sys
    sys.path.insert(0, str(ROOT / "scripts"))
    from make_e123_configs import CONDITIONS
    sp, kappa, moving, e3 = CONDITIONS[cond]
    c = dict(base)
    c.update(env_id=env, frozen_from=base["out"], manifest=str(manifest), out=str(tmp / f"e123_{env}"),
             speed_scale=sp, kappa=kappa, condition=dict(name=cond, e3=e3, smoke=True),
             seeds=dict(base["seeds"], test=[110, 112]))
    if moving:
        c["scenarios"] = ["S5", "S9"] if env == "A" else ["B5", "B9"]
    p = tmp / f"{env}_{cond}.yaml"
    p.write_text(yaml.safe_dump(c))
    return p, c


@pytest.mark.parametrize("env", ["A", "B"])
def test_all_conditions_mock(tmp_path, env):
    from tol import pipeline as P
    base = _frozen_mock(tmp_path, env)
    manifest = _manifest(tmp_path, env, base["out"])
    for cond in CONDS:
        p, c = _cond_cfg(tmp_path, env, cond, base, manifest)
        if c["kappa"] != 1.0:
            P.main([str(p), "--stage", "kselect", "--model", "mockA"])
        P.main([str(p), "--stage", "confirm", "--model", "mockA"])
        rows = [json.loads(l) for l in open(Path(c["out"]) / "mockA" / f"confirm_{cond}.jsonl")]
        meta = json.loads((Path(c["out"]) / "mockA" / f"confirm_{cond}_meta.json").read_text())
        n_eps = len(c["scenarios"]) * 2
        pols = set(meta["policies"])
        assert len(rows) == n_eps * len(pols), (cond, len(rows), n_eps, len(pols))
        assert {r["seed"] for r in rows} == {110, 111}                     # smoke seeds only
        assert {"allocator_probe_free", "allocator_tree", "allocator_tree_pf", "rule"} <= pols
        assert ("allocator_probe_free_undeclared" in pols) == (c["kappa"] != 1.0)
        assert ("pf_validity_oracle" in pols) == c["condition"]["e3"]
        if c["speed_scale"] != 1.0:
            assert all(r["key"].endswith(f"-x{c['speed_scale']:g}") for r in rows)
        else:
            assert all(r["key"] == r["base_key"] for r in rows)
        ev = [v for r in rows for v in r["validity_eval"]]
        assert all({"pred_prob", "pred_det", "truth"} <= set(v) for v in ev)
        _check_v861(rows, c)
        # resumable: a second run adds nothing
        P.main([str(p), "--stage", "confirm", "--model", "mockA"])
        assert len(open(Path(c["out"]) / "mockA" / f"confirm_{cond}.jsonl").readlines()) == len(rows)
    # v8.6.1: non-oracle policies are unaffected by running the oracle variants in the same session
    p, c = _cond_cfg(tmp_path, env, "nominal", base, manifest)
    c2 = dict(c, out=str(tmp_path / f"e123_{env}_no_e3"), condition=dict(c["condition"], e3=False))
    p2 = tmp_path / f"{env}_nominal_no_e3.yaml"
    p2.write_text(yaml.safe_dump(c2))
    P.main([str(p2), "--stage", "confirm", "--model", "mockA"])
    with_e3 = {(r["key"], r["policy"]): r for r in map(json.loads, open(Path(c["out"]) / "mockA" / "confirm_nominal.jsonl"))}
    alone = [json.loads(l) for l in open(Path(c2["out"]) / "mockA" / "confirm_nominal.jsonl")]
    assert alone and not any(r["policy"].startswith("pf_") for r in alone)
    for r in alone:
        w = with_e3[(r["key"], r["policy"])]
        for f in ("utility", "outcome", "decision_time", "evidence", "final_choice", "intervention"):
            assert r[f] == w[f], (r["key"], r["policy"], f)
    # the smoke report runs on these outputs and passes (both environments = this one twice)
    cfgd = tmp_path / "smoke_cfgs"
    cfgd.mkdir()
    for cond in CONDS:
        txt = (tmp_path / f"{env}_{cond}.yaml").read_text()
        for e in ("A", "B"):
            (cfgd / f"smoke_{e}_{cond}.yaml").write_text(txt)
    import sys as _s
    _s.path.insert(0, str(ROOT / "scripts"))
    import smoke_report
    rep = smoke_report.main(["--A", c["out"], "--B", c["out"], "--out", str(tmp_path / "smoke"), "--configs", str(cfgd),
                             "--frozen-A", base["out"], "--frozen-B", base["out"], "--manifest", str(manifest),
                             "--models", "mockA"])
    v = rep["verdicts"]
    assert v["C1_complete"] and v["C4_manifest"] and v["C5_isolation"] and v["O1_O3_oracle"], v
    assert rep["oracle"]["O2_questions"] > 0
    # the pre-registered analysis script runs end to end on these outputs (both environments = this one twice)
    import subprocess
    import sys as _sys
    r = subprocess.run([_sys.executable, str(ROOT / "scripts" / "e123_analysis.py"), "--A", c["out"], "--B", c["out"],
                        "--frozen-A", base["out"], "--frozen-B", base["out"], "--models", "mockA",
                        "--out", str(tmp_path / "analysis")], capture_output=True, text=True)   # real reference table
    assert r.returncode == 0, r.stderr[-2000:]
    res = json.loads((tmp_path / "analysis" / "e123_results.json").read_text())
    assert res["counts"] == {"F1_E2_primary": 2, "F2_E2_secondary": 12, "F3_E1_primary": 16,
                             "F4_E1_secondary": 36, "F5_E3": 6}            # v8.6.2: never reduced by graspability
    assert set(res["claims"]) and "pooled_supplementary" in res
    dec = res["e3_decomposition"]
    assert all(dec[f"A/{X}"]["same_evidence_final_variant"] == 1.0 for X in ("none", "det", "oracle")), dec
    assert res["e3a_populations"] and res["timing_decomposition"]["table"]
    assert all("graspability_reference" in r for r in res["families"]["F3_E1_primary"].values())
    assert all(r.get("p_holm") is not None for r in res["families"]["F3_E1_primary"].values())
    po = res["policy_outcomes"]
    assert po and {"task_success", "correct_abstain", "unneeded_abstain", "wrong_action", "graspable_at_action"} <= set(po[0])
    dd = res["difference_decomposition"]
    assert dd
    for r in dd.values():
        total = sum(r[c]["contribution"] for c in ("timing", "selection", "both", "neither"))
        assert abs(total - r["mean_diff"]) < 1e-9
        assert abs(sum(r[c]["share"] for c in ("timing", "selection", "both", "neither")) - 1) < 1e-9


def _check_v861(rows, c):
    """Per-row v8.6.1 guarantees on the mock run of one condition."""
    by = {}
    for r in rows:
        by.setdefault(r["key"], {})[r["policy"]] = r
        assert "target_graspable_exec" in r and "ledger" in r and "evidence" in r
        f0 = [v for v in r["validity_eval"] if v["question"] == "f0_horizon"]
        assert f0, (r["key"], r["policy"])                      # every episode contributes (unconditional)
        for v in r["validity_eval"]:
            if v["question"] != "act_now":
                continue
            exp = {"prob": v["pred_prob"], "det": v["pred_det"], "none": 1.0, "oracle": v["truth"]}[v["mode_used"]]
            assert abs(v["pred_used"] - exp) < 1e-9, (r["policy"], v)          # O2 plumbing
            if r["policy"] not in ("pf_validity_oracle", "pf_final_oracle"):
                assert v["mode_used"] != "oracle"                              # O3
        for v in r.get("validity_log") or []:
            if v.get("grasp_tag_is_target"):
                assert bool(v["valid"]) == (v["oracle_truth"] == 1.0), v       # O1
    if c["condition"]["e3"]:
        for k, pols in by.items():
            for X in ("none", "det", "oracle"):
                # the final-step-only variants gather exactly the primary allocator's evidence
                assert pols[f"pf_final_{X}"]["evidence"] == pols["allocator_probe_free"]["evidence"], (k, X)


def test_confirm_refuses_changed_artifact(tmp_path):
    from tol import pipeline as P
    base = _frozen_mock(tmp_path, "A")
    manifest = _manifest(tmp_path, "A", base["out"])
    p, c = _cond_cfg(tmp_path, "A", "nominal", base, manifest)
    sel = Path(base["out"]) / "mockA" / "selection.json"
    sel.write_text(sel.read_text().replace("{", "{ ", 1))            # same content, different bytes
    with pytest.raises(SystemExit):
        P.main([str(p), "--stage", "confirm", "--model", "mockA"])
    assert not (Path(c["out"]) / "mockA" / "confirm_nominal.jsonl").exists()


def test_speed_scale_changes_only_velocity():
    from tol.scenarios import make_episode
    for fam in ["S5", "S5D", "S5S", "S9", "B5", "B9", "S1", "S4", "B4"]:
        for seed in (110, 111):
            a, b = make_episode(fam, seed), make_episode(fam, seed, speed_scale=2.0)
            assert [o.pos for o in a.spec.objects] == [o.pos for o in b.spec.objects]
            assert [o.oid for o in a.spec.objects] == [o.oid for o in b.spec.objects]
            for oa, ob in zip(a.spec.objects, b.spec.objects):
                assert ob.vel[0] == pytest.approx(2.0 * oa.vel[0]) and ob.vel[1] == pytest.approx(2.0 * oa.vel[1])
            assert a.base_key == b.base_key and a.instruction == b.instruction


def test_e123_configs_select_conditions_by_config_only():
    """Shipped configs: fresh seeds 80-109 (smoke 110-112), conditions differ only in config keys."""
    import sys
    sys.path.insert(0, str(ROOT / "scripts"))
    from make_e123_configs import CONDITIONS, make
    for env in ("A", "B"):
        for cond in CONDITIONS:
            shipped = yaml.safe_load((ROOT / "configs" / "e123" / f"{env}_{cond}.yaml").read_text())
            assert shipped == make(env, cond, False)
            assert shipped["seeds"]["test"] == [80, 110]
            smoke = yaml.safe_load((ROOT / "configs" / "e123" / f"smoke_{env}_{cond}.yaml").read_text())
            assert smoke["seeds"]["test"] == [110, 113] and "e123smoke" in smoke["out"]
            for k in ("calibration", "validation"):
                assert shipped["seeds"][k][1] <= 80 and smoke["seeds"][k] == shipped["seeds"][k]
