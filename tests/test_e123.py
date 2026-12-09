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
        # resumable: a second run adds nothing
        P.main([str(p), "--stage", "confirm", "--model", "mockA"])
        assert len(open(Path(c["out"]) / "mockA" / f"confirm_{cond}.jsonl").readlines()) == len(rows)
    # the pre-registered analysis script runs end to end on these outputs (both environments = this one twice)
    import subprocess
    import sys as _sys
    r = subprocess.run([_sys.executable, str(ROOT / "scripts" / "e123_analysis.py"), "--A", c["out"], "--B", c["out"],
                        "--frozen-A", base["out"], "--frozen-B", base["out"], "--models", "mockA",
                        "--out", str(tmp_path / "analysis")], capture_output=True, text=True)
    assert r.returncode == 0, r.stderr[-2000:]
    res = json.loads((tmp_path / "analysis" / "e123_results.json").read_text())
    assert res["counts"] == {"F1_E2_primary": 2, "F2_E2_secondary": 12, "F3_E1_primary": 16,
                             "F4_E1_secondary": 36, "F5_E3": 6}
    assert set(res["claims"]) and "pooled_supplementary" in res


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
