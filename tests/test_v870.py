"""v8.7.0 E4 readiness (mock model): the five final-step arms share one upstream trajectory, the always-re-localize
arm never acts directly, the registered arms behave exactly as under the E1-E3 nominal configuration, and the new
logging is complete and consistent."""
import json
from pathlib import Path

import pytest
import yaml

ROOT = Path(__file__).resolve().parents[1]
ARMS = ["allocator_probe_free", "pf_final_always_rc", "pf_final_none", "pf_final_det", "pf_final_oracle"]
SEEDS = [190, 193]


def _e4_cfg(tmp, env, base, manifest, e4=True):
    c = dict(base)
    c.update(env_id=env, frozen_from=base["out"], manifest=str(manifest),
             out=str(tmp / (f"e4_{env}" if e4 else f"e123ref_{env}")), speed_scale=1.0, kappa=1.0,
             condition=(dict(name="e4_nominal", e3=False, e4=True, smoke=True) if e4
                        else dict(name="nominal", e3=True, smoke=True)),
             seeds=dict(base["seeds"], test=SEEDS))
    p = tmp / f"{env}_{'e4' if e4 else 'ref'}.yaml"
    p.write_text(yaml.safe_dump(c))
    return p, c


@pytest.fixture(scope="module")
def runs(tmp_path_factory):
    from test_e123 import _frozen_mock, _manifest
    from tol import pipeline as P
    out = {}
    for env in ("A", "B"):
        tmp = tmp_path_factory.mktemp(f"e4{env}")
        base = _frozen_mock(tmp, env)
        manifest = _manifest(tmp, env, base["out"])
        recs = {}
        for e4 in (True, False):
            p, c = _e4_cfg(tmp, env, base, manifest, e4)
            P.main([str(p), "--stage", "confirm", "--model", "mockA"])
            name = "e4_nominal" if e4 else "nominal"
            recs[e4] = [json.loads(l) for l in (Path(c["out"]) / "mockA" / f"confirm_{name}.jsonl").open()]
        out[env] = recs
    return out


@pytest.mark.parametrize("env", ["A", "B"])
def test_e4_arms_and_counts(runs, env):
    r = runs[env][True]
    keys = {x["key"] for x in r}
    assert sorted({x["policy"] for x in r}) == sorted(ARMS)
    assert len(r) == len(keys) * len(ARMS)
    assert all(SEEDS[0] <= x["seed"] < SEEDS[1] for x in r)


@pytest.mark.parametrize("env", ["A", "B"])
def test_identical_upstream_trajectory(runs, env):
    by = {}
    for x in runs[env][True]:
        by.setdefault(x["key"], {})[x["policy"]] = x
    n_calls = 0
    for key, arms in by.items():
        shas = {a: x["planning"]["sha256"] for a, x in arms.items()}
        assert len(set(shas.values())) == 1, (key, shas)
        ck = {a: tuple(x["planning"]["call_keys"]) for a, x in arms.items()}
        assert len(set(ck.values())) == 1, key
        assert all(k is not None for k in next(iter(ck.values())))
        n_calls += len(next(iter(ck.values())))
        # only the primary makes model calls; the other arms are pure cache hits
        for a, x in arms.items():
            if a != "allocator_probe_free":
                assert x["ledger"]["calls"] == x["ledger"]["cache_hits"], (key, a)
    assert n_calls > 0


@pytest.mark.parametrize("env", ["A", "B"])
def test_oracle_isolation_runtime_count(runs, env):
    """Decision-time oracle queries: none upstream in any arm, none at all outside the oracle arm."""
    seen_oracle = 0
    for x in runs[env][True]:
        pl = x["planning"]
        assert pl["oracle_calls"] == 0, (x["key"], x["policy"])
        if x["policy"] == "pf_final_oracle":
            seen_oracle += pl["oracle_calls_total"]
        else:
            assert pl["oracle_calls_total"] == 0, (x["key"], x["policy"])
    assert seen_oracle > 0


@pytest.mark.parametrize("env", ["A", "B"])
def test_stratum_recorded(runs, env):
    from tol.pipeline import e4_stratum
    from tol.scenarios import make_episode
    for x in runs[env][True]:
        assert x["e4_stratum"] == e4_stratum(make_episode(x["scenario"], x["seed"]))


@pytest.mark.parametrize("env", ["A", "B"])
def test_always_rc_never_acts_directly(runs, env):
    rc = [x for x in runs[env][True] if x["policy"] == "pf_final_always_rc"]
    assert rc and all(x["final_choice"] in ("rc", None) for x in rc)
    q = [v for x in rc for v in x["validity_eval"] if v["question"] == "act_now"]
    assert q and all(v["choice"] == "rc" for v in q)
    assert any(x["final_choice"] == "rc" for x in rc)


@pytest.mark.parametrize("env", ["A", "B"])
def test_registered_arms_unchanged_by_e4(runs, env):
    """The four registered arms give exactly the E1-E3 nominal records (same code path, final_gate=None)."""
    e4 = {(x["key"], x["policy"]): x for x in runs[env][True]}
    ref = {(x["key"], x["policy"]): x for x in runs[env][False]}
    fields = ["utility", "success", "wrong", "abstained", "outcome", "decision_time", "final_choice", "intervention",
              "evidence", "raw_identified"]
    n = 0
    for (k, pol), x in e4.items():
        if pol == "pf_final_always_rc":
            continue
        y = ref[(k, pol)]
        assert {f: x[f] for f in fields} == {f: y[f] for f in fields}, (k, pol)
        assert [v["truth"] for v in x["validity_eval"]] == [v["truth"] for v in y["validity_eval"]]
        n += 1
    assert n == len(e4) * 4 // 5


@pytest.mark.parametrize("env", ["A", "B"])
def test_gate_logging_consistent(runs, env):
    for x in runs[env][True]:
        for v in x["validity_eval"]:
            if v["question"] != "act_now":
                continue
            g, b = v["gate"], v["branches"]
            assert g is not None and b is not None
            assert abs(g["r_now"] - v["pred_used"]) < 1e-12
            if x["policy"] in ("allocator_probe_free", "pf_final_always_rc"):
                assert abs(g["prob_r_now"] - g["r_now"]) < 1e-12 and abs(g["prob_r_now"] - v["pred_prob"]) < 1e-12
            if x["policy"] == "pf_final_det":
                assert abs(g["det_r_now"] - g["r_now"]) < 1e-12
            if v["choice"] == "act":           # the act-now branch is exactly what the arm executed
                assert b["act"]["outcome"] == x["outcome"] and abs(b["act"]["utility"] - x["utility"]) < 1e-9
            if v["choice"] == "abstain":
                assert abs(b["abstain"]["utility"] - x["utility"]) < 1e-9
            if v["choice"] == "rc":
                assert "rc_abstain" in g


@pytest.mark.parametrize("env", ["A", "B"])
def test_rc_branch_shared(runs, env):
    """When the primary and the RC arm both re-localize, they get the same re-localization frame and outcome."""
    by = {}
    for x in runs[env][True]:
        by.setdefault(x["key"], {})[x["policy"]] = x
    for key, a in by.items():
        p, r = a["allocator_probe_free"], a["pf_final_always_rc"]
        if p["final_choice"] == "rc" and r["final_choice"] == "rc":
            assert (p["outcome"], p["utility"]) == (r["outcome"], r["utility"]), key
