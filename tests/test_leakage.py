"""v8.6 information boundary (E3 oracle and the post-decision validity log).

Simulator truth = the target's identity, the correct action, object kinematics (positions, velocities,
relocations) and an observed frame's true tag-to-object mapping. Only the simulator and perception layer
(tol.world, tol.scenes, tol.envb, tol.scenarios), the TEST-ONLY sensor stand-ins (MockDetector, like
the mock model, fakes what a real detector sees; the real OWLv2 path scores tags from image boxes and reads
no truth), the post-decision loggers (SimEnv._log_validity,
SimEnv._log_executed) and the oracle validity mode may read it. Four independent checks:

  1. static: tol/oracle.py is imported only inside the oracle-mode branches and the logger;
  2. attribute audit: every read of a truth attribute during a decision is traced to its reader;
  3. target-swap invariance: with the model's answers replayed through a backend that receives no truth,
     moving the hidden target to another object changes no decision of any non-oracle policy (same
     interventions, prompts, timings, final actions);
  4. oracle and logger isolation: the oracle function raising, and the logger's truth function returning
     noise, change no decision of any non-oracle policy.
"""
import copy
import dataclasses
import json
import random
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(Path(__file__).resolve().parent))

SIM_MODULES = {"tol.world", "tol.scenes", "tol.envb", "tol.scenarios"}
LOGGERS = {"_log_validity", "_log_executed"}
SKIP_FRAMES = {"__getattribute__", "xy_at", "__eq__", "__repr__", "__hash__", "name", "width", "half_height"}


# ------------------------------------------------------------------ 1. static
def test_oracle_imported_only_in_oracle_branches_and_logger():
    hits = []
    for p in sorted((ROOT / "tol").glob("*.py")):
        if p.name == "oracle.py":
            continue
        lines = p.read_text().splitlines()
        for i, line in enumerate(lines):
            if "oracle import" in line or "import oracle" in line:
                context = "\n".join(lines[max(0, i - 4):i + 1])
                hits.append((p.name, i + 1))
                assert p.name in ("env.py", "allocator.py"), f"{p.name}:{i + 1} imports tol.oracle"
                assert ('== "oracle"' in context or "_log_validity" in context or "_log_executed" in context), \
                    f"{p.name}:{i + 1}: {context}"
    assert hits, "expected the oracle branches and the logger to import tol.oracle"


# ------------------------------------------------------------------ helpers
def _uses_oracle(c):
    """Oracle variants: the oracle validity mode in planning and/or (v8.6.1) in the final step only."""
    return c.validity_mode == "oracle" or getattr(c, "final_validity_mode", None) == "oracle"


class Recorder:
    """Wraps a mock backend (which sees truth, as a stand-in for a real model's eyes) and records answers."""

    def __init__(self, inner, store):
        self.inner, self.store, self.is_mock = inner, store, getattr(inner, "is_mock", False)

    def generate(self, system, user_text, images, n, temperature, max_tokens, seed=None, **kw):
        out = self.inner.generate(system, user_text, images, n, temperature, max_tokens, seed=seed, **kw)
        self.store[_key(user_text, images, n, temperature, seed, kw)] = copy.deepcopy(out)
        return out


class Replay:
    """Replays recorded answers; like a real backend it receives no truth (is_mock False)."""
    is_mock = False

    def __init__(self, store):
        self.store = store

    def generate(self, system, user_text, images, n, temperature, max_tokens, seed=None, **kw):
        assert kw.get("oracle") is None, "a non-mock backend was handed truth"
        k = _key(user_text, images, n, temperature, seed, kw)
        assert k in self.store, "request not seen in the recorded run: a decision changed upstream"
        return copy.deepcopy(self.store[k])


def _key(user_text, images, n, temperature, seed, kw):
    return json.dumps([user_text, kw.get("image_hashes") or [str(i) for i in images], n, temperature, seed,
                       kw.get("reasoning")])


def _strip(o):
    if isinstance(o, dict):
        return {k: _strip(v) for k, v in o.items() if k not in ("identified", "raw_identified")}
    if isinstance(o, list):
        return [_strip(v) for v in o]
    return o


def _signature(res):
    """Everything a policy decided, nothing that is scored from truth."""
    return json.dumps(dict(intervention=res.intervention, t=round(res.decision_time, 9), calls=res.calls,
                           ktokens=round(res.ktokens, 9), abstained=res.abstained, trace=_strip(res.trace)),
                      sort_keys=True, default=str)


def _swap_target(ep):
    other = [o.oid for o in ep.spec.objects if o.oid != ep.target and getattr(o, "physical", True)]
    e2 = copy.deepcopy(ep)
    e2.target = other[0]
    return e2


class Audit:
    """Records the reader of every truth-attribute read (attribute name, module, function, stack functions)."""

    def __init__(self):
        self.reads, self.active = [], False

    def reader(self):
        f = sys._getframe(2)
        stack = []
        g = f
        while g is not None:
            stack.append(g.f_code.co_name)
            g = g.f_back
        while f is not None and (f.f_code.co_name in SKIP_FRAMES or f.f_globals.get("__name__", "").startswith("dataclasses")):
            f = f.f_back
        if f is None:
            return ("?", "?", stack)
        fn = f.f_code.co_name
        from tol.detector import MockDetector
        if isinstance(f.f_locals.get("self"), MockDetector):
            fn = "MockDetector." + fn
        return (f.f_globals.get("__name__", "?"), fn, stack)

    def install(self, monkeypatch):
        from tol.scenarios import Episode
        from tol.scenes import Obj
        from tol.world import ObsFrame
        audit = self
        for cls, names in ((Episode, {"target", "correct_action", "target_speed"}),
                           (Obj, {"pos", "vel", "moved_to"}),
                           (ObsFrame, {"tag_truth", "tag_truth_pos"})):
            orig = cls.__getattribute__

            def ga(self, name, _orig=orig, _names=names):
                if audit.active and name in _names:
                    audit.reads.append((name,) + audit.reader())
                return _orig(self, name)
            monkeypatch.setattr(cls, "__getattribute__", ga)

    def violations(self, oracle_mode):
        bad = []
        for name, module, fn, stack in self.reads:
            if module in SIM_MODULES:
                continue
            if module == "tol.detector" and fn.startswith("MockDetector."):     # test-only sensor stand-in
                continue
            if module == "tol.env" and fn in LOGGERS:
                continue
            if module == "tol.oracle" and (oracle_mode or any(s in LOGGERS for s in stack)):
                continue
            bad.append(f"{name} read by {module}.{fn} (via {' <- '.join(stack[2:7])})")
        return bad


@pytest.fixture(scope="module")
def frozen(tmp_path_factory):
    from test_e123 import _cond_cfg, _frozen_mock, _manifest
    out = {}
    for env in ("A", "B"):
        tmp = tmp_path_factory.mktemp(f"leak{env}")
        base = _frozen_mock(tmp, env)
        manifest = _manifest(tmp, env, base["out"])
        for cond in ("nominal", "kappa1.5"):
            p, c = _cond_cfg(tmp, env, cond, base, manifest)
            od = Path(c["out"]) / "mockA"
            od.mkdir(parents=True, exist_ok=True)
            rule = json.loads((Path(base["out"]) / "mockA" / "selection_rule.json").read_text())["best_rule"]
            (od / f"selection_kappa_{cond}.json").write_text(json.dumps(dict(best_rule=rule, best_fixed="fixed_look")))
            out[(env, cond)] = c
    return out


@pytest.mark.parametrize("env,cond", [("A", "nominal"), ("A", "kappa1.5"), ("B", "nominal"), ("B", "kappa1.5")])
def test_information_boundary(frozen, monkeypatch, env, cond):
    _boundary(frozen[(env, cond)], monkeypatch, env, min_policies=10)


@pytest.mark.parametrize("env", ["A", "B"])
def test_information_boundary_e4(frozen, monkeypatch, env):
    """v8.7.0: the same four checks on the E4 arms (always re-localize, Prob, NoRC, Det; Oracle audited as oracle)."""
    cfg = dict(frozen[(env, "nominal")])
    cfg["condition"] = dict(name="e4_nominal", e3=False, e4=True, smoke=True)
    _boundary(cfg, monkeypatch, env, min_policies=4)


def _boundary(cfg, monkeypatch, env, min_policies):
    from tol import oracle as oracle_mod
    from tol import pipeline as P
    from tol.env import SimEnv
    from tol.scenarios import make_episode
    P.verify_frozen(cfg)
    fams = ["S3", "S4", "S5", "S9"] if env == "A" else ["B3", "B4", "B5", "B9"]
    eps = [make_episode(f, s) for f in fams for s in (110, 111)]
    eps = [e for e in eps if e.target is not None]
    ctx = P.build_ctx(cfg, "mockA", P.perturbed(cfg), final_mode="full")
    store = {}
    ctx.backends.update({r: Recorder(b, store) for r, b in list(ctx.backends.items())})
    pols = P.confirm_policies(cfg, "mockA", ctx)
    for name, (fn, c) in pols.items():                       # 1. record the model's answers (mock sees truth)
        for ep in eps:
            fn(SimEnv(ep, c))
    replay = Replay(store)
    rctx = dataclasses.replace(ctx, backends={r: replay for r in ctx.backends})
    pols = P.confirm_policies(cfg, "mockA", rctx)
    audit = Audit()
    audit.install(monkeypatch)
    checked = 0
    for name, (fn, c) in pols.items():
        oracle_mode = _uses_oracle(c)
        for ep in eps:
            audit.reads, audit.active = [], True               # 2. attribute audit
            base = _signature(fn(SimEnv(ep, c)))
            audit.active = False
            bad = audit.violations(oracle_mode)
            assert not bad, f"{name} {ep.key}: " + "; ".join(bad[:3])
            if oracle_mode:
                continue
            swapped = _signature(fn(SimEnv(_swap_target(ep), c)))     # 3. target swap changes nothing
            assert swapped == base, f"{name} {ep.key}: a decision depends on the hidden target"
            checked += 1
    rng = random.Random(0)

    def raise_oracle(*a, **k):
        raise AssertionError("oracle_rho called outside the oracle mode")
    monkeypatch.setattr(oracle_mod, "oracle_rho", raise_oracle)          # 4. oracle and logger isolation
    monkeypatch.setattr(oracle_mod, "tag_validity", lambda *a, **k: rng.random())
    for name, (fn, c) in pols.items():
        if _uses_oracle(c):
            continue
        for ep in eps:
            audit.active = False
            assert _signature(fn(SimEnv(ep, c))) == _signature(fn(SimEnv(ep, c))), name
    # the noisy logger changed no decision: compare with an unpatched run
    monkeypatch.undo()
    pols_clean = P.confirm_policies(cfg, "mockA", rctx)
    sig_clean = {(n, e.key): _signature(f(SimEnv(e, c))) for n, (f, c) in pols_clean.items()
                 if not _uses_oracle(c) for e in eps}
    monkeypatch.setattr(oracle_mod, "oracle_rho", raise_oracle)
    monkeypatch.setattr(oracle_mod, "tag_validity", lambda *a, **k: rng.random())
    for (n, k), s in sig_clean.items():
        f, c = pols_clean[n]
        ep = next(e for e in eps if e.key == k)
        assert _signature(f(SimEnv(ep, c))) == s, f"{n} {k}: the post-decision logger changed a decision"
    assert checked >= min_policies * len(eps)


def test_oracle_is_truth():
    """Sanity: the oracle mode's validity equals the simulator outcome of a grasp at that time."""
    import numpy as np
    from tol.oracle import tag_validity
    from tol.scenarios import make_episode
    from tol.world import ObsFrame, grasp_tolerance
    ep = make_episode("S5", 110)
    t = next(o for o in ep.spec.objects if o.oid == ep.target)
    fr = ObsFrame(cam="top", t=0.0, memory=False, path="", raw_path="", tags={1: tuple(t.xy_at(0.0))},
                  tag_px={}, tag_truth={1: t.oid})
    tol = grasp_tolerance(t)
    for d in (0.0, 1.0, 3.0, 8.0):
        expect = float(np.linalg.norm(t.xy_at(d) - t.xy_at(0.0)) <= tol)
        assert tag_validity(ep, fr, 1, [d]) == expect
