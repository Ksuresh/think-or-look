"""All experiment stages, one CLI. Designed for Kaggle: sharded, resumable, append-only JSONL outputs.

    python -m tol.pipeline CONFIG --stage STAGE --model NAME [--shard i/n] [--workers W]

Stages (in order)
  smoke        5 tagged scenes per scenario family -> parse rate, empty outputs, evidence-flag use (no results)
  latency      sequential single-request calls -> latency model (one per served model id)
  factorial    C3: fixed configurations (reasoning x decoding x observation [x repeats]), clean perception,
               raw execution of the model's answer. Seeds: all blocks.
  collect      calibration block, perturbed perception: cheap call + every intervention as a live branch,
               plus probe-free branches; perception / detectability statistics
  fit          stage-1 and stage-2 estimators, eta, eps, sigma, h, latency samples (no model calls)
  stage3       calibration block: cheap -> a -> final step with out-of-fold stage-1 (cache hits only):
               realized utilities -> table / tree allocators
  validate     validation block, all policies: best fixed configuration, escalation thresholds,
               budget-matched threshold, predicted vs realized utility
  test         test block, all policies, two arms (full final step / re-localization disabled)
"""
from __future__ import annotations

import argparse
import json
import pickle
import sys
import threading
import time
import traceback
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import asdict
from pathlib import Path

import numpy as np
import yaml

from .allocator import INTERVENTIONS, TableAllocator, TreeAllocator, all_policies
from .backends import CachedBackend, make_backend
from .detector import DEFAULT_THRESHOLD, MockDetector, Owlv2Detector
from .env import Ctx, SimEnv
from .estimators import EXTRA, SPEC, Estimators, cross_fit_stage1, features, outcome_class
from .latency import LatencyModel
from .scenarios import make_episode
from .world import CLEAN, T_RC, Perception, PerceptionConfig, capture, initial_frames, rc_frame

LOCK = threading.Lock()
DEADLINE = [float("inf")]        # wall-clock time after which no new episode starts (--max-hours)


# ---------------------------------------------------------------- config helpers

def load_cfg(path):
    cfg = yaml.safe_load(Path(path).read_text())
    cfg["_path"] = str(path)
    return cfg


def seeds_of(cfg, block):
    a, b = cfg["seeds"][block]
    return list(range(a, b))


def episodes(cfg, blocks, shard=(0, 1), scenarios=None):
    scen = scenarios or cfg["scenarios"]
    eps = [(s, sd) for b in blocks for sd in seeds_of(cfg, b) for s in scen]
    i, n = shard
    sc = float(cfg.get("speed_scale", 1.0))
    return [make_episode(s, sd, speed_scale=sc) for k, (s, sd) in enumerate(eps) if k % n == i]


def out_dir(cfg, model):
    d = Path(cfg["out"]) / model
    d.mkdir(parents=True, exist_ok=True)
    return d


def jsonl_done(path, key_fn):
    done = set()
    if Path(path).exists():
        for line in open(path):
            try:
                done.add(key_fn(json.loads(line)))
            except Exception:
                pass
    return done


def append(path, row):
    with LOCK, open(path, "a") as fh:
        fh.write(json.dumps(row, default=_default) + "\n")


def append_many(path, rows):
    """One write for a whole episode's rows, so an interrupted session leaves no half-written episode."""
    if not rows:
        return
    blob = "".join(json.dumps(r, default=_default) + "\n" for r in rows)
    with LOCK, open(path, "a") as fh:
        fh.write(blob)
        fh.flush()


def _default(o):
    if isinstance(o, (np.floating, np.integer)):
        return o.item()
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, set):
        return sorted(o)
    return str(o)


_DETECTOR = None


def get_detector(cfg):
    global _DETECTOR
    if _DETECTOR is None:
        kind = cfg.get("detector", {}).get("kind", "owlv2")
        if kind == "owlv2":
            _DETECTOR = Owlv2Detector(Path(cfg["out"]) / "detector_cache.jsonl",
                                      device=cfg.get("detector", {}).get("device"))
        else:
            _DETECTOR = MockDetector(None, allow_mock=cfg.get("allow_mock", False))
    return _DETECTOR


_BACKENDS = {}


def get_backend(cfg, model_name, reasoning, spec, kind):
    """One cached backend per (model, reasoning mode) for the whole process: every stage, arm and thread
    shares the same in-memory call cache, so an identical request is never sent twice."""
    key = (model_name, reasoning)
    if key not in _BACKENDS:
        args = spec.get("backend_args", {})
        mid = args.get("model_id", f"{model_name}:{reasoning}")
        cache = out_dir(cfg, model_name) / f"call_cache_{reasoning}.jsonl"
        _BACKENDS[key] = (CachedBackend(make_backend(kind, **args), cache, mid), mid)
    return _BACKENDS[key]


_BOX_DETECTOR = None


def make_perception(cfg, perception_cfg):
    """Perception for the configured environment. ENV-B (cfg env: B) uses detector boxes (OWLv2, or the
    test-only mock box detector when the config's detector kind is mock)."""
    global _BOX_DETECTOR
    p = Perception(perception_cfg, cfg["cache"])
    if cfg.get("env", "A") == "B":
        if _BOX_DETECTOR is None:
            if cfg.get("detector", {}).get("kind", "owlv2") == "owlv2":
                _BOX_DETECTOR = get_detector(cfg)
            else:
                from .envb import MockBoxDetector
                _BOX_DETECTOR = MockBoxDetector(allow_mock=cfg.get("allow_mock", False))
        p.detector = _BOX_DETECTOR
        p.box_threshold = float(cfg.get("envb", {}).get("box_threshold", 0.15))
    return p


def build_ctx(cfg, model_name, perception_cfg, est=None, final_mode="full"):
    m = next(mm for mm in cfg["models"] if mm["name"] == model_name)
    backends, ids = {}, {}
    for r, spec in m["reasoning"].items():
        backends[r], ids[r] = get_backend(cfg, model_name, r, spec, m["backend"])
    lm = LatencyModel.load(Path(cfg["out"]) / "latency_model.json")
    lam = cfg.get("lam", {})
    return Ctx(model=model_name, backends=backends, model_ids=ids, max_tokens=cfg["max_tokens"],
               perception=make_perception(cfg, perception_cfg), cache_dir=cfg["cache"],
               detector=get_detector(cfg), det_threshold=cfg.get("detector", {}).get("threshold", DEFAULT_THRESHOLD),
               latency=lm, kappa=float(cfg.get("kappa", 1.0)), est=est, lam_w=lam.get("w", 1.0),
               lam_t=lam.get("t", 0.01), lam_c=lam.get("c", 0.0), final_mode=final_mode,
               grasp_r=float(cfg.get("envb", {}).get("grasp_r", 0.05) if cfg.get("env", "A") == "B" else 0.03),
               detector_latency_s=(float(cfg["detector_latency_s"]) if cfg.get("detector_latency_s") is not None else None))


def perturbed(cfg):
    p = cfg.get("perception", {})
    return PerceptionConfig(name=p.get("name", "perturbed"), sigma_loc=p.get("sigma_loc", 0.006),
                            p_miss=p.get("p_miss", 0.03), p_swap=p.get("p_swap", 0.02))


class DeadlineReached(Exception):
    pass


class StageFailed(Exception):
    pass


def parallel(items, fn, workers, fail_fast=10):
    """Run fn over items. Prints the first 3 tracebacks only. If the first `fail_fast` finished items all
    failed, cancels the rest and raises StageFailed (a systematic bug, not a flaky episode)."""
    errors, done, skipped = [0], [0], [0]
    msgs = {}

    def guarded(it):
        if time.time() > DEADLINE[0]:
            skipped[0] += 1
            return
        fn(it)
    with ThreadPoolExecutor(max_workers=workers) as ex:
        futs = {ex.submit(guarded, it): it for it in items}
        for f in as_completed(futs):
            done[0] += 1
            try:
                f.result()
            except Exception as e:
                errors[0] += 1
                key = f"{type(e).__name__}: {e}"[:300]
                msgs[key] = msgs.get(key, 0) + 1
                if errors[0] <= 3:
                    traceback.print_exc()
                if errors[0] == done[0] >= fail_fast:
                    for g in futs:
                        g.cancel()
                    ex.shutdown(wait=False, cancel_futures=True)
                    print(f"  ABORT: first {done[0]} episodes all failed. Errors: {msgs}", flush=True)
                    raise StageFailed(key)
            if done[0] % 25 == 0:
                print(f"  {done[0]}/{len(items)} done ({errors[0]} errors)", flush=True)
    if msgs:
        print(f"  error summary: {msgs}", flush=True)
    if skipped[0]:
        print(f"  DEADLINE: {skipped[0]} episodes not started; rerun the same stage to resume", flush=True)
        raise DeadlineReached()
    return errors[0]


# ---------------------------------------------------------------- stages

def stage_smoke(cfg, model, shard, workers):
    """Format check on real models before spending GPU hours."""
    ctx = build_ctx(cfg, model, CLEAN, final_mode="raw")
    path = out_dir(cfg, model) / "smoke.jsonl"
    eps = [make_episode(s, sd) for s in cfg["scenarios"] for sd in range(cfg.get("smoke_seeds", 3))]

    def run(ep):
        for r in ctx.backends:
            dec = {"direct": "greedy", "cot": "greedy", "think": "stoch1"}.get(r, "greedy")
            env = SimEnv(ep, ctx)
            d = env.call_cfg(r, dec)
            append(path, dict(key=ep.key, reasoning=r, action=d["action"], target=d["target"], evidence=d["evidence"],
                              parse_fail=d["parse_fail"], identified=d["identified"], ktokens=d["ktokens"]))
    errs = parallel(eps, run, workers)
    rows = _load(path)
    if not rows:
        raise StageFailed("smoke produced no rows")
    print(f"smoke {model}: {len(rows)} calls, {errs} episode errors")
    for r in sorted({x["reasoning"] for x in rows}):
        rr = [x for x in rows if x["reasoning"] == r]
        print(f"{model}/{r}: n={len(rr)} parse_fail={np.mean([x['parse_fail'] for x in rr]):.2f} "
              f"identified={np.mean([x['identified'] for x in rr]):.2f} "
              f"evidence={ {e: sum(x['evidence'] == e for x in rr) for e in ('sufficient', 'missing', 'ambiguous', 'unknown')} }")


def stage_latency(cfg, model, n_per=12):
    """Sequential (one request at a time) calls to fit the latency model; never run concurrently."""
    ctx = build_ctx(cfg, model, CLEAN, final_mode="raw")
    path = Path(cfg["out"]) / "latency_calls.jsonl"
    fams = ("B1", "B3", "B5") if cfg.get("env", "A") == "B" else ("S1", "S3", "S5")
    eps = [make_episode(s, sd) for s in fams for sd in range(100, 100 + n_per)]
    for r in ctx.backends:
        dec = "greedy" if r != "think" else "stoch1"
        for i, ep in enumerate(eps):
            env = SimEnv(ep, ctx)
            if i % 2:
                env.look()
            d = env.call_cfg(r, dec, repeat=1000 + i)          # unique seed -> a real call, not a cache hit
            if d["cache_hit"] or d["prompt_tokens"] is None:
                continue
            append(path, dict(model_id=ctx.model_ids[r], reasoning=r, decoding=dec, latency_s=d["wall_s"],
                              prompt_tokens=d["prompt_tokens"], completion_tokens=d["completion_tokens"]))
    rows = _load(path)
    lm = LatencyModel.fit(rows)
    lm.save(Path(cfg["out"]) / "latency_model.json")
    print(json.dumps(lm.meta, indent=1))


def stage_latency_refit(cfg, model):
    """Refit the latency model from the stored sequential calls (no model calls)."""
    rows = _load(Path(cfg["out"]) / "latency_calls.jsonl")
    if not rows:
        raise StageFailed("no latency_calls.jsonl to refit from")
    lm = LatencyModel.fit(rows)
    lm.save(Path(cfg["out"]) / "latency_model.json")
    print(json.dumps(dict(coef=lm.coef, meta=lm.meta), indent=1))


def stage_factorial(cfg, model, shard, workers):
    """C3 characterization: every configuration on every episode, clean perception, raw execution."""
    fcfg = cfg["factorial"]
    ctx = build_ctx(cfg, model, CLEAN, final_mode="raw")
    path = out_dir(cfg, model) / "factorial.jsonl"
    done = jsonl_done(path, lambda r: (r["key"], r["config"], r["repeat"]))
    m = next(mm for mm in cfg["models"] if mm["name"] == model)
    grid = []
    for r in m["reasoning"]:
        for dec in fcfg["decoding"].get(r, fcfg["decoding"]["default"]):
            for obs in fcfg["obs"]:
                reps = fcfg.get("repeats", 3) if dec != "greedy" else 1
                for rep in range(reps):
                    grid.append((r, dec, obs, rep))
    blocks = fcfg.get("blocks_by_model", {}).get(model, fcfg["blocks"])
    eps = episodes(cfg, blocks, shard, fcfg.get("scenarios"))

    def run(ep):
        for r, dec, obs, rep in grid:
            key = f"{model}|{r}|{dec}|{obs}"
            if (ep.key, key, rep) in done:
                continue
            env = SimEnv(ep, ctx)
            if obs == "multi":
                env.look()
            d = env.call_cfg(r, dec, repeat=rep)
            res = env.finish(d, key)
            last_frame_t = max(max(f.t, 0.0) for f in env.frames)
            append(path, dict(key=ep.key, scenario=ep.scenario, seed=ep.seed, variant=ep.variant,
                              correct_action=ep.correct_action, gt_target=ep.target, target_speed=ep.target_speed,
                              model=model, reasoning=r, decoding=dec, obs=obs, repeat=rep, config=key,
                              n={"vote5": 5, "vote3": 3}.get(dec, 1),
                              action=d["action"], target=d["target"], evidence=d["evidence"],
                              verbal_conf=d["verbal_conf"], vote_share=d["vote_share"], n_distinct=d["n_distinct"],
                              parse_fail=d["parse_fail"], identified=d["identified"], success=res.success,
                              wrong_action=res.wrong, abstained=res.abstained, outcome=res.outcome,
                              latency_s=d["latency"], completion_tokens=d["ktokens"] * 1000,
                              decision_time=res.decision_time, t_exec=env.clock, t_last_frame=last_frame_t,
                              backend=m["backend"], ledger=res.ledger))
    errs = parallel(eps, run, workers)
    print(f"factorial {model} shard {shard}: {len(eps)} episodes, {errs} errors")


# ---- calibration collection

def _branch_row(ep, env, d, a, mode, cheap):
    x_full = env.x()
    return dict(key=ep.key, scenario=ep.scenario, seed=ep.seed, intervention=a, mode=mode,
                x=env.x() if mode == "after_probe" else env.x(probe=False),
                x_noflag=env.x(use_evidence=False) if mode == "after_probe" else env.x(probe=False),
                x_pf=env.x(probe=False), signal=d["signal"], action=d["action"], target=d["target"],
                identified=bool(d["identified"]), correct_action=ep.correct_action,
                cls=outcome_class(bool(d["identified"]), d["action"], ep.correct_action),
                latency=d["latency"], ktokens=d["ktokens"], evidence=d["evidence"],
                cheap_action=cheap["action"] if cheap else None, cheap_target=cheap["target"] if cheap else None,
                verbal_conf=d["verbal_conf"], vote_share=d["vote_share"], _unused=len(x_full))


def stage_collect(cfg, model, shard, workers):
    ctx = build_ctx(cfg, model, perturbed(cfg), final_mode="raw")
    od = out_dir(cfg, model)
    p_rows, p_perc, p_det = od / "calib_rows.jsonl", od / "calib_perception.jsonl", od / "calib_det.jsonl"
    done = jsonl_done(p_rows, lambda r: r["key"])
    eps = [e for e in episodes(cfg, ["calibration"], shard) if e.key not in done]

    def run(ep):
        import uuid
        batch = uuid.uuid4().hex[:12]
        rows, perc_rows, det_rows = [], [], []
        # after-probe branches (allocator): cheap call, then each intervention from the same state
        base = SimEnv(ep, ctx)
        d0 = base.call("none", probe=True)
        rows.append(_branch_row(ep, base, d0, "none", "after_probe", d0))
        for a in [a for a in INTERVENTIONS if a != "none"] + list(EXTRA):
            env = SimEnv(ep, ctx)
            env.call("none", probe=True)                       # cache hit, identical state
            if SPEC[a][0]:
                env.look()
            d = env.call(a)
            rows.append(_branch_row(ep, env, d, a, "after_probe", env.cheap))
        # probe-free branches (fixed policies, probe-free allocator)
        for a in list(INTERVENTIONS) + list(EXTRA):
            env = SimEnv(ep, ctx)
            if SPEC[a][0]:
                env.look()
            d = env.call(a)
            rows.append(_branch_row(ep, env, d, a, "no_probe", None))
        # perception statistics (ground truth is allowed on the calibration block)
        f0 = base.f0
        for k, xy in f0.tags.items():
            if not f0.memory:
                tx, ty = f0.tag_truth_pos[k]
                perc_rows.append(dict(kind="loc", err=float(np.hypot(xy[0] - tx, xy[1] - ty)), key=ep.key))
        rcf = rc_frame(ep, ctx.perception, "top" if not f0.memory else "side", base.clock + T_RC, f0, ctx.cache_dir)
        for k in set(f0.tags) & set(rcf.tags):
            perc_rows.append(dict(kind="handoff", swapped=rcf.tag_truth[k] != f0.tag_truth[k], key=ep.key,
                                  memory=bool(f0.memory)))
        if f0.memory:
            for o in ep.spec.objects:
                perc_rows.append(dict(kind="memory", moved=o.moved_to is not None, age=60.0, key=ep.key))
        perc_rows.append(dict(kind="target_speed", speed=ep.target_speed, key=ep.key))
        for o in ep.spec.objects:
            perc_rows.append(dict(kind="obj_speed", speed=float(np.hypot(*o.vel[:2])), key=ep.key))
        for k in (base.candidates or sorted(f0.tags)):
            det_rows.append(dict(f=base.eta_features(k, f0), detected=k in rcf.tags, revealed=False, key=ep.key))
        envl = SimEnv(ep, ctx)
        envl.look()
        side = envl.frames[-1]
        if ep.target is not None:
            newk = [k for k, oid in side.tag_truth.items() if oid == ep.target and k not in f0.tags]
            if newk:
                rc2 = rc_frame(ep, ctx.perception, "side", envl.clock + T_RC, side, ctx.cache_dir)
                det_rows.append(dict(f=envl.eta_features(newk[0], side), detected=newk[0] in rc2.tags, revealed=True,
                                   key=ep.key))
        for group in (perc_rows, det_rows, rows):
            for r in group:
                r["batch"] = batch
        append_many(p_perc, perc_rows)
        append_many(p_det, det_rows)
        append_many(p_rows, rows)                 # written last: its presence marks the episode complete

    errs = parallel(eps, run, workers)
    print(f"collect {model} shard {shard}: {len(eps)} episodes, {errs} errors")


def _load(path):
    return [json.loads(l) for l in open(path)] if Path(path).exists() else []


def _scn(key: str) -> str:
    return key.rsplit("-", 1)[0]


def fit_estimators(cfg, model, exclude=()):
    """Fit all estimators from the calibration block. exclude: scenario families left out (leave-one-scenario-out)."""
    od = out_dir(cfg, model)
    ex = set(exclude)
    rows = [r for r in _load(od / "calib_rows.jsonl") if _scn(r["key"]) not in ex]
    ok = {r.get("batch") for r in rows}           # batches whose episode finished (see stage_collect)
    perc = [r for r in _load(od / "calib_perception.jsonl") if r.get("batch") in ok and _scn(r["key"]) not in ex]
    det = [r for r in _load(od / "calib_det.jsonl") if r.get("batch") in ok and _scn(r["key"]) not in ex]
    after = [r for r in rows if r["mode"] == "after_probe"]
    nop = [r for r in rows if r["mode"] == "no_probe"]
    est = Estimators()
    est.stage1.fit(after)
    est.stage2.fit(after)
    est.stage2_no_flag.fit([dict(r, x=r["x_noflag"]) for r in after])
    est.stage1_probe_free.fit([dict(r, x=r["x_pf"]) for r in nop])
    est.stage2_probe_free.fit([dict(r, x=r["x_pf"]) for r in nop])
    tmp = Estimators()
    tmp.fit(after, perc, [(d["f"], d["detected"], d["revealed"]) for d in det])
    for attr in ("eta", "eps", "sigma", "h", "latency", "tokens", "target_speeds", "speed_prior", "eta_unobserved", "keep_choice"):
        setattr(est, attr, getattr(tmp, attr))
    est.oof = cross_fit_stage1(after, k=cfg.get("cross_fit_k", 5))
    return est, rows, after


def stage_fit(cfg, model):
    od = out_dir(cfg, model)
    est, rows, after = fit_estimators(cfg, model)
    with open(od / "estimators.pkl", "wb") as fh:
        pickle.dump(est, fh)
    summ = dict(n_rows=len(rows), n_episodes=len({r['key'] for r in rows}), eps=est.eps, sigma=est.sigma, h=est.h,
                eta_prior=est.eta.prior, eta_unobserved=est.eta_unobserved,
                latency_median={a: float(np.median(v)) for a, v in est.latency.items()},
                class_counts={a: {c: sum(r["cls"] == c for r in after if r["intervention"] == a)
                                  for c in ("correct_pick", "correct_abstain", "other_pick", "unneeded_abstain")}
                              for a in INTERVENTIONS})
    (od / "estimators_summary.json").write_text(json.dumps(summ, indent=1))
    print(json.dumps(summ, indent=1))


def load_est(cfg, model):
    with open(out_dir(cfg, model) / "estimators.pkl", "rb") as fh:
        return pickle.load(fh)


def stage3(cfg, model, workers):
    """Realized utilities of cheap -> a -> final step on calibration episodes with out-of-fold stage 1."""
    est = load_est(cfg, model)
    od = out_dir(cfg, model)
    path = od / "stage3.jsonl"
    done = jsonl_done(path, lambda r: (r["key"], r["intervention"]))
    eps = episodes(cfg, ["calibration"])

    ctx = build_ctx(cfg, model, perturbed(cfg), est=est, final_mode="full")

    def run(ep):
        for a in INTERVENTIONS:
            if (ep.key, a) in done:
                continue
            env = SimEnv(ep, ctx, stage1_override=est.oof.get(ep.key, est.stage1))
            env.call("none", probe=True)
            if a != "none":
                if SPEC[a][0]:
                    env.look()
                d = env.call(a)
            else:
                d = env.cheap
            x, sig = env.x(), TableAllocator.signature(env.cheap, env.env_feats())
            res = env.finish(d, a)
            append(path, dict(key=ep.key, intervention=a, x=x, signature=list(sig), utility=res.utility,
                              success=res.success, wrong=res.wrong))
    parallel(eps, run, workers)
    rows = _load(path)
    for r in rows:
        r["signature"] = tuple(r["signature"])
    table = TableAllocator(m=cfg.get("table_m", 6)).fit(rows)
    tree = TreeAllocator(depth=cfg.get("tree_depth", 3)).fit(rows)
    with open(od / "learned_allocators.pkl", "wb") as fh:
        pickle.dump(dict(table=table, tree=tree), fh)
    print(f"stage3 {model}: {len(rows)} rows")


def primary(cfg) -> str:
    """Primary allocator policy (amendment A10: probe-free variant in the final runs)."""
    return cfg.get("primary_allocator", "allocator")


def run_policies(cfg, model, block, arms, shard, workers, tau_esc=0.7, tau_budget=0.7, out_name=None, only=None,
                 delta=0.0):
    est = load_est(cfg, model)
    learned = pickle.load(open(out_dir(cfg, model) / "learned_allocators.pkl", "rb"))
    path = out_dir(cfg, model) / (out_name or f"policies_{block}.jsonl")
    done = jsonl_done(path, lambda r: (r["key"], r["policy"], r["arm"]))
    eps = episodes(cfg, [block], shard)
    names = list(all_policies(tau_esc, tau_budget, learned["table"], learned["tree"]))
    if only:
        names = [n for n in names if n in only]

    ctxs = {arm: build_ctx(cfg, model, perturbed(cfg), est=est, final_mode=arm) for arm in arms}
    for c in ctxs.values():
        c.delta = float(delta)
    pols = all_policies(tau_esc, tau_budget, learned["table"], learned["tree"])

    def run(ep):
        for arm in arms:
            ctx = ctxs[arm]
            for name in names:
                if (ep.key, name, arm) in done:
                    continue
                env = SimEnv(ep, ctx)
                res = pols[name](env)
                row = dict(key=ep.key, scenario=ep.scenario, seed=ep.seed, model=model, policy=name, arm=arm,
                           **{k: v for k, v in asdict(res).items() if k not in ("trace",)}, trace=res.trace)
                append(path, row)
    errs = parallel(eps, run, workers)
    print(f"{block} {model} shard {shard}: {len(eps)} episodes x {len(names)} policies x {len(arms)} arms, {errs} errors")


def select_delta(cfg, model, workers):
    """Allocator tie-break margin (amendment A7), chosen on validation by mean utility; ties -> smaller delta."""
    import pandas as pd
    od = out_dir(cfg, model)
    res = {}
    for d in cfg.get("delta_grid", [0.0, 0.01, 0.02, 0.05]):
        run_policies(cfg, model, "validation", ["full"], (0, 1), workers, out_name=f"alloc_delta_{d}.jsonl",
                     only={primary(cfg)}, delta=d)
        res[d] = float(pd.DataFrame(_load(od / f"alloc_delta_{d}.jsonl")).utility.mean())
    best = max(res.values())
    delta = min(d for d, u in res.items() if u >= best - 1e-12)
    print(f"delta grid {res} -> delta = {delta}")
    return delta, res


def stage_validate(cfg, model, shard, workers):
    if shard[1] > 1:
        raise SystemExit("validate runs unsharded (it selects hyper-parameters)")
    delta, dres = select_delta(cfg, model, workers)
    run_policies(cfg, model, "validation", ["full"], shard, workers, delta=delta)
    stage_select(cfg, model, workers, delta=delta, delta_grid=dres)


def stage_select(cfg, model, workers, delta=0.0, delta_grid=None):
    """Choose best fixed configuration, escalation threshold and budget-matched threshold on validation."""
    import pandas as pd
    od = out_dir(cfg, model)
    df = pd.DataFrame(_load(od / "policies_validation.jsonl"))
    fixed = df[df.policy.str.startswith("fixed_")].groupby("policy").utility.mean()
    best_fixed = fixed.idxmax()
    alloc_time = df[df.policy == primary(cfg)].decision_time.mean()     # budget matched to the primary allocator
    grid = cfg.get("tau_grid", [0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9])
    res = {}
    for tau in grid:
        run_policies(cfg, model, "validation", ["full"], (0, 1), workers, tau_esc=tau, tau_budget=tau,
                     out_name=f"esc_tau_{tau}.jsonl", only={"conf_escalation"})
        d = pd.DataFrame(_load(od / f"esc_tau_{tau}.jsonl"))
        res[tau] = (d.utility.mean(), d.decision_time.mean())
    tau_esc = max(res, key=lambda t: res[t][0])
    tau_budget = min(res, key=lambda t: abs(res[t][1] - alloc_time))
    sel = dict(primary=primary(cfg), best_fixed=best_fixed, fixed_utilities=fixed.to_dict(), tau_esc=tau_esc, tau_budget=tau_budget,
               delta=delta, delta_grid={str(k): v for k, v in (delta_grid or {}).items()},
               allocator_mean_time=float(alloc_time), escalation_grid={str(k): v for k, v in res.items()})
    (od / "selection.json").write_text(json.dumps(sel, indent=1))
    print(json.dumps(sel, indent=1))


def stage_test(cfg, model, shard, workers):
    sel = json.loads((out_dir(cfg, model) / "selection.json").read_text())
    run_policies(cfg, model, "test", ["full", "no_rc"], shard, workers, sel["tau_esc"], sel["tau_budget"],
                 delta=sel.get("delta", 0.0))


def measure_eps(cfg, pc, n_seeds=None):
    """Swap rate at hand-offs for perception config pc, measured on calibration scenes (no model calls)."""
    perc = make_perception(cfg, pc)
    sw = tot = 0
    for ep in episodes(cfg, ["calibration"]):
        _, f0 = initial_frames(ep, perc, cfg["cache"])
        if f0.memory:                      # memory-gap hand-offs are not identity swaps (see Estimators.fit)
            continue
        rcf = rc_frame(ep, perc, "top", T_RC, f0, cfg["cache"])
        for k in set(f0.tags) & set(rcf.tags):
            tot += 1
            sw += rcf.tag_truth[k] != f0.tag_truth[k]
    return sw / max(tot, 1)


def stage_sweep(cfg, model, shard, workers):
    """H6: identity-swap sweep. Test block, both arms, a few policies; the estimators' eps is replaced by the
    swap rate measured at each level, so eps* - eps is the Prop. 4 prediction at that level."""
    import copy
    sc = cfg.get("sweep", {})
    grid = sc.get("p_swap", [0.0, 0.05, 0.1, 0.2, 0.35])
    pols_used = set(sc.get("policies", ["allocator", "fixed_none", "fixed_think", "fixed_sample"]))
    sel = json.loads((out_dir(cfg, model) / "selection.json").read_text())
    learned = pickle.load(open(out_dir(cfg, model) / "learned_allocators.pkl", "rb"))
    base_est = load_est(cfg, model)
    path = out_dir(cfg, model) / "sweep.jsonl"
    done = jsonl_done(path, lambda r: (r["key"], r["policy"], r["arm"], r["p_swap"]))
    pols = all_policies(sel["tau_esc"], sel["tau_budget"], learned["table"], learned["tree"])
    eps_list = sc.get("scenarios", ["S5", "S5D", "S5S", "S9", "S1", "S2", "S3"])
    for ps in grid:
        base = perturbed(cfg)
        pc = PerceptionConfig(name=f"swap{ps:g}", sigma_loc=base.sigma_loc, p_miss=base.p_miss, p_swap=ps)
        est = copy.copy(base_est)
        est.eps = measure_eps(cfg, pc)
        ctxs = {arm: build_ctx(cfg, model, pc, est=est, final_mode=arm) for arm in ("full", "no_rc")}
        for c in ctxs.values():
            c.delta = float(sel.get("delta", 0.0))
        eps_ = episodes(cfg, [sc.get("block", "test")], shard, eps_list)

        def run(ep, ps=ps, ctxs=ctxs, est=est):
            for arm, ctx in ctxs.items():
                for name in pols_used:
                    if (ep.key, name, arm, ps) in done:
                        continue
                    env = SimEnv(ep, ctx)
                    res = pols[name](env)
                    fin = next((t for t in reversed(res.trace) if t.get("step") == "final"), {})
                    append(path, dict(key=ep.key, scenario=ep.scenario, seed=ep.seed, policy=name, arm=arm, p_swap=ps,
                                      eps_measured=est.eps, eps_star=fin.get("eps_star"), utility=res.utility,
                                      success=res.success, wrong=res.wrong, abstained=res.abstained,
                                      moving=ep.target_speed > 0, choice=fin.get("choice")))
        print(f"sweep p_swap={ps}: measured eps={est.eps:.3f}")
        parallel(eps_, run, workers)


def stage_lamsweep(cfg, model, shard, workers):
    """Secondary analysis: price of time lambda_t. For each level, the best fixed policy is re-selected on
    validation, then the primary allocator, the full allocator and all fixed policies run on the test block
    (full arm). Estimators, delta and thresholds stay as selected at the main lambda_t."""
    import pandas as pd
    grid = cfg.get("lam_sweep", {}).get("t", [])
    if not grid:
        print("lamsweep: no lam_sweep.t in config"); return
    sel = json.loads((out_dir(cfg, model) / "selection.json").read_text())
    learned = pickle.load(open(out_dir(cfg, model) / "learned_allocators.pkl", "rb"))
    est = load_est(cfg, model)
    pols = all_policies(sel["tau_esc"], sel["tau_budget"], learned["table"], learned["tree"])
    names = sorted({primary(cfg), "allocator"} | {n for n in pols if n.startswith("fixed_")})
    path = out_dir(cfg, model) / "policies_lam.jsonl"
    done = jsonl_done(path, lambda r: (r["key"], r["policy"], r["lam_t"], r["block"]))
    for lt in grid:
        ctx = build_ctx(cfg, model, perturbed(cfg), est=est, final_mode="full")
        ctx.delta, ctx.lam_t = float(sel.get("delta", 0.0)), float(lt)
        for block in ("validation", "test"):
            eps_ = episodes(cfg, [block], shard if block == "test" else (0, 1))

            def run(ep, ctx=ctx, lt=lt, block=block):
                for name in names:
                    if (ep.key, name, lt, block) in done:
                        continue
                    res = pols[name](SimEnv(ep, ctx))
                    append(path, dict(key=ep.key, scenario=ep.scenario, seed=ep.seed, model=model, policy=name,
                                      lam_t=lt, block=block, utility=res.utility, success=res.success,
                                      wrong=res.wrong, abstained=res.abstained, decision_time=res.decision_time,
                                      intervention=res.intervention))
            parallel(eps_, run, workers)
        print(f"lamsweep {model}: lambda_t={lt} done")
    df = pd.DataFrame(_load(path))
    v = df[(df.block == "validation") & df.policy.str.startswith("fixed_")]
    best = {str(lt): g.groupby("policy").utility.mean().idxmax() for lt, g in v.groupby("lam_t")}
    (out_dir(cfg, model) / "selection_lam.json").write_text(json.dumps(dict(best_fixed=best), indent=1))
    print("lamsweep best fixed per lambda_t:", best)


# ---- v8.4: reviewer baselines and weight sensitivity

WEIGHT_GRID = [(0.5, 0.0), (2.0, 0.0), (5.0, 0.0), (1.0, 0.02)]   # (lam_w, lam_c per 1k tokens); main = (1, 0)


def _stage3pf(cfg, model, workers):
    """Probe-free realized utilities on the calibration block (no initial call): a -> final step, for the
    probe-free decision tree. Model calls are the calibration no-probe calls (cache hits)."""
    est = load_est(cfg, model)
    path = out_dir(cfg, model) / "stage3pf.jsonl"
    done = jsonl_done(path, lambda r: (r["key"], r["intervention"]))
    ctx = build_ctx(cfg, model, perturbed(cfg), est=est, final_mode="full")

    def run(ep):
        for a in INTERVENTIONS:
            if (ep.key, a) in done:
                continue
            env = SimEnv(ep, ctx, stage1_override=est.oof.get(ep.key, est.stage1))
            if SPEC[a][0]:
                env.look()
            d = env.call(a)
            x = env.x(probe=False)
            res = env.finish(d, a)
            append(path, dict(key=ep.key, intervention=a, x=x, utility=res.utility, success=res.success,
                              wrong=res.wrong, abstained=res.abstained, decision_time=res.decision_time,
                              ktokens=res.ktokens))
    parallel(episodes(cfg, ["calibration"]), run, workers)
    rows = _load(path)
    tree = TreeAllocator(depth=cfg.get("tree_depth", 3), name="tree_pf").fit(rows)
    with open(out_dir(cfg, model) / "learned_pf.pkl", "wb") as fh:
        pickle.dump(dict(tree_pf=tree), fh)
    print(f"stage3pf {model}: {len(rows)} rows")
    return tree


def stage_baselines(cfg, model, shard, workers):
    """Reviewer baselines, main utility weights. (1) Perception rule: its parameters (candidate threshold,
    staleness limit, kind of look) are selected on the validation block; the selected rule runs on the test
    block. (2) Probe-free decision tree, trained on probe-free calibration utilities (stage3pf)."""
    import pandas as pd
    from .allocator import rule_policies
    tree = _stage3pf(cfg, model, workers)
    sel = json.loads((out_dir(cfg, model) / "selection.json").read_text())
    pols = all_policies(sel["tau_esc"], sel["tau_budget"], None, None, tree_pf=tree, extras=True)
    rules = sorted(rule_policies())
    ctx = build_ctx(cfg, model, perturbed(cfg), est=load_est(cfg, model), final_mode="full")
    ctx.delta = float(sel.get("delta", 0.0))
    path = out_dir(cfg, model) / "policies_extra.jsonl"
    done = jsonl_done(path, lambda r: (r["key"], r["policy"], r["block"]))

    def runner(names, block):
        def run(ep):
            for name in names:
                if (ep.key, name, block) in done:
                    continue
                res = pols[name](SimEnv(ep, ctx))
                append(path, dict(key=ep.key, scenario=ep.scenario, seed=ep.seed, model=model, policy=name,
                                  block=block, arm="full", utility=res.utility, success=res.success, wrong=res.wrong,
                                  abstained=res.abstained, decision_time=res.decision_time, ktokens=res.ktokens,
                                  intervention=res.intervention))
        return run
    parallel(episodes(cfg, ["validation"]), runner(rules, "validation"), workers)
    df = pd.DataFrame(_load(path))
    v = df[(df.block == "validation") & df.policy.str.startswith("rule|")].groupby("policy").utility.mean()
    best = v.idxmax()
    (out_dir(cfg, model) / "selection_rule.json").write_text(json.dumps(
        dict(best_rule=best, validation_utility={k: round(float(x), 4) for k, x in v.sort_values().items()}), indent=1))
    print(f"baselines {model}: rule selected on validation = {best} ({v.max():.3f})")
    parallel(episodes(cfg, ["test"], shard), runner([best, "allocator_tree_pf"], "test"), workers)
    print(f"baselines {model}: done")


def stage_wsweep(cfg, model, shard, workers):
    """Secondary: wrong-action penalty and compute cost. At each (lam_w, lam_c) the best fixed configuration is
    re-selected on validation; the primary allocator and all fixed policies run on the
    test block (full arm). Estimators, delta and thresholds stay as selected at the main weights.
    The perception rule is not re-run here (its parameters are selected at the main weights only)."""
    import pandas as pd
    grid = [tuple(g) for g in cfg.get("weight_sweep", WEIGHT_GRID)]
    sel = json.loads((out_dir(cfg, model) / "selection.json").read_text())
    est = load_est(cfg, model)
    pols = all_policies(sel["tau_esc"], sel["tau_budget"], None, None, extras=True)
    names = sorted({primary(cfg)} | {n for n in pols if n.startswith("fixed_")})
    path = out_dir(cfg, model) / "policies_w.jsonl"
    done = jsonl_done(path, lambda r: (r["key"], r["policy"], r["lam_w"], r["lam_c"], r["block"]))
    for lw, lc in grid:
        ctx = build_ctx(cfg, model, perturbed(cfg), est=est, final_mode="full")
        ctx.delta, ctx.lam_w, ctx.lam_c = float(sel.get("delta", 0.0)), float(lw), float(lc)
        for block in ("validation", "test"):
            eps_ = episodes(cfg, [block], shard if block == "test" else (0, 1))

            run_names = names if block == "test" else [n for n in names if n.startswith("fixed_")]

            def run(ep, ctx=ctx, lw=lw, lc=lc, block=block, run_names=run_names):
                for name in run_names:
                    if (ep.key, name, lw, lc, block) in done:
                        continue
                    res = pols[name](SimEnv(ep, ctx))
                    append(path, dict(key=ep.key, scenario=ep.scenario, seed=ep.seed, model=model, policy=name,
                                      lam_w=lw, lam_c=lc, block=block, utility=res.utility, success=res.success,
                                      wrong=res.wrong, abstained=res.abstained, decision_time=res.decision_time,
                                      ktokens=res.ktokens, intervention=res.intervention))
            parallel(eps_, run, workers)
        print(f"wsweep {model}: lam_w={lw} lam_c={lc} done")
    df = pd.DataFrame(_load(path))
    v = df[(df.block == "validation") & df.policy.str.startswith("fixed_")]
    best = {f"{lw}|{lc}": g.groupby("policy").utility.mean().idxmax() for (lw, lc), g in v.groupby(["lam_w", "lam_c"])}
    (out_dir(cfg, model) / "selection_w.json").write_text(json.dumps(dict(best_fixed=best), indent=1))
    print("wsweep best fixed:", best)


# ---- v8.6: E1-E3 on fresh seeds with frozen v8.5 policies (protocol/E1-E3_ANALYSIS_PROTOCOL.md)

E3_MODES = ("none", "det", "oracle")      # E3 validity variants of the probe-free allocator (prob = primary)


def _frozen_dir(cfg, model=None):
    d = Path(cfg["frozen_from"])
    return d / model if model else d


def verify_frozen(cfg):
    """Refuse to run unless every frozen v8.5 artifact for this environment matches the committed manifest;
    then copy the latency model into the run folder (build_ctx reads it there)."""
    import shutil
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
    from freeze_manifest import MANIFEST, check
    manifest = json.loads(Path(cfg.get("manifest", MANIFEST)).read_text())
    bad = check(manifest, _frozen_dir(cfg), cfg["env_id"])
    if bad:
        raise StageFailed("frozen artifacts differ from protocol/frozen_v85_manifest.json: " + "; ".join(bad[:5]))
    Path(cfg["out"]).mkdir(parents=True, exist_ok=True)
    shutil.copy(_frozen_dir(cfg) / "latency_model.json", Path(cfg["out"]) / "latency_model.json")
    return manifest


def _frozen(cfg, model):
    fd = _frozen_dir(cfg, model)
    with open(fd / "estimators.pkl", "rb") as fh:
        est = pickle.load(fh)
    with open(fd / "learned_allocators.pkl", "rb") as fh:
        learned = pickle.load(fh)
    with open(fd / "learned_pf.pkl", "rb") as fh:
        tree_pf = pickle.load(fh)["tree_pf"]
    sel = json.loads((fd / "selection.json").read_text())
    rule = json.loads((fd / "selection_rule.json").read_text())["best_rule"]
    return est, learned, tree_pf, sel, rule


def _cond(cfg):
    c = cfg.get("condition", {})
    return dict(name=c.get("name", "nominal"), kappa=float(cfg.get("kappa", 1.0)),
                speed_scale=float(cfg.get("speed_scale", 1.0)), e3=bool(c.get("e3", True)),
                **({"e4": True} if c.get("e4") else {}))


def stage_kselect(cfg, model, shard, workers):
    """E1 latency, fair baselines: under the declared slow-down kappa, re-select the best fixed configuration
    and the perception-rule settings on the VALIDATION block (never the test block), as the allocator is
    re-informed by kappa. Writes selection_kappa.json in the run folder."""
    import dataclasses
    import pandas as pd
    from .allocator import rule_policies
    verify_frozen(cfg)
    cond = _cond(cfg)
    est, learned, tree_pf, sel, _ = _frozen(cfg, model)
    ctx = build_ctx(cfg, model, perturbed(cfg), est=est, final_mode="full")
    ctx = dataclasses.replace(ctx, delta=float(sel.get("delta", 0.0)))
    pols = all_policies(sel["tau_esc"], sel["tau_budget"], None, None, extras=True)
    names = sorted([n for n in pols if n.startswith("fixed_")] + sorted(rule_policies()))
    path = out_dir(cfg, model) / f"kselect_{cond['name']}.jsonl"
    done = jsonl_done(path, lambda r: (r["key"], r["policy"]))

    def run(ep):
        for name in names:
            if (ep.key, name) in done:
                continue
            t0 = time.time()
            res = pols[name](SimEnv(ep, ctx))
            append(path, dict(key=ep.key, scenario=ep.scenario, seed=ep.seed, model=model, policy=name,
                              utility=res.utility, calls=res.ledger.get("calls", 0),
                              parse_fail=res.ledger.get("parse_fail", 0), cache_hits=res.ledger.get("cache_hits", 0),
                              wall_episode_s=round(time.time() - t0, 3)))
    t_start = time.time()
    parallel(episodes(cfg, ["validation"]), run, workers)
    wall = round(time.time() - t_start, 1)
    df = pd.DataFrame(_load(path))
    m = df.groupby("policy").utility.mean()
    fx, ru = m[m.index.str.startswith("fixed_")], m[m.index.str.startswith("rule|")]
    out = dict(condition=cond, best_fixed=fx.idxmax(), best_rule=ru.idxmax(),
               validation_utility={k: round(float(v), 4) for k, v in m.items()},
               validation_seeds=cfg["seeds"]["validation"], wall_s_last_session=wall)
    (out_dir(cfg, model) / f"selection_kappa_{cond['name']}.json").write_text(json.dumps(out, indent=1))
    print(f"kselect {model} {cond['name']}: best fixed {out['best_fixed']}, rule {out['best_rule']}")


def confirm_policies(cfg, model, ctx):
    """name -> (policy callable, ctx) for one condition; every policy frozen at v8.5."""
    import dataclasses
    cond = _cond(cfg)
    est, learned, tree_pf, sel, rule = _frozen(cfg, model)
    base = dataclasses.replace(ctx, est=est, delta=float(sel.get("delta", 0.0)))
    pols = all_policies(sel["tau_esc"], sel["tau_budget"], learned["table"], learned["tree"], tree_pf, extras=True)
    shifted_latency = cond["kappa"] != 1.0
    allo = dataclasses.replace(base, declare_kappa=shifted_latency)          # declared kappa (primary)
    if cond.get("e4"):
        # v8.7.0 E4: five final-step arms on one upstream trajectory (the primary's). Every arm plans with the
        # frozen probabilistic validity, so its model calls are cache hits of the primary's; only the
        # final-action step differs. The primary runs first in each episode (dict order).
        assert not shifted_latency and cond.get("speed_scale", 1.0) in (1.0, None), "E4 is nominal only"
        pf = pols["allocator_probe_free"]
        return {"allocator_probe_free": (pf, allo),                                          # Prob (registered)
                "pf_final_always_rc": (pf, dataclasses.replace(allo, final_gate="always_rc")),   # RC (new)
                "pf_final_none": (pf, dataclasses.replace(allo, validity_mode="prob", final_validity_mode="none")),
                "pf_final_det": (pf, dataclasses.replace(allo, validity_mode="prob", final_validity_mode="det")),
                "pf_final_oracle": (pf, dataclasses.replace(allo, validity_mode="prob", final_validity_mode="oracle"))}
    out = {"allocator_probe_free": (pols["allocator_probe_free"], allo),
           "allocator": (pols["allocator"], allo),
           "allocator_tree": (pols["allocator_tree"], base),
           "allocator_tree_pf": (pols["allocator_tree_pf"], base),
           "rule": (pols[rule], base),
           "budget_matched_escalation": (pols["budget_matched_escalation"], base)}
    out.update({n: (pols[n], base) for n in pols if n.startswith("fixed_")})
    if shifted_latency:
        aware = dataclasses.replace(base, latency_aware=True)
        ks = json.loads((out_dir(cfg, model) / f"selection_kappa_{cond['name']}.json").read_text())
        out.update({"allocator_probe_free_undeclared": (pols["allocator_probe_free"], base),
                    "allocator_tree_lat": (pols["allocator_tree"], aware),
                    "allocator_tree_pf_lat": (pols["allocator_tree_pf"], aware),
                    "rule_kappa": (pols[ks["best_rule"]], base)})
    if cond["e3"]:
        for mode in E3_MODES:
            # full variant: this validity mode in planning (intervention choice) AND in the final-action step
            out[f"pf_validity_{mode}"] = (pols["allocator_probe_free"], dataclasses.replace(allo, validity_mode=mode))
            # v8.6.1 decomposition: probabilistic validity in planning, this mode in the final step only. It
            # gathers exactly the evidence of allocator_probe_free (same interventions, so every model call is
            # a cache hit), so its difference from allocator_probe_free is the final-step effect alone.
            out[f"pf_final_{mode}"] = (pols["allocator_probe_free"],
                                       dataclasses.replace(allo, validity_mode="prob", final_validity_mode=mode))
    return out


def e4_stratum(ep):
    """E4 strata, by rule from the scenario specification (fixed before the runs): stale memory if the decision view
    is a memory frame by design (S4, S10, B4), else moving if the target moves, else static."""
    if getattr(ep, "stale_top", False):
        return "stale_memory"
    return "moving" if ep.target_speed > 0 else "static"


def stage_confirm(cfg, model, shard, workers):
    """E1-E3: every frozen policy on the fresh test block (seeds 80-109) under this config's condition.
    Never fits or selects. Writes confirm_<condition>.jsonl in the run folder."""
    manifest = verify_frozen(cfg)
    cond = _cond(cfg)
    ctx = build_ctx(cfg, model, perturbed(cfg), final_mode="full")
    pols = confirm_policies(cfg, model, ctx)
    path = out_dir(cfg, model) / f"confirm_{cond['name']}.jsonl"
    meta_p0 = out_dir(cfg, model) / f"confirm_{cond['name']}_meta.json"
    prev = json.loads(meta_p0.read_text()).get("sessions", []) if meta_p0.exists() else []
    meta_p0.write_text(json.dumps(dict(
        condition=cond, policies=sorted(pols), seeds=cfg["seeds"]["test"], scenarios=cfg["scenarios"],
        manifest_source=manifest["source_commit"], manifest_sha256=manifest.get("sha256"),
        code_version=_code_version(), sessions=prev), indent=1))
    done = jsonl_done(path, lambda r: (r["key"], r["policy"]))
    err_path = out_dir(cfg, model) / f"confirm_{cond['name']}_errors.jsonl"

    def run(ep):
        failed = []
        for name, (fn, c) in pols.items():
            if (ep.key, name) in done:
                continue
            t0 = time.time()
            try:
                res = fn(SimEnv(ep, c))
            except Exception as e:                 # infrastructure failure: logged, rerun on resume (once)
                append(err_path, dict(key=ep.key, policy=name, error=f"{type(e).__name__}: {e}"[:500],
                                      at=time.strftime("%Y-%m-%dT%H:%M:%S")))
                failed.append(name)
                continue
            final = next((s.get("choice") for s in reversed(res.trace) if s.get("step") == "final"), None)
            append(path, dict(key=ep.key, base_key=ep.base_key, scenario=ep.scenario, seed=ep.seed, model=model,
                              policy=name, condition=cond["name"], kappa=cond["kappa"], speed_scale=cond["speed_scale"],
                              utility=res.utility, success=res.success, wrong=res.wrong, abstained=res.abstained,
                              outcome=res.outcome, decision_time=res.decision_time, ktokens=res.ktokens,
                              calls=res.calls, intervention=res.intervention, raw_identified=res.raw_identified,
                              final_choice=final, target_graspable_exec=res.target_graspable_exec,
                              evidence=[s.get("intervention", "look") for s in res.trace if s.get("step") in ("call", "look")],
                              ledger=res.ledger, wall_episode_s=round(time.time() - t0, 3),
                              validity_log=res.validity_log,
                              validity_eval=res.validity_eval,
                              **({"planning": res.planning, "e4_stratum": e4_stratum(ep)} if cond.get("e4") else {})))
        if failed:
            raise RuntimeError(f"{ep.key}: {len(failed)} policies failed: {failed[:3]}")
    t_start = time.time()
    parallel(episodes(cfg, ["test"], shard), run, workers)
    meta_p = out_dir(cfg, model) / f"confirm_{cond['name']}_meta.json"
    meta = json.loads(meta_p.read_text())
    meta.setdefault("sessions", []).append(dict(shard=shard, workers=workers, wall_s=round(time.time() - t_start, 1),
                                                finished=time.strftime("%Y-%m-%dT%H:%M:%S")))
    meta_p.write_text(json.dumps(meta, indent=1))
    print(f"confirm {model} {cond['name']}: done")


def _code_version():
    p = Path(__file__).resolve().parents[1] / "kaggle_run" / "CODE_VERSION"
    return p.read_text().strip() if p.exists() else "unknown"


LOSO_GROUPS = {"S5D": ("S5D", "S5D0"), "S5D0": None}   # S5-D and its stopped-belt control leave together


def stage_loso(cfg, model, shard, workers):
    """Leave-one-scenario-out: for each scenario family, refit every estimator on the calibration block of the
    OTHER families, then run the primary allocator on that family's test episodes (full final-action step).
    delta and thresholds stay as selected on validation; the comparison policies are the main test runs."""
    sel = json.loads((out_dir(cfg, model) / "selection.json").read_text())
    path = out_dir(cfg, model) / "loso.jsonl"
    done = jsonl_done(path, lambda r: (r["key"], r["policy"]))
    name = primary(cfg)
    for scn in cfg["scenarios"]:
        grp = LOSO_GROUPS.get(scn, (scn,))
        if grp is None:
            continue
        eps_ = [e for e in episodes(cfg, ["test"], shard) if e.scenario in grp]
        if all((e.key, name) in done for e in eps_):
            continue
        est, _, after = fit_estimators(cfg, model, exclude=grp)
        ctx = build_ctx(cfg, model, perturbed(cfg), est=est, final_mode="full")
        ctx.delta = float(sel.get("delta", 0.0))
        pol = all_policies(sel["tau_esc"], sel["tau_budget"], None, None)[name]

        def run(ep, ctx=ctx, pol=pol, grp=grp):
            if (ep.key, name) in done:
                return
            res = pol(SimEnv(ep, ctx))
            append(path, dict(key=ep.key, scenario=ep.scenario, seed=ep.seed, model=model, policy=name,
                              held_out="+".join(grp), utility=res.utility, success=res.success, wrong=res.wrong,
                              abstained=res.abstained, decision_time=res.decision_time,
                              intervention=res.intervention))
        parallel(eps_, run, workers)
        print(f"loso {model}: {'+'.join(grp)} held out ({len(after)} calibration rows left), {len(eps_)} test episodes")


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("config")
    ap.add_argument("--stage", required=True,
                    choices=["smoke", "latency", "latency_refit", "factorial", "collect", "fit", "stage3", "validate", "select", "test",
                             "sweep", "lamsweep", "loso", "baselines", "wsweep", "kselect", "confirm"])
    ap.add_argument("--model", required=True)
    ap.add_argument("--shard", default="0/1")
    ap.add_argument("--workers", type=int, default=None)
    ap.add_argument("--max-hours", type=float, default=None, help="stop starting new episodes after this")
    a = ap.parse_args(argv)
    if a.max_hours:
        DEADLINE[0] = time.time() + a.max_hours * 3600
    cfg = load_cfg(a.config)
    i, n = map(int, a.shard.split("/"))
    w = a.workers or cfg.get("workers", 8)
    t0 = time.time()
    stages = {"smoke": lambda: stage_smoke(cfg, a.model, (i, n), w),
     "latency": lambda: stage_latency(cfg, a.model, cfg.get("latency_n", 6)),
     "latency_refit": lambda: stage_latency_refit(cfg, a.model),
     "factorial": lambda: stage_factorial(cfg, a.model, (i, n), w),
     "collect": lambda: stage_collect(cfg, a.model, (i, n), w),
     "fit": lambda: stage_fit(cfg, a.model),
     "stage3": lambda: stage3(cfg, a.model, w),
     "validate": lambda: stage_validate(cfg, a.model, (i, n), w),
     "select": lambda: stage_select(cfg, a.model, w),
     "test": lambda: stage_test(cfg, a.model, (i, n), w),
     "sweep": lambda: stage_sweep(cfg, a.model, (i, n), w),
     "lamsweep": lambda: stage_lamsweep(cfg, a.model, (i, n), w),
     "loso": lambda: stage_loso(cfg, a.model, (i, n), w),
     "baselines": lambda: stage_baselines(cfg, a.model, (i, n), w),
     "wsweep": lambda: stage_wsweep(cfg, a.model, (i, n), w),
     "kselect": lambda: stage_kselect(cfg, a.model, (i, n), w),
     "confirm": lambda: stage_confirm(cfg, a.model, (i, n), w)}
    try:
        stages[a.stage]()
    except DeadlineReached:
        print(f"[{a.stage}] stopped at deadline after {(time.time() - t0) / 60:.1f} min (resumable)", file=sys.stderr)
        sys.exit(3)
    except StageFailed as e:
        print(f"[{a.stage}] FAILED: {e}", file=sys.stderr)
        sys.exit(1)
    print(f"[{a.stage}] finished in {(time.time() - t0) / 60:.1f} min", file=sys.stderr)


if __name__ == "__main__":
    main()
