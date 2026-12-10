"""E1-E3 smoke report (seeds 110-112; v8.6.1). Produces everything the reviewer asked for before seeds 80-109:

  1. completion of every stage (kselect, confirm) and condition, per environment and model;
  2. parse-failure rate (model replies that could not be parsed; counted as abstentions, not missing data)
     and infrastructure-failure rate (logged exceptions; episodes still missing after the resume);
  3. measured runtime per episode and the projected session hours for the full runs;
  4. frozen-artifact hashes against protocol/frozen_v85_manifest.json;
  5. test-seed isolation: no result, cache or frame file touches seeds 80-109;
  6. the oracle criteria O1-O3 (protocol, 'Oracle smoke criteria');
  7. code version and the commits since the pre-registration commit.

Pass criteria (all must hold; pre-registered):
  C1 every stage and condition complete for both models in both environments;
  C2 parse failures <= 5% of model calls per condition and model; no infrastructure failure left unresolved
     after one resume;
  C3 runtime feasibility: for each model, the projected full-run session hours (with a 15% retry allowance)
     fit within one account's weekly Kaggle GPU quota (QUOTA_H); models run on separate accounts;
  C4 all 26 frozen hashes match, and every confirm run recorded the same manifest;
  C5 zero rows, cache entries or frames from seeds 80-109;
  O1 executor agreement: for every executed pick whose grasp tag denotes the target (any policy, condition), the
     oracle validity of the grasped evidence equals the executor's outcome (success iff valid), 100%;
  O2 mode plumbing: for every final-step act-now question, the validity value the policy used equals the
     value of its declared mode exactly: prob -> pred_prob, det -> pred_det, none -> 1, oracle -> simulator
     truth (this also covers the pf_final_* variants, whose final step uses another mode than planning);
  O3 no oracle in non-oracle policies: no non-oracle policy's final step used the oracle mode, and the
     leakage tests pass at the commit that ran the smoke test (run: pytest tests/test_leakage.py).

    python scripts/smoke_report.py --A results/e123smoke_A --B results/e123smoke_B --out results/smoke_report
"""
import argparse
import json
import re
import subprocess
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
MODELS = ["qwen3vl8b", "internvl35-8b"]
CONDS = ["nominal", "speed1.5", "speed2", "kappa1.5", "kappa2", "combined"]
KAPPA_CONDS = {"kappa1.5", "kappa2", "combined"}
SMOKE_SEEDS = {110, 111, 112}
TEST_SEEDS = set(range(80, 110))
FULL_SEEDS = 30
PARSE_MAX = 0.05
QUOTA_H = 30.0          # Kaggle weekly GPU quota per account (one model per account)
PREREG = "9a67004"
ORACLE_POLICIES = {"pf_validity_oracle", "pf_final_oracle"}


def _jsonl(p):
    return [json.loads(l) for l in open(p)] if Path(p).exists() else []


def _seed_of(key):
    m = re.match(r"^[A-Z0-9]+-(\d+)", str(key))
    return int(m.group(1)) if m else None


def completion(dirs, cfgdir):
    import yaml
    out, ok = {}, True
    for env, d in dirs.items():
        for cond in CONDS:
            cfg = yaml.safe_load((cfgdir / f"smoke_{env}_{cond}.yaml").read_text())
            n_eps = len(cfg["scenarios"]) * len(range(*cfg["seeds"]["test"]))
            for m in MODELS:
                md = Path(d) / m
                meta_p = md / f"confirm_{cond}_meta.json"
                rows = _jsonl(md / f"confirm_{cond}.jsonl")
                meta = json.loads(meta_p.read_text()) if meta_p.exists() else {}
                pols = meta.get("policies", [])
                got = len({(r["key"], r["policy"]) for r in rows})
                exp = n_eps * len(pols)
                ks = md / f"selection_kappa_{cond}.json"
                entry = dict(confirm_rows=got, confirm_expected=exp, policies=len(pols),
                             confirm_complete=bool(pols) and got == exp,
                             kselect="n/a" if cond not in KAPPA_CONDS else ("done" if ks.exists() else "MISSING"))
                entry["complete"] = entry["confirm_complete"] and entry["kselect"] != "MISSING"
                ok &= entry["complete"]
                out[f"{env}/{cond}/{m}"] = entry
    return out, ok


def failures(dirs):
    out, ok = {}, True
    for env, d in dirs.items():
        for m in MODELS:
            md = Path(d) / m
            for cond in CONDS:
                rows = _jsonl(md / f"confirm_{cond}.jsonl") + _jsonl(md / f"kselect_{cond}.jsonl")
                calls = sum((r.get("ledger") or {}).get("calls", r.get("calls", 0)) for r in rows)
                pf = sum((r.get("ledger") or {}).get("parse_fail", r.get("parse_fail", 0)) for r in rows)
                errs = _jsonl(md / f"confirm_{cond}_errors.jsonl")
                done = {(r["key"], r["policy"]) for r in _jsonl(md / f"confirm_{cond}.jsonl")}
                unresolved = sorted({(e["key"], e["policy"]) for e in errs} - done)
                rate = pf / calls if calls else 0.0
                out[f"{env}/{cond}/{m}"] = dict(model_calls=calls, parse_failures=pf, parse_failure_rate=round(rate, 4),
                                                infra_failures_logged=len(errs), infra_unresolved=len(unresolved),
                                                errors=sorted({e["error"] for e in errs})[:5])
                ok &= rate <= PARSE_MAX and not unresolved
    return out, ok


def runtime(dirs, cfgdir):
    """Measured session seconds per condition (confirm + kselect), per smoke episode, scaled to 30 seeds. The
    kselect cost does not scale: it runs on the same validation block in the full run."""
    import yaml
    out, per_model = {}, {m: 0.0 for m in MODELS}
    for env, d in dirs.items():
        for cond in CONDS:
            cfg = yaml.safe_load((cfgdir / f"smoke_{env}_{cond}.yaml").read_text())
            n_seeds = len(range(*cfg["seeds"]["test"]))
            n_eps = len(cfg["scenarios"]) * n_seeds
            for m in MODELS:
                md = Path(d) / m
                meta_p = md / f"confirm_{cond}_meta.json"
                meta = json.loads(meta_p.read_text()) if meta_p.exists() else {}
                conf_s = sum(s.get("wall_s", 0) for s in meta.get("sessions", []))
                ks_p = md / f"selection_kappa_{cond}.json"
                ks_s = json.loads(ks_p.read_text()).get("wall_s_last_session", 0) if ks_p.exists() else 0.0
                rows = _jsonl(md / f"confirm_{cond}.jsonl")
                fresh = sum((r.get("ledger") or {}).get("calls", 0) - (r.get("ledger") or {}).get("cache_hits", 0) for r in rows)
                full_conf = conf_s * FULL_SEEDS / max(n_seeds, 1)
                per_model[m] += full_conf + ks_s
                out[f"{env}/{cond}/{m}"] = dict(smoke_episodes=n_eps, confirm_session_s=round(conf_s, 1),
                                                s_per_episode=round(conf_s / max(n_eps, 1), 2),
                                                fresh_model_calls=fresh, kselect_session_s=round(ks_s, 1),
                                                projected_full_h=round((full_conf + ks_s) / 3600, 2))
    proj = {m: dict(session_h=round(v / 3600, 2), with_15pct_retries_h=round(1.15 * v / 3600, 2),
                    sessions_of_11h=int(np.ceil(1.15 * v / 3600 / 11))) for m, v in per_model.items()}
    return out, proj


def manifest_check(dirs, frozen, manifest_path):
    from freeze_manifest import check
    man = json.loads(Path(manifest_path).read_text())
    bad = []
    for env, fd in frozen.items():
        bad += check(man, Path(fd), env)
    recorded = set()
    for env, d in dirs.items():
        for p in Path(d).glob("*/confirm_*_meta.json"):
            mt = json.loads(p.read_text())
            recorded.add(json.dumps(mt.get("manifest_sha256"), sort_keys=True))
    same = recorded == {json.dumps(man["sha256"], sort_keys=True)}
    return dict(n_artifacts=len(man["sha256"]), mismatches=bad, source_commit=man["source_commit"],
                every_run_recorded_this_manifest=same), (not bad and same)


def isolation(dirs, frame_cache=None):
    hits = []
    for env, d in dirs.items():
        for p in Path(d).rglob("*.jsonl"):
            for l in open(p):
                try:
                    r = json.loads(l)
                except json.JSONDecodeError:
                    continue
                s = r.get("seed", _seed_of(r.get("key")))
                if p.name.startswith("confirm_") and s is not None and s in TEST_SEEDS:
                    hits.append(f"{p}: seed {s}")
                    break
        bad_seeds = set()
        for p in Path(d).glob("*/confirm_*.jsonl"):
            bad_seeds |= {r.get("seed") for r in _jsonl(p)} - SMOKE_SEEDS
        if bad_seeds - {None}:
            hits.append(f"{env}: confirm rows with non-smoke seeds {sorted(bad_seeds - {None})[:5]}")
    if frame_cache and Path(frame_cache).exists():
        for p in Path(frame_cache).rglob("*"):
            s = _seed_of(p.name)
            if s in TEST_SEEDS:
                hits.append(f"frame {p.name}")
                break
    return dict(test_seed_hits=hits), not hits


def oracle_checks(dirs):
    o1_n = o1_bad = o2_n = o2_bad = o3_bad = 0
    o2_examples, o1_examples = [], []
    for env, d in dirs.items():
        for p in Path(d).glob("*/confirm_*.jsonl"):
            if p.name.endswith("_errors.jsonl"):
                continue
            for r in _jsonl(p):
                for v in r.get("validity_eval") or []:
                    if v.get("question") != "act_now":
                        continue
                    mode = v.get("mode_used")
                    exp = {"prob": v["pred_prob"], "det": v["pred_det"], "none": 1.0, "oracle": v["truth"]}.get(mode)
                    o2_n += 1
                    if exp is None or abs(v["pred_used"] - exp) > 1e-9:
                        o2_bad += 1
                        o2_examples.append((r["key"], r["policy"], mode, v["pred_used"], exp))
                    if mode == "oracle" and r["policy"] not in ORACLE_POLICIES:
                        o3_bad += 1
                for v in r.get("validity_log") or []:
                    if "oracle_truth" in v and v.get("grasp_tag_is_target"):
                        o1_n += 1
                        if bool(v["valid"]) != (v["oracle_truth"] == 1.0):
                            o1_bad += 1
                            o1_examples.append((r["key"], r["policy"], v.get("outcome"), v["oracle_truth"]))
    return (dict(O1_executed_picks=o1_n, O1_disagreements=o1_bad, O1_examples=o1_examples[:5],
                 O2_questions=o2_n, O2_mismatches=o2_bad, O2_examples=o2_examples[:5],
                 O3_non_oracle_policies_using_oracle=o3_bad),
            o1_bad == 0 and o2_bad == 0 and o3_bad == 0 and o2_n > 0)


def git_info():
    try:
        head = subprocess.run(["git", "-C", str(ROOT), "rev-parse", "--short", "HEAD"], capture_output=True, text=True).stdout.strip()
        log = subprocess.run(["git", "-C", str(ROOT), "log", "--oneline", f"{PREREG}..HEAD"], capture_output=True, text=True).stdout.strip()
        return dict(head=head, commits_since_preregistration=log.splitlines())
    except Exception as e:                                  # not a git checkout (e.g. the Kaggle code zip)
        return dict(error=str(e))


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--A", required=True)
    ap.add_argument("--B", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--configs", default=str(ROOT / "configs" / "e123"))
    ap.add_argument("--frozen-A", default=str(ROOT / "results" / "final"))
    ap.add_argument("--frozen-B", default=str(ROOT / "results" / "envb2"))
    ap.add_argument("--manifest", default=str(ROOT / "protocol" / "frozen_v85_manifest.json"))
    ap.add_argument("--frames", default=None, help="frame cache folder, scanned for test seeds")
    ap.add_argument("--models", nargs="+", default=MODELS)
    a = ap.parse_args(argv)
    MODELS[:] = a.models
    dirs = {"A": a.A, "B": a.B}
    cfgdir = Path(a.configs)
    comp, c1 = completion(dirs, cfgdir)
    fail, c2 = failures(dirs)
    rt, proj = runtime(dirs, cfgdir)
    man, c4 = manifest_check(dirs, {"A": a.frozen_A, "B": a.frozen_B}, a.manifest)
    iso, c5 = isolation(dirs, a.frames)
    orc, oc = oracle_checks(dirs)
    c3 = all(v["with_15pct_retries_h"] <= QUOTA_H for v in proj.values())
    rep = dict(verdicts=dict(C1_complete=c1, C2_failures=c2, C3_runtime_feasible=c3, C4_manifest=c4, C5_isolation=c5,
                             O1_O3_oracle=oc, all_pass=bool(c1 and c2 and c3 and c4 and c5 and oc)),
               completion=comp, failures=fail, runtime=rt, projection=proj, manifest=man, isolation=iso,
               oracle=orc, code=git_info())
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "smoke_report.json").write_text(json.dumps(rep, indent=1, default=float))
    print(json.dumps(dict(verdicts=rep["verdicts"], projection=proj, oracle=orc), indent=1, default=float))
    return rep


if __name__ == "__main__":
    main()
