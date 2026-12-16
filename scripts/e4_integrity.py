"""E4 integrity and verification (protocol/e4/E4_PROTOCOL.md, section 3.2). Structural checks read no outcome
field. The executor-agreement check (item 5) compares logged branch scores with executed results for equality
only; it computes no summary of outcomes.

    python scripts/e4_integrity.py --A results/e4_A --B results/e4_B --models qwen3vl8b internvl35-8b \
        --out integrity_e4.json [--smoke]
"""
import argparse
import json
from collections import Counter
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
ARMS = ["allocator_probe_free", "pf_final_always_rc", "pf_final_none", "pf_final_det", "pf_final_oracle"]
NAME = "e4_nominal"


def check(env, md, cfg, seeds, det_latency, manifest_sha):
    fams = cfg["scenarios"]
    meta = json.loads((md / f"confirm_{NAME}_meta.json").read_text())
    rows = [json.loads(l) for l in open(md / f"confirm_{NAME}.jsonl")]
    errf = md / f"confirm_{NAME}_errors.jsonl"
    errs = [json.loads(l) for l in open(errf)] if errf.exists() else []
    keys = Counter((r["key"], r["policy"]) for r in rows)
    exp = {(f, s, p) for f in fams for s in seeds for p in ARMS}
    got = {(r["scenario"], r["seed"], r["policy"]) for r in rows}
    calls = sum(r["ledger"]["calls"] for r in rows if r["policy"] == "allocator_probe_free")
    pf = sum(r["ledger"].get("parse_fail", 0) for r in rows if r["policy"] == "allocator_probe_free")
    det_bad = sum(abs(r["ledger"]["detector_s"] - det_latency) > 1e-9 or "detector_wall_s" not in r["ledger"] for r in rows)
    # item 3: identical upstream trajectory
    by = {}
    for r in rows:
        by.setdefault(r["key"], {})[r["policy"]] = r
    sha_mismatch = sum(len({x["planning"]["sha256"] for x in a.values()}) != 1 for a in by.values())
    keys_mismatch = sum(len({tuple(x["planning"]["call_keys"]) for x in a.values()}) != 1 for a in by.values())
    null_keys = sum(any(k is None for k in x["planning"]["call_keys"]) for x in rows)
    fresh_calls_non_primary = sum(x["ledger"]["calls"] - x["ledger"]["cache_hits"] for x in rows
                                  if x["policy"] != "allocator_probe_free")
    # item 4: oracle isolation (decision-time oracle queries)
    oracle_upstream = sum(x["planning"]["oracle_calls"] for x in rows)
    oracle_non_oracle_arms = sum(x["planning"]["oracle_calls_total"] for x in rows if x["policy"] != "pf_final_oracle")
    oracle_arm_queries = sum(x["planning"]["oracle_calls_total"] for x in rows if x["policy"] == "pf_final_oracle")
    # item 5: executor agreement (equality checks only)
    bad_branch = 0
    for x in rows:
        q = next((v for v in x["validity_eval"] if v["question"] == "act_now"), None)
        if q is None:
            continue
        if q["choice"] == "act" and (q["branches"]["act"]["outcome"] != x["outcome"]
                                     or abs(q["branches"]["act"]["utility"] - x["utility"]) > 1e-9):
            bad_branch += 1
        if q["choice"] == "abstain" and abs(q["branches"]["abstain"]["utility"] - x["utility"]) > 1e-9:
            bad_branch += 1
    rc_disagree = sum(1 for a in by.values() if len(a) == len(ARMS)
                      and a["allocator_probe_free"]["final_choice"] == "rc" and a["pf_final_always_rc"]["final_choice"] == "rc"
                      and (a["allocator_probe_free"]["outcome"], a["allocator_probe_free"]["utility"]) !=
                      (a["pf_final_always_rc"]["outcome"], a["pf_final_always_rc"]["utility"]))
    rc_arm_direct_acts = sum(1 for x in rows if x["policy"] == "pf_final_always_rc" and x["final_choice"] == "act")
    stratum_missing = sum("e4_stratum" not in x for x in rows)
    e = dict(rows=len(rows), unique=len(keys), expected=len(exp), missing=len(exp - got), extra=len(got - exp),
             duplicates=sum(v - 1 for v in keys.values()), seeds_outside_block=sorted({r["seed"] for r in rows} - set(seeds)),
             code_version=meta["code_version"][:6], manifest_ok=meta.get("manifest_sha256") == manifest_sha,
             policies_ok=sorted(meta["policies"]) == sorted(ARMS), infra_errors_logged=len(errs),
             model_calls_primary=calls, parse_failures=pf, parse_rate=round(pf / calls, 5) if calls else 0.0,
             detector_not_fixed=det_bad, sessions=len(meta.get("sessions", [])),
             session_wall_s=[s.get("wall_s") for s in meta.get("sessions", [])],
             upstream_sha_mismatch_episodes=sha_mismatch, call_key_mismatch_episodes=keys_mismatch,
             null_call_keys=null_keys, fresh_calls_in_non_primary_arms=fresh_calls_non_primary,
             oracle_queries_upstream=oracle_upstream, oracle_queries_non_oracle_arms=oracle_non_oracle_arms,
             oracle_queries_oracle_arm=oracle_arm_queries, branch_disagreements=bad_branch,
             prob_rc_vs_rc_arm_disagreements=rc_disagree, rc_arm_direct_acts=rc_arm_direct_acts,
             stratum_missing=stratum_missing)
    e["pass"] = (e["missing"] == 0 and e["extra"] == 0 and e["duplicates"] == 0 and not e["seeds_outside_block"]
                 and e["code_version"] == "v8.7.0" and e["manifest_ok"] and e["policies_ok"] and e["parse_rate"] <= 0.05
                 and det_bad == 0 and sha_mismatch == 0 and keys_mismatch == 0 and null_keys == 0
                 and fresh_calls_non_primary == 0 and oracle_upstream == 0 and oracle_non_oracle_arms == 0
                 and bad_branch == 0 and rc_disagree == 0 and rc_arm_direct_acts == 0 and stratum_missing == 0)
    return e


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--A", required=True)
    ap.add_argument("--B", required=True)
    ap.add_argument("--models", nargs="+", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--config-dir", default=str(ROOT / "configs" / "e4"))
    ap.add_argument("--manifest", default=str(ROOT / "protocol" / "frozen_v85_manifest.json"))
    ap.add_argument("--manifest-A", default=None, help="tests only: per-environment manifest")
    ap.add_argument("--manifest-B", default=None, help="tests only: per-environment manifest")
    a = ap.parse_args(argv)
    det = json.loads((ROOT / "protocol" / "detector_latency.json").read_text())
    rep, ok = {}, True
    for env, d in (("A", a.A), ("B", a.B)):
        cfg = yaml.safe_load((Path(a.config_dir) / f"{'smoke_' if a.smoke else ''}{env}_nominal.yaml").read_text())
        lo, hi = cfg["seeds"]["test"]
        for m in a.models:
            mp = getattr(a, f"manifest_{env}") or a.manifest
            man = json.loads(Path(mp).read_text())
            e = check(env, Path(d) / m, cfg, list(range(lo, hi)), det[env]["detector_latency_s"], man["sha256"])
            rep[f"{env}/{m}"] = e
            ok &= e["pass"]
    rep["all_pass"] = ok
    Path(a.out).write_text(json.dumps(rep, indent=1))
    for k, v in rep.items():
        if k == "all_pass":
            continue
        print(f"{k:18s} {v['unique']:5d}/{v['expected']:5d} miss={v['missing']} dup={v['duplicates']} "
              f"upstream_mismatch={v['upstream_sha_mismatch_episodes']} key_mismatch={v['call_key_mismatch_episodes']} "
              f"fresh_nonprimary={v['fresh_calls_in_non_primary_arms']} oracle_leak={v['oracle_queries_upstream'] + v['oracle_queries_non_oracle_arms']} "
              f"branch_bad={v['branch_disagreements']} rc_bad={v['prob_rc_vs_rc_arm_disagreements']} "
              f"parse={v['parse_rate']} {'PASS' if v['pass'] else 'FAIL'}")
    print("ALL PASS" if ok else "INTEGRITY FAILURE")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
