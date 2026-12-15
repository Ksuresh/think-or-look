"""Integrity and completeness check of full E1-E3 runs (seeds 80-109). Reads NO outcome field (utility, success,
outcome, ...): only structure, seeds, versions, manifests, failure counters and the fixed-detector timing field.

    python scripts/integrity_check.py --A results/e123_A --B results/e123_B --models qwen3vl8b --out integrity.json
"""
import argparse, json
from pathlib import Path
import yaml

ROOT = Path(__file__).resolve().parents[1]
CONDS = ["nominal", "speed1.5", "speed2", "kappa1.5", "kappa2", "combined"]
KAPPA = {"kappa1.5", "kappa2", "combined"}
TEST = set(range(80, 110))


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--A", required=True); ap.add_argument("--B", required=True)
    ap.add_argument("--models", nargs="+", required=True); ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    man = json.loads((ROOT / "protocol" / "frozen_v85_manifest.json").read_text())
    det = json.loads((ROOT / "protocol" / "detector_latency.json").read_text())
    rep, ok = {}, True
    for env, d in (("A", a.A), ("B", a.B)):
        for cond in CONDS:
            cfg = yaml.safe_load((ROOT / "configs" / "e123" / f"{env}_{cond}.yaml").read_text())
            fams = cfg["scenarios"]
            for m in a.models:
                md = Path(d) / m
                meta = json.loads((md / f"confirm_{cond}_meta.json").read_text())
                pols = meta["policies"]
                rows = [json.loads(l) for l in open(md / f"confirm_{cond}.jsonl")]
                keys = {(r["key"], r["policy"]) for r in rows}
                exp = {(f, s, p) for f in fams for s in TEST for p in pols}
                got = {(r["scenario"], r["seed"], r["policy"]) for r in rows}
                seeds = {r["seed"] for r in rows}
                errs = [json.loads(l) for l in open(md / f"confirm_{cond}_errors.jsonl")] if (md / f"confirm_{cond}_errors.jsonl").exists() else []
                calls = sum(r["ledger"]["calls"] for r in rows)
                pf = sum(r["ledger"].get("parse_fail", 0) for r in rows)
                det_bad = sum(abs(r["ledger"]["detector_s"] - det[env]["detector_latency_s"]) > 1e-9 or "detector_wall_s" not in r["ledger"] for r in rows)
                ks = (md / f"selection_kappa_{cond}.json")
                e = dict(rows=len(rows), unique=len(keys), expected=len(exp), missing=len(exp - got), extra=len(got - exp),
                         duplicates=len(rows) - len(keys), seeds_outside_80_109=sorted(seeds - TEST),
                         policies=len(pols), code_version=meta["code_version"][:6],
                         manifest_ok=meta.get("manifest_sha256") == man["sha256"],
                         kselect=("n/a" if cond not in KAPPA else (json.loads(ks.read_text())["best_fixed"] if ks.exists() else "MISSING")),
                         kselect_validation_seeds=(json.loads(ks.read_text()).get("validation_seeds") if ks.exists() else None),
                         infra_errors_logged=len(errs), model_calls=calls, parse_failures=pf,
                         parse_rate=round(pf / calls, 5) if calls else 0.0, detector_not_fixed=det_bad,
                         sessions=len(meta.get("sessions", [])))
                good = (e["missing"] == 0 and e["extra"] == 0 and e["duplicates"] == 0 and not e["seeds_outside_80_109"]
                        and e["code_version"] == "v8.6.4" and e["manifest_ok"] and e["kselect"] != "MISSING"
                        and e["parse_rate"] <= 0.05 and det_bad == 0)
                e["pass"] = good; ok &= good
                rep[f"{env}/{cond}/{m}"] = e
    rep["all_pass"] = ok
    Path(a.out).write_text(json.dumps(rep, indent=1))
    for k, v in rep.items():
        if k != "all_pass":
            print(f"{k:28s} {v['unique']:5d}/{v['expected']:5d} miss={v['missing']} dup={v['duplicates']} seeds_ok={not v['seeds_outside_80_109']} "
                  f"{v['code_version']} man={v['manifest_ok']} ks={v['kselect']} err={v['infra_errors_logged']} parse={v['parse_failures']}/{v['model_calls']} det_bad={v['detector_not_fixed']} sess={v['sessions']} {'PASS' if v['pass'] else 'FAIL'}")
    print("ALL PASS" if ok else "FAIL")


if __name__ == "__main__":
    main()
