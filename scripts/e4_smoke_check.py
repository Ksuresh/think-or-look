"""E4 smoke check (seeds 190-192, never analysed): integrity items 2-5 (scripts/e4_integrity.py --smoke), projected
runtime of the test block, and an EXECUTION-ONLY dry run of scripts/e4_analysis.py (its output is written to a
scratch folder and not printed or interpreted).

    python scripts/e4_smoke_check.py --A results/e4smoke_A --B results/e4smoke_B --models qwen3vl8b [internvl35-8b] --out smoke_e4.json
"""
import argparse
import json
import subprocess
import sys
import tempfile
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import e4_integrity  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--A", required=True)
    ap.add_argument("--B", required=True)
    ap.add_argument("--models", nargs="+", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    out = Path(a.out)
    integ = out.with_name(out.stem + "_integrity.json")
    rc = e4_integrity.main(["--A", a.A, "--B", a.B, "--models", *a.models, "--smoke", "--out", str(integ)])
    rep = dict(integrity=json.loads(integ.read_text()), runtime={})
    total_h = {}
    for env, d in (("A", a.A), ("B", a.B)):
        test = yaml.safe_load((ROOT / "configs" / "e4" / f"{env}_nominal.yaml").read_text())
        smoke = yaml.safe_load((ROOT / "configs" / "e4" / f"smoke_{env}_nominal.yaml").read_text())
        n_test = len(test["scenarios"]) * (test["seeds"]["test"][1] - test["seeds"]["test"][0])
        n_smoke = len(smoke["scenarios"]) * (smoke["seeds"]["test"][1] - smoke["seeds"]["test"][0])
        for m in a.models:
            meta = json.loads((Path(d) / m / "confirm_e4_nominal_meta.json").read_text())
            wall = sum(s.get("wall_s", 0) for s in meta.get("sessions", []))
            per_ep = wall / n_smoke
            proj = per_ep * n_test / 3600
            total_h[m] = total_h.get(m, 0) + proj
            rep["runtime"][f"{env}/{m}"] = dict(smoke_episodes=n_smoke, smoke_wall_s=wall, s_per_episode_all_arms=round(per_ep, 2),
                                                test_episodes=n_test, projected_test_hours=round(proj, 2))
    rep["runtime"]["projected_total_hours_per_model"] = {m: round(h, 2) for m, h in total_h.items()}
    rep["runtime"]["C3_within_one_12h_session"] = {m: h <= 11.0 for m, h in total_h.items()}
    if len(a.models) >= 1:
        with tempfile.TemporaryDirectory() as tmp:
            r = subprocess.run([sys.executable, str(ROOT / "scripts" / "e4_analysis.py"), "--A", a.A, "--B", a.B, "--out", tmp],
                               capture_output=True, text=True)
            produced = sorted(p.name for p in Path(tmp).iterdir())
        rep["analysis_dry_run"] = dict(exit_code=r.returncode, files=produced,
                                       error=(r.stderr[-1500:] if r.returncode else None))
    rep["smoke_pass"] = bool(rc == 0 and rep.get("analysis_dry_run", {}).get("exit_code") == 0)
    out.write_text(json.dumps(rep, indent=1))
    print(json.dumps(rep["runtime"], indent=1))
    print("analysis dry run:", "OK" if rep["analysis_dry_run"]["exit_code"] == 0 else "FAILED")
    print("SMOKE PASS" if rep["smoke_pass"] else "SMOKE FAIL")


if __name__ == "__main__":
    main()
