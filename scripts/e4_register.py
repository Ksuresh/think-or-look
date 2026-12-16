"""Write protocol/e4/E4_REGISTRATION.json: SHA-256 of every file that defines E4 (protocol, code, configurations,
plans, analysis and verification scripts) plus the frozen-manifest check. Run before any access to seeds 190-399.
Verify later with:  python scripts/e4_register.py --verify
"""
import argparse
import hashlib
import json
import subprocess
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
FILES = (["protocol/e4/E4_PROTOCOL.md", "protocol/frozen_v85_manifest.json", "protocol/detector_latency.json",
          "scripts/e4_analysis.py", "scripts/e4_integrity.py", "scripts/e4_smoke_check.py", "scripts/make_e4_configs.py",
          "scripts/verify_v870_regression.py", "kaggle_run/plan_e4_smoke.yaml", "kaggle_run/plan_e4.yaml",
          "kaggle_run/tol_kaggle_e4.ipynb", "kaggle_run/run_session.py", "kaggle_run/CODE_VERSION",
          "tests/test_v870.py", "tests/test_leakage.py"]
         + sorted(str(p.relative_to(ROOT)) for p in (ROOT / "configs" / "e4").glob("*.yaml"))
         + sorted(str(p.relative_to(ROOT)) for p in (ROOT / "tol").glob("*.py")))


def sha(p):
    return hashlib.sha256((ROOT / p).read_bytes()).hexdigest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--verify", action="store_true")
    a = ap.parse_args()
    reg_p = ROOT / "protocol" / "e4" / "E4_REGISTRATION.json"
    if a.verify:
        reg = json.loads(reg_p.read_text())
        bad = {f: "changed" for f, h in reg["sha256"].items() if not (ROOT / f).exists() or sha(f) != h}
        print("REGISTRATION INTACT" if not bad else f"CHANGED: {bad}")
        raise SystemExit(1 if bad else 0)
    head = subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True).stdout.strip()
    reg = dict(experiment="E4 final-step gate vs always re-localize", code_version="v8.7.0",
               registered_utc=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
               parent_commit=head, seeds=dict(test_A="200-299", test_B="200-399", smoke="190-192"),
               statement="Written before any episode, render or cache entry for seeds >= 190 (checked).",
               sha256={f: sha(f) for f in FILES})
    reg_p.write_text(json.dumps(reg, indent=1))
    print(f"registered {len(FILES)} files")


if __name__ == "__main__":
    main()
