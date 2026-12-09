"""Freeze manifest for the v8.6 E1-E3 runs: SHA-256 of every v8.5 artifact a frozen policy reads.

    python scripts/freeze_manifest.py            # writes protocol/frozen_v85_manifest.json
    python scripts/freeze_manifest.py --check    # exits 1 if any artifact differs from the manifest

The confirm stage (tol/pipeline.py) verifies these hashes against the frozen results folder before it
runs any episode and refuses to start on a mismatch.
"""
import argparse
import hashlib
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MANIFEST = ROOT / "protocol" / "frozen_v85_manifest.json"
ENVS = {"A": "results/final", "B": "results/envb2"}
MODELS = ["qwen3vl8b", "internvl35-8b"]
PER_MODEL = ["estimators.pkl", "selection.json", "selection_rule.json", "learned_allocators.pkl", "learned_pf.pkl"]
PER_ENV = ["latency_model.json"]


def sha256(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def artifacts(root: Path = ROOT):
    """(env, relative name, path) for every frozen artifact."""
    for env, d in ENVS.items():
        for f in PER_ENV:
            yield env, f, root / d / f
        for m in MODELS:
            for f in PER_MODEL:
                yield env, f"{m}/{f}", root / d / m / f
            si = root / d / f"serve_info_{m}.json"
            if si.exists():
                yield env, si.name, si


def build():
    commit = subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True).stdout.strip()
    files = {f"{env}/{name}": sha256(p) for env, name, p in artifacts()}
    return dict(version="v8.5 frozen artifacts for v8.6 E1-E3", source_commit=commit, envs=ENVS, sha256=files)


def check(manifest: dict, results_dir: Path, env: str) -> list:
    """Mismatches for one environment's frozen folder (e.g. /kaggle/working/results/final)."""
    bad = []
    for key, digest in manifest["sha256"].items():
        e, name = key.split("/", 1)
        if e != env:
            continue
        p = Path(results_dir) / name
        if not p.exists():
            bad.append(f"missing {p}")
        elif sha256(p) != digest:
            bad.append(f"hash differs {p}")
    return bad


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", action="store_true")
    a = ap.parse_args()
    if a.check:
        m = json.loads(MANIFEST.read_text())
        bad = [b for env, d in ENVS.items() for b in check(m, ROOT / d, env)]
        print("\n".join(bad) if bad else f"all {len(m['sha256'])} frozen artifacts match")
        sys.exit(1 if bad else 0)
    MANIFEST.parent.mkdir(exist_ok=True)
    out = build()
    MANIFEST.write_text(json.dumps(out, indent=1, sort_keys=True))
    print(f"wrote {MANIFEST} ({len(out['sha256'])} artifacts, source {out['source_commit'][:7]})")
