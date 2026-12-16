"""v8.7.0 regression check. The mock frozen artifacts are built ONCE (mock calibration is not bit-deterministic
across builds), copied, and the mock E1-E3 nominal confirm stage is run on identical copies with the old and the
new code tree; the records are compared field by field, ignoring only the fields added in v8.7.0
(validity_eval[*].gate, validity_eval[*].branches) and wall-clock timings. Usage:
    python scripts/verify_v870_regression.py build <code_root> <base_dir>
    python scripts/verify_v870_regression.py run <code_root> <base_dir> <out_dir>   (run on a copy of base_dir)
    python scripts/verify_v870_regression.py compare <out_dir_old> <out_dir_new>
"""
import json, sys
from pathlib import Path

NEW_EVAL_FIELDS = {"gate", "branches"}


def build(root, base_dir):
    root, base_dir = Path(root).resolve(), Path(base_dir).resolve()
    sys.path[:0] = [str(root), str(root / "tests")]
    from test_e123 import _cond_cfg, _frozen_mock, _manifest
    for env in ("A", "B"):
        tmp = base_dir / env
        tmp.mkdir(parents=True, exist_ok=True)
        base = _frozen_mock(tmp, env)
        manifest = _manifest(tmp, env, base["out"])
        _cond_cfg(tmp, env, "nominal", base, manifest)          # writes <env>_nominal.yaml (paths inside base_dir)


def run(root, base_dir, out):
    """Run on a fresh copy of base_dir at ONE fixed absolute path (the test-only ENV-B mock box detector seeds its
    jitter from the frame's absolute path, so both code versions must run at the same path, one after the other)."""
    import shutil
    import yaml
    root, base_dir, out = Path(root).resolve(), Path(base_dir).resolve(), Path(out).resolve()
    work = Path("/tmp/v870_regression_work")
    shutil.rmtree(work, ignore_errors=True)
    shutil.copytree(base_dir, work)
    out.mkdir(parents=True, exist_ok=True)
    sys.path[:0] = [str(root)]
    from tol import pipeline as P
    for env in ("A", "B"):
        txt = (work / env / f"{env}_nominal.yaml").read_text().replace(str(base_dir), str(work))
        (work / env / f"{env}_nominal.yaml").write_text(txt)
        for m in (work / env).glob("manifest_*.json"):
            m.write_text(m.read_text().replace(str(base_dir), str(work)))
        c = yaml.safe_load(txt)
        P.main([str(work / env / f"{env}_nominal.yaml"), "--stage", "confirm", "--model", "mockA"])
        src = Path(c["out"]) / "mockA" / "confirm_nominal.jsonl"
        (out / f"confirm_{env}.jsonl").write_text(src.read_text())


def _norm(r):
    r = dict(r)
    for k in ("wall_episode_s",):
        r.pop(k, None)
    r["ledger"] = {k: v for k, v in r["ledger"].items() if k not in ("wall_s", "detector_wall_s")}
    r["validity_eval"] = [{k: v for k, v in q.items() if k not in NEW_EVAL_FIELDS} for q in r["validity_eval"]]
    return r


def compare(a, b):
    bad = 0
    for env in ("A", "B"):
        ra = {(r["key"], r["policy"]): _norm(r) for r in map(json.loads, open(Path(a) / f"confirm_{env}.jsonl"))}
        rb = {(r["key"], r["policy"]): _norm(r) for r in map(json.loads, open(Path(b) / f"confirm_{env}.jsonl"))}
        assert set(ra) == set(rb), f"{env}: different record sets"
        diff = [k for k in ra if ra[k] != rb[k]]
        bad += len(diff)
        print(f"ENV-{env}: {len(ra)} records, {len(diff)} differ" + (f" e.g. {diff[:3]}" if diff else ""))
    print("IDENTICAL (except v8.7.0 logging fields and wall-clock timings)" if not bad else "DIFFERENCES FOUND")
    return bad


if __name__ == "__main__":
    if sys.argv[1] == "build":
        build(sys.argv[2], sys.argv[3])
    elif sys.argv[1] == "run":
        run(sys.argv[2], sys.argv[3], sys.argv[4])
    else:
        sys.exit(1 if compare(sys.argv[2], sys.argv[3]) else 0)
