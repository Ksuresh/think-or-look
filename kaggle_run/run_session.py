"""One Kaggle session for one account: resume -> serve model -> run its stages -> zip results.
Safe to run again and again: finished stages are skipped, unfinished ones resume where they stopped.

    python kaggle/run_session.py --account A [--hours 11] [--resume /kaggle/input/<your-results-dataset>]

Exit status: 0 = all of this account's stages finished; 3 = stopped at the time limit (run another session).
"""
from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
import time
import zipfile
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from kaggle_run.serve import serve, stop  # noqa: E402

import os
WORK = Path(os.environ.get("TOL_WORK", "/kaggle/working"))


def restore(resume: Path):
    """Restore the newest earlier results found under the input dirs, per account. Accepts results_*.zip files
    (notebook outputs) and folders named results_<acct>_<stamp> holding a results/ tree (Kaggle unpacks zips
    uploaded as datasets). Results from different accounts are restored together (different model folders)."""
    found = [p for p in resume.rglob("results_*.zip")]
    found += [d for d in resume.rglob("results_*") if d.is_dir() and (d / "results").is_dir()]
    if not found:
        print(f"[resume] no results_*.zip or results_* folder under {resume}")
        return
    by_acct = {}
    for f in sorted(found, key=lambda p: p.name.replace(".zip", "")):      # newest per account wins
        by_acct[f.name.split("_")[1]] = f
    for f in by_acct.values():
        if f.is_dir():
            shutil.copytree(f / "results", WORK / "results", dirs_exist_ok=True)
        else:
            with zipfile.ZipFile(f) as zf:
                zf.extractall(WORK)
        print(f"[resume] extracted {f}")


def seed_caches(src: Path, out: Path):
    """New run directory from an earlier run: copy the model-call caches, detector cache and the sequential
    latency calls (never results). Identical requests then replay from cache instead of using the GPU."""
    n = 0
    for f in list(src.glob("*/call_cache_*.jsonl")) + [src / "detector_cache.jsonl", src / "latency_calls.jsonl"]:
        if not f.exists():
            continue
        dst = out / f.relative_to(src)
        if dst.exists():
            continue
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(f, dst)
        n += 1
    print(f"[seed] copied {n} cache files from {src}")


STAGE_OUTPUTS = {
    "fit": ["estimators.pkl", "estimators_summary.json"],
    "stage3": ["stage3.jsonl", "learned_allocators.pkl"],
    "validate": ["policies_validation.jsonl", "esc_tau_*.jsonl", "alloc_delta_*.jsonl", "selection.json"],
    "test": ["policies_test.jsonl"],
    "sweep": ["sweep.jsonl"],
    "lamsweep": ["policies_lam.jsonl", "selection_lam.json"],
}


def redo_stages(out: Path, prog: dict, stages: list[str], models: list[str], tag: str):
    """Recompute stages from stored data: delete their outputs and progress marks, ONCE per results folder
    (a marker file stops a resumed session from wiping its own progress again)."""
    marker = out / f"redo_done_{tag}"
    if marker.exists():
        print(f"[redo] {tag} already applied")
        return
    for m in models:
        for st in stages:
            for pat in STAGE_OUTPUTS.get(st, []):
                for f in (out / m).glob(pat):
                    f.unlink()
            if st in prog.get(m, []):
                prog[m].remove(st)
    marker.write_text(json.dumps(dict(stages=stages, models=models)))
    print(f"[redo] cleared {stages} for {models}")


def zip_results(out, account: str):
    """out: one results folder or a list of them (a plan whose jobs use several configs)."""
    stamp = time.strftime("%Y%m%d_%H%M")
    zp = WORK / f"results_{account}_{stamp}.zip"
    outs = out if isinstance(out, (list, tuple)) else [out]
    with zipfile.ZipFile(zp, "w", zipfile.ZIP_DEFLATED) as z:
        for o in outs:
            for f in Path(o).rglob("*"):
                if f.is_file():
                    z.write(f, f.relative_to(WORK))
    for old in WORK.glob(f"results_{account}_*.zip"):        # keep only the newest zip in the output
        if old != zp:
            old.unlink()
    print(f"[zip] {zp} ({zp.stat().st_size / 1e6:.1f} MB)")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--account", required=True)
    ap.add_argument("--hours", type=float, default=11.0, help="session budget (Kaggle limit is 12 h)")
    ap.add_argument("--resume", default=None, help="comma-separated input dataset dirs")
    ap.add_argument("--stages", default="", help="only these stages this session, e.g. smoke,latency")
    ap.add_argument("--models", default="", help="only these models this session")
    ap.add_argument("--redo", default="", help="recompute these stages once, e.g. fit,stage3,validate,test,sweep")
    ap.add_argument("--plan", default=str(ROOT / "kaggle_run" / "plan.yaml"))
    a = ap.parse_args()
    t_end = time.time() + a.hours * 3600
    plan = yaml.safe_load(Path(a.plan).read_text())
    cfg_path = ROOT / plan["config"]
    cfg = yaml.safe_load(cfg_path.read_text())
    out = Path(cfg["out"])
    out.mkdir(parents=True, exist_ok=True)
    if a.resume:
        for r in a.resume.split(","):
            restore(Path(r))
    seed_from = cfg.get("seed_from")
    for src in ([seed_from] if isinstance(seed_from, str) else (seed_from or [])):
        if Path(src).exists() and (Path(src) / "latency_calls.jsonl").exists():   # first earlier run that exists
            seed_caches(Path(src), out)
            break
    prog_path = out / f"progress_{a.account}.json"
    prog = json.loads(prog_path.read_text()) if prog_path.exists() else {}
    if a.redo:
        stages = a.redo.split(",")
        models = [j["model"] for j in plan["accounts"][a.account] if any(st in j["stages"] for st in stages)]
        ver = (Path(__file__).resolve().parent / "CODE_VERSION").read_text().split()[0]
        redo_stages(out, prog, stages, models, tag=f"{ver}_" + a.redo.replace(",", "_"))
        prog_path.write_text(json.dumps(prog, indent=1))
    status = 0
    # A job may name its own config (e.g. leave-one-scenario-out over both environments in one session); its
    # progress is then kept under "<config stem>:<model>" so the same model in two environments does not clash.
    jobs = plan["accounts"][a.account]
    jcfg = lambda j: ROOT / j.get("config", plan["config"])
    jkey = lambda j: f"{Path(j['config']).stem}:{j['model']}" if "config" in j else j["model"]
    outs = sorted({str(Path(yaml.safe_load(jcfg(j).read_text())["out"])) for j in jobs} | {str(out)})
    for job in jobs:
        m = job["model"]
        pk = jkey(job)
        if a.models and m not in a.models.split(","):
            continue
        todo = [s for s in job["stages"] if s not in prog.get(pk, [])]
        if a.stages:
            todo = [s for s in todo if s in a.stages.split(",")]
        if not todo:
            print(f"[plan] {pk}: all stages done")
            continue
        need_server = job.get("serve") is not None and any(s != "fit" for s in todo)
        proc = None
        if need_server:
            proc, info = serve(job["serve"], mml=job.get("max_model_len", 8192),
                               trust=job.get("trust_remote_code", False), out=str(WORK))
            (out / f"serve_info_{m}.json").write_text(json.dumps(info, indent=1))
        try:
            for st in todo:
                left_h = (t_end - time.time()) / 3600 - 0.25          # keep 15 min for zipping
                if left_h <= 0.1:
                    status = 3
                    break
                cmd = [sys.executable, "-m", "tol.pipeline", str(jcfg(job)), "--stage", st, "--model", m,
                       "--max-hours", f"{left_h:.2f}"]
                print("$", " ".join(cmd), flush=True)
                env = dict(os.environ, PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True")
                rc = subprocess.call(cmd, cwd=ROOT, env=env)
                if rc == 0:
                    prog.setdefault(pk, []).append(st)
                    prog_path.write_text(json.dumps(prog, indent=1))
                    zip_results(outs, a.account)                      # checkpoint after every stage
                elif rc == 3:
                    status = 3
                    break
                else:
                    print(f"[plan] {pk}/{st} FAILED (exit {rc}); stopping the session (fix first, then resume)", flush=True)
                    status = 1
                    break
        finally:
            if proc is not None:
                stop(proc)
        if status in (1, 3):
            break
    zip_results(outs, a.account)
    left = {jkey(j): [s for s in j["stages"] if s not in prog.get(jkey(j), [])] for j in jobs}
    print(f"[plan] remaining: {left}")
    print("ALL DONE for this account" if not any(left.values()) else
          "Not finished: save this version's output as a dataset and run another session with --resume.")
    sys.exit(status)


if __name__ == "__main__":
    main()
