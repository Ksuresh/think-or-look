"""ENV-B detector check (run on Kaggle before the ENV-B runs; GPU, no VLM).

    python scripts/check_envb.py [--n 4] [--threshold 0.15] [--out /kaggle/working/envb_check]

Renders n seeds of every ENV-B family (head camera and far-side camera), runs OWLv2 with all category queries,
and reports per family: object recall (objects that received a tag), false-positive tags (no object under the
box centre), median localization error of tags, identity consistency from head to far-side view, and whether
the target is tagged in each view. Writes tagged images and envb_check.json, zipped as envb_check.zip.
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
from pathlib import Path

os.environ.setdefault("MUJOCO_GL", "egl")
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np  # noqa: E402

from tol.detector import Owlv2Detector  # noqa: E402
from tol.envb import ENVB_FAMILIES, QUERIES  # noqa: E402
from tol.scenarios import make_episode  # noqa: E402
from tol.world import Perception, PerceptionConfig, capture  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=4)
    ap.add_argument("--threshold", type=float, default=0.15)
    ap.add_argument("--out", default="/kaggle/working/envb_check")
    a = ap.parse_args()
    out = Path(a.out)
    (out / "img").mkdir(parents=True, exist_ok=True)
    cache = out / "frames"
    perc = Perception(PerceptionConfig(name="detector"), cache)
    perc.detector = Owlv2Detector(out / "detector_cache.jsonl")
    perc.box_threshold = a.threshold
    res = {}
    for fam in ENVB_FAMILIES:
        st = dict(objects=0, tagged=0, tags=0, fp=0, err=[], id_same=0, id_tot=0, target_top=0, target_side=0, n=0)
        for seed in range(a.n):
            ep = make_episode(fam, seed)
            t0 = capture(ep, "top", 0.0, cache, memory=ep.stale_top)
            t1 = capture(ep, "side", 2.0, cache)
            f0 = perc.observe(ep, t0, "decision")
            f1 = perc.observe(ep, t1, "look", prev=f0)
            for f, tf in ((f0, t0), (f1, t1)):
                vis = {oid for oid, px in tf.visible_px.items() if px >= 150}     # clearly visible objects
                st["objects"] += len(vis)
                st["tagged"] += len(vis & set(f.tag_truth.values()))
                st["tags"] += len(f.tags)
                st["fp"] += len(f.tags) - len(f.tag_truth)
                st["err"] += [float(np.hypot(*np.subtract(f.tags[k], f.tag_truth_pos[k]))) for k in f.tag_truth]
            for k in set(f0.tag_truth) & set(f1.tag_truth):
                st["id_tot"] += 1
                st["id_same"] += f0.tag_truth[k] == f1.tag_truth[k]
            st["target_top"] += ep.target in f0.tag_truth.values()
            st["target_side"] += ep.target in f1.tag_truth.values()
            st["n"] += 1
            for tag, f, tf in (("top", f0, t0), ("side", f1, t1)):
                shutil.copy(f.path, out / "img" / f"{ep.key}_{tag}.png")
                raw, _ = perc.detector.multi_boxes(tf.raw_path, QUERIES)       # cached: raw proposals, for offline tuning
                (out / "img" / f"{ep.key}_{tag}_boxes.json").write_text(json.dumps(raw))
        e = st.pop("err")
        res[fam] = dict(st, recall=st["tagged"] / max(st["objects"], 1), fp_rate=st["fp"] / max(st["tags"], 1),
                        loc_err_median=float(np.median(e)) if e else None,
                        id_consistency=st["id_same"] / max(st["id_tot"], 1))
        r = res[fam]
        print(f"{fam}: recall {r['recall']:.2f}  fp {r['fp_rate']:.2f}  loc err {r['loc_err_median']:.3f} m  "
              f"id {r['id_consistency']:.2f}  target tagged top {r['target_top']}/{r['n']} side {r['target_side']}/{r['n']}",
              flush=True)
    (out / "envb_check.json").write_text(json.dumps(res, indent=1))
    shutil.copy(out / "envb_check.json", out / "img" / "envb_check.json")
    if (out / "detector_cache.jsonl").exists():
        shutil.copy(out / "detector_cache.jsonl", out / "img" / "detector_cache.jsonl")
    shutil.make_archive(str(out.parent / "envb_check"), "zip", out, "img")
    print(f"wrote {out}/envb_check.json and {out.parent}/envb_check.zip")


if __name__ == "__main__":
    main()
