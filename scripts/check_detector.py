"""1-minute OWLv2 check (no vLLM): does the detector run, and does it rank the instructed object first?

    python scripts/check_detector.py
"""
import os
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
os.environ.setdefault("MUJOCO_GL", "egl")

from tol.detector import Owlv2Detector, candidate_set, tag_scores  # noqa: E402
from tol.scenarios import make_episode  # noqa: E402
from tol.world import CLEAN, Perception, initial_frames  # noqa: E402

cache = Path("/tmp/detcheck")
det = Owlv2Detector(cache / "det.jsonl")
print("device:", det.device, det.dtype)
hits = tot = 0
for s in ("S1", "S2", "S5", "S6", "S7", "S8"):
    for seed in range(3):
        ep = make_episode(s, seed)
        _, f0 = initial_frames(ep, Perception(CLEAN, cache), cache)
        t = time.perf_counter()
        sc, secs = tag_scores(det, ep, f0, ep.phrase)
        best = max(sc, key=sc.get) if sc else None
        tgt = next((k for k, o in f0.tag_truth.items() if o == ep.target), None)
        top_ok = best is not None and f0.tag_truth.get(best) is not None and \
            next(o for o in ep.spec.objects if o.oid == f0.tag_truth[best]).name == ep.phrase
        tot += 1
        hits += top_ok
        cands = candidate_set(sc)
        print(f"{ep.key:8s} '{ep.phrase}': top tag {best} score {sc.get(best, 0):.2f} "
              f"{'OK ' if top_ok else 'MISS'} candidates={len(cands)} ({secs:.2f}s)")
print(f"\ntop-1 phrase match: {hits}/{tot}")
print("DETECTOR OK" if hits >= tot * 0.6 else "DETECTOR WEAK: send this output")
