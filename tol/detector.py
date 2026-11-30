"""Candidate set from an open-vocabulary detector (paper Sec. V-A).

For a frame and the instruction's object phrase, the detector scores boxes; each tag receives the best
score among boxes that contain its pixel centre. Candidates = tags with score >= threshold.

  owlv2 : google/owlv2-base-patch16-ensemble via transformers (used for all reported runs).
  mock  : TEST ONLY. Reads ground-truth object names. Refused unless allow_mock=True; never use for results.
Scores are cached per (raw image, phrase); detector wall time is recorded so it can be charged as cost.
"""
from __future__ import annotations

import hashlib
import json
import threading
import time
from pathlib import Path

DEFAULT_THRESHOLD = 0.10


class _Cache:
    def __init__(self, path: Path):
        self.path, self.lock, self.d = Path(path), threading.Lock(), {}
        if self.path.exists():
            for line in self.path.open():
                r = json.loads(line)
                self.d[r["k"]] = r["v"]

    def get(self, k):
        return self.d.get(k)

    def put(self, k, v):
        with self.lock:
            self.d[k] = v
            with self.path.open("a") as fh:
                fh.write(json.dumps({"k": k, "v": v}) + "\n")


class Owlv2Detector:
    """OWLv2 on GPU in fp16 (CPU fp32 fallback). Post-processing is done here from the raw outputs
    (logits, pred_boxes) so it does not depend on transformers' post-processing API, which changes between
    versions. pred_boxes are (cx, cy, w, h) normalised to the padded square input."""
    name = "owlv2"

    def __init__(self, cache_path: Path, model_id: str = "google/owlv2-base-patch16-ensemble", device: str | None = None):
        import torch
        from transformers import Owlv2ForObjectDetection, Owlv2Processor
        self.torch = torch
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.dtype = torch.float16 if str(self.device).startswith("cuda") else torch.float32
        self.proc = Owlv2Processor.from_pretrained(model_id)
        self.model_id = model_id
        self.model = Owlv2ForObjectDetection.from_pretrained(model_id, dtype=self.dtype).to(self.device).eval()
        self.cache, self.lock = _Cache(cache_path), threading.Lock()

    def _forward(self, img, phrase, device, dtype, model):
        torch = self.torch
        inputs = self.proc(text=[[f"a photo of a {phrase}"]], images=img, return_tensors="pt")
        inputs = {k: (v.to(device, dtype) if v.is_floating_point() else v.to(device)) for k, v in inputs.items()}
        with torch.inference_mode():
            out = model(**inputs)
        logits = out.logits[0].float()                  # (patches, queries)
        boxes = out.pred_boxes[0].float()               # (patches, 4) cx, cy, w, h in [0, 1]
        scores = torch.sigmoid(logits).max(dim=-1).values
        keep = scores >= 0.01
        side = float(max(img.size))
        cx, cy, w, h = boxes[keep].unbind(-1)
        xyxy = torch.stack([(cx - w / 2) * side, (cy - h / 2) * side, (cx + w / 2) * side, (cy + h / 2) * side], -1)
        return [dict(box=[float(v) for v in b], score=float(sc))
                for b, sc in zip(xyxy.cpu().tolist(), scores[keep].cpu().tolist())]

    def multi_boxes(self, raw_path: str, queries):
        """All queries in one forward pass (ENV-B object proposals); score = best query per box."""
        from PIL import Image
        qs = list(queries)
        key = hashlib.sha256(Path(raw_path).read_bytes() + ("|multi|" + "|".join(qs)).encode()).hexdigest()
        hit = self.cache.get(key)
        if hit is not None:
            return hit["boxes"], hit["seconds"]
        img = Image.open(raw_path).convert("RGB")
        with self.lock:
            t0 = time.perf_counter()
            boxes = self._forward_multi(img, qs)
            secs = time.perf_counter() - t0
        self.cache.put(key, dict(boxes=boxes, seconds=secs))
        return boxes, secs

    def _forward_multi(self, img, qs):
        torch = self.torch
        inputs = self.proc(text=[[f"a photo of a {q}" for q in qs]], images=img, return_tensors="pt")
        inputs = {k: (v.to(self.device, self.dtype) if v.is_floating_point() else v.to(self.device)) for k, v in inputs.items()}
        with torch.inference_mode():
            out = self.model(**inputs)
        logits = out.logits[0].float()
        boxes = out.pred_boxes[0].float()
        sc, lab = torch.sigmoid(logits).max(dim=-1)
        keep = sc >= 0.05
        side = float(max(img.size))
        cx, cy, w, h = boxes[keep].unbind(-1)
        xyxy = torch.stack([(cx - w / 2) * side, (cy - h / 2) * side, (cx + w / 2) * side, (cy + h / 2) * side], -1)
        return [dict(box=[float(v) for v in b], score=float(s), label=qs[int(l)])
                for b, s, l in zip(xyxy.cpu().tolist(), sc[keep].cpu().tolist(), lab[keep].cpu().tolist())]

    def boxes(self, raw_path: str, phrase: str):
        from PIL import Image
        key = hashlib.sha256(Path(raw_path).read_bytes() + ("|" + phrase).encode()).hexdigest()
        hit = self.cache.get(key)
        if hit is not None:
            return hit["boxes"], hit["seconds"]
        img = Image.open(raw_path).convert("RGB")
        with self.lock:                                 # one detector forward at a time (GPU memory)
            t0 = time.perf_counter()
            try:
                boxes = self._forward(img, phrase, self.device, self.dtype, self.model)
            except self.torch.OutOfMemoryError:
                self.torch.cuda.empty_cache()
                print("[detector] GPU out of memory: moving OWLv2 to CPU", flush=True)
                self.device, self.dtype = "cpu", self.torch.float32
                self.model = self.model.to("cpu", self.torch.float32)
                t0 = time.perf_counter()
                boxes = self._forward(img, phrase, self.device, self.dtype, self.model)
            secs = time.perf_counter() - t0
        self.cache.put(key, dict(boxes=boxes, seconds=secs))
        return boxes, secs


class MockDetector:
    """TEST ONLY: scores from ground-truth names with noise. Never used for reported results."""
    name = "mock"

    def __init__(self, ep_lookup, allow_mock=False, noise=0.1):
        if not allow_mock:
            raise RuntimeError("MockDetector is for tests only (pass allow_mock=True)")
        self.ep_lookup, self.noise = ep_lookup, noise

    def tag_scores(self, ep, frame, phrase):
        import random
        rng = random.Random(f"{frame.raw_path}|{phrase}")
        names = {o.oid: o.name for o in ep.spec.objects}
        return {k: (0.6 if names.get(oid) == phrase else 0.02) + rng.uniform(0, self.noise)
                for k, oid in frame.tag_truth.items()}, 0.05


def tag_scores(detector, ep, frame, phrase):
    """Return ({tag: score}, detector_seconds)."""
    if isinstance(detector, MockDetector):
        return detector.tag_scores(ep, frame, phrase)
    boxes, secs = detector.boxes(frame.raw_path, phrase)
    scores = {}
    for k, (u, v) in frame.tag_px.items():
        best = 0.0
        for b in boxes:
            x0, y0, x1, y1 = b["box"]
            if x0 <= u <= x1 and y0 <= v <= y1:
                best = max(best, b["score"])
        scores[k] = best
    return scores, secs


def candidate_set(scores: dict, threshold: float = DEFAULT_THRESHOLD):
    return sorted(k for k, s in scores.items() if s >= threshold)
