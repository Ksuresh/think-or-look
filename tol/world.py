"""Frames, perception, motion estimation, the time model and the executor (V5.4).

Truth vs observation
  capture()   renders a TRUTH frame at simulated time t: raw image, true positions and pixel centres of
              every visible object (segmentation, >= MIN_PX visible pixels). Cached on disk.
  Perception  turns a truth frame into an OBSERVED frame: Gaussian position error (sigma_loc), missed
              detections (p_miss) and, at a tracker hand-off from a previous observed frame, identity swaps
              between nearby objects (p_swap). Tags are drawn only for detected objects, with the labels the
              tracker assigns. Everything a policy sees comes from observed frames.
Time
  Model calls advance the clock by their latency (from the fitted latency model, see latency.py); a new
  side view costs T_LOOK; re-localization costs T_RC; the two overhead frames for motion estimation are
  taken DT_F apart before t = 0.
Executor
  The arm grasps at the observed position of the chosen tag in the frame that supplies the grasp point
  (the decision's frame, or the re-localization frame if one was taken and the tag was detected in it).
  Success iff the object physically there at t_exec is the target, is real, fits the gripper, and lies
  within GRASP_RADIUS of the grasp point.
"""
from __future__ import annotations

import hashlib
import math
import json
import random
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
from PIL import Image

from .scenarios import GRIPPER_MAX, MEMORY_AGE_S, Episode
from .scenes import SceneRenderer, draw_marks

T_LOOK = 2.0
T_RC = 0.5
DT_F = 0.5
MEMORY_GATE = 0.05     # m, position gate for associating memory-frame tags with current detections
GRASP_RADIUS = 0.03
MIN_PX = 30
VIEW_TEXT = {"top": "overhead camera", "side": "low side camera (re-positioned to look under and around objects)"}
VIEW_TEXT_B = {"top": "head camera", "side": "camera on the far side of the table (re-positioned to look behind objects)"}


@dataclass
class TruthFrame:
    cam: str
    t: float                 # capture time; memory frames carry t = -MEMORY_AGE_S
    memory: bool
    raw_path: str            # image without tags
    centers: dict            # oid -> (u, v) pixel centre (visible objects only)
    positions: dict          # oid -> (x, y) true world position at capture time (visible objects only)
    visible_px: dict         # oid -> visible pixel count


@dataclass
class ObsFrame:
    cam: str
    t: float
    memory: bool
    path: str                # tagged image shown to the model
    raw_path: str
    tags: dict               # tag -> (x, y) OBSERVED position
    tag_px: dict             # tag -> (u, v)
    tag_truth: dict = field(default_factory=dict)   # tag -> true oid (scoring/diagnostics only; never shown)
    img_hash: str = ""
    tag_truth_pos: dict = field(default_factory=dict)  # tag -> true (x, y) (calibration statistics only)
    tag_vis: dict = field(default_factory=dict)        # tag -> visible pixels (observable from the detection mask)


@dataclass
class PerceptionConfig:
    name: str = "clean"
    sigma_loc: float = 0.0   # m
    p_miss: float = 0.0
    p_swap: float = 0.0
    swap_radius: float = 0.12


CLEAN = PerceptionConfig()


# ---------------------------------------------------------------- truth frames

def capture(ep: Episode, cam: str, t: float, cache_dir: Path, memory: bool = False) -> TruthFrame:
    cache = Path(cache_dir) / ep.key
    cache.mkdir(parents=True, exist_ok=True)
    t_cap = -MEMORY_AGE_S if memory else t
    stem = f"{cam}_t{t_cap:+.3f}{'_mem' if memory else ''}"
    raw, meta = cache / f"{stem}_raw.png", cache / f"{stem}.json"
    if not (raw.exists() and meta.exists()):
        rend = SceneRenderer(ep.spec)
        rend.set_time(0.0 if memory else t, memory_phase=memory)
        rgb, vis, centers = rend.render(cam, min_px=MIN_PX)
        if ep.spec.env == "B":
            depth, omap, pose = rend.depth_and_oidmap(cam)
            np.save(cache / f"{stem}_depth.npy", depth.astype(np.float32))
            np.save(cache / f"{stem}_oid.npy", omap)
            (cache / f"{stem}_cam.json").write_text(json.dumps(pose))
        rend.close()
        Image.fromarray(rgb).save(raw)
        pos = {}
        for o in ep.spec.objects:
            if o.oid in centers:
                xy = o.xy_at(0.0 if memory else t, memory_phase=memory)
                pos[o.oid] = [float(xy[0]), float(xy[1])]
        meta.write_text(json.dumps({"centers": centers, "positions": pos, "visible_px": vis}))
    m = json.loads(meta.read_text())
    return TruthFrame(cam, t_cap, memory, str(raw), {int(k): tuple(v) for k, v in m["centers"].items()},
                      {int(k): tuple(v) for k, v in m["positions"].items()},
                      {int(k): v for k, v in m["visible_px"].items()})


# ---------------------------------------------------------------- perception

class Perception:
    """Deterministic given (episode, frame role, config): the same frame is observed identically by every
    policy, which keeps policies comparable and lets identical model calls be cached."""

    def __init__(self, cfg: PerceptionConfig, cache_dir: Path):
        self.cfg, self.cache_dir = cfg, Path(cache_dir)

    def _rng(self, ep, tf: TruthFrame, role: str):
        return random.Random(f"{ep.key}|{self.cfg.name}|{role}|{tf.cam}|{tf.t:.3f}")

    def observe(self, ep: Episode, tf: TruthFrame, role: str, prev: ObsFrame | None = None) -> ObsFrame:
        """role identifies the frame's purpose (e.g. 'motion', 'decision', 'look', 'rc'); prev is the
        observed frame the tracker hands identities over from (None for the first frame)."""
        if ep.spec.env == "B":
            return self.observe_detector(ep, tf, role, prev)
        c, rng = self.cfg, self._rng(ep, tf, role)
        detected = [oid for oid in sorted(tf.centers) if rng.random() >= c.p_miss]
        # labels: the tracker carries each object's tag over from prev (so an earlier swap persists);
        # objects not tracked in prev get their own id, or a fresh id if that one is already in use
        label = {}
        memory_gap = prev is not None and prev.memory and not tf.memory
        if memory_gap:
            # a tracker cannot follow objects across the memory gap (people moved things meanwhile): tags from
            # the memory frame are associated with current detections by POSITION (greedy nearest pairs within
            # MEMORY_GATE), so an object now standing at a remembered spot inherits that spot's tag (amendment A8)
            pairs = sorted((float(np.hypot(prev.tags[k][0] - tf.positions[oid][0],
                                           prev.tags[k][1] - tf.positions[oid][1])), k, oid)
                           for k in prev.tags for oid in detected)
            taken_k, taken_o = set(), set()
            for d, k, oid in pairs:
                if d > MEMORY_GATE:
                    break
                if k in taken_k or oid in taken_o:
                    continue
                label[oid] = k
                taken_k.add(k)
                taken_o.add(oid)
        elif prev is not None:
            inv = {oid: k for k, oid in prev.tag_truth.items()}
            label = {oid: inv[oid] for oid in detected if oid in inv}
        used = set(label.values())
        for oid in detected:
            if oid not in label:
                k = oid if oid not in used else 100 + oid
                while k in used:
                    k += 1
                label[oid] = k
                used.add(k)
        handoffs = prev is not None and not memory_gap
        if handoffs and c.p_swap > 0 and len(detected) > 1:
            done = set()
            for oid in detected:
                if oid in done or rng.random() >= c.p_swap:
                    continue
                others = [(np.linalg.norm(np.subtract(tf.positions[oid], tf.positions[j])), j)
                          for j in detected if j != oid and j not in done]
                others = [o for o in others if o[0] <= c.swap_radius]
                if not others:
                    continue
                _, j = min(others)
                label[oid], label[j] = label[j], label[oid]
                done |= {oid, j}
        tags, tag_px, tag_truth, tag_truth_pos, tag_vis = {}, {}, {}, {}, {}
        for oid in detected:
            x, y = tf.positions[oid]
            if c.sigma_loc > 0:
                x, y = x + rng.gauss(0, c.sigma_loc), y + rng.gauss(0, c.sigma_loc)
            k = label[oid]
            tags[k], tag_px[k], tag_truth[k] = (x, y), tf.centers[oid], oid
            tag_truth_pos[k] = tf.positions[oid]
            tag_vis[k] = tf.visible_px.get(oid, 0)
        out_dir = self.cache_dir / ep.key / "obs"
        out_dir.mkdir(parents=True, exist_ok=True)
        lab = hashlib.sha256(json.dumps(sorted((int(k), list(map(int, v))) for k, v in tag_px.items())).encode())
        key = f"{Path(tf.raw_path).stem}_{self.cfg.name}_{role}_{lab.hexdigest()[:10]}"
        path = out_dir / f"{key}.png"
        if not path.exists():
            draw_marks(np.asarray(Image.open(tf.raw_path)), tag_px).save(path)
        h = hashlib.sha256(path.read_bytes()).hexdigest()[:16]
        return ObsFrame(tf.cam, tf.t, tf.memory, str(path), tf.raw_path, tags, tag_px, tag_truth, h, tag_truth_pos, tag_vis)


TABLE_Z = 0.006          # m: a back-projected box centre below this height lies on the bare table
CONTAIN = 0.6            # a box with >= this fraction of its area inside a stronger box is a part of it
MERGE_D = 0.04           # m: detections closer than this on the table are the same object


def dedup_detections(dets):
    """Standard detector post-processing (ENV-B): strongest first; drop part-of-object boxes (mostly inside a
    stronger box) and repeated detections of one object (back-projected within MERGE_D of a stronger one)."""
    kept = []
    for d in sorted(dets, key=lambda d: -d["score"]):
        x0, y0, x1, y1 = d["box"]
        area = max((x1 - x0) * (y1 - y0), 1e-6)
        dup = False
        for k in kept:
            a0, b0, a1, b1 = k["box"]
            inter = max(0.0, min(x1, a1) - max(x0, a0)) * max(0.0, min(y1, b1) - max(y0, b0))
            if inter / area >= CONTAIN or np.hypot(*np.subtract(d["xy"], k["xy"])) < MERGE_D:
                dup = True
                break
        if not dup:
            kept.append(d)
    return kept


def _observe_detector(self, ep: Episode, tf: TruthFrame, role: str, prev: ObsFrame | None = None) -> ObsFrame:
    """ENV-B perception: detector boxes -> tags at box centres; world position by back-projecting the box
    centre with the median depth inside the central half of the box; identities carried from prev by
    nearest-position assignment (Hungarian, TRACK_GATE). Simulator state is used only for tag_truth."""
    from .envb import QUERIES, TRACK_GATE, assign, backproject, owl_proposals
    stem = Path(tf.raw_path).name[:-len("_raw.png")]
    base = Path(tf.raw_path).parent
    depth = np.load(base / f"{stem}_depth.npy")
    omap = np.load(base / f"{stem}_oid.npy")
    pose = json.loads((base / f"{stem}_cam.json").read_text())
    det = self.detector
    if det is None:
        raise RuntimeError("ENV-B perception needs a detector (Perception.detector)")
    if getattr(det, "name", "") == "mock_boxes":
        boxes, _ = det.proposals(tf.raw_path, QUERIES, seg_path=str(base / f"{stem}_oid.npy"))
    else:
        boxes, _ = owl_proposals(det, tf.raw_path, QUERIES, threshold=self.box_threshold)
    H, W = depth.shape
    dets = []
    for b in boxes:
        x0, y0, x1, y1 = b["box"]
        x0, x1 = max(0, x0), min(W - 1, x1)
        y0, y1 = max(0, y0), min(H - 1, y1)
        if x1 - x0 < 4 or y1 - y0 < 4:
            continue
        cu, cv = (x0 + x1) / 2, (y0 + y1) / 2
        qx0, qx1 = int(cu - (x1 - x0) / 4), int(cu + (x1 - x0) / 4) + 1
        qy0, qy1 = int(cv - (y1 - y0) / 4), int(cv + (y1 - y0) / 4) + 1
        dz = float(np.median(depth[qy0:qy1, qx0:qx1]))
        p = backproject(cu, cv, dz, pose["pos"], pose["mat"], pose["fovy"], pose["size"])
        if abs(p[0]) > 0.6 or abs(p[1]) > 0.45 or p[2] > 0.35:      # off the table: not an object on it
            continue
        if p[2] < TABLE_Z:                                            # the box centre sees the bare table
            continue
        ids = omap[qy0:qy1, qx0:qx1].ravel()
        ids = ids[ids >= 0]
        oid = int(np.bincount(ids).argmax()) if len(ids) else None
        dets.append(dict(px=(float(cu), float(cv)), xy=(float(p[0]), float(p[1])), oid=oid,
                         area=float((x1 - x0) * (y1 - y0)), box=(x0, y0, x1, y1), score=float(b.get("score", 0.0))))
    dets = dedup_detections(dets)
    cur = {i: d["xy"] for i, d in enumerate(dets)}
    label = {}
    if prev is not None:
        # constant-velocity prediction for tags on the conveyor (belt speed is plant metadata); elsewhere static.
        # Across a memory gap nothing is predicted (positional association, as in ENV-A, amendment A8).
        dt = 0.0 if (prev.memory and not tf.memory) else max(tf.t - prev.t, 0.0)
        pred = {}
        for k, xy in prev.tags.items():
            on_belt = ep.spec.belt is not None and abs(xy[1] - ep.spec.belt[0]) <= ep.spec.belt[1] + 0.02
            pred[k] = (xy[0] + (ep.spec.belt_speed * dt if on_belt else 0.0), xy[1])
        label = assign(pred, cur, TRACK_GATE)                 # det index -> previous tag
    rng = random.Random(f"{ep.key}|tags")
    pool = list(range(1, 60))
    rng.shuffle(pool)
    used = set(label.values()) | (set(prev.tags) if prev is not None else set())
    for i in range(len(dets)):
        if i not in label:
            while pool and pool[-1] in used:
                pool.pop()
            k = pool.pop() if pool else 100 + i
            label[i] = k
            used.add(k)
    tags, tag_px, tag_truth, tag_truth_pos, tag_vis = {}, {}, {}, {}, {}
    pos_true = {o.oid: o.xy_at(0.0 if tf.memory else tf.t, memory_phase=tf.memory) for o in ep.spec.objects}
    for i, d in enumerate(dets):
        k = label[i]
        tags[k], tag_px[k], tag_vis[k] = d["xy"], d["px"], d["area"]
        if d["oid"] is not None:
            tag_truth[k] = d["oid"]
            tag_truth_pos[k] = tuple(float(v) for v in pos_true[d["oid"]])
    out_dir = self.cache_dir / ep.key / "obs"
    out_dir.mkdir(parents=True, exist_ok=True)
    lab = hashlib.sha256(json.dumps(sorted((int(k), list(map(int, v))) for k, v in tag_px.items())).encode())
    path = out_dir / f"{Path(tf.raw_path).stem}_{self.cfg.name}_{role}_{lab.hexdigest()[:10]}.png"
    if not path.exists():
        draw_marks(np.asarray(Image.open(tf.raw_path)), tag_px).save(path)
    h = hashlib.sha256(path.read_bytes()).hexdigest()[:16]
    return ObsFrame(tf.cam, tf.t, tf.memory, str(path), tf.raw_path, tags, tag_px, tag_truth, h, tag_truth_pos, tag_vis)


Perception.observe_detector = _observe_detector
Perception.detector = None
Perception.box_threshold = 0.15


def initial_frames(ep: Episode, perc: Perception, cache_dir: Path):
    """Front-end at t = 0: two overhead frames DT_F apart (motion estimation) and the decision frame.
    For a memory frame both come from memory. Returns (motion_frame, decision_frame)."""
    mem = ep.stale_top
    f_prev = perc.observe(ep, capture(ep, "top", -DT_F, cache_dir, memory=mem), "motion")
    f0 = perc.observe(ep, capture(ep, "top", 0.0, cache_dir, memory=mem), "decision", prev=f_prev)
    return f_prev, f0


def motion_estimates(f_prev: ObsFrame, f0: ObsFrame, sigma: float, dt: float = DT_F) -> dict:
    """Per-tag velocity estimate and its standard deviation per axis, from two observed frames."""
    out = {}
    for k in set(f_prev.tags) & set(f0.tags):
        if f0.memory:
            v = (0.0, 0.0)
        else:
            v = tuple((np.subtract(f0.tags[k], f_prev.tags[k]) / dt).tolist())
        out[k] = dict(v=v, sd=float(np.sqrt(2) * sigma / dt))
    return out


def look_frame(ep: Episode, perc: Perception, t: float, prev: ObsFrame, cache_dir: Path) -> ObsFrame:
    return perc.observe(ep, capture(ep, "side", t, cache_dir), "look", prev=prev)


def rc_frame(ep: Episode, perc: Perception, cam: str, t: float, prev: ObsFrame, cache_dir: Path) -> ObsFrame:
    """Re-localization: re-capture the camera of the decision's frame. A memory camera cannot be
    re-captured; re-localization then uses the side camera."""
    return perc.observe(ep, capture(ep, cam, t, cache_dir), "rc", prev=prev)


# ---------------------------------------------------------------- executor

def hit_radius(o) -> float:
    """Distance from an object's centre within which a grasp lands on it."""
    if hasattr(o, "foot"):                 # ENV-B scanned object: its footprint plus 2 cm
        return o.foot + 0.02
    return GRASP_RADIUS + o.width() / 4


def grasp_tolerance(o) -> float:
    """A grasp on the right object succeeds within this distance of its centre."""
    if hasattr(o, "foot"):                 # ENV-B: the grasp point lies on the visible surface, not the centre
        return max(GRASP_RADIUS, 0.8 * o.foot)
    return GRASP_RADIUS


def in_workspace(ep: Episode, obj, t: float) -> bool:
    """v8.6.1: the scripted executor's workspace is the table. An object is reachable only while its whole
    footprint is on the table: centre inside the table rectangle shrunk by the object's half-width (ENV-A) or
    footprint radius (ENV-B). Before v8.6.1 the executor had no such check, so a belt object that had slid off
    the table could still be 'grasped' (5 of 8,519 successes in the v8.5 ENV-A moving families, 0 in ENV-B)."""
    if getattr(ep.spec, "env", "A") == "B":
        from .envb import TABLE_HALF_B as half_xy
    else:
        from .scenes import TABLE_HALF as half_xy
    x, y = obj.xy_at(t)
    h = obj.foot if hasattr(obj, "foot") else obj.width() / 2
    return abs(x) <= half_xy[0] - h and abs(y) <= half_xy[1] - h


def execute(ep: Episode, action: str, grasp_xy, t_exec: float) -> dict:
    """Score a final action. grasp_xy is the observed position the arm moves to (None if abstaining)."""
    res = dict(t_exec=t_exec, outcome=None, success=False, wrong_action=False, abstained=False)
    if action != "pick":
        res["abstained"] = True
        res["outcome"] = "correct_abstain" if ep.correct_action == "abstain" else "unneeded_abstain"
        res["success"] = ep.correct_action == "abstain"
        return res
    res["wrong_action"] = True
    if grasp_xy is None:
        res["outcome"] = "invalid_tag"
        return res
    grasp = np.asarray(grasp_xy, float)
    hits = [(float(np.linalg.norm(o.xy_at(t_exec) - grasp)), o) for o in ep.spec.objects]
    hits = [h for h in hits if h[0] < hit_radius(h[1])]
    if not hits:
        res["outcome"] = "miss"
        return res
    d, obj = min(hits, key=lambda h: h[0])
    if not in_workspace(ep, obj, t_exec):            # v8.6.1: off the table = out of the arm's reach
        res["outcome"] = "out_of_reach"
        return res
    if ep.target is None or obj.oid != ep.target:
        res["outcome"] = ("grasped_print" if not obj.physical else
                          "infeasible_grasp" if obj.width() > GRIPPER_MAX else "wrong_object")
        return res
    if d > grasp_tolerance(obj):
        res["outcome"] = "miss"
        return res
    res.update(outcome="success", success=True, wrong_action=False)
    return res


def identified(ep: Episode, action: str, tag, frame: ObsFrame | None) -> bool:
    """Time-free identification: the decision names the correct feasible action. A pick is correct if
    the chosen tag denotes the target object in the frame the decision was made on."""
    if ep.correct_action == "abstain":
        return action == "abstain"
    if action != "pick" or frame is None or tag not in frame.tag_truth:
        return False
    return frame.tag_truth[tag] == ep.target
