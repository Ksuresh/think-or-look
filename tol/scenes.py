"""Kinematic MuJoCo tabletop scenes: building, rendering, visibility and set-of-marks labels.

MuJoCo is used for rendering and ground-truth geometry only. Object poses are set
kinematically (no contact dynamics): the study is about the decision layer, and an
oracle executor (executor.py) scores decisions against simulator state.
"""
from __future__ import annotations

import os
from dataclasses import dataclass, field, asdict

os.environ.setdefault("MUJOCO_GL", "egl")

import mujoco  # noqa: E402
import numpy as np  # noqa: E402
from PIL import Image, ImageDraw, ImageFont  # noqa: E402

COLORS = {
    "red": (0.85, 0.12, 0.12),
    "green": (0.15, 0.65, 0.20),
    "teal": (0.10, 0.55, 0.55),
    "blue": (0.15, 0.30, 0.85),
    "yellow": (0.95, 0.85, 0.15),
    "orange": (0.95, 0.50, 0.10),
    "purple": (0.55, 0.20, 0.70),
    "pink": (0.95, 0.55, 0.70),
    "white": (0.92, 0.92, 0.92),
    "black": (0.08, 0.08, 0.08),
}

SHAPE_WORDS = {"box": "block", "cylinder": "cylinder", "sphere": "ball", "decoy_disc": "cylinder"}

TABLE_HALF = (0.40, 0.30)  # metres; checker squares are 10 cm
IMG = 640


@dataclass
class Obj:
    oid: int                    # label shown to the agent
    shape: str                  # box | cylinder | sphere | decoy_disc
    color: str
    size: tuple                 # half-extents (box), (radius, half-height) cylinder, (radius,) sphere
    pos: tuple                  # (x, y) at t = 0
    vel: tuple = (0.0, 0.0)     # m/s, kinematic motion (S5)
    moved_to: tuple | None = None  # new (x, y) after the memory frame (S4)
    physical: bool = True       # False for printed decoys (S6)

    @property
    def name(self) -> str:
        return f"{self.color} {SHAPE_WORDS[self.shape]}"

    def half_height(self) -> float:
        if self.shape == "box":
            return self.size[2]
        if self.shape in ("cylinder", "decoy_disc"):
            return self.size[1]
        return self.size[0]

    def width(self) -> float:
        """Smallest horizontal extent (what a parallel gripper must span)."""
        if self.shape == "box":
            return 2 * min(self.size[0], self.size[1])
        return 2 * self.size[0]

    def xy_at(self, t: float, memory_phase: bool = False) -> np.ndarray:
        base = np.array(self.pos, dtype=float)
        if self.moved_to is not None and not memory_phase:
            base = np.array(self.moved_to, dtype=float)
        return base + t * np.array(self.vel)


@dataclass
class Shelf:
    """Raised plate that hides whatever is under it from the overhead camera."""
    center: tuple
    half: tuple            # (hx, hy)
    height: float = 0.16   # plate height above table


@dataclass
class SceneSpec:
    objects: list = field(default_factory=list)
    shelves: list = field(default_factory=list)
    belt: tuple | None = None   # (y_center, half_width) of a dark conveyor strip
    env: str = "A"              # "A" tabletop primitives | "B" scanned objects (tol/envb.py)
    view: object = None         # ENV-B per-episode camera/light randomization (envb.EnvBView)
    belt_speed: float = 0.0     # ENV-B: conveyor speed (m/s, +x), plant metadata known to the robot's tracker

    def to_dict(self):
        return asdict(self)


# ---------------------------------------------------------------- XML

def _look_at(pos, target, up=(0, 0, 1)):
    pos, target, up = map(lambda v: np.asarray(v, float), (pos, target, up))
    f = target - pos
    f /= np.linalg.norm(f)
    right = np.cross(f, up)
    if np.linalg.norm(right) < 1e-6:
        right = np.array([1.0, 0.0, 0.0])
    right /= np.linalg.norm(right)
    cam_up = np.cross(right, f)
    return " ".join(f"{v:.5f}" for v in (*right, *cam_up))


CAMERAS = {
    # overhead view: the robot's default perception camera
    "top": dict(pos=(0.0, 0.0, 1.00), xyaxes="1 0 0 0 1 0", fovy=42),
    # low side view: the "look again" view (wrist/head re-pose)
    "side": dict(pos=(0.0, -0.80, 0.24), xyaxes=_look_at((0.0, -0.80, 0.24), (0.0, 0.02, 0.02)), fovy=52),
}


def build_xml(spec: SceneSpec) -> str:
    hx, hy = TABLE_HALF
    parts = [
        '<mujoco model="tabletop">',
        '<visual><global offwidth="1024" offheight="1024"/><quality shadowsize="2048"/>'
        '<headlight ambient="0.25 0.25 0.25" diffuse="0.25 0.25 0.25" specular="0 0 0"/></visual>',
        "<asset>",
        '<texture name="sky" type="skybox" builtin="gradient" rgb1="0.82 0.85 0.90" rgb2="0.55 0.58 0.63" width="256" height="256"/>',
        '<texture name="grid" type="2d" builtin="checker" rgb1="0.62 0.58 0.50" rgb2="0.52 0.48 0.41" width="256" height="256"/>',
        f'<material name="table" texture="grid" texrepeat="{hx*10:.1f} {hy*10:.1f}" reflectance="0" specular="0.05"/>',
        '<material name="matte" specular="0.15" shininess="0.2" reflectance="0"/>',
        "</asset>",
        "<worldbody>",
        '<light pos="0.05 -0.05 2.0" dir="0 0 -1" diffuse="0.55 0.55 0.55" specular="0.1 0.1 0.1" castshadow="false"/>',
        '<light pos="0 -1.5 1.0" dir="0 1 -0.5" diffuse="0.25 0.25 0.25" specular="0 0 0" castshadow="false"/>',
        '<geom name="floor" type="plane" pos="0 0 -0.002" size="3 3 0.01" rgba="0.32 0.33 0.35 1"/>',
        f'<geom name="table" type="plane" size="{hx} {hy} 0.01" material="table"/>',
    ]
    for cname, c in CAMERAS.items():
        p = " ".join(map(str, c["pos"]))
        parts.append(f'<camera name="{cname}" pos="{p}" xyaxes="{c["xyaxes"]}" fovy="{c["fovy"]}"/>')
    if spec.belt is not None:
        yc, hw = spec.belt
        parts.append(f'<geom name="belt" type="box" pos="0 {yc} 0.001" size="{hx} {hw} 0.001" rgba="0.18 0.18 0.2 1"/>')
    for i, s in enumerate(spec.shelves):
        (cx, cy), (sx, sy), h = s.center, s.half, s.height
        parts.append(f'<geom name="shelf{i}" type="box" pos="{cx} {cy} {h}" size="{sx} {sy} 0.008" rgba="0.55 0.38 0.22 1"/>')
        for j, (dx, dy) in enumerate([(-sx + 0.01, -sy + 0.01), (sx - 0.01, sy - 0.01), (-sx + 0.01, sy - 0.01), (sx - 0.01, -sy + 0.01)]):
            parts.append(f'<geom name="leg{i}_{j}" type="cylinder" pos="{cx+dx} {cy+dy} {h/2}" size="0.006 {h/2}" rgba="0.45 0.3 0.18 1"/>')
    for o in spec.objects:
        r, g, b = COLORS[o.color]
        rgba = f"{r} {g} {b} 1"
        hz = o.half_height()
        if o.shape == "box":
            gs = f'type="box" size="{o.size[0]} {o.size[1]} {o.size[2]}"'
        elif o.shape in ("cylinder", "decoy_disc"):
            gs = f'type="cylinder" size="{o.size[0]} {o.size[1]}"'
        else:
            gs = f'type="sphere" size="{o.size[0]}"'
        parts.append(f'<body name="obj{o.oid}" pos="0 0 {hz}"><freejoint/><geom name="g{o.oid}" {gs} rgba="{rgba}" '
                     f'material="matte"/></body>')
    parts += ["</worldbody>", "</mujoco>"]
    return "\n".join(parts)


# ---------------------------------------------------------------- rendering

class SceneRenderer:
    def __init__(self, spec: SceneSpec, size: int = IMG):
        self.spec = spec
        self.size = size
        if spec.env == "B":
            from .envb import build_xml_b
            self.model = mujoco.MjModel.from_xml_string(build_xml_b(spec))
        else:
            self.model = mujoco.MjModel.from_xml_string(build_xml(spec))
        self.data = mujoco.MjData(self.model)
        self.renderer = mujoco.Renderer(self.model, size, size)

    def close(self):
        self.renderer.close()

    def set_time(self, t: float, memory_phase: bool = False):
        for o in self.spec.objects:
            body = self.model.body(f"obj{o.oid}")
            adr = self.model.jnt_qposadr[body.jntadr[0]]
            x, y = o.xy_at(t, memory_phase)
            self.data.qpos[adr:adr + 3] = (x, y, o.half_height())
            self.data.qpos[adr + 3:adr + 7] = (1, 0, 0, 0)
        mujoco.mj_forward(self.model, self.data)

    def _project(self, cam: str, p: np.ndarray):
        cid = self.model.camera(cam).id
        c = self.data.cam_xpos[cid]
        R = self.data.cam_xmat[cid].reshape(3, 3)
        pc = R.T @ (p - c)
        if pc[2] >= 0:
            return None
        f = (self.size / 2) / np.tan(np.deg2rad(self.model.cam_fovy[cid]) / 2)
        u = self.size / 2 + f * pc[0] / (-pc[2])
        v = self.size / 2 - f * pc[1] / (-pc[2])
        return float(u), float(v)

    def depth_and_oidmap(self, cam: str):
        """Metric depth image and a per-pixel object-id map (-1: no object). ENV-B perception/scoring only."""
        self.renderer.enable_depth_rendering()
        self.renderer.update_scene(self.data, camera=cam)
        depth = self.renderer.render().copy()
        self.renderer.disable_depth_rendering()
        self.renderer.enable_segmentation_rendering()
        self.renderer.update_scene(self.data, camera=cam)
        seg = self.renderer.render()[..., 0].copy()
        self.renderer.disable_segmentation_rendering()
        omap = np.full(seg.shape, -1, np.int16)
        for o in self.spec.objects:
            omap[seg == self.model.geom(f"g{o.oid}").id] = o.oid
        cid = self.model.camera(cam).id
        pose = dict(pos=self.data.cam_xpos[cid].tolist(), mat=self.data.cam_xmat[cid].tolist(),
                    fovy=float(self.model.cam_fovy[cid]), size=self.size)
        return depth, omap, pose

    def render(self, cam: str, min_px: int = 30):
        """Return (rgb image, {oid: visible_pixels}, {oid: (u, v)})."""
        self.renderer.update_scene(self.data, camera=cam)
        rgb = self.renderer.render().copy()
        self.renderer.enable_segmentation_rendering()
        self.renderer.update_scene(self.data, camera=cam)
        seg = self.renderer.render()[..., 0].copy()
        self.renderer.disable_segmentation_rendering()
        vis, centers = {}, {}
        for o in self.spec.objects:
            gid = self.model.geom(f"g{o.oid}").id
            mask = seg == gid
            n = int(mask.sum())
            vis[o.oid] = n
            if n >= min_px:
                ys, xs = np.nonzero(mask)
                centers[o.oid] = (float(xs.mean()), float(ys.mean()))
        return rgb, vis, centers


def draw_marks(rgb: np.ndarray, centers: dict) -> Image.Image:
    """Set-of-marks overlay: a numbered tag next to each visible object."""
    im = Image.fromarray(rgb)
    d = ImageDraw.Draw(im)
    try:
        font = ImageFont.truetype("DejaVuSans-Bold.ttf", 17)
    except OSError:
        font = ImageFont.load_default()
    for oid, (u, v) in centers.items():
        txt = str(oid)
        tw = d.textbbox((0, 0), txt, font=font)[2]
        w, h = tw + 10, 22
        x0, y0 = u + 9, v - h - 4
        x0 = min(max(x0, 2), im.width - w - 2)
        y0 = min(max(y0, 2), im.height - h - 2)
        d.rectangle([x0, y0, x0 + w, y0 + h], fill=(255, 255, 255), outline=(0, 0, 0), width=2)
        d.text((x0 + 5, y0 + 1), txt, fill=(0, 0, 0), font=font)
    return im
