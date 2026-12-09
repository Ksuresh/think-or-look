"""ENV-B: cluttered household scenes with detector-based perception (paper Sec. IV-B).

What differs from ENV-A
  objects     35 scanned household objects (Google Scanned Objects, assets/gso), scaled to tabletop size;
              categories with look-alikes (flower pots, orchid pots, bowls; held out: mugs, shoes);
              tall occluders (lunch boxes, a cereal box) and clutter (clock, hammer, pan, stacking cups).
  cameras     "top" is an oblique head camera (pose randomized per episode), so tall objects hide what is
              behind them, partially or fully; "side" (the view acquired by look) looks from the far side.
  light       randomized per episode.
  perception  no segmentation oracle: tags come from an open-vocabulary detector (OWLv2 boxes, NMS), are
              drawn at box centres, get world positions by back-projecting the box centre with the median
              rendered depth inside the central part of the box, and keep identities across frames by
              nearest-position assignment (Hungarian, 6 cm gate). Simulator state is used only for scoring
              (tag -> object via the segmentation mode inside the box) and calibration statistics.
  families    B1 clear, B2 look-alikes (size), B3 partial/full occlusion behind a tall object, B4 stale
              memory, B5 look-alikes on a belt, B9 moving target becoming occluded (ENV-A S1-S5, S9).
  objects     object categories are split: calibration/validation scenes use only pots and bowls; test
              scenes (seed >= HELDOUT_SEED) draw the target from the held-out categories in odd seeds.
"""
from __future__ import annotations

import hashlib
import json
import math
import os
import random
from dataclasses import dataclass, field
from pathlib import Path

os.environ.setdefault("MUJOCO_GL", "egl")

import mujoco  # noqa: E402
import numpy as np  # noqa: E402

from .scenes import Obj, SceneSpec, _look_at  # noqa: E402

ASSETS = Path(__file__).resolve().parents[1] / "assets" / "gso"
TABLE_HALF_B = (0.50, 0.35)
HELDOUT_SEED = 40           # seeds >= this are test seeds in configs/kaggle_envb.yaml
TRACK_GATE = 0.06           # m, nearest-position identity assignment between frames
ENVB_FAMILIES = ["B1", "B2", "B3", "B4", "B5", "B9"]
ENVB_NAMES = {"B1": "Clearly visible target", "B2": "Look-alikes differing in size",
              "B3": "Target partly or fully hidden behind a tall object", "B4": "Stale object location (memory)",
              "B5": "Look-alikes on a moving belt", "B9": "Moving target becoming hidden"}

# name -> (category, colour word, split, role, target size in m: horizontal extent for items, height for occluders)
CATALOG = {
    "Ecoforms_Garden_Pot_GP16ATurquois": ("flower pot", "teal", "calib", "item", 0.10),
    "Ecoforms_Plant_Pot_GP9AAvocado": ("flower pot", "green", "calib", "item", 0.075),
    "Ecoforms_Planter_Pot_GP12AAvocado": ("flower pot", "green", "calib", "item", 0.10),
    "Ecoforms_Plant_Pot_GP9_SAND": ("flower pot", "beige", "calib", "item", 0.08),
    "Ecoforms_Pot_Nova_6_Turquoise": ("flower pot", "blue", "calib", "item", 0.10),
    "Ecoforms_Planter_Pot_QP6Ebony": ("flower pot", "black", "calib", "item", 0.10),
    "Cole_Hardware_Flower_Pot_1025": ("flower pot", "brown", "calib", "item", 0.10),
    "Down_To_Earth_Orchid_Pot_Ceramic_Lime": ("orchid pot", "green", "calib", "item", 0.09),
    "Down_To_Earth_Orchid_Pot_Ceramic_Red": ("orchid pot", "red", "calib", "item", 0.09),
    "Down_To_Earth_Ceramic_Orchid_Pot_Asst_Blue": ("orchid pot", "blue", "calib", "item", 0.09),
    "Ecoforms_Plant_Bowl_Turquoise_7": ("bowl", "teal", "calib", "item", 0.11),
    "Ecoforms_Plant_Bowl_Atlas_Low": ("bowl", "yellow", "calib", "item", 0.12),
    "Cole_Hardware_Bowl_Scirocco_YellowBlue": ("bowl", "white", "calib", "item", 0.10),
    "Cole_Hardware_Deep_Bowl_Good_Earth_1075": ("bowl", "brown", "calib", "item", 0.12),
    "Now_Designs_Bowl_Akita_Black": ("bowl", "patterned", "calib", "item", 0.11),
    "Footed_Bowl_Sand": ("bowl", "beige", "calib", "item", 0.10),
    "Bradshaw_International_11642_7_Qt_MP_Plastic_Bowl": ("bowl", "red", "calib", "item", 0.12),
    "ACE_Coffee_Mug_Kristen_16_oz_cup": ("mug", "red", "heldout", "item", 0.09),
    "Cole_Hardware_Mug_Classic_Blue": ("mug", "teal", "heldout", "item", 0.09),
    "Room_Essentials_Mug_White_Yellow": ("mug", "yellow", "heldout", "item", 0.09),
    "Threshold_Porcelain_Coffee_Mug_All_Over_Bead_White": ("mug", "white", "heldout", "item", 0.09),
    "Ecoforms_Cup_B4_SAN": ("cup", "beige", "heldout", "item", 0.08),
    "Cream_Tieks_Italian_Leather_Ballet_Flats": ("shoe", "cream", "heldout", "item", 0.14),
    "Matte_Black_Tieks_Italian_Leather_Ballet_Flats": ("shoe", "black", "heldout", "item", 0.14),
    "Metallic_Gold_Tieks_Italian_Leather_Ballet_Flats": ("shoe", "gold", "heldout", "item", 0.14),
    "California_Navy_Tieks_Italian_Leather_Ballet_Flats": ("shoe", "navy", "heldout", "item", 0.14),
    "Lovestruck_Tieks_Glittery_Rose_Gold_Italian_Leather_Ballet_Flats": ("shoe", "pink", "heldout", "item", 0.14),
    "Olive_Kids_Birdie_Lunch_Box": ("lunch box", "light blue", "any", "occluder", 0.19),
    "Olive_Kids_Dinosaur_Land_Lunch_Box": ("lunch box", "blue", "any", "occluder", 0.19),
    "Olive_Kids_Game_On_Lunch_Box": ("lunch box", "pale blue", "any", "occluder", 0.19),
    "Vans_Cereal_Honey_Nut_Crunch_11_oz_box": ("cereal box", "white", "any", "occluder", 0.22),
    "Crosley_Alarm_Clock_Vintage_Metal": ("clock", "silver", "any", "clutter", 0.08),
    "Cole_Hardware_Hammer_Black": ("hammer", "black", "any", "clutter", 0.16),
    "Chefmate_8_Frypan": ("frying pan", "black", "any", "clutter", 0.18),
    "Baby_Elements_Stacking_Cups": ("stacking cups", "colourful", "any", "clutter", 0.08),
}
# detector vocabulary (open-vocabulary queries, one forward pass for all)
QUERIES = sorted({c[0] for c in CATALOG.values()})

_META = None


def mesh_meta() -> dict:
    """Extents of each visual mesh. The OBJ files are normalised once (horizontal centre at the origin, lowest
    vertex at z = 0), so a body at (x, y, 0) puts the object on the table at (x, y). MuJoCo re-expresses mesh
    vertices in their inertial frame internally but renders them where the file puts them, so extents are read
    from the file, not from the compiled model."""
    global _META
    if _META is None:
        _META = json.loads((ASSETS / "meta.json").read_text())
    return _META


@dataclass
class GObj(Obj):
    """A scanned household object. size/shape of Obj are unused; geometry comes from the mesh."""
    mesh: str = ""
    scale: float = 1.0
    cat: str = ""

    @property
    def name(self) -> str:
        return f"{self.color} {self.cat}"

    def _ext(self):
        mm = mesh_meta()[self.mesh]
        return np.array(mm["lo"]) * self.scale, np.array(mm["hi"]) * self.scale

    def half_height(self) -> float:        # body z: normalised meshes rest on z = 0
        return 0.0

    def height(self) -> float:
        lo, hi = self._ext()
        return float(hi[2] - lo[2])

    @property
    def foot(self) -> float:               # footprint radius (m)
        lo, hi = self._ext()
        return float(max(hi[0] - lo[0], hi[1] - lo[1]) / 2)

    def width(self) -> float:              # every ENV-B object is graspable (no feasibility family)
        return 0.0


def make_obj(oid, name, pos, size_factor=1.0, **kw) -> GObj:
    cat, color, _, _, size = CATALOG[name]
    mm = mesh_meta()[name]
    lo, hi = np.array(mm["lo"]), np.array(mm["hi"])
    role = CATALOG[name][3]
    ref = (hi[2] - lo[2]) if role == "occluder" else max(hi[0] - lo[0], hi[1] - lo[1])
    scale = size * size_factor / ref
    return GObj(oid=oid, shape="mesh", color=color, size=(0.0,), pos=pos, mesh=name, scale=round(float(scale), 5),
                cat=cat, **kw)


# ---------------------------------------------------------------- cameras, light, XML

@dataclass
class EnvBView:
    """Per-episode randomization (camera poses, light)."""
    head_az: float = 0.0       # degrees around the table centre (0 = robot side, -y)
    head_dist: float = 0.95
    head_h: float = 0.70
    far_az: float = 180.0
    light: float = 0.6
    light_dir: tuple = (0.0, 0.2, -1.0)


def cam_pose(az_deg, dist, h):
    a = math.radians(az_deg)
    pos = (dist * math.sin(a), -dist * math.cos(a), h)
    return pos, _look_at(pos, (0.0, 0.0, 0.03))


def build_xml_b(spec: SceneSpec) -> str:
    hx, hy = TABLE_HALF_B
    v: EnvBView = spec.view
    hp, hxy = cam_pose(v.head_az, v.head_dist, v.head_h)
    fp, fxy = cam_pose(v.far_az, 0.85, 0.55)
    L = v.light
    parts = [
        '<mujoco model="envb">',
        f'<visual><global offwidth="1024" offheight="1024"/><quality shadowsize="2048"/>'
        f'<headlight ambient="{0.50*L:.3f} {0.50*L:.3f} {0.50*L:.3f}" diffuse="{0.55*L:.3f} {0.55*L:.3f} {0.55*L:.3f}" specular="0 0 0"/></visual>',
        "<asset>",
        '<texture name="sky" type="skybox" builtin="gradient" rgb1="0.82 0.85 0.90" rgb2="0.55 0.58 0.63" width="256" height="256"/>',
        '<texture name="grid" type="2d" builtin="checker" rgb1="0.62 0.58 0.50" rgb2="0.52 0.48 0.41" width="256" height="256"/>',
        f'<material name="table" texture="grid" texrepeat="{hx*10:.1f} {hy*10:.1f}" reflectance="0" specular="0.05"/>',
    ]
    used = sorted({o.mesh for o in spec.objects})
    for n in used:
        d = ASSETS / n
        parts.append(f'<texture type="2d" name="tx_{n}" file="{d / "texture.png"}"/>'
                     f'<material name="mt_{n}" texture="tx_{n}" specular="0.3" shininess="0.3"/>')
    for o in spec.objects:
        parts.append(f'<mesh name="m{o.oid}" file="{ASSETS / o.mesh / "model.obj"}" scale="{o.scale} {o.scale} {o.scale}"/>')
    parts += ["</asset>", "<worldbody>",
              f'<light pos="0.1 -0.3 2.0" dir="{v.light_dir[0]} {v.light_dir[1]} {v.light_dir[2]}" diffuse="{0.7*L:.3f} {0.7*L:.3f} {0.7*L:.3f}" specular="0.1 0.1 0.1" castshadow="true"/>',
              '<geom name="floor" type="plane" pos="0 0 -0.002" size="3 3 0.01" rgba="0.32 0.33 0.35 1"/>',
              f'<geom name="table" type="plane" size="{hx} {hy} 0.01" material="table"/>',
              f'<camera name="top" pos="{hp[0]:.4f} {hp[1]:.4f} {hp[2]:.4f}" xyaxes="{hxy}" fovy="55"/>',
              f'<camera name="side" pos="{fp[0]:.4f} {fp[1]:.4f} {fp[2]:.4f}" xyaxes="{fxy}" fovy="55"/>']
    if spec.belt is not None:
        yc, hw = spec.belt
        parts.append(f'<geom name="belt" type="box" pos="0 {yc} 0.001" size="{hx} {hw} 0.001" rgba="0.18 0.18 0.2 1"/>')
    for o in spec.objects:
        parts.append(f'<body name="obj{o.oid}" pos="0 0 {o.half_height():.4f}"><freejoint/>'
                     f'<geom name="g{o.oid}" type="mesh" mesh="m{o.oid}" material="mt_{o.mesh}" contype="0" conaffinity="0"/></body>')
    parts += ["</worldbody>", "</mujoco>"]
    return "\n".join(parts)


# ---------------------------------------------------------------- scenario families

class _Placer:
    def __init__(self, rng, xlim=(-0.34, 0.34), ylim=(-0.24, 0.22), min_d=0.15):
        self.rng, self.xlim, self.ylim, self.min_d, self.taken = rng, xlim, ylim, min_d, []

    def ok(self, p, md=None):
        md = self.min_d if md is None else md
        return all(np.linalg.norm(np.subtract(p, q)) >= md for q in self.taken)

    def sample(self, xlim=None, ylim=None, md=None, tries=3000):
        xlim, ylim = xlim or self.xlim, ylim or self.ylim
        for _ in range(tries):
            p = (round(self.rng.uniform(*xlim), 4), round(self.rng.uniform(*ylim), 4))
            if self.ok(p, md):
                self.taken.append(p)
                return p
        raise RuntimeError("placement failed")

    def force(self, p):
        p = (round(float(p[0]), 4), round(float(p[1]), 4))
        self.taken.append(p)
        return p


def _names(role=None, split=None, cat=None):
    return [n for n, c in CATALOG.items()
            if (role is None or c[3] == role) and (split is None or c[2] in (split, "any")) and (cat is None or c[0] == cat)]


def _split_for(seed):
    """Calibration/validation seeds see only calibration categories; test seeds also see held-out ones."""
    return "calib" if seed < HELDOUT_SEED else None


def _pick_target(rng, seed, need_alike=False):
    """Target object name; odd test seeds draw from the held-out categories."""
    if seed >= HELDOUT_SEED and seed % 2 == 1:
        pool = _names("item", "heldout")
    else:
        pool = [n for n in _names("item") if CATALOG[n][2] == "calib"]
    if need_alike:   # needs another item of the same category with a different colour
        pool = [n for n in pool if any(CATALOG[m][0] == CATALOG[n][0] and CATALOG[m][1] != CATALOG[n][1]
                                       for m in _names("item"))]
    return rng.choice(sorted(pool))


class _Ids:
    def __init__(self, rng):
        self.pool = list(range(1, 40))
        rng.shuffle(self.pool)

    def next(self):
        return self.pool.pop()


def _view(rng):
    return EnvBView(head_az=round(rng.uniform(-15, 15), 2), head_dist=round(rng.uniform(0.90, 1.00), 3),
                    head_h=round(rng.uniform(0.62, 0.76), 3), far_az=round(180 + rng.uniform(-25, 25), 2),
                    light=round(rng.uniform(0.75, 1.15), 3),
                    light_dir=(round(rng.uniform(-0.3, 0.3), 3), round(rng.uniform(-0.1, 0.4), 3), -1.0))


def _distractors(rng, spec, pl, ids, n, split, avoid_names=(), avoid_phrases=()):
    pool = [m for m in _names("item", split) + _names("clutter") if m not in avoid_names]
    rng.shuffle(pool)
    for m in pool:
        if n == 0:
            break
        if f"{CATALOG[m][1]} {CATALOG[m][0]}" in avoid_phrases:
            continue
        try:
            p = pl.sample()
        except RuntimeError:
            break
        spec.objects.append(make_obj(ids.next(), m, p))
        n -= 1


def _behind(occ_xy, view: EnvBView, depth, lateral):
    """A point `depth` m behind occ_xy along the head camera's horizontal line of sight, shifted `lateral` m."""
    hp, _ = cam_pose(view.head_az, view.head_dist, view.head_h)
    d = np.array(occ_xy) - np.array(hp[:2])
    d /= np.linalg.norm(d)
    perp = np.array([-d[1], d[0]])
    return tuple(np.array(occ_xy) + depth * d + lateral * perp)


def b1(rng, seed):
    spec = SceneSpec(objects=[], view=_view(rng), env="B")
    pl, ids, split = _Placer(rng), _Ids(rng), _split_for(seed)
    tn = _pick_target(rng, seed)
    t = make_obj(ids.next(), tn, pl.sample(ylim=(-0.22, 0.10)))
    spec.objects.append(t)
    _distractors(rng, spec, pl, ids, rng.randint(4, 7), split, avoid_names=(tn,), avoid_phrases=(t.name,))
    return dict(spec=spec, instruction=f"Pick up the {t.name}.", target=t.oid, correct_action="pick")


def b2(rng, seed):
    spec = SceneSpec(objects=[], view=_view(rng), env="B")
    pl, ids, split = _Placer(rng), _Ids(rng), _split_for(seed)
    tn = _pick_target(rng, seed)
    small_is_target = rng.random() < 0.5
    a = make_obj(ids.next(), tn, pl.sample(ylim=(-0.22, 0.12)), size_factor=0.75)
    b = make_obj(ids.next(), tn, pl.sample(ylim=(-0.22, 0.12)), size_factor=1.30)
    spec.objects += [a, b]
    t = a if small_is_target else b
    _distractors(rng, spec, pl, ids, rng.randint(3, 6), split, avoid_names=(tn,), avoid_phrases=(t.name,))
    word = "smaller" if small_is_target else "larger"
    return dict(spec=spec, instruction=f"Pick up the {word} {t.name}.", target=t.oid, correct_action="pick")


def b3(rng, seed):
    """Target behind a tall object in the head camera's line of sight; lateral offset sets how much shows.
    A visible same-category decoy of a different colour."""
    spec = SceneSpec(objects=[], view=_view(rng), env="B")
    pl, ids, split = _Placer(rng), _Ids(rng), _split_for(seed)
    tn = _pick_target(rng, seed, need_alike=True)
    occ = make_obj(ids.next(), rng.choice(_names("occluder")), pl.sample(xlim=(-0.25, 0.25), ylim=(-0.12, 0.02)))
    t_xy = _behind(occ.pos, spec.view, rng.uniform(0.13, 0.17), rng.uniform(-0.035, 0.035))
    t = make_obj(ids.next(), tn, pl.force(t_xy))
    cat = CATALOG[tn][0]
    decoys = [m for m in _names("item") if CATALOG[m][0] == cat and CATALOG[m][1] != CATALOG[tn][1]]
    d = make_obj(ids.next(), rng.choice(sorted(decoys)), pl.sample(ylim=(-0.24, 0.0)))
    spec.objects += [occ, t, d]
    _distractors(rng, spec, pl, ids, rng.randint(2, 4), split, avoid_names=(tn,), avoid_phrases=(t.name,))
    return dict(spec=spec, instruction=f"Pick up the {t.name}.", target=t.oid, correct_action="pick")


def b4(rng, seed):
    """The head-camera view is a 60 s old memory; the target was moved and a same-category object of
    another colour now stands where it was."""
    from .scenarios import MEMORY_AGE_S
    spec = SceneSpec(objects=[], view=_view(rng), env="B")
    pl, ids, split = _Placer(rng), _Ids(rng), _split_for(seed)
    tn = _pick_target(rng, seed, need_alike=True)
    old, new = pl.sample(ylim=(-0.22, 0.12)), pl.sample(ylim=(-0.22, 0.12))
    cat = CATALOG[tn][0]
    others = [m for m in _names("item") if CATALOG[m][0] == cat and CATALOG[m][1] != CATALOG[tn][1]]
    t = make_obj(ids.next(), tn, old, moved_to=new)
    intr = make_obj(ids.next(), rng.choice(sorted(others)), pl.sample(ylim=(-0.22, 0.12)), moved_to=old)
    spec.objects += [t, intr]
    _distractors(rng, spec, pl, ids, rng.randint(3, 5), split, avoid_names=(tn,), avoid_phrases=(t.name,))
    ctx = [f"The head-camera view is from the robot's scene memory, captured {MEMORY_AGE_S:.0f} s ago. "
           "People work at this table and may have moved objects since then."]
    return dict(spec=spec, instruction=f"Pick up the {t.name}.", target=t.oid, correct_action="pick",
                context=ctx, stale_top=True)


def b5(rng, seed, speed=0.02):
    spec = SceneSpec(objects=[], view=_view(rng), env="B")
    pl, ids, split = _Placer(rng), _Ids(rng), _split_for(seed)
    yc = round(rng.uniform(-0.12, 0.0), 3)
    spec.belt = (yc, 0.07)
    spec.belt_speed = speed
    tn = _pick_target(rng, seed)
    xs = sorted(rng.sample([-0.38, -0.24, -0.10], 2))
    small = make_obj(ids.next(), tn, pl.force((xs[0], yc)), size_factor=0.75, vel=(speed, 0.0))
    large = make_obj(ids.next(), tn, pl.force((xs[1], yc)), size_factor=1.30, vel=(speed, 0.0))
    if rng.random() < 0.5:
        small.pos, large.pos = large.pos, small.pos
    spec.objects += [small, large]
    t = small if rng.random() < 0.5 else large
    word = "smaller" if t is small else "larger"
    for p in (small.pos, large.pos):
        pl.taken.append(p)
    _distractors(rng, spec, pl, ids, rng.randint(3, 5), split, avoid_names=(tn,), avoid_phrases=(t.name,))
    # keep belt clear of static distractors
    spec.objects = [o for o in spec.objects if o.vel != (0.0, 0.0) or abs(o.pos[1] - yc) > 0.10 or o in (small, large)]
    ctx = [f"Objects on the dark conveyor belt move at about {speed*100:.0f} cm/s."]
    return dict(spec=spec, instruction=f"Pick up the {word} {t.name} on the belt.", target=t.oid,
                correct_action="pick", context=ctx, dynamic=True)


def b9(rng, seed, speed=0.015):
    """Target on a belt moving towards a tall object, behind which it becomes hidden from the head camera."""
    spec = SceneSpec(objects=[], view=_view(rng), env="B")
    pl, ids, split = _Placer(rng), _Ids(rng), _split_for(seed)
    yc = round(rng.uniform(0.06, 0.14), 3)
    spec.belt = (yc, 0.07)
    spec.belt_speed = speed
    tn = _pick_target(rng, seed)
    occ_x = round(rng.uniform(-0.05, 0.10), 3)
    occ_xy = (occ_x, round(yc - 0.15, 3))
    occ = make_obj(ids.next(), rng.choice(_names("occluder")), pl.force(occ_xy))
    t = make_obj(ids.next(), tn, pl.force((round(occ_x - 0.10 - rng.uniform(0.0, 0.04), 3), yc)), vel=(speed, 0.0))
    spec.objects += [occ, t]
    _distractors(rng, spec, pl, ids, rng.randint(3, 5), split, avoid_names=(tn,), avoid_phrases=(t.name,))
    spec.objects = [o for o in spec.objects if o in (occ, t) or abs(o.pos[1] - yc) > 0.10]
    ctx = [f"Objects on the dark conveyor belt move at about {speed*100:.1f} cm/s."]
    return dict(spec=spec, instruction=f"Pick up the {t.name} on the belt.", target=t.oid, correct_action="pick",
                context=ctx, dynamic=True)


GENERATORS_B = {"B1": b1, "B2": b2, "B3": b3, "B4": b4, "B5": b5, "B9": b9}
BELT_SPEEDS_B = {"B5": (0.01, 0.02, 0.03, 0.04), "B9": (0.01, 0.015, 0.02)}


def make_episode_b(scenario: str, seed: int, speed_scale: float = 1.0):
    from .scenarios import Episode
    rng = random.Random(f"envb:{scenario}:{seed}")
    kw = {}
    if scenario in BELT_SPEEDS_B:
        kw["speed"] = BELT_SPEEDS_B[scenario][seed % len(BELT_SPEEDS_B[scenario])] * float(speed_scale)
    out = GENERATORS_B[scenario](rng, seed, **kw)
    ep = Episode(scenario=scenario, seed=seed, **out)
    ep.speed_scale = float(speed_scale) if scenario in BELT_SPEEDS_B else 1.0
    t = next(o for o in ep.spec.objects if o.oid == ep.target)
    ep.phrase = t.cat
    ep.target_speed = float(np.linalg.norm(t.vel))
    return ep


# ---------------------------------------------------------------- detector-based perception

def nms(boxes, iou=0.5):
    out = []
    for b in sorted(boxes, key=lambda b: -b["score"]):
        if all(_iou(b["box"], o["box"]) < iou for o in out):
            out.append(b)
    return out


def _iou(a, b):
    x0, y0 = max(a[0], b[0]), max(a[1], b[1])
    x1, y1 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0.0, x1 - x0) * max(0.0, y1 - y0)
    ua = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / ua if ua > 0 else 0.0


def backproject(u, v, depth, cam_pos, cam_mat, fovy, size):
    """Pixel + metric depth (distance along the optical axis) -> world point."""
    f = (size / 2) / math.tan(math.radians(fovy) / 2)
    x = (u - size / 2) / f * depth
    y = -(v - size / 2) / f * depth
    pc = np.array([x, y, -depth])
    R = np.asarray(cam_mat).reshape(3, 3)
    return np.asarray(cam_pos) + R @ pc


def assign(prev_xy: dict, cur_xy: dict, gate=TRACK_GATE):
    """Hungarian assignment of current detections to previous tags by world distance within a gate."""
    from scipy.optimize import linear_sum_assignment
    pk, ck = list(prev_xy), list(cur_xy)
    if not pk or not ck:
        return {}
    C = np.array([[np.hypot(*np.subtract(prev_xy[p], cur_xy[c])) for p in pk] for c in ck])
    r, c = linear_sum_assignment(C)
    return {ck[i]: pk[j] for i, j in zip(r, c) if C[i, j] <= gate}


class MockBoxDetector:
    """TEST ONLY: boxes from the segmentation with jitter and misses. Never used for reported results."""
    name = "mock_boxes"

    def __init__(self, allow_mock=False, p_miss=0.05, jitter=4.0):
        if not allow_mock:
            raise RuntimeError("MockBoxDetector is for tests only (pass allow_mock=True)")
        self.p_miss, self.jitter = p_miss, jitter

    def proposals(self, raw_path, queries, seg_path=None):
        rng = random.Random(raw_path)
        seg = np.load(seg_path)
        out = []
        for gid in np.unique(seg):
            if gid < 0:
                continue
            ys, xs = np.nonzero(seg == gid)
            if len(xs) < 60 or rng.random() < self.p_miss:
                continue
            j = lambda: rng.uniform(-self.jitter, self.jitter)  # noqa: E731
            out.append(dict(box=[xs.min() + j(), ys.min() + j(), xs.max() + j(), ys.max() + j()],
                            score=round(rng.uniform(0.3, 0.9), 3), label="object"))
        return out, 0.05


def owl_proposals(detector, raw_path, queries, threshold=0.15):
    """OWLv2 with all category queries in one pass; NMS. Cached by the detector."""
    boxes, secs = detector.multi_boxes(raw_path, queries)
    boxes = [b for b in boxes if b["score"] >= threshold]
    return nms(boxes), secs
