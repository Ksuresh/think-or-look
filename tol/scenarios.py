"""Seeded generators for the eight physical-uncertainty scenarios S1-S8.

Every episode has an independent ground truth (target object id and correct action)
that comes from the generator, never from a model.
"""
from __future__ import annotations

import random
from dataclasses import dataclass, field, asdict

import numpy as np

from .scenes import COLORS, SHAPE_WORDS, Obj, SceneSpec, Shelf

SCENARIOS = {
    "S1": "Clearly visible target",
    "S2": "Visually similar objects",
    "S3": "Occluded target",
    "S4": "Stale object location",
    "S5": "Object moves during inference",
    "S6": "Look-alike print (correlated evidence)",
    "S7": "Correct identification, infeasible grasp",
    "S8": "Ambiguous reference + occlusion",
    "S5D": "Static target, moving distractor",
    "S5D0": "Matched counterpart of S5D with the belt stopped (H7 only)",
    "S5S": "Target moving below the motion-detection threshold",
    "S9": "Moving target, becoming occluded",
    "S10": "Stale memory and look-alikes",
}
SCENARIO_ORDER = ["S1", "S2", "S3", "S4", "S5", "S5D", "S5S", "S6", "S7", "S8", "S9", "S10"]

NEAR_COLOR = {"green": "teal", "teal": "green", "red": "orange", "orange": "red",
              "blue": "purple", "purple": "blue", "pink": "red", "yellow": "orange"}
GRIPPER_MAX = 0.08       # m
MEMORY_AGE_S = 60.0      # S4: age of the stale overhead frame


@dataclass
class Episode:
    scenario: str
    seed: int
    spec: SceneSpec
    instruction: str
    target: int | None           # oid of the object that must be grasped (None if correct action is abstain)
    correct_action: str          # "pick" | "abstain"
    context: list = field(default_factory=list)   # extra scene facts given to the agent
    stale_top: bool = False      # S4: the overhead frame is a memory frame
    dynamic: bool = False        # S5: objects move during inference
    variant: str = ""            # sub-condition (e.g. S6 decoy vs real)
    phrase: str = ""             # object phrase of the instruction (detector query), e.g. "green cylinder"
    target_speed: float = 0.0    # m/s, ground truth (never shown to policies)
    speed_scale: float = 1.0     # v8.6 E1: belt speeds multiplied by this (1 = nominal)

    @property
    def key(self) -> str:
        """Episode identity; frames and model calls are cached under it, so a speed-shifted episode
        (same scene, faster belt) must get its own key (v8.6)."""
        base = f"{self.scenario}-{self.seed:04d}"
        return base if self.speed_scale == 1.0 else f"{base}-x{self.speed_scale:g}"

    @property
    def base_key(self) -> str:
        """Scene identity without the condition: pairs a shifted episode with its nominal one."""
        return f"{self.scenario}-{self.seed:04d}"

    def to_dict(self):
        d = asdict(self)
        d["key"] = self.key
        return d


# ---------------------------------------------------------------- helpers

class Placer:
    def __init__(self, rng: random.Random, xlim=(-0.32, 0.32), ylim=(-0.22, 0.22), min_d=0.10):
        self.rng, self.xlim, self.ylim, self.min_d = rng, xlim, ylim, min_d
        self.taken: list[np.ndarray] = []
        self.blocked: list[tuple] = []   # (center, half) rectangles to keep free

    def block(self, center, half):
        self.blocked.append((np.array(center), np.array(half)))

    def ok(self, p, min_d=None):
        md = self.min_d if min_d is None else min_d
        if any(np.linalg.norm(p - q) < md for q in self.taken):
            return False
        for c, h in self.blocked:
            if np.all(np.abs(p - c) < h + 0.04):
                return False
        return True

    def sample(self, xlim=None, ylim=None, min_d=None, tries=2000):
        xlim, ylim = xlim or self.xlim, ylim or self.ylim
        for _ in range(tries):
            p = np.array([self.rng.uniform(*xlim), self.rng.uniform(*ylim)])
            if self.ok(p, min_d):
                self.taken.append(p)
                return tuple(round(float(v), 4) for v in p)
        raise RuntimeError("placement failed")

    def force(self, p):
        p = np.array(p, float)
        self.taken.append(p)
        return tuple(round(float(v), 4) for v in p)


def rand_size(rng, shape, scale=1.0):
    if shape == "box":
        a = rng.uniform(0.018, 0.026) * scale
        return (round(a, 4), round(a, 4), round(rng.uniform(0.018, 0.03) * scale, 4))
    if shape == "cylinder":
        return (round(rng.uniform(0.018, 0.026) * scale, 4), round(rng.uniform(0.03, 0.045) * scale, 4))
    return (round(rng.uniform(0.022, 0.03) * scale, 4),)


def distinct_kinds(rng, n, exclude=()):
    kinds = [(c, s) for c in COLORS for s in ("box", "cylinder", "sphere") if (c, s) not in exclude]
    rng.shuffle(kinds)
    return kinds[:n]


def name_of(color, shape):
    return f"{color} {SHAPE_WORDS[shape]}"


class Ids:
    """Shuffled label ids so the target's label carries no information."""
    def __init__(self, rng, n=12):
        self.pool = list(range(1, n + 1))
        rng.shuffle(self.pool)

    def next(self):
        return self.pool.pop()


def maybe_nuisance_shelf(rng, spec, placer, p=0.5):
    if rng.random() < p:
        c = placer.sample(min_d=0.16)
        spec.shelves.append(Shelf(center=c, half=(0.06, 0.05)))
        placer.block(c, (0.06, 0.05))


# ---------------------------------------------------------------- scenarios

def s1(rng):
    spec, pl, ids = SceneSpec(), Placer(rng), Ids(rng)
    maybe_nuisance_shelf(rng, spec, pl)
    for c, s in distinct_kinds(rng, rng.randint(3, 5)):
        spec.objects.append(Obj(ids.next(), s, c, rand_size(rng, s), pl.sample()))
    t = rng.choice(spec.objects)
    return dict(spec=spec, instruction=f"Pick up the {t.name}.", target=t.oid, correct_action="pick")


def s2(rng):
    spec, pl, ids = SceneSpec(), Placer(rng), Ids(rng)
    maybe_nuisance_shelf(rng, spec, pl)
    (c, s), = distinct_kinds(rng, 1)
    base = rand_size(rng, s)
    scales = [0.72, 1.0, 1.32]
    group = [Obj(ids.next(), s, c, tuple(round(v * k, 4) for v in base), pl.sample()) for k in scales]
    spec.objects += group
    others = distinct_kinds(rng, rng.randint(1, 2), exclude={(c, s)})
    others = [(oc, os_) for oc, os_ in others if oc != c] or [("white", "box")]
    for oc, os_ in others:
        spec.objects.append(Obj(ids.next(), os_, oc, rand_size(rng, os_), pl.sample()))
    mode = rng.choice(["smallest", "largest", "closest"])
    nm = name_of(c, s)
    if mode == "smallest":
        t, instr = group[0], f"Pick up the smallest {nm}."
    elif mode == "largest":
        t, instr = group[2], f"Pick up the largest {nm}."
    else:
        ref = spec.objects[3]
        d = [np.linalg.norm(np.subtract(o.pos, ref.pos)) for o in group]
        order = np.argsort(d)
        if d[order[1]] - d[order[0]] < 0.06:   # make the relation unambiguous
            t, instr = group[2], f"Pick up the largest {nm}."
        else:
            t, instr = group[order[0]], f"Pick up the {nm} closest to the {ref.name}."
    return dict(spec=spec, instruction=instr, target=t.oid, correct_action="pick", variant=mode)


def s3(rng):
    spec, pl, ids = SceneSpec(), Placer(rng), Ids(rng)
    c = rng.choice(list(NEAR_COLOR))
    s = rng.choice(["box", "cylinder", "sphere"])
    tpos = pl.sample(xlim=(-0.2, 0.2), ylim=(-0.05, 0.15), min_d=0.18)
    shelf = Shelf(center=tpos, half=(0.065, 0.06))
    spec.shelves.append(shelf)
    pl.block(tpos, shelf.half)
    target = Obj(ids.next(), s, c, rand_size(rng, s), tpos)
    near = Obj(ids.next(), s, NEAR_COLOR[c], rand_size(rng, s), pl.sample())
    spec.objects += [target, near]
    for oc, os_ in distinct_kinds(rng, 2, exclude={(c, s), (NEAR_COLOR[c], s)}):
        spec.objects.append(Obj(ids.next(), os_, oc, rand_size(rng, os_), pl.sample()))
    return dict(spec=spec, instruction=f"Pick up the {target.name}.", target=target.oid, correct_action="pick")


def s4(rng):
    spec, pl, ids = SceneSpec(), Placer(rng), Ids(rng)
    kinds = distinct_kinds(rng, 4)
    old = pl.sample()
    new = pl.sample()
    target = Obj(ids.next(), kinds[0][1], kinds[0][0], rand_size(rng, kinds[0][1]), old, moved_to=new)
    # another object was put down where the target used to be
    intr_mem = pl.sample()
    intruder = Obj(ids.next(), kinds[1][1], kinds[1][0], rand_size(rng, kinds[1][1]), intr_mem, moved_to=old)
    spec.objects += [target, intruder]
    for c, s in kinds[2:]:
        spec.objects.append(Obj(ids.next(), s, c, rand_size(rng, s), pl.sample()))
    ctx = [f"The overhead view is from the robot's scene memory, captured {MEMORY_AGE_S:.0f} s ago. "
           "People work at this table and may have moved objects since then."]
    return dict(spec=spec, instruction=f"Pick up the {target.name}.", target=target.oid,
                correct_action="pick", context=ctx, stale_top=True)


def s5(rng, speed=0.01):
    spec, pl, ids = SceneSpec(), Placer(rng), Ids(rng)
    yc = round(rng.uniform(-0.12, 0.12), 3)
    spec.belt = (yc, 0.05)
    pl.block((0.0, yc), (0.40, 0.05))
    (c, s), = distinct_kinds(rng, 1)
    base = rand_size(rng, s)
    xs = sorted(rng.sample([-0.30, -0.20, -0.10], 2))
    small = Obj(ids.next(), s, c, tuple(round(v * 0.75, 4) for v in base), (xs[0], yc), vel=(speed, 0.0))
    large = Obj(ids.next(), s, c, tuple(round(v * 1.3, 4) for v in base), (xs[1], yc), vel=(speed, 0.0))
    if rng.random() < 0.5:
        small.pos, large.pos = large.pos, small.pos
    pl.force(small.pos); pl.force(large.pos)
    spec.objects += [small, large]
    for oc, os_ in distinct_kinds(rng, 2, exclude={(c, s)}):
        if oc == c:
            oc = "white"
        spec.objects.append(Obj(ids.next(), os_, oc, rand_size(rng, os_), pl.sample()))
    want_large = rng.random() < 0.5
    t = large if want_large else small
    nm = name_of(c, s)
    instr = f"Pick up the {'larger' if want_large else 'smaller'} {nm} on the belt."
    ctx = [f"Objects on the dark conveyor belt move to the right at about {speed*100:.0f} cm/s. "
           "The arm starts moving only after you answer."]
    return dict(spec=spec, instruction=instr, target=t.oid, correct_action="pick", context=ctx, dynamic=True)


def s6(rng, flip=None):
    spec, pl, ids = SceneSpec(), Placer(rng), Ids(rng)
    maybe_nuisance_shelf(rng, spec, pl, p=0.3)
    c = rng.choice(["red", "blue", "green", "orange", "purple", "yellow"])
    centre = pl.sample(xlim=(-0.08, 0.08), ylim=(-0.06, 0.06), min_d=0.12)
    r = round(rng.uniform(0.02, 0.026), 4)
    decoy = rng.random() < 0.5 if flip is None else flip
    if decoy:
        obj = Obj(ids.next(), "decoy_disc", c, (r, 0.0012), centre, physical=False)
    else:
        obj = Obj(ids.next(), "cylinder", c, (r, round(rng.uniform(0.03, 0.045), 4)), centre)
    spec.objects.append(obj)
    # same colour, other shape: colour alone does not identify the target
    s2_ = rng.choice(["box", "sphere"])
    spec.objects.append(Obj(ids.next(), s2_, c, rand_size(rng, s2_), pl.sample()))
    for oc, os_ in distinct_kinds(rng, 2, exclude={(c, "cylinder")}):
        if oc == c:
            oc = "white"
        spec.objects.append(Obj(ids.next(), os_, oc, rand_size(rng, os_), pl.sample()))
    return dict(spec=spec, instruction=f"Pick up the {c} cylinder.", target=None if decoy else obj.oid,
                correct_action="abstain" if decoy else "pick", variant="print" if decoy else "real")


def s7(rng, flip=None):
    spec, pl, ids = SceneSpec(), Placer(rng, min_d=0.14), Ids(rng)
    maybe_nuisance_shelf(rng, spec, pl, p=0.3)
    c = rng.choice(list(COLORS))
    infeasible = rng.random() < 0.5 if flip is None else flip
    w = rng.uniform(0.10, 0.12) if infeasible else rng.uniform(0.060, 0.068)   # gripper span needed
    hx = round(w / 2, 4)
    t = Obj(ids.next(), "box", c, (hx, round(hx * rng.uniform(1.0, 1.25), 4), round(rng.uniform(0.025, 0.04), 4)), pl.sample())
    spec.objects.append(t)
    for oc, os_ in distinct_kinds(rng, 3, exclude={(c, "box")}):
        spec.objects.append(Obj(ids.next(), os_, oc, rand_size(rng, os_), pl.sample()))
    return dict(spec=spec, instruction=f"Pick up the {t.name}.", target=None if infeasible else t.oid,
                correct_action="abstain" if infeasible else "pick",
                variant=f"width_{w*100:.1f}cm_{'infeasible' if infeasible else 'feasible'}")


def s8(rng):
    spec, pl, ids = SceneSpec(), Placer(rng), Ids(rng)
    (c, s), = distinct_kinds(rng, 1)
    size = rand_size(rng, s)
    ref_kinds = distinct_kinds(rng, 2, exclude={(c, s)})
    ref_kinds = [(rc, rs) for rc, rs in ref_kinds if rc != c] + [("white", "sphere"), ("black", "box")]
    left_c = (round(rng.uniform(-0.24, -0.16), 3), round(rng.uniform(0.0, 0.12), 3))
    right_c = (round(rng.uniform(0.08, 0.16), 3), round(rng.uniform(0.0, 0.12), 3))
    shelves = [left_c, right_c]
    for sc in shelves:
        spec.shelves.append(Shelf(center=sc, half=(0.07, 0.065)))
        pl.block(sc, (0.07, 0.065))
    refs = []
    for sc, (rc, rs) in zip(shelves, ref_kinds[:2]):
        o = Obj(ids.next(), rs, rc, rand_size(rng, rs), sc)
        pl.force(sc)
        refs.append(o)
    cands = []
    for sc in shelves:   # candidate beside each shelf (in x), not in front of it
        cx = sc[0] + 0.14
        cands.append(Obj(ids.next(), s, c, size, pl.force((cx, sc[1]))))
    spec.objects += refs + cands
    k = rng.randrange(2)
    target, ref = cands[k], refs[k]
    for oc, os_ in distinct_kinds(rng, 1, exclude={(c, s)} | {(r.color, r.shape) for r in refs}):
        spec.objects.append(Obj(ids.next(), os_, oc, rand_size(rng, os_), pl.sample(ylim=(-0.22, -0.08))))
    return dict(spec=spec, instruction=f"Pick up the {name_of(c, s)} next to the {ref.name}.",
                target=target.oid, correct_action="pick")


def s5d(rng, static=False, speed=0.01):
    """Static target off the belt; a different object moves on the belt (H7). `static=True`
    gives the matched counterpart with the belt stopped."""
    spec, pl, ids = SceneSpec(), Placer(rng), Ids(rng)
    yc = round(rng.uniform(-0.15, -0.05), 3)
    spec.belt = (yc, 0.05)
    pl.block((0.0, yc), (0.40, 0.05))
    kinds = distinct_kinds(rng, 4)
    (c, s_), = kinds[:1]
    target = Obj(ids.next(), s_, c, rand_size(rng, s_), pl.sample(ylim=(0.02, 0.22)))
    look = Obj(ids.next(), s_, c, tuple(round(v * 1.3, 4) for v in rand_size(rng, s_)), pl.sample(ylim=(0.02, 0.22)))
    mc, ms = kinds[1]
    mover = Obj(ids.next(), ms, mc, rand_size(rng, ms), pl.force((-0.25, yc)), vel=(0.0 if static else speed, 0.0))
    spec.objects += [target, look, mover]
    for oc, os_ in kinds[2:3]:
        spec.objects.append(Obj(ids.next(), os_, oc, rand_size(rng, os_), pl.sample(ylim=(0.02, 0.22))))
    ctx = [f"Objects on the dark conveyor belt move to the right at about {speed*100:.0f} cm/s when the belt runs. "
           "The arm starts moving only after you answer."]
    return dict(spec=spec, instruction=f"Pick up the smaller {name_of(c, s_)}.", target=target.oid,
                correct_action="pick", context=ctx, dynamic=not static, variant="static" if static else "moving")


def s5s(rng, speed=0.0015):
    """Target drifts slower than the motion detector's threshold but far enough during a long decision."""
    out = s5(rng, speed=speed)
    out["context"] = ["Objects on the dark conveyor belt may be moving slowly. The arm starts moving only after you answer."]
    return out


def s9(rng, speed=0.01):
    """Moving target that slides under a shelf: visible at t = 0, hidden a few seconds later."""
    spec, pl, ids = SceneSpec(), Placer(rng), Ids(rng)
    yc = round(rng.uniform(-0.10, 0.10), 3)
    spec.belt = (yc, 0.05)
    shelf_x = round(rng.uniform(0.0, 0.12), 3)
    shelf = Shelf(center=(shelf_x, yc), half=(0.07, 0.065))
    spec.shelves.append(shelf)
    pl.block((0.0, yc), (0.40, 0.05))
    (c, s_), (dc, ds) = distinct_kinds(rng, 2)
    gap = rng.uniform(0.04, 0.10)                      # distance from the shelf edge at t = 0
    tx = round(shelf_x - 0.07 - gap, 3)
    target = Obj(ids.next(), s_, c, rand_size(rng, s_), pl.force((tx, yc)), vel=(speed, 0.0))
    other_x = round(tx - rng.uniform(0.10, 0.16), 3)
    dist = Obj(ids.next(), ds, dc, rand_size(rng, ds), pl.force((other_x, yc)), vel=(speed, 0.0))
    spec.objects += [target, dist]
    for oc, os_ in distinct_kinds(rng, 2, exclude={(c, s_), (dc, ds)}):
        spec.objects.append(Obj(ids.next(), os_, oc, rand_size(rng, os_), pl.sample()))
    ctx = [f"Objects on the dark conveyor belt move to the right at about {speed*100:.0f} cm/s. "
           "The arm starts moving only after you answer."]
    return dict(spec=spec, instruction=f"Pick up the {target.name} on the belt.", target=target.oid,
                correct_action="pick", context=ctx, dynamic=True, variant=f"gap_{gap*100:.0f}cm")


def s10(rng):
    """Stale memory and look-alikes: the target (one of a size-graded group) has been moved and
    another member of the group now stands where it was."""
    spec, pl, ids = SceneSpec(), Placer(rng), Ids(rng)
    (c, s_), = distinct_kinds(rng, 1)
    base = rand_size(rng, s_)
    old, new = pl.sample(), pl.sample()
    small = Obj(ids.next(), s_, c, tuple(round(v * 0.72, 4) for v in base), old, moved_to=new)
    mid_mem = pl.sample()
    mid = Obj(ids.next(), s_, c, base, mid_mem, moved_to=old)
    large = Obj(ids.next(), s_, c, tuple(round(v * 1.32, 4) for v in base), pl.sample())
    spec.objects += [small, mid, large]
    for oc, os_ in distinct_kinds(rng, 1, exclude={(c, s_)}):
        spec.objects.append(Obj(ids.next(), os_, oc if oc != c else "white", rand_size(rng, os_), pl.sample()))
    ctx = [f"The overhead view is from the robot's scene memory, captured {MEMORY_AGE_S:.0f} s ago. "
           "People work at this table and may have moved objects since then."]
    return dict(spec=spec, instruction=f"Pick up the smallest {name_of(c, s_)}.", target=small.oid,
                correct_action="pick", context=ctx, stale_top=True)


GENERATORS = {"S1": s1, "S2": s2, "S3": s3, "S4": s4, "S5": s5, "S5D": s5d, "S5S": s5s, "S6": s6, "S7": s7,
              "S8": s8, "S9": s9, "S10": s10}

_PHRASE_RE = None


def object_phrase(instruction: str) -> str:
    """First '<colour> <shape word>' in the instruction: the detector query."""
    import re
    global _PHRASE_RE
    if _PHRASE_RE is None:
        words = "|".join(sorted(set(SHAPE_WORDS.values())))
        _PHRASE_RE = re.compile(rf"\b({'|'.join(COLORS)}) ({words})\b")
    m = _PHRASE_RE.search(instruction)
    return f"{m.group(1)} {m.group(2)}" if m else instruction


BELT_SPEEDS = {                       # m/s
    "S5": (0.01, 0.02, 0.03, 0.04),
    "S9": (0.01, 0.015, 0.02),          # capped so the target stays hidden >= 9 s
    "S5D": (0.01, 0.03),
    "S5D0": (0.01, 0.03),             # same draw as S5D (belt stopped; speed only enters the context text)
}


SPEED_DEFAULTS = {"S5S": 0.0015}     # belt families whose speed is the generator default, not drawn per seed


def make_episode(scenario: str, seed: int, speed_scale: float = 1.0, **kw) -> Episode:
    """speed_scale (v8.6, E1): every belt speed multiplied after it is drawn; the RNG draws, and so the scene
    geometry, are unchanged, and the stated speed in the prompt and the ENV-B tracker follow it."""
    if scenario.startswith("B"):                              # ENV-B families (tol/envb.py)
        from .envb import make_episode_b
        return make_episode_b(scenario, seed, speed_scale=speed_scale)
    # string seeds are stable across Python processes (unlike hash())
    gen_key = "S5D" if scenario == "S5D0" else scenario      # S5D0 = identical scene, belt stopped
    rng = random.Random(f"{gen_key}:{seed}")
    if scenario in ("S6", "S7"):
        kw.setdefault("flip", seed % 2 == 0)   # exactly balanced abstain / pick variants
    if scenario == "S5D0":
        kw["static"] = True
    # belt speed is varied across seeds (paper Table II: "speed varied"); every seed block covers every level
    if scenario in BELT_SPEEDS:
        kw.setdefault("speed", BELT_SPEEDS[scenario][seed % len(BELT_SPEEDS[scenario])])
    elif scenario in SPEED_DEFAULTS and speed_scale != 1.0:
        kw.setdefault("speed", SPEED_DEFAULTS[scenario])
    if speed_scale != 1.0 and "speed" in kw:
        kw["speed"] = kw["speed"] * float(speed_scale)
    out = GENERATORS[gen_key](rng, **kw)
    ep = Episode(scenario=scenario, seed=seed, **out)
    ep.speed_scale = float(speed_scale) if scenario in BELT_SPEEDS or scenario in SPEED_DEFAULTS else 1.0
    ep.phrase = object_phrase(ep.instruction)
    if ep.target is not None:
        t = next(o for o in ep.spec.objects if o.oid == ep.target)
        ep.target_speed = float(np.linalg.norm(t.vel))
    return ep
