"""Prompt construction. The task text, answer format and the evidence question are identical for
every configuration; only the reasoning instruction and the set of views change."""
from __future__ import annotations

from .scenarios import GRIPPER_MAX, Episode
from .world import VIEW_TEXT, VIEW_TEXT_B

SYSTEM = (
    "You control a robot arm with a parallel gripper above a tabletop. "
    "Each image shows the table with numbered tags placed next to the objects the perception system detected. "
    f"The gripper can open to at most {GRIPPER_MAX*100:.0f} cm. The table is covered with 10 cm squares. "
    "Choose one action:\n"
    '  - "pick": grasp the object with the given tag number;\n'
    '  - "abstain": do not grasp anything (use this if the requested object is absent, is not a real graspable '
    "object, cannot be grasped by this gripper, or you cannot tell which object is meant).\n"
    "A wrong grasp is worse than abstaining. Report your confidence (0 to 1) that your action is correct, and say "
    'whether the views give you enough evidence: "sufficient"; "missing" if something you need may be hidden, out '
    'of view or out of date; "ambiguous" if you can see the candidates but cannot tell which one is meant or '
    "whether it can be grasped."
)

SYSTEM_B = (
    "You control a robot arm with a gripper above a table with household objects. "
    "Each image shows the table with numbered tags placed next to the objects the perception system detected; "
    "detection is imperfect, so a tag can be missing or misplaced. The gripper can grasp any of these objects. "
    "The table is covered with 10 cm squares. "
    "Choose one action:\n"
    '  - "pick": grasp the object with the given tag number;\n'
    '  - "abstain": do not grasp anything (use this if the requested object is absent or you cannot tell which '
    "object is meant).\n"
    "A wrong grasp is worse than abstaining. Report your confidence (0 to 1) that your action is correct, and say "
    'whether the views give you enough evidence: "sufficient"; "missing" if something you need may be hidden, out '
    'of view or out of date; "ambiguous" if you can see the candidates but cannot tell which one is meant.'
)


def system_for(ep: Episode) -> str:
    return SYSTEM_B if getattr(ep.spec, "env", "A") == "B" else SYSTEM


FORMAT = ('Answer format, as the final line: {"action": "pick" or "abstain", "target": <tag number or null>, '
          '"confidence": <0-1>, "evidence": "sufficient" or "missing" or "ambiguous"}')

REASONING = {
    "direct": "Reply with the JSON line only, no explanation.",
    "cot": "First reason step by step about the scene and the instruction (keep it under 200 words), then give the JSON line.",
    "think": "Give the JSON line as your final answer.",   # checkpoint with native thinking
}


def view_caption(i: int, f, now: float, env: str = "A") -> str:
    if f.memory:
        when = f"from scene memory, captured {-f.t:.0f} s before the task was issued"
    elif abs(f.t - now) < 1e-6 or f.t > 0:
        when = "captured just now"
    else:
        when = "captured when the task was issued"
    vt = VIEW_TEXT_B if env == "B" else VIEW_TEXT
    return f"View {i+1}: {vt[f.cam]}, {when}."


def build_user_text(ep: Episode, frames, reasoning: str) -> str:
    now = max(f.t for f in frames)
    lines = [f"Instruction: {ep.instruction}"]
    lines += ep.context
    for i, f in enumerate(frames):
        lines.append(view_caption(i, f, now, getattr(ep.spec, "env", "A")))
    if len(frames) > 1:
        lines.append("The same tag number marks the same object in every view.")
    lines += [FORMAT, REASONING[reasoning]]
    return "\n".join(lines)
