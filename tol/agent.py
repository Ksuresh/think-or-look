"""One decision = one inference configuration applied to one set of frames.

Decoding levels separate temperature from candidate count:
    greedy : n = 1, T = 0         (deterministic)
    stoch1 : n = 1, T = T_SAMPLE  (temperature only)
    vote5  : n = 5, T = T_SAMPLE  (candidate count at the same temperature)
Two confidence signals are kept apart and never merged:
    verbal_conf : the model's stated confidence (mean over the voters for the chosen answer)
    vote_share  : fraction of candidates that chose the final answer (only meaningful for n > 1)
"""
from __future__ import annotations

import hashlib
import json
import re
from collections import Counter
from dataclasses import dataclass, asdict

from .prompts import build_user_text, system_for
from .scenarios import Episode

JSON_RE = re.compile(r"\{[^{}]*\}", re.S)
EVIDENCE = ("sufficient", "missing", "ambiguous")


@dataclass(frozen=True)
class InferenceConfig:
    model: str          # model family name
    reasoning: str      # direct | cot | think   (think = separate reasoning checkpoint)
    decoding: str       # greedy | stoch1 | vote5 | vote3
    n: int
    temperature: float
    obs: str            # single | multi   (fixed configurations only)

    def __post_init__(self):
        if self.n > 1 and self.temperature == 0:
            raise ValueError("n>1 with temperature 0 gives identical candidates")

    @property
    def key(self) -> str:
        return f"{self.model}|{self.reasoning}|{self.decoding}|{self.obs}"

    def to_dict(self):
        d = asdict(self)
        d["config"] = self.key
        return d


def parse_answer(text: str):
    """Return (action, target, confidence, evidence) or None if unparseable. Uses the last JSON object."""
    for m in reversed(JSON_RE.findall(text or "")):
        try:
            js = json.loads(m)
        except json.JSONDecodeError:
            continue
        act = str(js.get("action", "")).strip().lower()
        if act not in ("pick", "abstain"):
            continue
        tgt = js.get("target")
        try:
            tgt = int(tgt) if tgt is not None and act == "pick" else None
        except (TypeError, ValueError):
            tgt = None
        if act == "pick" and tgt is None:
            continue
        try:
            conf = min(max(float(js.get("confidence", 0.5)), 0.0), 1.0)
        except (TypeError, ValueError):
            conf = 0.5
        ev = str(js.get("evidence", "")).strip().lower()
        ev = ev if ev in EVIDENCE else "unknown"
        return act, tgt, conf, ev
    return None


def aggregate(parsed: list) -> dict:
    """Majority vote over (action, target); ties broken by mean stated confidence."""
    valid = [p for p in parsed if p is not None]
    if not valid:
        return dict(action="abstain", target=None, vote_share=0.0, verbal_conf=0.0, evidence="unknown",
                    parse_fail=True, n_valid=0, n_distinct=0)
    counts = Counter((a, t) for a, t, _, _ in valid)

    def score(k):
        confs = [c for a, t, c, _ in valid if (a, t) == k]
        return (counts[k], sum(confs) / len(confs))
    act, tgt = max(counts, key=score)
    voters = [p for p in valid if (p[0], p[1]) == (act, tgt)]
    ev = Counter(p[3] for p in voters).most_common(1)[0][0]
    return dict(action=act, target=tgt, vote_share=counts[(act, tgt)] / len(parsed),
                verbal_conf=sum(p[2] for p in voters) / len(voters), evidence=ev,
                parse_fail=False, n_valid=len(valid), n_distinct=len(counts))


def call_seed(ep_key: str, cfg_key: str, frames, repeat: int = 0) -> int:
    """Seed from episode, configuration, repeat and the CONTENT of the images shown, so identical
    requests (same images, same configuration) get identical seeds across policies."""
    sig = ",".join(getattr(f, "img_hash", "") or f"{f.cam}@{f.t:+.2f}" for f in frames)
    return int(hashlib.sha256(f"{ep_key}|{cfg_key}|{sig}|r{repeat}".encode()).hexdigest()[:8], 16)


def decide(backend, ep: Episode, frames, cfg: InferenceConfig, max_tokens: int, repeat: int = 0) -> dict:
    user = build_user_text(ep, frames, cfg.reasoning)
    oracle = None
    if getattr(backend, "is_mock", False):
        truth_tag = None
        for f in reversed(frames):
            for k, oid in f.tag_truth.items():
                if oid == ep.target:
                    truth_tag = k
            if truth_tag is not None:
                break
        oracle = dict(correct_action=ep.correct_action, target=truth_tag,
                      visible_tags=sorted({t for f in frames for t in f.tags}),
                      target_visible=truth_tag is not None)
    out = backend.generate(system_for(ep), user, [f.path for f in frames], n=cfg.n, temperature=cfg.temperature,
                           max_tokens=max_tokens, seed=call_seed(ep.key, cfg.key, frames, repeat), oracle=oracle,
                           reasoning=cfg.reasoning, image_hashes=[getattr(f, "img_hash", "") for f in frames])
    parsed = [parse_answer(a) for a in out["answers"]]
    return dict(prompt=user, raw=out, parsed=parsed, decision=aggregate(parsed))
