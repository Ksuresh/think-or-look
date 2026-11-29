"""Latency model.

Runs on Kaggle send many requests concurrently to use the GPUs, so wall-clock latency under load is not
the latency a robot making one call at a time would see. The simulated clock therefore uses
    L = a + b * prompt_tokens + c * completion_tokens      (per served model)
fitted by least squares on SEQUENTIAL single-request calibration calls on the same GPU
(scripts/latency_calibration.py). Wall-clock latency is still logged for every call.
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np


@dataclass
class LatencyModel:
    coef: dict            # model_id -> (a, b, c)
    meta: dict

    def predict(self, model_id: str, prompt_tokens: int | None, completion_tokens: int | None,
                fallback: float | None = None) -> float:
        if model_id not in self.coef or prompt_tokens is None or completion_tokens is None:
            if fallback is None:
                raise KeyError(f"no latency model for {model_id}")
            return float(fallback)
        a, b, c = self.coef[model_id]
        return float(max(a + b * prompt_tokens + c * completion_tokens, 0.05))

    @classmethod
    def fit(cls, rows: list[dict]) -> "LatencyModel":
        """rows: dicts with model_id, prompt_tokens, completion_tokens, latency_s (sequential calls)."""
        coef, meta = {}, {}
        by = {}
        for r in rows:
            by.setdefault(r["model_id"], []).append(r)
        for m, rs in by.items():
            X = np.array([[1.0, r["prompt_tokens"], r["completion_tokens"]] for r in rs], float)
            y = np.array([r["latency_s"] for r in rs], float)
            # non-negative coefficients: longer prompts or outputs cannot be faster (amendment A3)
            from scipy.optimize import nnls
            beta, _ = nnls(X, y)
            pred = X @ beta
            coef[m] = tuple(float(b) for b in beta)
            meta[m] = dict(n=len(rs), r2=float(1 - ((y - pred) ** 2).sum() / max(((y - y.mean()) ** 2).sum(), 1e-12)),
                           mae_s=float(np.abs(y - pred).mean()))
        return cls(coef, meta)

    def save(self, path):
        Path(path).write_text(json.dumps(dict(coef=self.coef, meta=self.meta), indent=1))

    @classmethod
    def load(cls, path) -> "LatencyModel | None":
        p = Path(path)
        if not p.exists():
            return None
        d = json.loads(p.read_text())
        return cls({k: tuple(v) for k, v in d["coef"].items()}, d["meta"])
