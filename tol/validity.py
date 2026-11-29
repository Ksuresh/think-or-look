"""Geometric validity (paper eq. 6), tracking validity (eq. 4) and predicted detectability.

Empirical-Bayes form (protocol amendment A5). The grasp goes to the observed tag position, so the grasp
error is e = n + v Delta with localization noise n ~ N(0, sigma^2 I) and true velocity v. The speed |v| is
unknown; the two-frame estimate |v_hat| has a Rice likelihood with per-axis sd sigma_v = sqrt(2) sigma / Delta_f.
With a discrete prior pi_j over object speeds s_j (calibration block, all objects):
    w_j ∝ pi_j Rice(|v_hat|; s_j, sigma_v),
    rho_geo(Delta, M) = exp(-h M) E_Delta[ sum_j w_j P(||e_j|| <= r) ],  ||e_j||^2/sigma^2 ~ ncx2(2, (s_j Delta / sigma)^2).
The flat-prior form (prior=None) keeps the original eq. 6, Sigma_Delta = sigma^2 (1 + 2 Delta^2/Delta_f^2) I,
which treats a static object as possibly moving at ~sigma_v and is badly pessimistic for long calls.
"""
from __future__ import annotations

import numpy as np
from scipy.stats import ncx2, rice

from .world import DT_F, GRASP_RADIUS


def p_within(mean_xy, s, r=GRASP_RADIUS):
    m2 = float(np.dot(mean_xy, mean_xy))
    if s <= 1e-9:
        return float(m2 <= r * r)
    return float(ncx2.cdf(r * r / (s * s), df=2, nc=m2 / (s * s)))


MAX_DELAY_SAMPLES = 64      # delay samples are reduced to <= 64 quantiles (error < 1e-3 on rho)
_RHO_CACHE: dict = {}


def _delay_grid(delays):
    d = np.sort(np.atleast_1d(np.asarray(delays, float)))
    if d.size > MAX_DELAY_SAMPLES:
        d = np.quantile(d, (np.arange(MAX_DELAY_SAMPLES) + 0.5) / MAX_DELAY_SAMPLES)
    return d


def speed_prior(speeds, bins: int = 24):
    """Discrete prior (support, weights) from a list of object speeds (m/s)."""
    sp = np.asarray(speeds, float)
    if sp.size == 0:
        return (np.array([0.0]), np.array([1.0]))
    sp = np.round(sp, 4)
    u, c = np.unique(sp, return_counts=True)
    if u.size > bins:                       # merge into quantile bins, keeping the zero atom
        zero = u == 0
        z = c[zero].sum()
        nz, cz = u[~zero], c[~zero]
        edges = np.quantile(np.repeat(nz, cz), np.linspace(0, 1, bins))
        idx = np.clip(np.searchsorted(edges, nz, side="right") - 1, 0, bins - 2)
        sup = np.array([np.average(nz[idx == i], weights=cz[idx == i]) for i in np.unique(idx)])
        w = np.array([cz[idx == i].sum() for i in np.unique(idx)], float)
        if z:
            sup, w = np.concatenate([[0.0], sup]), np.concatenate([[z], w])
        u, c = sup, w
    return (u.astype(float), (c / c.sum()).astype(float))


def rho_geo(v, sigma: float, delays, memory_age: float = 0.0, h: float = 0.0, r: float = GRASP_RADIUS,
            dt_f: float = DT_F, prior=None) -> float:
    """Validity for a tag with velocity estimate v (2-vector), averaged over delay samples.
    prior=(support, weights) -> empirical-Bayes form; prior=None -> flat-prior eq. 6.
    Vectorized over delays and prior support; memoized on rounded inputs."""
    v = np.asarray(v, float)
    d = _delay_grid(delays)
    vh = float(np.hypot(*v[:2]))
    pk = None if prior is None else (tuple(np.round(prior[0], 5)), tuple(np.round(prior[1], 5)))
    key = (round(vh, 5), round(float(sigma), 6), round(float(memory_age), 3), round(float(h), 6), r, dt_f,
           d.size, round(float(d.sum()), 4), round(float(d[0]), 4), round(float(d[-1]), 4), pk)
    hit = _RHO_CACHE.get(key)
    if hit is not None:
        return hit
    if prior is None:
        m2 = vh * vh * d * d
        if sigma > 0:
            s2 = sigma * sigma * (1.0 + 2.0 * d * d / (dt_f * dt_f))
            vals = ncx2.cdf(r * r / s2, df=2, nc=m2 / s2)
        else:
            vals = (m2 <= r * r).astype(float)
        p = float(np.mean(vals))
    else:
        sup, pi = np.asarray(prior[0], float), np.asarray(prior[1], float)
        if sup.size == 1 or sigma <= 0:
            w = pi
        else:
            sv = np.sqrt(2.0) * sigma / dt_f
            lik = rice.pdf(max(vh, 1e-9), b=sup / sv, scale=sv)
            w = pi * lik
            w = w / w.sum() if w.sum() > 0 else pi
        disp = sup[None, :] * d[:, None]                 # delays x support
        if sigma > 0:
            vals = ncx2.cdf(r * r / (sigma * sigma), df=2, nc=(disp / sigma) ** 2)
        else:
            vals = (disp <= r).astype(float)
        p = float(np.mean(vals @ w))
    out = float(np.exp(-h * memory_age) * p)
    if len(_RHO_CACHE) < 500_000:
        _RHO_CACHE[key] = out
    return out


def rho_geo_deterministic(v, delays, memory_age: float = 0.0, r: float = GRASP_RADIUS) -> float:
    """Baseline: 1[||v|| Delta <= r] at the median delay; memory treated as invalid if older than 10 s."""
    d = float(np.median(np.atleast_1d(delays)))
    return float(np.linalg.norm(v) * d <= r and memory_age <= 10.0)


def rho_total(rho_g: float, eps: float, handoffs: int) -> float:
    return float((1.0 - eps) ** handoffs * rho_g)


class Detectability:
    """eta_k: probability that tag k is detected in a frame taken tau_rc later. Logistic model on
    observable features: visible area (pixels), speed, distance to the nearest shelf edge, current
    detection score. Fitted on calibration episodes (scripts in online.py)."""

    FEATURES = ("log_px", "speed", "occluder_dist", "det_score")

    def __init__(self, model=None, prior: float = 0.95):
        self.model, self.prior = model, prior

    @staticmethod
    def features(px, speed, occluder_dist, det_score):
        return [np.log1p(px), speed, min(occluder_dist, 0.5), det_score]

    def fit(self, X, y):
        from sklearn.linear_model import LogisticRegression
        y = np.asarray(y, int)
        if len(set(y)) < 2:
            self.model, self.prior = None, float(np.mean(y)) if len(y) else 0.95
            return self
        self.model = LogisticRegression(C=1.0, max_iter=1000).fit(np.asarray(X, float), y)
        self.prior = float(np.mean(y))
        return self

    def __call__(self, feats) -> float:
        if self.model is None:
            return self.prior
        return float(self.model.predict_proba(np.asarray([feats], float))[0, 1])
