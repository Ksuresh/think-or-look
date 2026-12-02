"""Registered H4 fallback (isotonic recalibration of the probabilistic validity estimator), reported as an
additional analysis: fit on the validation block's moving episodes, evaluate on the test block's.
    python scripts/validity_isotonic.py results/final qwen3vl8b internvl35-8b
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.isotonic import IsotonicRegression

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from tol.analysis import DET_CLIP, logloss  # noqa: E402


def rows(path, model):
    out = []
    for l in open(path):
        r = json.loads(l)
        if r.get("arm", "full") != "full":
            continue
        for v in r.get("validity_log") or []:
            if v.get("moving"):
                out.append(dict(key=r["key"], model=model, policy=r["policy"], **v))
    return pd.DataFrame(out)


def main(out, models):
    res, diffs_iso, diffs_reg = {}, [], []
    for m in models:
        V = rows(Path(out) / m / "policies_validation.jsonl", m)
        T = rows(Path(out) / m / "policies_test.jsonl", m)
        if V.empty or T.empty:
            continue
        iso = IsotonicRegression(y_min=1e-3, y_max=1 - 1e-3, out_of_bounds="clip").fit(V.pred_prob, V.valid.astype(float))
        y = T.valid.astype(float).values
        T = T.assign(ll_prob=logloss(T.pred_prob, y), ll_iso=logloss(iso.predict(T.pred_prob), y),
                     ll_det=logloss(np.clip(T.pred_det, DET_CLIP, 1 - DET_CLIP), y))
        g = T.groupby("key")[["ll_prob", "ll_iso", "ll_det"]].mean()
        res[m] = dict(n_val=len(V), n_test=len(T), episodes=len(g), ll_prob=float(T.ll_prob.mean()),
                      ll_iso=float(T.ll_iso.mean()), ll_det=float(T.ll_det.mean()),
                      ll_prob_ep=float(g.ll_prob.mean()), ll_iso_ep=float(g.ll_iso.mean()), ll_det_ep=float(g.ll_det.mean()))
        diffs_iso.append((g.ll_det - g.ll_iso).rename(lambda k: f"{m}|{k}"))
        diffs_reg.append((g.ll_det - g.ll_prob).rename(lambda k: f"{m}|{k}"))
    for name, dl in (("det_minus_iso", diffs_iso), ("det_minus_prob", diffs_reg)):
        d = pd.concat(dl)
        se = d.std(ddof=1) / np.sqrt(len(d))
        res[name] = dict(n=len(d), mean=float(d.mean()), ci95=[float(d.mean() - 1.96 * se), float(d.mean() + 1.96 * se)],
                         p_greater=float(stats.ttest_1samp(d, 0, alternative="greater").pvalue))
    print(json.dumps(res, indent=1))
    (Path(out) / "analysis" / "validity_isotonic.json").write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2:])
