# Paper v8 (1 Dec 2026): ENV-B added

The ENV-B text is now unconditional (the `\ifenvb` gate is removed). Every ENV-B number is computed from `results/envb2` (code v8.2, both models, all stages):
- `python -m tol.analysis <kaggle_envb.yaml with out: results/envb2>` gives H1–H4 and H8, and the λ_t sweep.
- `tol/analysis.py` maps the ENV-A family names to ENV-B (S2→B2, S3→B3, S4→B4, S5→B5, S9→B9). H5, H6 and H7 are undefined in ENV-B. ENV-A outputs are unchanged (checked).

## Changes
- **Abstract, introduction (C4, findings), conclusion:** one ENV-B sentence each.
- **New Sec. "ENV-B: scanned objects and detector-based perception":**
  - Fig. `figs/fig_envb.pdf` (`scripts/render_gallery_envb.py 41`; raw renders, target circled for the reader only).
  - Families table.
  - Perception pipeline and detector check statistics (from the v8.2 Kaggle check log, 4 calibration seeds per family).
  - Executor tolerance.
- **Protocol:** ENV-B seeds (0–29 / 30–39 / 40–69); no thinking checkpoint and no swap sweep in ENV-B.
- **Deviations:** ENV-B paragraph.
  - Designed after the ENV-A final runs.
  - Hypothesis mapping.
  - Post-processing set on the check set.
  - The v8.1 Qwen run is superseded (tracker bug on the belt; it reached test seeds; it is released, not reported).
- **Results, new subsection "ENV-B: second environment":**
  - Factorial table: success for B1–B4, q for B5/B9.
  - Policy table.
  - H2 mapped: +0.25 [0.13, 0.37], p 4e-5.
  - H8: pooled +0.014 [−0.034, 0.062], non-inferiority p 2e-6, vs budget-matched +0.298.
  - λ_t sweep, failures (B5 Qwen, B5/B9 InternVL), held-out categories, re-localization ablation.
- **Discussion:** ENV-B failures and higher abstention. Threats now cover:
  - ENV-B was designed after ENV-A.
  - The tracker uses the stated belt speed.
  - One alternative viewpoint.
  - Leave-one-scenario-out is still deferred.

## Still open
- Leave-one-scenario-out (deferred; text says so).
- Authors, journal name, short author list (3 `\TBD`).
- Pre-existing 3 pt overfull box in the amendments table.
