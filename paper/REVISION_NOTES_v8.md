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

# v8.1 (2 Dec 2026): leave-one-scenario-out added
- Run: code v8.3, `plan_loso.yaml`, one Kaggle session (friend's account, `ACCOUNT L`). Both environments and both models; 390 + 180 test episodes per model; 0 errors.
- Results are in `results/{final,envb2}/<model>/loso.jsonl` and `analysis/loso.json`.
- **New Sec. VII-F and Table X.**
  - Without the memory families, the refit allocator matched the one fit on all families: ENV-A +0.012 [−0.015, 0.039], ENV-B −0.011 [−0.043, 0.022]. It stayed non-inferior to the best fixed policy.
  - Stale memory did not transfer. ENV-B: without B4 the estimated relocation rate h is 0, and the allocator loses 0.30 and 0.40. ENV-A: the other memory family supplies h, and the losses are 0.06–0.19.
- **Abstract, discussion and conclusion:** one sentence each. The deviations section says LOSO keeps δ and the best fixed policy selected on validation seeds of all families.
- The threats paragraph no longer calls LOSO deferred.

# v8.2 (2 Dec 2026): review response, offline part
These are changes in response to the internal review (issues 1–6, presentation). The Kaggle part (issue 1 baselines, issue 6 weight sweep) is pending: code v8.4, `plan_extras.yaml`.
- **Abstract:** rewritten, 420 → 243 words. It now states three findings and the scope (high-level decisions, scripted executor, not grasp control).
- **Eq. 7 (issue 5):** described as a conservative plug-in approximation of (3). The three approximations are named: candidate-averaged precision; max at averages ≤ expected max (Jensen); worst case over K_a. The decomposition (eq:decomp) stays exact.
- **H8 statement and contrast (issue 4):** state the A10 amendment (non-inferiority against best fixed, superiority against budget-matched).
- **Power (issue 4):** H2 (120 episodes vs 429 planned), H1 and H4 are marked underpowered. H2 was supported because the observed effect (0.16) exceeded the planned 0.10.
- **ENV-B (issue 4):** labelled a post-amendment replication, because the tracker fix came after a run had reached test seeds.
- **H4 (issues 2 and 4):**
  - The log loss is reconciled: 0.288 vs 0.193 is the per-prediction average; −0.089 is the per-episode contrast, the registered unit.
  - Isotonic fallback added as an extra analysis (`scripts/validity_isotonic.py`; `analysis/validity_isotonic.json`):
    - ENV-A: det − iso −0.027 [−0.076, 0.023].
    - ENV-B: +0.11 [−0.02, 0.24], p 0.05.
  - The contribution is repositioned as validity-aware allocation, not a sharper estimator.
- **Table X:** S10 relabelled "memory + look-alikes".
- **Limitations:** the evidence flag applies to the probe-based variants only, not the primary allocator. Observation latency is fixed by the simulator.
- **Statistics:**
  - Episode-clustered H8 and LOSO results are added (both models share seeds). `tol/analysis.py` now writes `clustered` into the H8 and LOSO output.
  - ENV-A clustered intervals: H8 [−0.029, 0.003]; vs budget-matched [0.205, 0.333].
  - ENV-B clustered: H8 [−0.031, 0.059], p 8e-7; vs budget-matched [0.208, 0.388].
  - The LOSO numbers in the text are now the clustered ones.
- **0.10 margin:** justified as equal to the registered minimum effect. The intervals exclude losses larger than 0.031.
- **New Fig. 3:** architecture diagram (`figs/fig_arch.tex`, TikZ).
- **New Fig. 4:** utility vs price of time, both environments (`scripts/fig_lambda.py`).

# v8.3 (2 Dec 2026): probe-free baselines (review issue 1)
- **Run:** code v8.5, `plan_extras.yaml` account L (friend's Kaggle session), all 4 jobs, 0 errors. Outputs in `policies_extra.jsonl`, `selection_rule.json`, `stage3pf.jsonl`, `learned_pf.pkl`; `scripts/baselines_table.py` → `analysis/baselines.json`.
- **Selected rules:** Qwen A rule|1.0|30|look; InternVL A rule|2.0|inf|look; Qwen B rule|2.0|30|look_think; InternVL B rule|2.0|inf|look.
- **Allocator vs perception rule** (clustered by episode):
  - ENV-A: +0.030 [−0.004, 0.063], p 0.08.
  - ENV-B: +0.090 [0.030, 0.149], p 0.003.
  - Why the rule loses: under occlusion it answered directly in 9–12 of 30 episodes, because exactly one candidate was visible. InternVL's rule (staleness limit ∞) also grasped wrongly in B4.
  - Where the rule is enough: clear scenes, the stopped-belt control, and Qwen S8.
- **Allocator vs probe-free tree:** ENV-A +0.025 [−0.011, 0.060], ENV-B +0.023 [−0.015, 0.060], both not significant. The paper says so; what the allocator adds is analytic adaptation to weights and inspectable terms.
- **Paper changes:**
  - Method list: baselines (viii) and (ix) added, marked as post-review.
  - Table VI and Table IX: two new rows each.
  - New results subsection "Simple probe-free baselines".
  - One clause added to the abstract.

# v8.4 (3 Dec 2026): wrong-action penalty and compute cost (review issue 6)
- **Run:** code v8.5, `plan_extras.yaml` account W (friend's Kaggle session), all 4 jobs, 0 errors. Outputs in `policies_w.jsonl` and `selection_w.json`; `scripts/wsweep_table.py` → `analysis/wsweep.json`.
- **Allocator minus re-selected best fixed** (pooled, clustered by episode):

  | Setting | ENV-A | ENV-B |
  |---|---|---|
  | λ_w 0.5 | +0.036 [0.010, 0.062] | −0.051 [−0.095, −0.008] |
  | λ_w 1 (main) | −0.013 | +0.014 |
  | λ_w 1, λ_c 0.02 | +0.003 | +0.026 |
  | λ_w 2 | +0.010 | +0.026 |
  | λ_w 5 | +0.053 | +0.040 [0.013, 0.068] |

  Non-inferior at the 0.10 margin everywhere (p ≤ 0.015).
- **Adaptation:** abstention went from 5–32% at λ_w 0.5 to 68–99% at λ_w 5, and wrong actions from 0–4% at λ_w 5. The best fixed configuration changes with the weights.
- **Paper changes:** new Sec. "Wrong-action penalty and compute cost" with Table XI; the limitation sentence is updated; one clause added to the abstract.

# Extended version (3 Dec 2026)
- `paper/main_extended.tex` is generated from `main.tex` by `scripts/make_appendix.py`, together with `paper/appendix_generated.tex`. Edit main.tex, then rerun the script.
- The appendix tables are computed directly from `results/`:
  - every hypothesis test in both environments;
  - the full factorial (success and q, every family, model, instruction and view; decoding effects);
  - every policy in every family, per environment and model;
  - the re-localization ablation;
  - price of time and weight sweeps per model;
  - LOSO per family;
  - the perception-rule validation grid;
  - validity log loss with the isotonic fallback;
  - the ENV-B detector check;
  - reproduction commands.
- Build: `python scripts/make_appendix.py && cd paper && pdflatex main_extended && bibtex main_extended && pdflatex main_extended && pdflatex main_extended`. Result: 27 pages (`think_or_look_v8.4_extended.pdf`).
