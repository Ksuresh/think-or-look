# Think More or Look Again? — code and results

Code and results for *Think More or Look Again? Understanding Inference-Time Scaling under Physical
Uncertainty in Robotic Agents* (protocol V5.4 + amendments A1–A10, see `AMENDMENTS.md`).

Frozen code version for the final ENV-A runs: **v7** (v8 adds ENV-B and leaves ENV-A unchanged) (`kaggle_run/CODE_VERSION`). Every file under `results/final/`
was produced by v7 with `configs/kaggle_final.yaml`.

## Pipeline

```
python -m tol.pipeline CONFIG --stage {smoke,latency,latency_refit,factorial,collect,fit,stage3,validate,test,sweep,lamsweep} --model NAME
python -m tol.analysis CONFIG [--models a,b] [--power]   # H1-H8, Holm, lambda_t sweep, power
python scripts/merge_results.py OUT IN1 IN2               # merge accounts/sessions
```
Kaggle (2x T4): see `README_KAGGLE.md`, `kaggle_run/tol_kaggle.ipynb`, `kaggle_run/plan.yaml` (accounts A/B).
Local plumbing test without GPU: `configs/mock_pilot.yaml` (mock model and detector, never results).
Tests: `MUJOCO_GL=egl pytest -q`.
Fig. 1: `MUJOCO_GL=egl python scripts/render_gallery.py --seed 3 --cols 6 --out paper/figs/fig_scenarios.pdf`.

Modules: `scenarios/scenes` (13 scenario families), `world` (render, perception noise/miss/swap, memory
hand-off, execution), `validity` (empirical-Bayes geometric validity, detectability), `detector` (OWLv2),
`estimators` (stage 1/2, cross-fitting), `env` (simulated clock + final-action step), `allocator` (eq. 7,
probe-free variant, baselines, table/tree), `latency` (L = a + b·prompt + c·completion), `pipeline`, `analysis`.

## Environment and models

- ENV-A: procedurally generated MuJoCo tabletop scenes, 13 families (S1–S10, S5-D, S5-D0, S5-S); a seed is
  one random instance; ground truth known.
- Models (vLLM, fp16, 2x T4): Qwen3-VL-8B-Instruct, InternVL3.5-8B, Qwen3-VL-8B-Thinking (factorial only).

## Seed blocks (per family)

| Block | Pilot (`results/pilot2`) | Final (`results/final`) |
|---|---|---|
| calibration | 0–9 | 0–39 (pilot seeds reused only here) |
| validation | 10–13 | 40–49 |
| test | 14–19 | 50–79 (fresh; Thinking factorial and H6 sweep: 50–64) |

## Results layout

```
results/pilot2/                 pilot (code v5), used for design decisions; NOT headline results
results/final/<model>/
  factorial.jsonl               C3 characterization (clean perception, raw execution), test block
  calib_*.jsonl, estimators*    calibration branches and fitted estimators
  stage3.jsonl, learned_allocators.pkl
  policies_validation.jsonl     validation runs; selection.json = choices made on validation
  policies_test.jsonl           all policies x {full, no_rc} arms, test block (H4, H7, H8)
  sweep.jsonl                   identity-swap sweep (H6)
  policies_lam.jsonl            price-of-time sweep (secondary); selection_lam.json
  call_cache_*.jsonl            every model call (replay without GPU, same renders)
results/final/analysis/         contrasts.json (H1-H8 + Holm), tables.md, lam_sweep.json, robustness.json
```

## Status

- Final runs complete for all models (30 Nov 2026): Qwen3-VL-8B and Qwen3-VL-8B-Thinking (account A),
  InternVL3.5-8B (account B). `results/final/` is the merge of both accounts (`scripts/merge_results.py`);
  every InternVL file is identical to account B's output (call caches: same keys, same answers).
- Analysis: `python -m tol.analysis CONFIG` with `out: results/final` writes `results/final/analysis/`
  (contrasts.json, tables.md, lam_sweep.json); `python scripts/robustness.py results/final` adds
  robustness.json (episode bootstrap, sign-flip permutation, mixed-effects and GEE regressions; needs statsmodels).
- Paper: `paper/main.tex` (v7), `paper/think_or_look_v7.pdf`; revision notes in `paper/REVISION_NOTES_v7.md`.
- ENV-B (code v8): `tol/envb.py`, `assets/gso/` (35 Google Scanned Objects), `configs/kaggle_envb.yaml`,
  `kaggle_run/plan_envb.yaml` (notebook: `PLAN = 'kaggle_run/plan_envb.yaml'`), detector check
  `scripts/check_envb.py`. Local test: `configs/mock_envb.yaml`, `tests/test_envb.py`.
- Planned: leave-one-scenario-out.
