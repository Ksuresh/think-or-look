---
title: "Think More or Look Again? — E1–E3 results package (seeds 80–109)"
date: "16 December 2026"
---

**Scope.** This report covers the frozen v8.5 policies evaluated on fresh test seeds 80–109, with code `25f070e` (v8.6.4), for two models (Qwen3-VL-8B-Instruct, InternVL3.5-8B) in two environments.

**Analysis.** `scripts/e123_analysis.py` is unchanged since the authorized commit. It was run **once**, at 2026-12-16T01:01:02Z, after the completeness and seed-isolation checks for both models. No manuscript change has been made.

# 1. Integrity and execution record

- **Completeness:** 37,860 of 37,860 policy-episodes per model, across 12 runs each. No missing, duplicated or extra rows, and no condition incomplete under the >5% rule.
- **Seed isolation:** only seeds 80–109 appear in any test result. κ re-selection used the validation seeds only.
- **Version and frozen artifacts:** code v8.6.4 recorded in every run. All 26 frozen hashes match, and every run recorded the same manifest.
- **Failures:** 0 infrastructure failures and 0 reruns. Each model finished in one Kaggle session.
- **Parse failures:** 3 in 40,890 model calls (Qwen) and 4 in 42,124 (InternVL), counted as model abstentions per protocol.
- **Detector latency:** fixed at 0.247 s (ENV-A) and 0.267 s (ENV-B) in every row, per the simulation timing-model amendment. The measured detector wall time is preserved in each row as `ledger.detector_wall_s`.
- **Outcome inspection:** no test outcome was inspected before the single analysis run. Monitoring during execution read only progress counts.
- **Deviations during execution:** none. All protocol changes (v8.6.1–v8.6.4) predate the test runs and were reviewed. They are listed in `protocol/E1-E3_ANALYSIS_PROTOCOL.md`.

# 2. Hypothesis-level conclusions

Δ is the probe-free allocator minus the comparator, in realised utility per episode. Intervals are 95% t-intervals; the bootstrap intervals agree with them for every test. "Not rejected" means *no evidence of a difference*, never equivalence.

**E2: nominal performance (F1 primary, F2 secondary)**

- **Non-inferiority to the best fixed configuration at margin 0.10: supported in both environments.**
  - ENV-A: Δ +0.005 [−0.013, +0.024].
  - ENV-B: Δ +0.018 [−0.049, +0.084].
  - At the secondary margin 0.05 it holds in ENV-A, but not in ENV-B (Holm p = 0.135).
- **Superiority to the best fixed configuration: no evidence in either environment.**
- **Against the other baselines in ENV-A:** the allocator is superior to the perception rule (+0.046), the probe-based tree (+0.073) and budget-matched escalation (+0.294). Against the probe-free tree, Δ +0.044 [+0.009, +0.079], but the Holm-adjusted p is 0.050, above α = 0.025, so it is not significant.
- **Against the other baselines in ENV-B:** only superiority to budget-matched escalation (+0.293) is significant. The rule, the probe-free tree and the probe-based tree comparisons are positive but not significant. In particular, the v8.5 ENV-B advantage over the perception rule (+0.090) is **not replicated** on the fresh seeds: +0.044 [−0.019, +0.106].

**E1: robustness under distribution shift (F3, 16 confirmatory comparisons, Holm over 16)**

- **No confirmatory advantage under any shift in either environment: 0 of 16 comparisons rejected.**
- **Against the best fixed configuration under speed shifts, the point estimates are negative in both environments.**
  - ENV-A speed ×2: Δ −0.045 [−0.080, −0.010]. The interval lies entirely on the unfavourable side.
  - Pooled (supplementary), speed ×2: −0.107 [−0.224, +0.009].
- **Against the probe-free tree, the point estimates are positive throughout but not significant after Holm.** Unadjusted intervals exclude 0 in ENV-A under κ = 1.5 (+0.035) and κ = 2 (+0.031).
- **Under latency shifts the allocator matches the latency-aware best fixed configuration:**
  - ENV-A: Δ +0.008 and +0.001.
  - ENV-B: Δ −0.024 and −0.024.

  The information-conditioned and uninformed secondary comparisons show the same pattern.
- **The models disagree in ENV-B under speed shifts.** The two models' estimates have opposite signs:

  | Shift | Qwen Δ vs best fixed | InternVL Δ vs best fixed |
  |---|---|---|
  | speed ×1.5 | +0.119 [−0.086, +0.323] | −0.344 [−0.566, −0.123] |
  | speed ×2 | +0.170 [−0.107, +0.447] | −0.509 [−0.799, −0.219] |

**Mechanism (descriptive decomposition, section F).** The E1 differences are associated almost entirely with *intervention selection*, not with acting earlier:

- Episodes where only one policy could still grasp the target at action time contribute ≈ 0, with one exception: Qwen in ENV-B under speed shifts.
- That exception is Qwen's slower best fixed configuration (look + think, about 12 s per decision), which lost graspability under speed ×2 (0.833 against 1.000 for the allocator). The "both" category contributes +0.30 there.
- InternVL's ENV-B shortfall comes from selection: under faster belts its allocator shifted from *look* to *sample* and missed moving targets more often. Misses rose from 4 at nominal to 15 at speed ×2, out of 60 moving-target episodes.
- This is consistent with E3-A: the frozen ENV-B validity estimator is overconfident for moving targets.

**E3: validity estimation (F5, Holm over 6)**

- **Accounting for validity improves decisions: strongly supported in both environments.**
  - Probabilistic validity against validity removed: ENV-A +0.352, ENV-B +0.501.
  - Most of the gain is in the final-step decision (+0.247 and +0.402 with identical evidence).
  - The remainder comes through intervention selection (+0.105 and +0.099).
- **Probabilistic against deterministic validity: utility is higher in both environments** (ENV-A +0.023, ENV-B +0.105). Under the registered claim rule (Brier lower *or* utility higher), the claim therefore holds in both environments.
- **The calibration tests disagree between environments.**
  - ENV-A: the probabilistic estimate has a much better Brier score (Δ −0.456).
  - ENV-B: its Brier score is *worse* (Δ +0.120). On moving targets it predicts validity far above the observed base rate (0.135), with ECE 0.71.
  - So in ENV-B the probabilistic estimate improves decisions while being poorly calibrated for moving targets.
- **The oracle headroom is small:** simulator-truth validity adds 0.015 (ENV-A) and 0.030 (ENV-B, interval includes 0).

# 3. What the evidence supports and does not support

**Supports:**

- Non-inferiority of the allocator to the best fixed configuration at nominal conditions, in both environments, without per-deployment tuning.
- A clear advantage over budget-matched escalation.
- An advantage over the rule and the probe-based tree in ENV-A.
- A large benefit from explicitly modelling evidence validity, mostly at the final action decision.

**Does not support:**

- Any advantage under distribution shift: 0 of 16 confirmatory tests.
- An ENV-B advantage over the perception rule; the v8.5 result was not replicated.
- Superiority to the best fixed configuration.

**Shows:**

- Model-dependent fragility under faster motion in ENV-B: InternVL is clearly worse than its fixed configuration.
- Miscalibration of the ENV-B validity estimator for moving targets.

Small samples limit the ENV-B speed comparisons: 60 episodes per model, from the moving families only.

# 4. Package contents

| Item | Location |
|---|---|
| Raw episode-level JSONL, both models | `raw/e123_{A,B}/<model>/confirm_<condition>.jsonl`, plus `kselect_*.jsonl`, `selection_kappa_*.json`, `confirm_*_meta.json` |
| Configurations | `configs/e123/` |
| Artifact manifest, detector latency | `protocol/frozen_v85_manifest.json`, `protocol/detector_latency.json` |
| Integrity and completeness | `protocol/full_runs/integrity_*.json` |
| Analysis outputs (single run) | `protocol/full_runs/analysis/` (`e123_results.json`, `describe.csv`, `choices.csv`, run log, run time) |
| All tables below, generated from `e123_results.json` | `protocol/full_runs/RESULTS_TABLES.md`, `policy_outcomes.csv` |
| Protocol, amendments, smoke and verification reports | `protocol/` |

Raw JSONL is in the package zip (too large for the repository); everything else is in the repository at the commit stated in the covering note and in the zip. Model-call caches are retained and available on request.

# Appendix: complete results tables

## A. Data integrity and completeness

| Model | Runs | Policy-episodes (got / expected) | Seeds | Code | Frozen hashes | Infra failures | Parse failures / model calls |
|---|---|---|---|---|---|---|---|
| Qwen | 12 | 37,860 / 37,860 | 80–109 only | v8.6.4 | all match | 0 | 3 / 40,890 |
| InternVL | 12 | 37,860 / 37,860 | 80–109 only | v8.6.4 | all match | 0 | 4 / 42,124 |

Missing-data rule (>5% missing → incomplete): incomplete conditions = none. Registered test counts: {'F1_E2_primary': 2, 'F2_E2_secondary': 12, 'F3_E1_primary': 16, 'F4_E1_secondary': 36, 'F5_E3': 6}.

## B. E2 — nominal conditions (F1 primary, F2 secondary)

Δ = probe-free allocator minus comparator, realised utility per episode, the two models averaged within episode. Non-inferiority (NI): H0 Δ ≤ −margin; superiority: H0 Δ ≤ 0; one-sided α = 0.025.

| Comparison | n | Δ utility, 95% CI (both models) | d_z | p | p (Holm) | Decision | Qwen Δ [CI] | InternVL Δ [CI] |
|---|---|---|---|---|---|---|---|---|
| A: NI 0.10 vs best fixed | 390 | +0.005 [-0.013, +0.024] | +0.03 | <0.001 | — | **reject H0** | +0.011 [-0.008, +0.029] | +0.000 [-0.036, +0.037] |
| B: NI 0.10 vs best fixed | 180 | +0.018 [-0.049, +0.084] | +0.04 | <0.001 | — | **reject H0** | +0.072 [-0.016, +0.160] | -0.036 [-0.117, +0.044] |

| Comparison | n | Δ utility, 95% CI (both models) | d_z | p | p (Holm) | Decision | Qwen Δ [CI] | InternVL Δ [CI] |
|---|---|---|---|---|---|---|---|---|
| A: NI 0.05 vs best fixed | 390 | +0.005 [-0.013, +0.024] | +0.03 | <0.001 | <0.001 | **reject H0** | — | — |
| A: superiority vs best_fixed | 390 | +0.005 [-0.013, +0.024] | +0.03 | 0.285 | 0.570 | not rejected | +0.011 [-0.008, +0.029] | +0.000 [-0.036, +0.037] |
| A: superiority vs rule | 390 | +0.046 [+0.015, +0.076] | +0.15 | 0.002 | 0.015 | **reject H0** | +0.034 [+0.006, +0.061] | +0.058 [+0.011, +0.104] |
| A: superiority vs tree_pf | 390 | +0.044 [+0.009, +0.079] | +0.12 | 0.007 | 0.050 | not rejected | +0.033 [-0.014, +0.081] | +0.055 [+0.004, +0.106] |
| A: superiority vs tree | 390 | +0.073 [+0.027, +0.119] | +0.16 | 0.001 | 0.009 | **reject H0** | +0.068 [+0.014, +0.123] | +0.078 [+0.009, +0.147] |
| A: superiority vs budget | 390 | +0.294 [+0.230, +0.359] | +0.46 | <0.001 | <0.001 | **reject H0** | +0.222 [+0.152, +0.291] | +0.367 [+0.280, +0.454] |
| B: NI 0.05 vs best fixed | 180 | +0.018 [-0.049, +0.084] | +0.04 | 0.023 | 0.135 | not rejected | — | — |
| B: superiority vs best_fixed | 180 | +0.018 [-0.049, +0.084] | +0.04 | 0.298 | 0.570 | not rejected | +0.072 [-0.016, +0.160] | -0.036 [-0.117, +0.044] |
| B: superiority vs rule | 180 | +0.044 [-0.019, +0.106] | +0.10 | 0.084 | 0.420 | not rejected | +0.052 [-0.019, +0.123] | +0.036 [-0.058, +0.129] |
| B: superiority vs tree_pf | 180 | +0.027 [-0.025, +0.080] | +0.08 | 0.152 | 0.457 | not rejected | +0.054 [-0.025, +0.133] | +0.001 [-0.082, +0.083] |
| B: superiority vs tree | 180 | +0.036 [-0.019, +0.092] | +0.10 | 0.100 | 0.420 | not rejected | +0.064 [-0.008, +0.137] | +0.008 [-0.082, +0.099] |
| B: superiority vs budget | 180 | +0.293 [+0.205, +0.381] | +0.49 | <0.001 | <0.001 | **reject H0** | +0.255 [+0.160, +0.350] | +0.331 [+0.221, +0.441] |

## C. E1 — distribution shifts, all 16 confirmatory comparisons (F3, Holm over 16)

Under κ the comparators are the latency-aware versions (trees adjusted for expected extra latency; best fixed and rule re-selected on validation seeds). The final column is the descriptive graspability reference (both policies ≥ 95% of moving targets graspable at their own median decision time, geometric pre-check); it did not affect the test.

| Comparison | n | Δ (both models) | p (Holm) | Decision | Qwen Δ | InternVL Δ | ≥95% reference |
|---|---|---|---|---|---|---|---|
| A: speed1.5 vs best_fixed | 120 | -0.004 [-0.034, +0.025] | 1.000 | not rejected | +0.010 [-0.007, +0.027] | -0.019 [-0.076, +0.038] | yes |
| A: speed1.5 vs tree_pf | 120 | +0.047 [-0.024, +0.118] | 1.000 | not rejected | +0.061 [-0.031, +0.154] | +0.033 [-0.070, +0.136] | yes |
| A: speed2 vs best_fixed | 120 | -0.045 [-0.080, -0.010] | 1.000 | not rejected | -0.054 [-0.108, -0.001] | -0.036 [-0.083, +0.011] | yes |
| A: speed2 vs tree_pf | 120 | +0.072 [-0.008, +0.152] | 0.543 | not rejected | +0.113 [-0.003, +0.229] | +0.031 [-0.071, +0.132] | yes |
| A: kappa1.5 vs best_fixed_lat | 390 | +0.008 [-0.010, +0.026] | 1.000 | not rejected | +0.008 [+0.002, +0.013] | +0.008 [-0.027, +0.044] | yes |
| A: kappa1.5 vs tree_pf_lat | 390 | +0.035 [+0.008, +0.062] | 0.098 | not rejected | +0.023 [-0.008, +0.055] | +0.046 [+0.001, +0.091] | yes |
| A: kappa2 vs best_fixed_lat | 390 | +0.001 [-0.021, +0.022] | 1.000 | not rejected | +0.002 [-0.014, +0.019] | -0.001 [-0.040, +0.039] | yes |
| A: kappa2 vs tree_pf_lat | 390 | +0.031 [+0.005, +0.058] | 0.147 | not rejected | +0.014 [-0.017, +0.045] | +0.049 [+0.004, +0.094] | yes |
| B: speed1.5 vs best_fixed | 60 | -0.113 [-0.280, +0.054] | 1.000 | not rejected | +0.119 [-0.086, +0.323] | -0.344 [-0.566, -0.123] | yes |
| B: speed1.5 vs tree_pf | 60 | +0.000 [-0.129, +0.129] | 1.000 | not rejected | +0.227 [+0.045, +0.409] | -0.226 [-0.442, -0.011] | yes |
| B: speed2 vs best_fixed | 60 | -0.169 [-0.404, +0.065] | 1.000 | not rejected | +0.170 [-0.107, +0.447] | -0.509 [-0.799, -0.219] | no |
| B: speed2 vs tree_pf | 60 | +0.091 [-0.055, +0.236] | 1.000 | not rejected | +0.213 [+0.019, +0.406] | -0.032 [-0.267, +0.203] | yes |
| B: kappa1.5 vs best_fixed_lat | 180 | -0.024 [-0.076, +0.029] | 1.000 | not rejected | +0.017 [-0.028, +0.063] | -0.064 [-0.141, +0.012] | yes |
| B: kappa1.5 vs tree_pf_lat | 180 | +0.024 [-0.029, +0.077] | 1.000 | not rejected | +0.060 [-0.015, +0.136] | -0.013 [-0.095, +0.070] | yes |
| B: kappa2 vs best_fixed_lat | 180 | -0.024 [-0.073, +0.024] | 1.000 | not rejected | +0.021 [-0.012, +0.054] | -0.070 [-0.149, +0.010] | yes |
| B: kappa2 vs tree_pf_lat | 180 | +0.033 [-0.020, +0.086] | 1.000 | not rejected | +0.069 [-0.006, +0.145] | -0.004 [-0.092, +0.085] | yes |

## D. E1 secondary (F4, Holm over 36)

| Comparison | n | Δ utility, 95% CI (both models) | d_z | p | p (Holm) | Decision | Qwen Δ [CI] | InternVL Δ [CI] |
|---|---|---|---|---|---|---|---|---|
| A: speed1.5 vs tree | 120 | +0.059 [-0.034, +0.153] | +0.11 | 0.106 | 1.000 | not rejected | — | — |
| A: speed1.5 vs rule | 120 | +0.015 [-0.029, +0.058] | +0.06 | 0.254 | 1.000 | not rejected | — | — |
| A: speed2 vs tree | 120 | +0.139 [+0.037, +0.240] | +0.25 | 0.004 | 0.105 | not rejected | — | — |
| A: speed2 vs rule | 120 | +0.044 [-0.026, +0.114] | +0.11 | 0.108 | 1.000 | not rejected | — | — |
| A: kappa1.5 vs tree_lat | 390 | +0.097 [+0.050, +0.145] | +0.20 | <0.001 | 0.001 | **reject H0** | — | — |
| A: kappa1.5 vs rule_lat | 390 | +0.059 [+0.028, +0.091] | +0.19 | <0.001 | 0.005 | **reject H0** | — | — |
| A: kappa1.5 undeclared allocator vs best_fixed (both uninformed) | 390 | +0.004 [-0.016, +0.023] | +0.02 | 0.354 | 1.000 | not rejected | — | — |
| A: kappa1.5 declared allocator vs unadjusted best_fixed (information-conditioned) | 390 | +0.003 [-0.016, +0.022] | +0.02 | 0.379 | 1.000 | not rejected | — | — |
| A: kappa1.5 undeclared allocator vs tree_pf (both uninformed) | 390 | +0.053 [+0.019, +0.087] | +0.15 | 0.001 | 0.035 | not rejected | — | — |
| A: kappa1.5 declared allocator vs unadjusted tree_pf (information-conditioned) | 390 | +0.052 [+0.019, +0.085] | +0.16 | 0.001 | 0.034 | not rejected | — | — |
| A: kappa2 vs tree_lat | 390 | +0.133 [+0.088, +0.177] | +0.30 | <0.001 | <0.001 | **reject H0** | — | — |
| A: kappa2 vs rule_lat | 390 | +0.064 [+0.027, +0.101] | +0.17 | <0.001 | 0.013 | **reject H0** | — | — |
| A: kappa2 undeclared allocator vs best_fixed (both uninformed) | 390 | +0.003 [-0.018, +0.025] | +0.02 | 0.382 | 1.000 | not rejected | — | — |
| A: kappa2 declared allocator vs unadjusted best_fixed (information-conditioned) | 390 | +0.001 [-0.021, +0.022] | +0.00 | 0.467 | 1.000 | not rejected | — | — |
| A: kappa2 undeclared allocator vs tree_pf (both uninformed) | 390 | +0.056 [+0.023, +0.090] | +0.17 | <0.001 | 0.018 | **reject H0** | — | — |
| A: kappa2 declared allocator vs unadjusted tree_pf (information-conditioned) | 390 | +0.054 [+0.021, +0.087] | +0.16 | <0.001 | 0.022 | **reject H0** | — | — |
| A: combined vs best_fixed_lat | 120 | -0.008 [-0.039, +0.023] | -0.05 | 0.690 | 1.000 | not rejected | — | — |
| A: combined vs tree_pf_lat | 120 | +0.079 [+0.015, +0.143] | +0.22 | 0.008 | 0.206 | not rejected | — | — |
| B: speed1.5 vs tree | 60 | -0.047 [-0.212, +0.118] | -0.07 | 0.715 | 1.000 | not rejected | — | — |
| B: speed1.5 vs rule | 60 | -0.029 [-0.219, +0.161] | -0.04 | 0.619 | 1.000 | not rejected | — | — |
| B: speed2 vs tree | 60 | -0.027 [-0.159, +0.105] | -0.05 | 0.660 | 1.000 | not rejected | — | — |
| B: speed2 vs rule | 60 | -0.069 [-0.297, +0.160] | -0.08 | 0.725 | 1.000 | not rejected | — | — |
| B: kappa1.5 vs tree_lat | 180 | +0.058 [+0.006, +0.109] | +0.16 | 0.015 | 0.363 | not rejected | — | — |
| B: kappa1.5 vs rule_lat | 180 | +0.009 [-0.048, +0.066] | +0.02 | 0.375 | 1.000 | not rejected | — | — |
| B: kappa1.5 undeclared allocator vs best_fixed (both uninformed) | 180 | +0.047 [-0.020, +0.114] | +0.10 | 0.083 | 1.000 | not rejected | — | — |
| B: kappa1.5 declared allocator vs unadjusted best_fixed (information-conditioned) | 180 | +0.042 [-0.025, +0.110] | +0.09 | 0.108 | 1.000 | not rejected | — | — |
| B: kappa1.5 undeclared allocator vs tree_pf (both uninformed) | 180 | +0.030 [-0.023, +0.084] | +0.08 | 0.134 | 1.000 | not rejected | — | — |
| B: kappa1.5 declared allocator vs unadjusted tree_pf (information-conditioned) | 180 | +0.026 [-0.028, +0.079] | +0.07 | 0.174 | 1.000 | not rejected | — | — |
| B: kappa2 vs tree_lat | 180 | +0.076 [+0.024, +0.128] | +0.21 | 0.002 | 0.066 | not rejected | — | — |
| B: kappa2 vs rule_lat | 180 | +0.007 [-0.047, +0.060] | +0.02 | 0.403 | 1.000 | not rejected | — | — |
| B: kappa2 undeclared allocator vs best_fixed (both uninformed) | 180 | +0.059 [-0.014, +0.133] | +0.12 | 0.055 | 1.000 | not rejected | — | — |
| B: kappa2 declared allocator vs unadjusted best_fixed (information-conditioned) | 180 | +0.056 [-0.018, +0.129] | +0.11 | 0.068 | 1.000 | not rejected | — | — |
| B: kappa2 undeclared allocator vs tree_pf (both uninformed) | 180 | +0.039 [-0.015, +0.093] | +0.11 | 0.079 | 1.000 | not rejected | — | — |
| B: kappa2 declared allocator vs unadjusted tree_pf (information-conditioned) | 180 | +0.035 [-0.019, +0.089] | +0.10 | 0.100 | 1.000 | not rejected | — | — |
| B: combined vs best_fixed_lat | 60 | -0.190 [-0.372, -0.009] | -0.27 | 0.980 | 1.000 | not rejected | — | — |
| B: combined vs tree_pf_lat | 60 | +0.067 [-0.105, +0.240] | +0.10 | 0.219 | 1.000 | not rejected | — | — |

## E. Pooled (supplementary; equal weight per environment; intervals only, no tests)

| Comparison | Pooled Δ [95% CI] |
|---|---|
| NI 0.10 vs best fixed | +0.012 [-0.023, +0.046] |
| speed1.5 vs best_fixed | -0.059 [-0.142, +0.025] |
| speed1.5 vs tree_pf | +0.024 [-0.048, +0.096] |
| speed2 vs best_fixed | -0.107 [-0.224, +0.009] |
| speed2 vs tree_pf | +0.081 [-0.001, +0.163] |
| kappa1.5 vs best_fixed_lat | -0.008 [-0.035, +0.020] |
| kappa1.5 vs tree_pf_lat | +0.029 [-0.000, +0.059] |
| kappa2 vs best_fixed_lat | -0.012 [-0.038, +0.015] |
| kappa2 vs tree_pf_lat | +0.032 [+0.003, +0.062] |
| Brier prob minus det (two-sided) | -0.168 [-0.210, -0.125] |
| utility prob vs validity removed | +0.426 [+0.360, +0.492] |
| utility prob vs det (two-sided) | +0.064 [+0.033, +0.095] |

Environments disagreeing on a registered claim: none.

## F. Where E1 differences come from: earlier action vs intervention selection (descriptive)

Per model and comparison: share of episodes / contribution to the mean Δ. timing = target graspable at action for only one policy, same interventions; selection = different interventions, same graspability; both; neither. Contributions sum to the mean. Associations, not causal effects.

| Comparison [model] | Mean Δ | Δ decision time (s) | timing | selection | both | neither |
|---|---|---|---|---|---|---|
| A: speed1.5 PF vs best_fixed [qwen3vl8b] | +0.010 | -0.18 | 0.00 / +0.000 | 0.70 / +0.010 | 0.00 / +0.000 | 0.30 / +0.000 |
| A: speed1.5 PF vs best_fixed [internvl35-8b] | -0.019 | +0.23 | 0.00 / +0.000 | 0.72 / -0.019 | 0.00 / +0.000 | 0.28 / +0.000 |
| A: speed1.5 PF vs tree_pf [qwen3vl8b] | +0.061 | -1.97 | 0.00 / +0.000 | 0.53 / -0.001 | 0.05 / +0.062 | 0.42 / +0.000 |
| A: speed1.5 PF vs tree_pf [internvl35-8b] | +0.033 | -0.79 | 0.00 / +0.000 | 0.66 / +0.007 | 0.02 / +0.026 | 0.33 / +0.000 |
| A: speed2 PF vs best_fixed [qwen3vl8b] | -0.054 | -0.38 | 0.00 / +0.000 | 0.74 / -0.054 | 0.00 / +0.000 | 0.26 / +0.000 |
| A: speed2 PF vs best_fixed [internvl35-8b] | -0.036 | +0.27 | 0.00 / +0.000 | 0.73 / -0.019 | 0.01 / -0.017 | 0.26 / +0.000 |
| A: speed2 PF vs tree_pf [qwen3vl8b] | +0.113 | -2.14 | 0.00 / +0.000 | 0.66 / +0.024 | 0.07 / +0.089 | 0.27 / +0.000 |
| A: speed2 PF vs tree_pf [internvl35-8b] | +0.031 | -0.58 | 0.00 / +0.000 | 0.70 / +0.005 | 0.02 / +0.026 | 0.28 / +0.000 |
| A: kappa1.5 PF vs best_fixed_lat [qwen3vl8b] | +0.008 | -1.04 | 0.00 / +0.000 | 0.39 / +0.008 | 0.00 / +0.000 | 0.61 / +0.000 |
| A: kappa1.5 PF vs best_fixed_lat [internvl35-8b] | +0.008 | -0.59 | 0.00 / +0.000 | 0.86 / +0.008 | 0.00 / +0.000 | 0.14 / +0.000 |
| A: kappa1.5 PF vs tree_pf_lat [qwen3vl8b] | +0.023 | -1.06 | 0.00 / +0.000 | 0.44 / +0.015 | 0.01 / +0.008 | 0.56 / +0.000 |
| A: kappa1.5 PF vs tree_pf_lat [internvl35-8b] | +0.046 | -0.79 | 0.00 / +0.000 | 0.28 / +0.036 | 0.01 / +0.011 | 0.71 / +0.000 |
| A: kappa2 PF vs best_fixed_lat [qwen3vl8b] | +0.002 | -1.27 | 0.00 / +0.000 | 0.78 / +0.002 | 0.00 / +0.000 | 0.22 / +0.000 |
| A: kappa2 PF vs best_fixed_lat [internvl35-8b] | -0.001 | -1.22 | 0.00 / +0.000 | 0.86 / -0.001 | 0.00 / +0.000 | 0.14 / +0.000 |
| A: kappa2 PF vs tree_pf_lat [qwen3vl8b] | +0.014 | -1.40 | 0.00 / +0.000 | 0.44 / +0.006 | 0.01 / +0.008 | 0.56 / +0.000 |
| A: kappa2 PF vs tree_pf_lat [internvl35-8b] | +0.049 | -1.29 | 0.00 / +0.000 | 0.26 / +0.038 | 0.01 / +0.011 | 0.73 / +0.000 |
| B: speed1.5 PF vs best_fixed [qwen3vl8b] | +0.119 | -6.88 | 0.00 / +0.000 | 0.92 / -0.005 | 0.08 / +0.123 | 0.00 / +0.000 |
| B: speed1.5 PF vs best_fixed [internvl35-8b] | -0.344 | -2.24 | 0.00 / +0.000 | 0.67 / -0.344 | 0.00 / +0.000 | 0.33 / +0.000 |
| B: speed1.5 PF vs tree_pf [qwen3vl8b] | +0.227 | -1.03 | 0.00 / +0.000 | 0.83 / +0.226 | 0.02 / +0.001 | 0.15 / +0.000 |
| B: speed1.5 PF vs tree_pf [internvl35-8b] | -0.226 | -2.38 | 0.00 / +0.000 | 0.92 / -0.260 | 0.02 / +0.034 | 0.07 / +0.000 |
| B: speed2 PF vs best_fixed [qwen3vl8b] | +0.170 | -6.99 | 0.00 / +0.000 | 0.83 / -0.127 | 0.17 / +0.297 | 0.00 / +0.000 |
| B: speed2 PF vs best_fixed [internvl35-8b] | -0.509 | -2.46 | 0.00 / +0.000 | 0.67 / -0.578 | 0.07 / +0.069 | 0.27 / +0.000 |
| B: speed2 PF vs tree_pf [qwen3vl8b] | +0.213 | -1.29 | 0.00 / +0.000 | 0.83 / +0.161 | 0.03 / +0.052 | 0.13 / +0.000 |
| B: speed2 PF vs tree_pf [internvl35-8b] | -0.032 | -1.81 | 0.00 / +0.000 | 0.85 / -0.135 | 0.08 / +0.103 | 0.07 / +0.000 |
| B: kappa1.5 PF vs best_fixed_lat [qwen3vl8b] | +0.017 | -1.17 | 0.00 / +0.000 | 0.73 / +0.017 | 0.00 / +0.000 | 0.27 / +0.000 |
| B: kappa1.5 PF vs best_fixed_lat [internvl35-8b] | -0.064 | -2.46 | 0.00 / +0.000 | 0.39 / -0.064 | 0.00 / +0.000 | 0.61 / +0.000 |
| B: kappa1.5 PF vs tree_pf_lat [qwen3vl8b] | +0.060 | -2.16 | 0.00 / +0.000 | 0.60 / +0.060 | 0.00 / +0.000 | 0.40 / +0.000 |
| B: kappa1.5 PF vs tree_pf_lat [internvl35-8b] | -0.013 | -3.17 | 0.00 / +0.000 | 0.63 / -0.024 | 0.01 / +0.012 | 0.36 / +0.000 |
| B: kappa2 PF vs best_fixed_lat [qwen3vl8b] | +0.021 | -1.52 | 0.00 / +0.000 | 0.73 / +0.021 | 0.00 / +0.000 | 0.27 / +0.000 |
| B: kappa2 PF vs best_fixed_lat [internvl35-8b] | -0.070 | -3.03 | 0.00 / +0.000 | 0.39 / -0.070 | 0.00 / +0.000 | 0.61 / +0.000 |
| B: kappa2 PF vs tree_pf_lat [qwen3vl8b] | +0.069 | -3.04 | 0.00 / +0.000 | 0.61 / +0.069 | 0.00 / +0.000 | 0.39 / +0.000 |
| B: kappa2 PF vs tree_pf_lat [internvl35-8b] | -0.004 | -4.07 | 0.00 / +0.000 | 0.63 / -0.027 | 0.01 / +0.024 | 0.36 / +0.000 |

## G. ENV-B speed ×2 and κ = 2 against the best fixed configuration (moving-target episodes)

| Comparison [model] | Policy | Graspable at action | Task success | Out of reach | Utility | Decision time (s) |
|---|---|---|---|---|---|---|
| B: speed2 vs best_fixed [qwen3vl8b] | allocator_probe_free | 1.000 | 0.583 | 0.000 | +0.399 | 5.09 |
| B: speed2 vs best_fixed [qwen3vl8b] | fixed_look_think | 0.833 | 0.567 | 0.033 | +0.229 | 12.08 |
| B: speed2 vs best_fixed [qwen3vl8b] | best fixed at nominal speed | 1.000 | | | | |
| B: speed2 vs best_fixed [internvl35-8b] | allocator_probe_free | 1.000 | 0.483 | 0.000 | +0.044 | 5.60 |
| B: speed2 vs best_fixed [internvl35-8b] | fixed_look | 0.933 | 0.783 | 0.050 | +0.553 | 8.06 |
| B: speed2 vs best_fixed [internvl35-8b] | best fixed at nominal speed | 1.000 | | | | |
| B: kappa2 vs best_fixed_lat [qwen3vl8b] | allocator_probe_free | 1.000 | 0.594 | 0.000 | +0.446 | 7.64 |
| B: kappa2 vs best_fixed_lat [qwen3vl8b] | fixed_look_sample | 1.000 | 0.589 | 0.000 | +0.425 | 9.15 |
| B: kappa2 vs best_fixed_lat [qwen3vl8b] | best fixed at nominal speed | 1.000 | | | | |
| B: kappa2 vs best_fixed_lat [internvl35-8b] | allocator_probe_free | 1.000 | 0.600 | 0.000 | +0.352 | 9.79 |
| B: kappa2 vs best_fixed_lat [internvl35-8b] | fixed_look | 1.000 | 0.683 | 0.000 | +0.422 | 12.82 |
| B: kappa2 vs best_fixed_lat [internvl35-8b] | best fixed at nominal speed | 1.000 | | | | |

## H. E3 — validity estimation (F5, Holm over 6)

| Comparison | n | Δ utility, 95% CI (both models) | d_z | p | p (Holm) | Decision | Qwen Δ [CI] | InternVL Δ [CI] |
|---|---|---|---|---|---|---|---|---|
| A: Brier prob minus det (two-sided) | 353 | -0.456 [-0.522, -0.390] | -0.72 | <0.001 | <0.001 | **reject H0** | — | — |
| A: utility prob vs validity removed | 390 | +0.352 [+0.285, +0.418] | +0.53 | <0.001 | <0.001 | **reject H0** | — | — |
| A: utility prob vs det (two-sided) | 390 | +0.023 [+0.001, +0.045] | +0.10 | 0.040 | 0.020 | **reject H0** | — | — |
| B: Brier prob minus det (two-sided) | 144 | +0.120 [+0.067, +0.174] | +0.37 | <0.001 | <0.001 | **reject H0** | — | — |
| B: utility prob vs validity removed | 180 | +0.501 [+0.386, +0.615] | +0.64 | <0.001 | <0.001 | **reject H0** | — | — |
| B: utility prob vs det (two-sided) | 180 | +0.105 [+0.047, +0.163] | +0.26 | <0.001 | <0.001 | **reject H0** | — | — |

Two-sided F5 p-values are halved onto the one-sided α = 0.025 scale before Holm, as registered; Brier Δ < 0 means the probabilistic estimate is better.

### H.1 Decision-level ablation (descriptive)

total = U(prob) − U(X); final-step = U(prob) − U(prob planning, X final step), identical evidence; selection = total − final-step.

| Env / mode X | Total | Final-step effect | Selection effect | Same evidence (full variant) | Same evidence (final-step variant) |
|---|---|---|---|---|---|
| A/none | +0.352 [+0.285, +0.418] | +0.247 [+0.182, +0.312] | +0.105 [+0.078, +0.132] | 0.88 | 1.00 |
| A/det | +0.023 [+0.001, +0.045] | +0.016 [-0.005, +0.036] | +0.007 [-0.002, +0.017] | 0.96 | 1.00 |
| A/oracle | -0.015 [-0.025, -0.004] | -0.015 [-0.025, -0.005] | +0.000 [-0.000, +0.001] | 0.99 | 1.00 |
| B/none | +0.501 [+0.386, +0.615] | +0.402 [+0.295, +0.509] | +0.099 [+0.044, +0.153] | 0.67 | 1.00 |
| B/det | +0.105 [+0.047, +0.163] | +0.092 [+0.037, +0.147] | +0.013 [-0.011, +0.037] | 0.84 | 1.00 |
| B/oracle | -0.030 [-0.075, +0.016] | -0.019 [-0.036, -0.002] | -0.011 [-0.051, +0.030] | 0.75 | 1.00 |

### H.2 Calibration (E3-A, primary allocator, nominal; descriptive)

| Population | Stratum | n | Base rate | Brier prob / det | ECE prob / det | AUROC prob / det |
|---|---|---|---|---|---|---|
| A/act_now (eligible 0.84) | all | 656 | 0.835 | 0.134 / 0.599 | 0.088 / 0.599 | 0.731 / 0.623 |
| A/act_now (eligible 0.84) | moving | 531 | 0.804 | 0.159 / 0.732 | 0.113 / 0.732 | 0.696 / 0.541 |
| A/act_now (eligible 0.84) | static_live | 125 | 0.968 | 0.031 / 0.032 | 0.016 / 0.032 | 0.682 / 0.5 |
| A/f0_horizon h=2s | all | 1462 | 0.865 | 0.089 / 0.587 | 0.013 / 0.587 | 0.852 / 0.648 |
| A/f0_horizon h=2s | moving | 1181 | 0.933 | 0.060 / 0.628 | 0.015 / 0.628 | 0.777 / 0.634 |
| A/f0_horizon h=2s | static_live | 49 | 0.980 | 0.020 / 0.020 | 0.002 / 0.020 | 0.385 / 0.5 |
| A/f0_horizon h=2s | memory | 232 | 0.496 | 0.250 / 0.496 | 0.007 / 0.496 | 0.5 / 0.5 |
| A/f0_horizon h=5s | all | 1462 | 0.822 | 0.123 / 0.750 | 0.026 / 0.750 | 0.77 / 0.538 |
| A/f0_horizon h=5s | moving | 1181 | 0.881 | 0.102 / 0.830 | 0.031 / 0.830 | 0.681 / 0.523 |
| A/f0_horizon h=5s | static_live | 49 | 0.959 | 0.039 / 0.041 | 0.012 / 0.041 | 0.383 / 0.5 |
| A/f0_horizon h=5s | memory | 232 | 0.496 | 0.250 / 0.496 | 0.022 / 0.496 | 0.5 / 0.5 |
| A/f0_horizon h=10s | all | 1462 | 0.822 | 0.123 / 0.787 | 0.026 / 0.787 | 0.77 / 0.518 |
| A/f0_horizon h=10s | moving | 1181 | 0.881 | 0.102 / 0.875 | 0.031 / 0.875 | 0.681 / 0.503 |
| A/f0_horizon h=10s | static_live | 49 | 0.959 | 0.039 / 0.041 | 0.012 / 0.041 | 0.383 / 0.5 |
| A/f0_horizon h=10s | memory | 232 | 0.496 | 0.250 / 0.496 | 0.022 / 0.496 | 0.5 / 0.5 |
| B/act_now (eligible 0.71) | all | 257 | 0.681 | 0.245 / 0.121 | 0.165 / 0.121 | 0.51 / 0.834 |
| B/act_now (eligible 0.71) | moving | 74 | 0.135 | 0.624 / 0.176 | 0.712 / 0.176 | 0.68 / 0.603 |
| B/act_now (eligible 0.71) | static_live | 183 | 0.902 | 0.092 / 0.098 | 0.057 / 0.098 | 0.512 / 0.5 |
| B/f0_horizon h=2s | all | 981 | 0.872 | 0.102 / 0.149 | 0.050 / 0.149 | 0.862 / 0.82 |
| B/f0_horizon h=2s | moving | 93 | 0.441 | 0.431 / 0.301 | 0.430 / 0.301 | 0.791 / 0.705 |
| B/f0_horizon h=2s | static_live | 716 | 0.986 | 0.027 / 0.014 | 0.115 / 0.014 | 0.458 / 0.5 |
| B/f0_horizon h=2s | memory | 172 | 0.628 | 0.235 / 0.628 | 0.038 / 0.628 | 0.5 / 0.5 |
| B/f0_horizon h=5s | all | 981 | 0.844 | 0.124 / 0.127 | 0.053 / 0.127 | 0.865 / 0.89 |
| B/f0_horizon h=5s | moving | 93 | 0.151 | 0.601 / 0.075 | 0.688 / 0.075 | 0.969 / 0.838 |
| B/f0_horizon h=5s | static_live | 716 | 0.986 | 0.036 / 0.014 | 0.148 / 0.014 | 0.458 / 0.5 |
| B/f0_horizon h=5s | memory | 172 | 0.628 | 0.237 / 0.628 | 0.060 / 0.628 | 0.5 / 0.5 |
| B/f0_horizon h=10s | all | 981 | 0.844 | 0.126 / 0.134 | 0.063 / 0.133 | 0.865 / 0.894 |
| B/f0_horizon h=10s | moving | 93 | 0.151 | 0.586 / 0.140 | 0.677 / 0.140 | 0.969 / 0.536 |
| B/f0_horizon h=10s | static_live | 716 | 0.986 | 0.039 / 0.014 | 0.158 / 0.014 | 0.458 / 0.5 |
| B/f0_horizon h=10s | memory | 172 | 0.628 | 0.238 / 0.628 | 0.067 / 0.628 | 0.5 / 0.5 |

## I. Per-policy outcomes, nominal condition (full table for all conditions: policy_outcomes.csv)

| Env | Model | Policy | Utility | Task success | Correct abstain | Unneeded abstain | Wrong action | Decision time (s) | Graspable at action |
|---|---|---|---|---|---|---|---|---|---|
| A | InternVL | allocator | +0.487 | 0.72 | 0.03 | 0.10 | 0.15 | 10.3 | 1.000 |
| A | InternVL | allocator_probe_free | +0.536 | 0.73 | 0.03 | 0.10 | 0.14 | 8.0 | 1.000 |
| A | InternVL | allocator_tree | +0.458 | 0.70 | 0.03 | 0.10 | 0.17 | 10.1 | 1.000 |
| A | InternVL | allocator_tree_pf | +0.481 | 0.72 | 0.03 | 0.09 | 0.17 | 8.9 | 1.000 |
| A | InternVL | budget_matched_escalation | +0.168 | 0.44 | 0.02 | 0.33 | 0.21 | 9.0 | 0.997 |
| A | InternVL | fixed_look | +0.535 | 0.74 | 0.03 | 0.09 | 0.15 | 8.0 | 1.000 |
| A | InternVL | fixed_look_sample | +0.502 | 0.73 | 0.03 | 0.07 | 0.17 | 8.0 | 1.000 |
| A | InternVL | fixed_look_think | +0.356 | 0.70 | 0.01 | 0.08 | 0.21 | 13.9 | 0.986 |
| A | InternVL | fixed_none | +0.211 | 0.45 | 0.02 | 0.31 | 0.22 | 4.6 | 1.000 |
| A | InternVL | rule | +0.478 | 0.69 | 0.03 | 0.12 | 0.16 | 7.6 | 1.000 |
| A | Qwen | allocator | +0.473 | 0.71 | 0.01 | 0.13 | 0.15 | 9.2 | 1.000 |
| A | Qwen | allocator_probe_free | +0.531 | 0.69 | 0.01 | 0.19 | 0.11 | 5.4 | 1.000 |
| A | Qwen | allocator_tree | +0.463 | 0.70 | 0.01 | 0.13 | 0.16 | 8.6 | 1.000 |
| A | Qwen | allocator_tree_pf | +0.498 | 0.69 | 0.01 | 0.17 | 0.13 | 7.7 | 0.997 |
| A | Qwen | budget_matched_escalation | +0.309 | 0.52 | 0.01 | 0.33 | 0.14 | 7.0 | 1.000 |
| A | Qwen | fixed_look | +0.526 | 0.69 | 0.01 | 0.19 | 0.11 | 6.2 | 1.000 |
| A | Qwen | fixed_look_sample | +0.520 | 0.69 | 0.01 | 0.19 | 0.12 | 6.2 | 1.000 |
| A | Qwen | fixed_look_think | +0.453 | 0.73 | 0.01 | 0.08 | 0.17 | 11.9 | 0.992 |
| A | Qwen | fixed_none | +0.346 | 0.50 | 0.01 | 0.36 | 0.13 | 4.1 | 1.000 |
| A | Qwen | rule | +0.497 | 0.66 | 0.01 | 0.22 | 0.12 | 5.1 | 1.000 |
| B | InternVL | allocator | +0.309 | 0.59 | 0.00 | 0.21 | 0.20 | 8.5 | 1.000 |
| B | InternVL | allocator_probe_free | +0.422 | 0.62 | 0.00 | 0.25 | 0.13 | 6.1 | 1.000 |
| B | InternVL | allocator_tree | +0.414 | 0.66 | 0.00 | 0.21 | 0.13 | 10.8 | 1.000 |
| B | InternVL | allocator_tree_pf | +0.422 | 0.65 | 0.00 | 0.21 | 0.14 | 8.4 | 1.000 |
| B | InternVL | budget_matched_escalation | +0.091 | 0.32 | 0.00 | 0.52 | 0.16 | 7.0 | 0.994 |
| B | InternVL | fixed_look | +0.459 | 0.68 | 0.00 | 0.18 | 0.14 | 8.0 | 1.000 |
| B | InternVL | fixed_look_sample | +0.370 | 0.63 | 0.00 | 0.18 | 0.18 | 8.0 | 1.000 |
| B | InternVL | fixed_look_think | +0.312 | 0.64 | 0.00 | 0.17 | 0.19 | 14.4 | 0.983 |
| B | InternVL | fixed_none | +0.077 | 0.33 | 0.00 | 0.46 | 0.21 | 4.6 | 1.000 |
| B | InternVL | rule | +0.387 | 0.62 | 0.00 | 0.23 | 0.16 | 7.4 | 1.000 |
| B | Qwen | allocator | +0.429 | 0.62 | 0.00 | 0.27 | 0.11 | 8.7 | 0.994 |
| B | Qwen | allocator_probe_free | +0.491 | 0.61 | 0.00 | 0.32 | 0.07 | 5.3 | 1.000 |
| B | Qwen | allocator_tree | +0.427 | 0.59 | 0.00 | 0.33 | 0.08 | 9.0 | 0.994 |
| B | Qwen | allocator_tree_pf | +0.437 | 0.59 | 0.00 | 0.33 | 0.08 | 6.8 | 1.000 |
| B | Qwen | budget_matched_escalation | +0.236 | 0.41 | 0.00 | 0.49 | 0.10 | 7.5 | 1.000 |
| B | Qwen | fixed_look | +0.450 | 0.59 | 0.00 | 0.32 | 0.08 | 6.1 | 1.000 |
| B | Qwen | fixed_look_sample | +0.478 | 0.60 | 0.00 | 0.34 | 0.06 | 6.1 | 1.000 |
| B | Qwen | fixed_look_think | +0.419 | 0.67 | 0.00 | 0.19 | 0.13 | 12.0 | 1.000 |
| B | Qwen | fixed_none | +0.293 | 0.43 | 0.00 | 0.47 | 0.10 | 4.1 | 1.000 |
| B | Qwen | rule | +0.439 | 0.60 | 0.00 | 0.33 | 0.07 | 8.8 | 1.000 |
