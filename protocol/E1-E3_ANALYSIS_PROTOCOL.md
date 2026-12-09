# E1–E3 analysis protocol (pre-registered, code v8.6)

Committed before any episode on test seeds 80–109 was run. The analysis is `scripts/e123_analysis.py` at this commit, run once after all runs. Any later change is recorded as a deviation with its commit.

## Design
- Frozen v8.5 policies and estimators. SHA-256 of 26 artifacts in `protocol/frozen_v85_manifest.json`; the `confirm` stage refuses to run on a mismatch.
- Seeds 80–109: 30 per family, per environment, per model.
  - ENV-A: 13 families, 390 episodes per model.
  - ENV-B: 6 families, 180 episodes per model.
  - Seeds 110–112 are smoke tests only, never analysed.
- Models: Qwen3-VL-8B-Instruct and InternVL3.5-8B, same seeds, prompts and configurations.
- Weights: λ_w = 1, λ_t = 0.01 /s, λ_c = 0. Full final-action step for every policy.

## Conditions (configs/e123/, selected by configuration only)

| Condition | Change | Families | E3 variants |
|---|---|---|---|
| nominal (E2, E3) | none | all | yes |
| speed1.5, speed2 | belt speeds ×1.5, ×2 | moving: S5, S5-D, S5-S, S9; B5, B9 | yes (secondary) |
| kappa1.5, kappa2 | model latency ×κ | all | no |
| combined | speed ×1.5 and κ = 1.5 | moving | no |

- **Speed ×3** was excluded before any run. Only 28–52% of moving targets are still on the table at the 95th-percentile decision time.
- **Speed ×2 validity criterion:** ≥ 95% of moving targets on the table when the fastest policy acts. Measured on seeds 110–139: 100% in both environments.
- **Memory-age shift:** dropped from this sprint. As coded, the target is always moved. The proposed relocation constant (60 s) has no empirical basis, and validating one would delay E1–E3. It is stated as a limitation.

## Latency: baseline fairness
The allocator is told κ; its latency samples are scaled by κ. The baselines receive the same information, without any change to their learned structure:
- **Decision trees (probe-based and probe-free):** the predicted utility of intervention a is lowered by λ_t (κ − 1) E[latency_a], using the same calibration latency samples.
- **Best fixed configuration and perception rule:** re-selected under κ on the validation block (seeds 40–49 ENV-A, 30–39 ENV-B; `kselect` stage), never on test seeds.

The primary latency comparison is the declared allocator against these latency-aware baselines. Two secondary comparisons:
- **Information-conditioned:** the declared allocator against the unadjusted baselines. Never read as algorithmic superiority.
- **Uninformed:** the undeclared allocator against the unadjusted baselines.

## Unit, pairing, effect size, intervals, tests
- **Primary endpoint:** realised utility per episode.
- **Unit:** the episode (environment, family, seed).
  - Policies are compared on the same episode.
  - The two models' paired differences are averaged within an episode.
  - Per-model results are reported beside the pooled one.
- **Effect size:** the mean paired difference in utility units, with its 95% t-interval and d_z.
- **Sensitivity check:** an episode bootstrap (10,000 resamples). If it disagrees with the t-interval, the more conservative verdict is reported.
- **Tests:**
  - One-sided paired t at α = 0.025: non-inferiority H0 Δ ≤ −m; superiority H0 Δ ≤ 0.
  - Two-sided at α = 0.05 where stated.
- **Environments:** primary tests are per environment. The pooled result weights the environments equally, (Δ_A + Δ_B)/2; it is supplementary, with an interval only, no test and no claim. Any disagreement between the environments is reported.
- **Margins:** 0.10 (registered, A10) and a secondary 0.05. A non-significant superiority test is never read as equivalence.

## Multiplicity: five disjoint families (72 tests)

| Family | Tests | Comparisons | Correction |
|---|---|---|---|
| F1 E2 primary | 2 | non-inferiority at 0.10 vs best fixed, ENV-A and ENV-B | each at α; intersection–union for "both environments" |
| F2 E2 secondary | 12 | per environment: non-inferiority at 0.05 vs best fixed; superiority vs best fixed, perception rule, probe-free tree, probe-based tree, budget-matched escalation | Holm over 12 |
| F3 E1 primary | 16 | per environment, each of speed1.5, speed2, kappa1.5, kappa2: superiority vs best fixed and vs probe-free tree (latency-aware versions under κ) | Holm over 16 |
| F4 E1 secondary | 36 | per environment and shift: vs probe-based tree and rule (latency-aware under κ), 16; under κ: undeclared vs unadjusted best fixed and probe-free tree, 8; information-conditioned declared vs unadjusted, 8; combined vs best fixed and probe-free tree, 4 | Holm over 36 |
| F5 E3 | 6 | per environment: Brier score of probabilistic vs deterministic validity (two-sided); utility of probabilistic validity vs validity removed (one-sided); utility of probabilistic vs deterministic validity (two-sided) | Holm over 6 (two-sided p scaled to the one-sided α) |

Reported with intervals only, no tests:
- the oracle-validity headroom;
- the change from nominal to shifted per policy;
- E3 under the speed shifts;
- per-model and pooled results;
- the E3-A estimator metrics (Brier, log loss, ECE with 10 bins, AUROC), overall and for moving and memory decisions.

## Claims and the tests they need
| Claim | Needs |
|---|---|
| Non-inferior to the best fixed configuration in environment X | F1 for X |
| Non-inferior in both environments | F1 for A and B |
| Advantage under shift S in environment X | both F3 tests for (X, S) after Holm; named exactly, no general robustness claim |
| Under latency, any advantage | stated as "with matched latency information"; the information-conditioned result is never stated as superiority |
| Accounting for validity improves decisions in X | F5 "prob vs validity removed" for X |
| Probabilistic validity better than deterministic in X | F5 Brier lower, or F5 utility higher, for X |
| A claim covering both environments | the test passes in each environment; a positive pooled result alone never suffices |

## Failed runs and missing episodes
- A model reply that cannot be parsed is an abstention by the model, not missing data.
- An infrastructure failure is rerun once with the same seed. If the episode is still missing, it is dropped for every policy in that comparison (complete pairs only).
- More than 5% missing for any condition and model means the condition is reported as incomplete, with no verdict.
- There is no interim look at outcomes.

## Oracle and information boundary
Simulator truth is read only by the simulator and perception layer, test-only sensor stand-ins, the post-decision loggers, and the oracle validity mode (`tol/oracle.py`). `tests/test_leakage.py` enforces this in four ways:
- a static import check;
- an attribute-read audit;
- target-swap invariance of every non-oracle policy, with the model's answers replayed through a backend that receives no truth;
- oracle and logger isolation.
