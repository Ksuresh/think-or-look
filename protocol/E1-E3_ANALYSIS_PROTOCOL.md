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

---

# Amendment v8.6.1 (9 Dec 2026, before the smoke test and before any run on seeds 80–109)

Made in response to the reviewer's clarification requests. No frozen allocator, estimator, prompt, utility weight, selection threshold, baseline or registered test was changed. Each item is infrastructure, logging or a pre-run rule, and each is tested.

## 1. Shift validity (replaces the "fastest policy" criterion)
The v8.6 criterion used one reference time, the fastest policy's maximum decision time, and checked only that the target was still on the table. That was insufficient. `scripts/check_shift_validity.py` now does the following for every compared policy:
- **Policies covered:** the probe-free allocator, the probe-based allocator, both trees, budget-matched escalation, every fixed configuration and every perception-rule variant.
- **Conditions covered:** every condition and environment.
- **Measures:** whether the target is *present*, *reachable* and *graspable*.
- **Decision times:** the policy's own p50, p90, p95 and maximum decision time, per model.
- **Data used:** decision times come from the v8.5 nominal runs on already-used seeds (ENV-A 40–79, ENV-B 30–69), with model-call latency scaled by κ. Geometry comes from seeds 110–169. No test seed is read.

Definitions:
- **Present:** the target's centre is on the table.
- **Reachable:** the target's whole footprint is on the table, which is the scripted executor's workspace.
- **Graspable:** reachable, and a pick at the target's true position at that time succeeds under the executor.

**F3 eligibility gate (withdrawn in v8.6.2; see below).** An E1 primary comparison (allocator vs comparator, environment, shift) is confirmatory only if, for each model, both policies have ≥ 95% of moving targets graspable at their own median decision time. Otherwise it is reported with intervals only, outside the Holm family.
- Under κ the comparator is the one re-selected on validation; the gate is applied by `scripts/e123_analysis.py` from `protocol/shift_validity.json`.
- Target loss at longer decision times is the time cost the study measures, and it occurs at nominal speed too. It is therefore disclosed in full (p50/p90/p95/max per policy), not used to exclude conditions.

**Timing decomposition (descriptive).** Every episode logs whether the target was still graspable at the moment the policy acted (`target_graspable_exec`, written by a post-decision logger). For each comparison, the difference in this rate is reported beside the utility difference, so an advantage that comes from acting sooner is named as such.

## 2. Executor workspace
`tol.world.execute` now refuses a pick on an object outside the workspace (outcome `out_of_reach`). Before v8.6.1 a belt object that had slid off the table could still be grasped: 5 of 8,519 successes in the v8.5 ENV-A moving families, none in ENV-B. No static target starts outside the workspace (tested, seeds 0–119).

## 3. E3-A calibration populations
1. **act_now (conditional, registered F5 Brier test unchanged).** One question for every final step the primary allocator reached with a pick of a visible tag, logged whatever the final choice (act, abstain, re-localize). Episodes where the model abstained, or named no visible tag, contribute none. Calibration on this population is described as conditional on these assessments, and the eligible fraction is reported per family.
2. **f0_horizon (unconditional, descriptive).** Every tag of the initial decision frame, at 2, 5 and 10 s. Every episode contributes, independent of the intervention later chosen.

Strata, pre-specified for both populations and both environments:
- **moving:** the questioned tag's estimated speed is above 2 mm/s, live frame;
- **static live:** live frame, below that speed;
- **memory:** memory frame.

## 4. E3: separating validity estimation from the interventions it causes
Model answers are a deterministic function of the request: the cache key and the sampling seed both depend on the episode, configuration, image content and repeat index. Any request two variants share therefore returns the same answer from the cache. A variant that chooses a different intervention sees different images and makes new calls; those are fresh calls, cached thereafter.

New variants `pf_final_{none,det,oracle}` plan with probabilistic validity and use mode X only in the final-action step. They gather exactly the primary allocator's evidence (tested: identical intervention sequences, so every call is a cache hit). Per mode X, the following are reported with intervals only (no new tests):
- **total** = U(prob) − U(X), the registered F5 comparisons for none and det;
- **final-step effect** = U(prob) − U(final-only X), identical evidence;
- **selection effect** = total − final-step;
- **same evidence:** the fraction of episodes with identical evidence.

## 5. Oracle smoke criteria (replaces "the oracle never beats truth")
Oracle validity is now defined by the executor's own landing rule: the grasp lands on the tagged object (nearest object, within tolerance, inside the workspace). All three criteria must hold on every smoke run:
- **O1 executor agreement:** for every executed pick whose grasp tag denotes the target, success holds if and only if oracle validity = 1. 100% agreement required.
- **O2 mode plumbing:** for every final-step act-now question, the validity value the policy used equals its declared mode's value exactly: prob → probabilistic estimate; det → deterministic; none → 1; oracle → simulator truth.
- **O3 no leakage:** no non-oracle policy's final step used the oracle mode. The six leakage tests pass at the smoke commit. Non-oracle policies give identical results whether or not the oracle variants run in the same session (tested).

## 6. Smoke report
`scripts/smoke_report.py` produces:
- completion per stage, condition, environment and model;
- parse-failure and infrastructure-failure rates;
- measured seconds per episode and projected session hours;
- the frozen-hash check;
- test-seed isolation;
- O1–O3;
- the commits since `9a67004`.

Pass criteria:
- **C1:** every stage and condition complete;
- **C2:** parse failures ≤ 5% of model calls per condition and model, and no infrastructure failure unresolved after one resume;
- **C4:** all 26 hashes match;
- **C5:** zero rows, cache entries or frames from seeds 80–109;
- **O1–O3** as above.

---

# Amendment v8.6.2 (9 Dec 2026, reviewer decision; before the smoke test and before any run on seeds 80–109)

This is a correction to the eligibility and reporting rule only. No allocator, estimator, prompt, utility weight, baseline or registered test was changed.

1. **The F3 eligibility gate is withdrawn.** All 16 pre-specified E1 primary comparisons are confirmatory, with Holm over the complete F3 family. The policy-specific graspability at p50, p90, p95 and maximum decision time (`protocol/shift_validity.json`) is reported as descriptive results. The 95% value is shown as a descriptive reference beside each F3 result and never decides whether a comparison is confirmatory.
2. **Per-policy outcomes.** For every policy, environment, condition and model, the following are reported side by side:
   - utility;
   - task success (pick completed);
   - correct abstention (abstain episode);
   - unneeded abstention (pick episode; safe, task not done);
   - wrong action (including `out_of_reach` and `miss`);
   - decision time;
   - target graspability at action time (`policy_outcomes`).
3. **Decomposition of utility differences.** For every F1/F2 (nominal) and F3 comparison, per model, each episode is classified by what differed between the two policies:
   - **timing:** the target was graspable at action time for one policy and not the other, with the same interventions;
   - **selection:** different interventions, same graspability;
   - **both;**
   - **neither.**

   Each category's share of episodes and its contribution to the mean utility difference are reported; the contributions sum to the mean. Mean differences in decision time and in the graspable-at-action rate are reported alongside. These are associations, not causal effects (`difference_decomposition`).
4. **ENV-B emphasis.** The ENV-B speed ×2 and κ = 2 comparisons against the best fixed configuration are reported with particular attention to the comparator's loss of graspability (`envb_best_fixed_focus`). This covers, per model:
   - the graspable-at-action rate under the shift and at nominal speed;
   - the `out_of_reach` rate;
   - utility split by whether the target was still graspable when each policy acted.
5. **Scoring verified (tested in `tests/test_v861.py`).**
   - A target that left the workspace before a pick is a task failure with the wrong-action penalty: outcome `out_of_reach`, utility −λ_w − λ_t·t.
   - A pick at a stale position after the target has moved is a task failure with the penalty (`miss`).
   - Abstaining on a pick episode is a task failure without the penalty (`unneeded_abstain`, utility −λ_t·t).
   - Only a correct abstention on an abstain episode earns credit, and it is reported separately from task success.

---

# Infrastructure change v8.6.3 (10 Dec 2026, after the Qwen smoke test, before any run on seeds 80–109)
**Performance only; outputs identical.** The Qwen smoke test showed that 73–89% of session time in the conditions with E3 variants went to `pf_validity_oracle`, a policy that makes no model calls. The cause was the oracle's landing check: it ran one Python loop per candidate time, roughly 8,000 calls of 520 delays each per plan, and that CPU-bound work held the GIL against the other worker threads. `tol.oracle.lands_many` computes the same rule for all times in one array operation.
- **Exact equality:** `tests/test_v861.py::test_lands_many_equals_lands_on` compares the old and new checks in every family, at speed ×1 and ×2, for every object as the tagged object, with grasps at and near every object (jittered across tolerance boundaries) at 121 times.
- **Identical outputs:** a mock nominal run with E3 variants, using the old and the new code, gives identical rows (utility, outcome, decision time, evidence, final choice, validity logs).
- **Speed:** each call is 45× faster.
- **Runtime:** the Qwen full-run projection drops from 35.7 h to about 8.4 h, before server start-up and retries.
- **Tests:** 210 pass; frozen hashes unchanged.

---

# Infrastructure correction v8.6.4 (10 Dec 2026, reviewer verification request; before any run on seeds 80–109)
**Finding.** The reviewer asked whether reduced CPU contention could change timing and therefore physical outcomes. An audit of every increment to the simulated clock found that:
- model-call latency comes from the fitted latency model (prompt and completion tokens × κ), never from wall time;
- the fallback to measured time never fired: all 4,383 cached smoke calls carry token counts;
- looks and re-localizations add fixed constants;
- **the detector's latency, however, was its measured wall time and was added to the clock.** That is load-dependent.

Per-episode detector seconds in ENV-A, as median / p90:

| Run | Median | p90 |
|---|---|---|
| v8.5 | 0.26 s | 1.75 s |
| InternVL smoke, v8.6.3 | 1.52 s | 2.58 s |
| Qwen smoke, v8.6.2 (CPU saturated) | 4.62 s | 18.4 s |

All policies in an episode share one cached detector time, so paired comparisons were unaffected. Absolute timing, however, and with it moving-target graspability, depended on machine load.

**Correction.** The simulated detector latency is fixed at the v8.5 median from the frozen ledgers (validation and test, both models; `protocol/detector_latency.json`):
- ENV-A: 0.247 s, from 1,040 episodes;
- ENV-B: 0.267 s, from 480 episodes.

The measured wall time is logged as `detector_wall_s` for disclosure only. The simulated clock is now fully load-independent:
- fixed detector latency;
- latency-model call times;
- fixed look and re-localization times.

`tests/test_v861.py::test_simulated_clock_independent_of_detector_wall_time` verifies this: every confirm policy, E3 variants included, gives identical decisions, times and outcomes whether the measured detector time is 0.05 s or 25 s.

No frozen allocator, estimator, prompt, utility weight, threshold, baseline or registered test is changed. The frozen policies were calibrated with measured detector times whose median this value equals.

**Verification (reviewer request).** A smoke run on the final code for both models, seeds 110–112 (outcomes not analysed). It is compared with the earlier smoke runs by `scripts/verify_vs_smoke.py`:
- decision-time distributions and graspability at action time, per policy, before and after;
- the part of the change explained by the detector correction;
- κ re-selection before and after;
- the integrity checks below, which must hold for every row.

Integrity checks:
- **V1:** utility recomputes exactly from the row's own fields.
- **V2:** decision time equals the sum of the simulated time components.
- **V3:** detector time equals the fixed value in every row.

**C3 defined.** C3 is runtime feasibility: for each model, the projected full-run session hours (with a 15% retry allowance) must fit one account's weekly Kaggle quota (30 h). Each model runs on its own account.

---

# Simulation timing-model amendment (v8.6.4; approved by the reviewer, 15 Dec 2026)
This entry formally records the v8.6.4 infrastructure correction above as an amendment to the simulation timing model.

**Timing model, for the methodology.** The simulated decision clock of every episode is the sum of these components, and nothing else:

1. **Front-end time:** 0.5 s.
2. **Detector latency:** fixed at **0.247 s (ENV-A)** and **0.267 s (ENV-B)**. These are the medians of the per-episode detector times recorded in the frozen v8.5 validation and test ledgers, both models (`protocol/detector_latency.json`; 1,040 and 480 episodes).
3. **Model-call latencies:** predicted by the frozen fitted latency model from prompt and completion tokens, multiplied by κ under the latency shifts.
4. **Fixed costs:** fixed look and re-localization costs.

No measured wall time enters the simulated clock.

**What was there before.** Before v8.6.4, item 2 was the detector's measured wall time, which depended on machine load. ENV-A median / p90 per episode: v8.5 0.26 / 1.75 s; smoke runs 1.52 / 2.58 s and 4.62 / 18.4 s.

**Disclosure.** The measured detector wall time of every episode is preserved in each result row as `ledger.detector_wall_s`. It is reported descriptively.

**Verification on v8.6.4, seeds 110–112, both models:**
- C1–C5, O1–O3 and V1–V3 pass;
- all 26 frozen hashes match;
- no test seed was accessed.

Reports are in `protocol/smoke/verify_v864/` and `protocol/smoke/VERIFICATION_NOTE_v864.md`.

**Execution (reviewer, 15 Dec):** full E1–E3 runs on seeds 80–109 with code commit `25f070e`, Qwen first. InternVL proceeds after its v8.6.4 verification, which passed on 14 Dec. Test outcomes are not inspected during execution. Infrastructure failures and reruns are documented. `scripts/e123_analysis.py` is run once, after completeness and seed-isolation checks on both models.
