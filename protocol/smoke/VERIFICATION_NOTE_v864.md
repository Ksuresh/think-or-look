---
title: "Think More or Look Again? — verification on the final code (v8.6.4) and C3"
date: "14 December 2026"
---

This note responds to the two verification requests of 10 December. Smoke seeds 110–112 only; no outcomes were analysed; no test-seed (80–109) episode has been run.

# 1. What the timing audit found, and the correction (v8.6.4, commit `25f070e`)

Your concern was that reduced CPU contention could change wall-clock timing and therefore physical outcomes. We audited every input to the simulated clock:

- **Model calls:** fitted latency model (tokens × κ), not wall time. The fallback to measured time never fired; all 4,383 cached calls carry token counts.
- **Look and re-localization:** fixed constants.
- **Detector: measured wall time.** This was load-dependent.

ENV-A median / p90 of detector seconds per episode:

| Run | Median | p90 |
|---|---|---|
| v8.5 | 0.26 s | 1.75 s |
| InternVL, v8.6.3 | 1.52 s | 2.58 s |
| Qwen, v8.6.2 (CPU saturated) | 4.62 s | 18.4 s |

All policies in an episode shared one value, so paired comparisons were not biased. Absolute timing and moving-target graspability, however, depended on machine load.

The simulated detector latency is now fixed at the v8.5 median from the frozen ledgers: 0.247 s in ENV-A and 0.267 s in ENV-B. The measured value is logged for disclosure only, and the simulated clock no longer depends on load. A test confirms that every confirm policy gives identical decisions, times and outcomes whether the measured detector time is 0.05 s or 25 s.

No frozen allocator, estimator, prompt, utility weight, threshold, baseline or registered test was changed. 211 tests pass, and all 26 frozen hashes match.

# 2. Qwen verification on v8.6.4 (seeds 110–112)

The run covered all 12 jobs (6 conditions × 2 environments) on code v8.6.4, verified from each run's metadata. All smoke criteria pass:

| Criterion | Result |
|---|---|
| C1 completion | all stages and conditions complete, both environments |
| C2 failures | 0 parse failures in 14,097 calls; 0 infrastructure failures |
| C3 runtime | 6.1 h measured; 7.0 h with 15% retries (≤ 30 h) |
| C4 frozen hashes | 26/26 match; every run recorded the same manifest |
| C5 isolation | no row, cache entry or frame from seeds 80–109 |
| O1 executor agreement | 0 disagreements in 2,473 executed picks |
| O2 mode plumbing | 0 mismatches in 2,996 questions |
| O3 no oracle leakage | 0 |
| V1 utility recomputes exactly from each row's fields | 0 failures (every row) |
| V2 decision time = sum of simulated components only | 0 failures (every row) |
| V3 detector time = fixed value in every row | 0 failures |

**Decision time and graspability.** Before is the v8.6.2 smoke run; after is v8.6.4. Times are the median / p90 of decision time; graspability is the rate at action time on pick episodes.

| ENV-A condition | Primary allocator: time | Graspable | Probe-free tree: time | Graspable |
|---|---|---|---|---|
| nominal | 10.1 / 24.1 → 6.2 / 6.3 s | 0.97 → 1.00 | 12.4 / 25.7 → 6.2 / 12.0 s | 0.97 → 1.00 |
| speed ×2 | 12.5 / 24.2 → 6.2 / 6.3 s | 0.83 → 1.00 | 17.2 / 24.3 → 6.3 / 12.0 s | 0.75 → 0.83 |
| κ = 2 | 13.1 / 27.1 → 9.2 / 9.3 s | 0.97 → 1.00 | 18.5 / 33.3 → 9.2 / 20.8 s | 0.91 → 0.94 |

ENV-B shows the same pattern with smaller shifts: its v8.6.2 detector inflation was smaller (median +0.3 s).

The changes go in the direction and have the size expected from removing the load-inflated detector time:
- **ENV-A:** the median detector excess in the old run was 4.4–6.3 s.
- **The long tails disappear:** the old p90 times of 24–33 s came from CPU contention.
- **Fixed configurations:** their times now vary only through the latency model.

Per-policy tables for every condition are in `protocol/smoke/verify_v864/`. The same smoke-seed data had been run before under the contaminated timing, so these differences describe the correction itself, not experimental results.

**κ re-selection (validation seeds).** The best fixed configuration is unchanged in all six κ conditions. The re-selected perception-rule thresholds changed in three of them:

| Condition | Rule before | Rule after |
|---|---|---|
| ENV-A κ = 2 | 1.0 | 2.0 |
| ENV-B κ = 1.5 | look | look + sample |
| ENV-B κ = 2 | look | look + sample |

This is expected, because the rule's validation utilities include decision time. The procedure is the frozen one; only its timing input is now load-free.

**Runtime.**

| Condition | v8.6.2 session | v8.6.4 session |
|---|---|---|
| ENV-A nominal | 106.7 min | 9.5 min |
| ENV-A speed ×2 | 34.3 min | 3.2 min |
| ENV-B nominal | 16.6 min | 3.1 min |

The projected Qwen full run is 6.1 h, 7.0 h with retries: one Kaggle session.

# 3. C3

C3 is runtime feasibility: for each model, the projected full-run session hours with a 15% retry allowance must fit one account's weekly Kaggle GPU quota (30 h). Each model runs on its own account.

| Model | Projection with retries | Basis | Result |
|---|---|---|---|
| Qwen | 7.0 h | measured on v8.6.4 | pass |
| InternVL | 10.4 h | measured on v8.6.3 (re-measured on v8.6.4) | pass |

C3 was evaluated at the smoke stage but left out of the first report. The revised smoke report now states it.

# 4. InternVL on the final code

The detector correction changes timing for both models, so InternVL also gets a verification smoke on v8.6.4, with the same checks and comparison. Its result will be reported before its full run starts.

# 5. Next

Full E1–E3 runs on seeds 80–109 with commit `25f070e` (v8.6.4): Qwen on one Kaggle account, InternVL on another, using `plan_e123.yaml`. Then `scripts/e123_analysis.py` is run once, and the results package is returned (raw JSONL, configurations, analysis outputs, confidence intervals, model-specific results, hypothesis-level interpretation) before any manuscript change.
