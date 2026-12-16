---
title: "Think More or Look Again? — E4 proposal: selective action vs. always re-localize"
subtitle: "Draft for reviewer approval. 16 December 2026. Nothing has been implemented or run."
---

# 0. Summary

**Question.** Does the validity-aware allocator do better than a simple *always re-localize* rule, by acting directly on existing evidence when that evidence is genuinely safe?

**Design.**

- Five final-step policies are compared on **one shared planning trajectory per episode**: always re-localize, never re-localize, the frozen probabilistic gate, the frozen deterministic gate, and the validity-oracle gate.
- Everything before the final step (interventions, model calls, evidence) is identical across arms, so any difference is caused by the final-step decision alone.
- One condition (nominal), both environments, both models, fresh seeds 200–399.
- The final step makes no model calls, so the four extra arms cost almost nothing to run. The whole experiment is about one Kaggle session per model.

**Three things the reviewer should know before approving.**

1. **The outcome for the frozen gate is largely predictable.**
   - On seeds 80–109 the frozen probabilistic gate never acted directly at nominal: 0 of 913 final steps.
   - So on fresh seeds it will almost certainly behave identically to always re-localize, and it will fail the adaptivity criterion (§3.2).
   - The experiment's value is to establish this on untouched seeds, against an explicit always-re-localize arm, and to measure how much any gate *could* gain at all.
2. **The registered costs make re-localization almost free.**
   - A re-localization costs λt·T_RC = 0.01 × 0.5 s = **0.005** utility.
   - Acting on stale evidence swings utility by about 2 (a wrong action instead of a success).
   - Selective acting can therefore gain only (a) the 0.005 time saving on valid evidence and (b) the cases where re-localization itself fails (target not re-observed, abstention after re-localization).
   - On seeds 80–109 the oracle gate's total advantage over the primary, which behaved as always-re-localize, was **+0.015 (A) and +0.019 (B)**. That is ≈ +0.004–0.009 on static scenes, +0.04–0.05 on moving scenes, and ≈ 0 in stale-memory scenes.
   - This is an upper reference for what *any* validity estimator can add at the final step under the frozen costs.
3. **The stale-memory stratum will probably be uninformative about the gate.** In S4, S10 and B4 the allocator gathers a live view before its final step, so the final evidence is rarely a memory frame. All arms differed by ≤ 0.001 there on seeds 80–109. The stratum is still reported, together with the type of evidence actually used at the final step (memory vs. live).

These figures come from seeds 80–109 and are used **only for sample-size planning and for stating expectations**, never to tune or select a policy.

# 1. Arms

All arms use the frozen v8.5 probe-free allocator for planning (`validity_mode = prob`). The frozen artifacts (26 SHA-256-locked files), utility function, action costs, executor rules, estimators, prompts and thresholds are unchanged. The arms differ only in how the final-action step chooses among *act*, *re-localize* and *abstain*.

| Arm | Final-step rule | Implementation |
|---|---|---|
| **RC: always re-localize** | Whenever a pick with a visible tag is reached, re-localize first. The existing post-re-localization check is kept: abstain if g(pred) < ψ. | **New:** `final_gate = "always_rc"` (≈10 lines) |
| **NoRC: never re-localize** | Act on existing evidence whenever the pick clears the abstention threshold (validity treated as 1); never re-localize. | Existing `pf_final_none` (registered E3 arm) |
| **Prob: frozen probabilistic gate** | Registered Prop. 5 rule with the probabilistic validity estimate. | Existing `allocator_probe_free` (registered primary) |
| **Det: frozen deterministic gate** | The same rule with the deterministic estimate. | Existing `pf_final_det` |
| **Oracle: validity-oracle gate** (diagnostic) | The same rule with simulator-truth validity (act-now, re-localize and late). | Existing `pf_final_oracle` |

The decision- and execution-time quantities p, ψ, η and ε stay the model's own estimates in every arm.

**Why final-step-only deterministic and oracle arms, rather than whole-policy variants.** The question concerns the final gate. Whole-policy variants (`pf_validity_det`, `pf_validity_oracle`) change which evidence is gathered, which would confound the comparison. Their registered results on seeds 80–109 remain available.

**The oracle is not a strict upper bound.** It knows evidence validity but still uses the model's estimates of p, η and ε. It is reported as a diagnostic reference.

# 2. Protocol

- **Seeds.**
  - Test block: **ENV-A seeds 200–299; ENV-B seeds 200–399**, i.e. 1,300 and 1,200 episodes per model.
  - Smoke: seeds 190–192, never analysed.
  - Before any run, a seed-isolation check confirms that no rows, cache entries or frames exist for seeds ≥ 190 in the repository, the Kaggle datasets or the frame cache.
  - Seeds 80–109 are not read for anything other than this planning.
- **Condition.** Nominal only (κ = 1, registered belt speeds). Both models (Qwen3-VL-8B, InternVL3.5-8B), same seeds.
- **Execution.**
  - The primary arm runs first in each episode and makes every model call.
  - The other arms replay the same planning from the deterministic request cache (registered v8.6.1 mechanism; all four existing arms showed `wall_s` = 0 on seeds 80–109) and diverge only at the final step.
  - Re-localization frames are deterministic per (episode, camera, time) and shared through the frame cache.
- **Integrity.**
  - Same rules as E1–E3: infrastructure failures are rerun once with the same seed, otherwise dropped for every arm; no rerun is triggered by outcomes.
  - The integrity check covers expected counts, duplicates, seed range, code version, manifest hash, parse failures and fixed detector latency.
  - **Identical-evidence check:** for every episode, all five arms must share the same intervention sequence, model-call cache keys, decision frame and decision clock. Any mismatch is reported as a deviation.
- **Pre-registration.** This protocol, `scripts/e4_analysis.py` (dry-run on smoke output only) and the configs are committed and hashed **before** the first test-seed episode. The analysis is run once.

# 3. Outcomes and analysis

## 3.1 Outcomes (per arm, per environment, per model, per stratum)

- Utility (registered function)
- Task success
- Wrong-action rate (wrong object or miss)
- Abstention rate
- Re-localization rate
- Direct-action rate
- Decision time (s)
- Share of episodes with no final step

**Strata** are defined by rule from the scenario specification, fixed before the runs:

| Stratum | Rule | Families |
|---|---|---|
| **Stale memory** | `stale_top` scenario | S4, S10, B4 |
| **Moving** | Otherwise, the episode target moves (`target_speed` > 0) | — |
| **Static** | Otherwise | — |

The share of final steps whose evidence is a memory frame is also reported.

## 3.2 Adaptivity criterion (pre-specified; Prob arm and, descriptively, Det)

Among final steps with a pick and a visible tag:

- **A1 (both decisions used):** direct-action rate ≥ 10% **and** re-localization rate ≥ 10%, in that environment.
- **A2 (selective):** P(decision-time evidence valid | act) − P(valid | re-localize) > 0, with the 95% episode-cluster bootstrap interval excluding 0.
- **Also reported:**
  - the 2 × 2 table of decision (act / re-localize) × decision-time validity;
  - the precision of direct action, P(valid | act);
  - wasted re-localizations, P(valid | re-localize).

The gate is called *adaptive* only if A1 and A2 both hold. A policy that always re-localizes fails A1 by definition.

## 3.3 Tests

- **Unit and method.**
  - The unit is the episode (environment, family, seed).
  - The two models are averaged within episode, as registered.
  - Paired t-intervals are used, with a 10,000-replicate paired bootstrap as a check.
  - Each environment is analysed separately; there is no pooled test.
- **Confirmatory, per environment.** Holm over 2 tests, one-sided α = 0.025:
  - **C1:** Prob − RC > 0. Does the estimator add value over always re-localizing?
  - **C2:** Oracle − RC > 0. Is there anything to gain from final-step selectivity at all?
- **Secondary, per environment.** Holm over 4 tests, two-sided α = 0.05:
  - Det − RC
  - NoRC − RC
  - Prob − Det
  - Prob vs RC equivalence at ±δ (TOST)
- **Margin.** δ = **0.01 utility**: the time cost of two re-localizations, or 0.5 percentage points of wrong actions. It is fixed from the cost structure, not from data. Non-significance is never read as equivalence; only the TOST supports "no meaningful difference".
- **Descriptive only (no tests):**
  - capture ratio (Prob − RC) / (Oracle − RC), with bootstrap interval, reported only if C2 holds;
  - all outcomes by stratum and by model;
  - stratum-level paired differences with 95% intervals.
- **Offline cost sensitivity (descriptive; no extra runs, frozen policies unchanged).**
  - Because RC and NoRC record the outcome of both branches for every episode, and the gate's inputs (p, ψ, η, ε, r_now, r_rc, r_late under prob, det and oracle) are logged, we can recompute what each gate would have chosen if re-localization cost more.
  - Re-localization cost values: λt·T_RC ∈ {0.005 (registered), 0.02, 0.05, 0.10}.
  - Planning is held fixed. This analysis is not used for any claim about the registered costs.

# 4. Sample size and power

Planning SDs of the per-episode paired difference come from seeds 80–109 (final-step arms; models averaged):

- Oracle vs. primary: 0.10 (A), 0.12 (B).
- Det vs. primary: 0.20 (A), 0.37 (B).
- Moving stratum: about 0.19.

| Scenario for the Prob − RC difference | Paired SD | 95% half-width, A (n = 1,300) | 95% half-width, B (n = 1,200) | Power, superiority at Δ = 0.02 (A / B) | Power, TOST at ±0.01, true 0 (A / B) |
|---|---|---|---|---|---|
| Frozen gate behaves as always-RC (expected) | ≈ 0.01 | 0.0005 | 0.0006 | 1.00 / 1.00 | 1.00 / 1.00 |
| Selective like the oracle | 0.11 | 0.006 | 0.006 | 1.00 / 1.00 | 0.81 / 0.77 |
| Selective like the deterministic gate | 0.20 / 0.37 | 0.011 | 0.021 | 0.95 / 0.47 | 0.00 / 0.00 |

- **C2 (oracle headroom).** At the planning effect sizes (+0.015 A, +0.019 B), power is ≥ 0.99 in both environments.
- **Moving stratum.** About 300 (A) and 400 (B) episodes give a 95% half-width of about 0.02, and power ≥ 0.95 for a stratum headroom of 0.04.
- **Minimal option.** ENV-A 60 seeds (780 episodes) and ENV-B 100 seeds (600 episodes), at about 60% of the runtime. C1 and C2 keep power ≥ 0.92 under the expected and oracle-like scenarios. TOST power drops to 0.44 (A) and 0.21 (B) if the gate turns out oracle-like selective.

Recommendation: the full block. The extra runtime is about 1–2 hours per model.

# 5. Code modifications (v8.7.0)

1. **`tol/env.py`.**
   - New context field `final_gate: None | "always_rc"`. When set, the final step chooses re-localize whenever a pick with a visible tag is reached; the post-re-localization check is unchanged. With `None`, every existing path is untouched.
   - **Logging only** (never read by any policy): at each final step, log the gate inputs (p, ψ, η, ε, r_now, r_rc and r_late under prob and det), the option utilities, the chosen option and whether the frame is a memory frame. Oracle values for the same quantities are computed after the episode's last decision, in `_log_validity`; the leakage rule is unchanged.
2. **`tol/pipeline.py`.**
   - New stage `e4` that runs only the five arms (primary first), nominal, on the E4 seed block. It does no κ re-selection, fitting or selection, and verifies the frozen manifest exactly as `stage_confirm` does.
3. **`configs/e4/{A,B}_nominal.yaml`, smoke configs, `kaggle_run/plan_e4.yaml`.** Same notebook, new plan file.
4. **`scripts/e4_analysis.py`** (pre-registered) and an extended **`scripts/integrity_check.py`** (new seed range, identical-evidence check).
5. **Tests.**
   - With `final_gate = None`, outputs on smoke seeds 110–112 are bit-identical to the v8.6.4 smoke JSONL.
   - The always-RC arm never acts directly.
   - The leakage test passes.
   - The identical-evidence check holds on smoke.
6. **Protocol.** `protocol/E4_PROTOCOL.md` (this document, finalized) plus a v8.7.0 manifest that re-verifies the 26 frozen artifacts unchanged.

Estimated effort: about one day, including tests and the smoke check.

# 6. Runtime

| | Qwen3-VL-8B | InternVL3.5-8B |
|---|---|---|
| Model calls per episode (primary planning; arms hit the cache) | ≈ 0.85 | ≈ 0.85 |
| Elapsed per episode, all five arms (render, detector, calls) | ≈ 2–4 s | ≈ 5–9 s |
| Test block (2,500 episodes) | **≈ 2–3 h** | **≈ 4–6 h** |
| Smoke (3 seeds × 19 families) plus regression check | ≈ 15 min | ≈ 25 min |

That is one Kaggle session per model, run sequentially on the single account, with about 9 h of GPU in total. The estimates scale from the E1–E3 full runs (Qwen: 40,890 calls in about 7 h). The smoke run will confirm them before the test block starts.

# 7. What each outcome permits us to claim (per environment)

| Result | Permitted claim |
|---|---|
| **C2 fails and the Oracle − RC upper limit is < δ** | Under the registered costs, *no* validity estimator can add meaningful value at the final step. Conservative re-localization is near-optimal. The E3 contribution should be stated as "re-localize before the final grasp", not as validity estimation. |
| **C2 holds; C1 fails; adaptivity fails** (expected for the frozen gate) | Selective action has measurable value (reported by stratum, likely concentrated in moving scenes), but the frozen estimator does not capture it: it behaves as always re-localize. No adaptive-estimation claim. The headroom can be reported as a limitation or future work. |
| **C1 holds and A1 + A2 hold** | The validity-aware gate adds measurable value over always re-localizing by acting selectively on safe evidence. This would be an adaptive-estimation claim, specific to that environment, with the capture ratio stated. |
| **C1 holds but adaptivity fails** (e.g. the gain comes through abstentions) | There is a benefit over always re-localizing, but not through selective direct action. Describe the mechanism; no adaptive-estimation claim. |
| **Prob − RC significantly negative** (secondary) | The estimator is harmful relative to always re-localizing; recommend always re-localize. |
| **TOST within ±0.01** | The frozen gate is practically equivalent to always re-localizing at the registered costs. |
| **Interval spans ±δ, no test significant** | Inconclusive. No claim in either direction; not equivalence. |
| **Det − RC negative** (secondary; expected in ENV-B) | Confident deterministic validity is harmful: it acts on stale moving targets. This supports the audit's explanation of the E3 prob-vs-det result. |

Results that differ between the two environments are reported as environment-specific. Results that differ between the two models are reported per model, with no pooled claim.

# 8. Optional, separately evaluated modification (not recommended by default)

The frozen gate cannot be selective at nominal, so the only route to a positive C1 is a modified estimator. If the reviewer wants that question answered, the minimal version is:

- **M: development-seed recalibration of the act-now probability.**
  - A monotone isotonic map from `pred_prob` to P(valid), fitted on act-now questions from the **development seeds** (A 40–79, B 30–69).
  - This needs one extra primary-allocator run per model on those seeds (≈ 1–2 h per model).
  - The map is frozen and hashed before the test block and evaluated as a **sixth arm** in a separate secondary family (M − RC, M − Prob), never pooled with C1.
- **Expected value is low.**
  - Recalibration does not change ranking, and in ENV-B the estimate is nearly constant (AUROC 0.51 on seeds 80–109), so M can be selective essentially only in ENV-A.
  - Its ceiling is the oracle headroom (≈ 0.015).
  - A positive M result would be a new-method result needing its own validation, which widens the campaign.

# 9. Decisions requested from the reviewer

1. Approve the five-arm design with the final-step-only deterministic and oracle arms (§1).
2. Approve the seed block (A 200–299, B 200–399) or choose the minimal option (§4).
3. Approve δ = 0.01 and the adaptivity thresholds (10% / 10%, A2).
4. Include or exclude the offline cost-sensitivity analysis (descriptive, §3.3).
5. Include or exclude option M (§8).

No manuscript changes will be made, and no test seeds will be touched, until these decisions are made and the protocol is committed.
