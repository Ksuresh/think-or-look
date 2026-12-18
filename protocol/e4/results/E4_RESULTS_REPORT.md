---
title: "Think More or Look Again? — E4 results: final-step gate vs. always re-localize"
subtitle: "Registered protocol v8.7.0 (registration 1f7c859). Seeds ENV-A 200–299, ENV-B 200–399; Qwen3-VL-8B and InternVL3.5-8B. Single registered analysis. 18 December 2026."
---

**Scope.** All five arms share the upstream planning of the frozen probabilistic allocator. Every statement below concerns the **final-step gate only, under that upstream planning**. None of it is an end-to-end comparison with an independently operating always-re-localize policy. The validity-oracle arm is a **diagnostic** that keeps the model's other estimates; it is not a strict upper bound.

# 1. Answer to the registered question

**The frozen probabilistic final-step gate adds no meaningful value over always re-localizing, and it is not adaptive.**

- It **never acted directly** on existing evidence: 0 of 2,186 final steps in ENV-A and 0 of 1,746 in ENV-B, for both models. It fails A1 in both environments and for both models.
- **Qwen:** the gate was identical to always re-localize in every episode of both environments.
- **InternVL:** it differed in 22 of 2,500 episodes, by abstaining immediately where always-re-localize first re-localized and then abstained with the same outcome (Table M).
- **TOST (registered, ±0.01): practical equivalence to always re-localize holds in both environments.** ENV-A 90% CI [+0.00003, +0.00005]; ENV-B [−0.000001, +0.000006]. Both are Holm-adjusted p < 1e-12.
- **C1 is rejected in ENV-A** (Prob − RC = +0.00004 [+0.00002, +0.00006], Holm p = 2.1e-06) and **not rejected in ENV-B** (Holm p = 0.159).
  - The ENV-A rejection is a statistically detectable but practically negligible effect, 0.4% of the 0.01 margin.
  - Its entire source is 21 InternVL abstentions in the stale-memory families S4 (17) and S10 (4). In each, Prob abstained at the decision point, saving the 0.005 re-localization cost of an abstention that always-re-localize also made.
  - Under protocol §6 this is the case *"C1 holds but adaptivity fails"*: a benefit that does not come from selective direct action, so **no adaptive-estimation claim** is permitted.

**Selectivity does have measurable value at the final step, according to the validity-oracle diagnostic (C2 rejected in both environments), but it is small.**

- Oracle − RC: **+0.0116** [+0.0073, +0.0159] in ENV-A and **+0.0224** [+0.0163, +0.0285] in ENV-B.
- The value is concentrated in **moving** scenes (+0.029 A, +0.049 B) and, in ENV-B, in **stale-memory** scenes (+0.025). In static scenes it is at most about the cost of one re-localization (+0.007 A, +0.003 B).
- The frozen gate realizes almost none of it: capture ratio 0.35% [0.19%, 0.61%] in ENV-A and 0.01% [0, 0.03%] in ENV-B.

**The deterministic gate is adaptive, but it is worse than always re-localizing** (secondary tests, Holm-significant in both environments).

- It passes A1 and A2 in both environments and for both models. In ENV-A, P(valid | act) = 0.934 vs. P(valid | RC) = 0.809; in ENV-B, 0.868 vs. 0.074.
- Yet Det − RC = −0.032 [−0.046, −0.019] in ENV-A and −0.101 [−0.123, −0.078] in ENV-B, driven by moving scenes (−0.144 A, −0.320 B).
- Under the registered costs, a direct action only beats a 0.005 re-localization when the evidence is almost certainly valid. The deterministic gate's direct actions are wrong in 6.6% (A) and 13.2% (B) of cases, and those errors cost more than the re-localizations they save.
- Never re-localizing is much worse still: NoRC − RC = −0.244 (A) and −0.431 (B).

**The two models agree on the direction and significance of Oracle − RC, Det − RC, NoRC − RC and Prob − Det in both environments** (Table D). They differ only on the negligible Prob − RC contrast: it is exactly 0 for Qwen in both environments, and +0.00008 [+0.00005, +0.00012] (A) and +0.000004 (B, interval includes 0) for InternVL, from the 22 abstentions above. Per-model A1/A2 results and contingency tables are reported separately (Table E); both models fail A1 for the probabilistic gate, and both pass A1 and A2 for the deterministic and oracle gates.

# 2. What each result permits (protocol §6)

| Env | Registered results | Permitted claim |
|---|---|---|
| A | C2 yes; C1 yes but negligible (+0.00004); A1 fails (0 direct acts); TOST yes | Final-step selectivity has small measurable value according to the validity-oracle diagnostic (+0.012), concentrated in moving scenes. The frozen probabilistic gate does not realize it: it is **practically equivalent to always re-localizing** (±0.01). Its tiny statistical advantage comes from early abstentions, not selective direct action. **No adaptive-estimation claim.** |
| B | C2 yes; C1 no; A1 fails; TOST yes | Same, with diagnostic headroom +0.022, concentrated in moving and stale-memory scenes. The frozen gate is **practically equivalent to always re-localizing**. **No adaptive-estimation claim.** |
| A, B | Det − RC significantly negative | At the final step, the frozen deterministic gate (adaptive by A1/A2) is **harmful** relative to always re-localizing, mainly on moving targets. |
| A, B | NoRC − RC significantly negative | Acting on existing evidence without re-localizing is strongly harmful relative to always re-localizing. |

The descriptive cost sensitivity (Table J) supports no claim about whole-policy behaviour at higher observation costs.

# 3. Final-step decision sensitivity under fixed upstream planning (descriptive)

This is an **approximation**: every re-localization branch uses the always-re-localize arm's post-re-localization outcome, and upstream planning stays at the registered costs. It is not an exact simulation of each policy under higher re-localization costs.

- At the registered cost (0.005) and at 0.02, the probabilistic gate still never acts directly.
- At c = 0.10 it acts directly in 54% (A) and 72% (B) of episodes and falls below always re-localizing: 0.395 vs. 0.442 (A), −0.006 vs. 0.351 (B). This is consistent with the E3 audit's finding that its validity estimates are overconfident on moving targets.
- The validity-oracle diagnostic stays above always re-localizing at every cost. Its advantage grows from +0.008 (A) and +0.007 (B) at c = 0.005 to +0.075 (A) and +0.053 (B) at c = 0.10.
- The deterministic gate stays below always re-localizing at every cost examined.
- **Size of the approximation.** At the registered cost the recomputed choices match the actual decisions in 100% of final steps, and the probabilistic gate's utility is reproduced exactly. For the deterministic and oracle gates the approximation lowers utility relative to their own registered outcomes, because their re-localization branches use the always-re-localize arm's post-re-localization check:
  - oracle: +0.008 (A) and +0.007 (B) above always re-localizing here, vs. +0.012 and +0.022 registered;
  - deterministic: 0.488 vs. 0.490 (A) and 0.309 vs. 0.320 (B).

  The sensitivity numbers should be read as trends only.

# 4. Execution, integrity and deviations

- **Completeness.** 2 models × (1,300 + 1,200) episodes × 5 arms = **50,000 policy-episodes**, all present. There were no infrastructure errors, no parse failures (0 of 4,329 model calls) and no reruns; each environment-model pair ran in one session.
- **Verification (Table A).**
  - Planning fingerprints and model-call cache keys are identical across all five arms in every episode, and the non-primary arms made 0 fresh model calls.
  - Decision-time oracle queries: 0 upstream in every arm, 0 outside the oracle arm.
  - Executor agreement: 0 disagreements. The always-re-localize arm never acted directly.
- **Hashes.** The frozen manifest hash is verified in every record. `scripts/e4_register.py --verify` reports REGISTRATION INTACT; the SHA-256 of `scripts/e4_analysis.py` at execution equals the registered value (`2634d8eb…`).
- **Seed isolation.** Only seeds 200–299 (A) and 200–399 (B) appear in the data. The smoke test used 190–192 and is not analysed.
- **Single analysis.** `scripts/e4_analysis.py` was executed once (time stamp in `results/analysis/analysis_run_utc.txt`), with exit code 0.
- **Deviations: none in protocol or analysis.** Administrative notes:
  1. **Execution account.** The test block was executed on the reviewer's Kaggle account, from the same registered code archive. The notebook copy differs from the registered notebook only in the preset plan line.
  2. **Quarantined session.** The accidental, incomplete `plan_e123` session of 16 December remains quarantined and unused.
  3. **Post-hoc tables.** Table M (the Prob-vs-RC mechanism) and this report's interpretation are post-hoc and descriptive. They are explanatory and add no test.
- **Statistical note on C1 in ENV-A.** 1,279 of 1,300 paired differences are exactly zero and 21 equal +0.0025 (one model's +0.005, averaged over two models). The registered t-test and the bootstrap agree, but the rejection reflects a very small standard error, not a meaningful effect. The registered TOST is the appropriate basis for interpretation.

# 5. Tables
### Table A. Completeness and verification

| Env / model | Records | Missing / dup / outside block | Infra errors | Parse failures / calls | Sessions (wall h) | Fingerprint / key mismatches | Fresh calls outside primary | Oracle queries: upstream / non-oracle arms / oracle arm | Executor disagreements | RC-arm direct acts | Pass |
|---|---|---|---|---|---|---|---|---|---|---|---|
| A / Qwen | 6,500 / 6,500 | 0 / 0 / 0 | 0 | 0 / 1,100 | 1 (3.40) | 0 / 0 | 0 | 0 / 0 / 4,363 | 0 | 0 | ✓ |
| A / InternVL | 6,500 / 6,500 | 0 / 0 / 0 | 0 | 0 / 1,198 | 1 (3.30) | 0 / 0 | 0 | 0 / 0 / 4,737 | 0 | 0 | ✓ |
| B / Qwen | 6,000 / 6,000 | 0 / 0 / 0 | 0 | 0 / 1,029 | 1 (1.65) | 0 / 0 | 0 | 0 / 0 / 3,570 | 0 | 0 | ✓ |
| B / InternVL | 6,000 / 6,000 | 0 / 0 / 0 | 0 | 0 / 1,002 | 1 (1.73) | 0 / 0 | 0 | 0 / 0 / 4,007 | 0 | 0 | ✓ |

### Table B. Confirmatory tests (per environment; Holm over 2, one-sided α = 0.025; both models averaged within episode)

| Env | Test | Contrast | n | Mean Δ utility | 95% CI (t) | 95% CI (bootstrap) | p (one-sided) | Holm p | Rejected |
|---|---|---|---|---|---|---|---|---|---|
| A | C1 | Prob - RC | 1300 | +0.00004 | [+0.00002, +0.00006] | [+0.00002, +0.00006] | 2.1e-06 | 2.1e-06 | **yes** |
| A | C2 | Oracle - RC | 1300 | +0.0116 | [+0.0073, +0.0159] | [+0.0075, +0.0162] | 7.6e-08 | 1.5e-07 | **yes** |
| B | C1 | Prob - RC | 1200 | +0.00000 | [-0.00000, +0.00001] | [+0.00000, +0.00001] | 0.159 | 0.159 | **no** |
| B | C2 | Oracle - RC | 1200 | +0.0224 | [+0.0163, +0.0285] | [+0.0166, +0.0287] | <1e-12 | 1.1e-12 | **yes** |

### Table C. Secondary tests (per environment; Holm over 4, α = 0.05)

| Env | Test | Mean Δ utility | 95% CI | 90% CI (TOST) | p | Holm p | Rejected |
|---|---|---|---|---|---|---|---|
| A | Det - RC | -0.0323 | [-0.0460, -0.0185] | – | 4.6e-06 | 8.9e-06 | **yes** |
| A | NoRC - RC | -0.2443 | [-0.2792, -0.2093] | – | <1e-12 | <1e-12 | **yes** |
| A | Prob - Det | +0.0323 | [+0.0185, +0.0461] | – | 4.5e-06 | 8.9e-06 | **yes** |
| A | TOST Prob vs RC (±0.01) | +0.00004 | [+0.00002, +0.00006] | [+0.00003, +0.00005] | <1e-12 | <1e-12 | **yes** |
| B | Det - RC | -0.1006 | [-0.1233, -0.0779] | – | <1e-12 | <1e-12 | **yes** |
| B | NoRC - RC | -0.4314 | [-0.4739, -0.3888] | – | <1e-12 | <1e-12 | **yes** |
| B | Prob - Det | +0.1006 | [+0.0779, +0.1233] | – | <1e-12 | <1e-12 | **yes** |
| B | TOST Prob vs RC (±0.01) | +0.00000 | [-0.00000, +0.00001] | [-0.00000, +0.00001] | <1e-12 | <1e-12 | **yes** |

### Table D. Per-model paired comparisons (descriptive; 95% t-intervals)

| Env | Model | Prob − RC | Oracle − RC | Det − RC | NoRC − RC | Prob − Det |
|---|---|---|---|---|---|---|
| A | InternVL | +0.00008 [+0.00005, +0.00012] | +0.011 [+0.005, +0.016] | -0.030 [-0.046, -0.015] | -0.263 [-0.301, -0.225] | +0.030 [+0.015, +0.046] |
| A | Qwen | +0.00000 [+0.00000, +0.00000] | +0.013 [+0.007, +0.019] | -0.034 [-0.051, -0.018] | -0.225 [-0.261, -0.190] | +0.034 [+0.018, +0.051] |
| B | InternVL | +0.00000 [-0.00000, +0.00001] | +0.027 [+0.018, +0.036] | -0.106 [-0.136, -0.077] | -0.459 [-0.507, -0.411] | +0.106 [+0.077, +0.136] |
| B | Qwen | +0.00000 [+0.00000, +0.00000] | +0.018 [+0.011, +0.026] | -0.095 [-0.122, -0.068] | -0.404 [-0.450, -0.358] | +0.095 [+0.068, +0.122] |

### Table E. Adaptivity (A1, A2) and decision × decision-time validity counts

Denominator: final steps with a pick and a visible tag. Validity label: decision-time evidence validity (for re-localization decisions, the counterfactual validity of the original decision-frame evidence). A2 uses the episode-cluster bootstrap, with both models' steps of an episode resampled together.

| Env | Arm | Model | Final steps | Act: valid / invalid | Re-localize: valid / invalid | Abstain: valid / invalid | Act rate | RC rate | P(valid \| act) | P(valid \| RC) | A2 diff [95% CI] | A1 | A2 | Adaptive |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| A | Prob | Both (registered) | 2186 | 0 / 0 | 1809 / 356 | 21 / 0 | 0.000 | 0.990 | – | 0.836 | not evaluable | ✗ | ✗ | **no** |
| A | Prob | InternVL | 1136 | 0 / 0 | 922 / 193 | 21 / 0 | 0.000 | 0.982 | – | 0.827 | not evaluable | ✗ | ✗ | **no** |
| A | Prob | Qwen | 1050 | 0 / 0 | 887 / 163 | 0 / 0 | 0.000 | 1.000 | – | 0.845 | not evaluable | ✗ | ✗ | **no** |
| A | Det | Both (registered) | 2186 | 538 / 38 | 1263 / 299 | 29 / 19 | 0.263 | 0.715 | 0.934 | 0.809 | +0.125 [+0.089, +0.161] | ✓ | ✓ | **yes** |
| A | Det | InternVL | 1136 | 260 / 16 | 659 / 166 | 24 / 11 | 0.243 | 0.726 | 0.942 | 0.799 | +0.143 [+0.104, +0.182] | ✓ | ✓ | **yes** |
| A | Det | Qwen | 1050 | 278 / 22 | 604 / 133 | 5 / 8 | 0.286 | 0.702 | 0.927 | 0.820 | +0.107 [+0.066, +0.148] | ✓ | ✓ | **yes** |
| A | Oracle | Both (registered) | 2186 | 1809 / 0 | 0 / 356 | 21 / 0 | 0.828 | 0.163 | 1.000 | 0.000 | +1.000 [+1.000, +1.000] | ✓ | ✓ | **yes** |
| A | Oracle | InternVL | 1136 | 922 / 0 | 0 / 193 | 21 / 0 | 0.812 | 0.170 | 1.000 | 0.000 | +1.000 [+1.000, +1.000] | ✓ | ✓ | **yes** |
| A | Oracle | Qwen | 1050 | 887 / 0 | 0 / 163 | 0 / 0 | 0.845 | 0.155 | 1.000 | 0.000 | +1.000 [+1.000, +1.000] | ✓ | ✓ | **yes** |
| A | RC | Both (registered) | 2186 | 0 / 0 | 1830 / 356 | 0 / 0 | 0.000 | 1.000 | – | 0.837 | not evaluable | ✗ | ✗ | **no** |
| A | RC | InternVL | 1136 | 0 / 0 | 943 / 193 | 0 / 0 | 0.000 | 1.000 | – | 0.830 | not evaluable | ✗ | ✗ | **no** |
| A | RC | Qwen | 1050 | 0 / 0 | 887 / 163 | 0 / 0 | 0.000 | 1.000 | – | 0.845 | not evaluable | ✗ | ✗ | **no** |
| A | NoRC | Both (registered) | 2186 | 1809 / 356 | 0 / 0 | 21 / 0 | 0.990 | 0.000 | 0.836 | – | not evaluable | ✗ | ✗ | **no** |
| A | NoRC | InternVL | 1136 | 922 / 193 | 0 / 0 | 21 / 0 | 0.982 | 0.000 | 0.827 | – | not evaluable | ✗ | ✗ | **no** |
| A | NoRC | Qwen | 1050 | 887 / 163 | 0 / 0 | 0 / 0 | 1.000 | 0.000 | 0.845 | – | not evaluable | ✗ | ✗ | **no** |
| B | Prob | Both (registered) | 1746 | 0 / 0 | 1141 / 604 | 1 / 0 | 0.000 | 0.999 | – | 0.654 | not evaluable | ✗ | ✗ | **no** |
| B | Prob | InternVL | 920 | 0 / 0 | 591 / 328 | 1 / 0 | 0.000 | 0.999 | – | 0.643 | not evaluable | ✗ | ✗ | **no** |
| B | Prob | Qwen | 826 | 0 / 0 | 550 / 276 | 0 / 0 | 0.000 | 1.000 | – | 0.666 | not evaluable | ✗ | ✗ | **no** |
| B | Det | Both (registered) | 1746 | 1109 / 169 | 33 / 415 | 0 / 20 | 0.732 | 0.257 | 0.868 | 0.074 | +0.794 [+0.756, +0.830] | ✓ | ✓ | **yes** |
| B | Det | InternVL | 920 | 570 / 94 | 22 / 228 | 0 / 6 | 0.722 | 0.272 | 0.858 | 0.088 | +0.770 [+0.725, +0.813] | ✓ | ✓ | **yes** |
| B | Det | Qwen | 826 | 539 / 75 | 11 / 187 | 0 / 14 | 0.743 | 0.240 | 0.878 | 0.056 | +0.822 [+0.780, +0.861] | ✓ | ✓ | **yes** |
| B | Oracle | Both (registered) | 1746 | 1142 / 0 | 0 / 593 | 0 / 11 | 0.654 | 0.340 | 1.000 | 0.000 | +1.000 [+1.000, +1.000] | ✓ | ✓ | **yes** |
| B | Oracle | InternVL | 920 | 592 / 0 | 0 / 327 | 0 / 1 | 0.643 | 0.355 | 1.000 | 0.000 | +1.000 [+1.000, +1.000] | ✓ | ✓ | **yes** |
| B | Oracle | Qwen | 826 | 550 / 0 | 0 / 266 | 0 / 10 | 0.666 | 0.322 | 1.000 | 0.000 | +1.000 [+1.000, +1.000] | ✓ | ✓ | **yes** |
| B | RC | Both (registered) | 1746 | 0 / 0 | 1142 / 604 | 0 / 0 | 0.000 | 1.000 | – | 0.654 | not evaluable | ✗ | ✗ | **no** |
| B | RC | InternVL | 920 | 0 / 0 | 592 / 328 | 0 / 0 | 0.000 | 1.000 | – | 0.643 | not evaluable | ✗ | ✗ | **no** |
| B | RC | Qwen | 826 | 0 / 0 | 550 / 276 | 0 / 0 | 0.000 | 1.000 | – | 0.666 | not evaluable | ✗ | ✗ | **no** |
| B | NoRC | Both (registered) | 1746 | 1142 / 604 | 0 / 0 | 0 / 0 | 1.000 | 0.000 | 0.654 | – | not evaluable | ✗ | ✗ | **no** |
| B | NoRC | InternVL | 920 | 592 / 328 | 0 / 0 | 0 / 0 | 1.000 | 0.000 | 0.643 | – | not evaluable | ✗ | ✗ | **no** |
| B | NoRC | Qwen | 826 | 550 / 276 | 0 / 0 | 0 / 0 | 1.000 | 0.000 | 0.666 | – | not evaluable | ✗ | ✗ | **no** |

### Table F. Paired differences by stratum (descriptive; both models averaged within episode; 95% t-intervals)

| Env | Stratum | n | Prob − RC | Oracle − RC | Det − RC | NoRC − RC |
|---|---|---|---|---|---|---|
| A | static | 800 | +0.00000 [+0.00000, +0.00000] | +0.007 [+0.004, +0.009] | +0.000 [-0.009, +0.009] | +0.007 [+0.004, +0.009] |
| A | moving | 300 | +0.00000 [+0.00000, +0.00000] | +0.029 [+0.013, +0.044] | -0.144 [-0.197, -0.092] | -1.080 [-1.186, -0.974] |
| A | stale memory | 200 | +0.00026 [+0.00016, +0.00037] | +0.006 [-0.004, +0.016] | +0.006 [-0.004, +0.016] | +0.006 [-0.004, +0.016] |
| B | static | 600 | +0.00000 [-0.00000, +0.00001] | +0.003 [+0.002, +0.005] | +0.004 [+0.002, +0.005] | +0.004 [+0.002, +0.005] |
| B | moving | 400 | +0.00000 [+0.00000, +0.00000] | +0.049 [+0.033, +0.066] | -0.320 [-0.382, -0.257] | -1.298 [-1.372, -1.224] |
| B | stale memory | 200 | +0.00000 [+0.00000, +0.00000] | +0.025 [+0.010, +0.041] | +0.025 [+0.010, +0.041] | -0.002 [-0.007, +0.003] |

### Table G. Outcomes per arm, both models (all episodes)

| Env | Model | Stratum | Arm | Episodes | Utility | Success | Wrong action | Abstention | Re-localize rate | Direct-act rate | Decision time (s) | No final pick |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| A | Both | all | RC | 1300 | 0.5218 | 0.721 | 0.132 | 0.168 | 0.841 | 0.000 | 6.71 | 0.159 |
| A | Both | all | NoRC | 1300 | 0.2775 | 0.597 | 0.257 | 0.167 | 0.000 | 0.833 | 6.29 | 0.159 |
| A | Both | all | Prob | 1300 | 0.5218 | 0.721 | 0.132 | 0.168 | 0.833 | 0.000 | 6.70 | 0.159 |
| A | Both | all | Det | 1300 | 0.4895 | 0.693 | 0.138 | 0.193 | 0.601 | 0.222 | 6.59 | 0.159 |
| A | Both | all | Oracle | 1300 | 0.5334 | 0.723 | 0.127 | 0.172 | 0.137 | 0.696 | 6.36 | 0.159 |
| B | Both | all | RC | 1200 | 0.4205 | 0.602 | 0.125 | 0.273 | 0.728 | 0.000 | 5.70 | 0.273 |
| B | Both | all | NoRC | 1200 | -0.0109 | 0.385 | 0.343 | 0.273 | 0.000 | 0.728 | 5.34 | 0.273 |
| B | Both | all | Prob | 1200 | 0.4205 | 0.602 | 0.125 | 0.273 | 0.727 | 0.000 | 5.70 | 0.273 |
| B | Both | all | Det | 1200 | 0.3198 | 0.541 | 0.167 | 0.292 | 0.187 | 0.532 | 5.43 | 0.273 |
| B | Both | all | Oracle | 1200 | 0.4429 | 0.603 | 0.105 | 0.292 | 0.247 | 0.476 | 5.46 | 0.273 |

### Table H. Outcomes per arm and model (all episodes)

| Env | Model | Stratum | Arm | Episodes | Utility | Success | Wrong action | Abstention | Re-localize rate | Direct-act rate | Decision time (s) | No final pick |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| A | InternVL | all | RC | 1300 | 0.4979 | 0.732 | 0.153 | 0.142 | 0.874 | 0.000 | 8.06 | 0.126 |
| A | InternVL | all | NoRC | 1300 | 0.2346 | 0.598 | 0.287 | 0.142 | 0.000 | 0.858 | 7.62 | 0.126 |
| A | InternVL | all | Prob | 1300 | 0.4980 | 0.732 | 0.153 | 0.142 | 0.858 | 0.000 | 8.05 | 0.126 |
| A | InternVL | all | Det | 1300 | 0.4676 | 0.704 | 0.157 | 0.168 | 0.635 | 0.212 | 7.94 | 0.126 |
| A | InternVL | all | Oracle | 1300 | 0.5085 | 0.734 | 0.148 | 0.145 | 0.148 | 0.709 | 7.69 | 0.126 |
| A | Qwen | all | RC | 1300 | 0.5456 | 0.711 | 0.112 | 0.194 | 0.808 | 0.000 | 5.36 | 0.192 |
| A | Qwen | all | NoRC | 1300 | 0.3204 | 0.597 | 0.227 | 0.192 | 0.000 | 0.808 | 4.96 | 0.192 |
| A | Qwen | all | Prob | 1300 | 0.5456 | 0.711 | 0.112 | 0.194 | 0.808 | 0.000 | 5.36 | 0.192 |
| A | Qwen | all | Det | 1300 | 0.5114 | 0.683 | 0.119 | 0.217 | 0.567 | 0.231 | 5.24 | 0.192 |
| A | Qwen | all | Oracle | 1300 | 0.5582 | 0.713 | 0.105 | 0.198 | 0.125 | 0.682 | 5.02 | 0.192 |
| B | InternVL | all | RC | 1200 | 0.3830 | 0.605 | 0.161 | 0.234 | 0.767 | 0.000 | 6.12 | 0.233 |
| B | InternVL | all | NoRC | 1200 | -0.0757 | 0.374 | 0.393 | 0.233 | 0.000 | 0.767 | 5.73 | 0.233 |
| B | InternVL | all | Prob | 1200 | 0.3830 | 0.605 | 0.161 | 0.234 | 0.766 | 0.000 | 6.12 | 0.233 |
| B | InternVL | all | Det | 1200 | 0.2766 | 0.539 | 0.204 | 0.257 | 0.208 | 0.553 | 5.84 | 0.233 |
| B | InternVL | all | Oracle | 1200 | 0.4096 | 0.605 | 0.137 | 0.258 | 0.273 | 0.493 | 5.87 | 0.233 |
| B | Qwen | all | RC | 1200 | 0.4579 | 0.599 | 0.088 | 0.312 | 0.688 | 0.000 | 5.29 | 0.312 |
| B | Qwen | all | NoRC | 1200 | 0.0538 | 0.396 | 0.292 | 0.312 | 0.000 | 0.688 | 4.95 | 0.312 |
| B | Qwen | all | Prob | 1200 | 0.4579 | 0.599 | 0.088 | 0.312 | 0.688 | 0.000 | 5.29 | 0.312 |
| B | Qwen | all | Det | 1200 | 0.3630 | 0.543 | 0.130 | 0.327 | 0.165 | 0.512 | 5.03 | 0.312 |
| B | Qwen | all | Oracle | 1200 | 0.4761 | 0.600 | 0.073 | 0.327 | 0.222 | 0.458 | 5.06 | 0.312 |

### Table I. Outcomes per arm by stratum, both models

| Env | Model | Stratum | Arm | Episodes | Utility | Success | Wrong action | Abstention | Re-localize rate | Direct-act rate | Decision time (s) | No final pick |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| A | Both | static | RC | 800 | 0.5475 | 0.800 | 0.177 | 0.058 | 0.943 | 0.000 | 7.50 | 0.057 |
| A | Both | static | NoRC | 800 | 0.5541 | 0.801 | 0.177 | 0.057 | 0.000 | 0.943 | 7.03 | 0.057 |
| A | Both | static | Prob | 800 | 0.5475 | 0.800 | 0.177 | 0.058 | 0.943 | 0.000 | 7.50 | 0.057 |
| A | Both | static | Det | 800 | 0.5476 | 0.792 | 0.171 | 0.076 | 0.671 | 0.270 | 7.37 | 0.057 |
| A | Both | static | Oracle | 800 | 0.5541 | 0.801 | 0.177 | 0.057 | 0.000 | 0.943 | 7.03 | 0.057 |
| A | Both | moving | RC | 300 | 0.7913 | 0.920 | 0.055 | 0.025 | 0.977 | 0.000 | 7.37 | 0.023 |
| A | Both | moving | NoRC | 300 | -0.2888 | 0.378 | 0.598 | 0.023 | 0.000 | 0.977 | 6.88 | 0.023 |
| A | Both | moving | Prob | 300 | 0.7913 | 0.920 | 0.055 | 0.025 | 0.977 | 0.000 | 7.37 | 0.023 |
| A | Both | moving | Det | 300 | 0.6471 | 0.818 | 0.098 | 0.083 | 0.813 | 0.123 | 7.29 | 0.023 |
| A | Both | moving | Oracle | 300 | 0.8199 | 0.925 | 0.033 | 0.042 | 0.593 | 0.383 | 7.18 | 0.023 |
| A | Both | stale memory | RC | 200 | 0.0145 | 0.107 | 0.068 | 0.825 | 0.228 | 0.000 | 2.55 | 0.772 |
| A | Both | stale memory | NoRC | 200 | 0.0207 | 0.110 | 0.065 | 0.825 | 0.000 | 0.175 | 2.43 | 0.772 |
| A | Both | stale memory | Prob | 200 | 0.0148 | 0.107 | 0.068 | 0.825 | 0.175 | 0.000 | 2.52 | 0.772 |
| A | Both | stale memory | Det | 200 | 0.0207 | 0.110 | 0.065 | 0.825 | 0.000 | 0.175 | 2.43 | 0.772 |
| A | Both | stale memory | Oracle | 200 | 0.0207 | 0.110 | 0.065 | 0.825 | 0.000 | 0.175 | 2.43 | 0.772 |
| B | Both | static | RC | 600 | 0.4906 | 0.715 | 0.154 | 0.131 | 0.870 | 0.000 | 7.02 | 0.130 |
| B | Both | static | NoRC | 600 | 0.4941 | 0.715 | 0.155 | 0.130 | 0.000 | 0.870 | 6.59 | 0.130 |
| B | Both | static | Prob | 600 | 0.4906 | 0.715 | 0.154 | 0.131 | 0.869 | 0.000 | 7.02 | 0.130 |
| B | Both | static | Det | 600 | 0.4941 | 0.715 | 0.155 | 0.130 | 0.000 | 0.870 | 6.59 | 0.130 |
| B | Both | static | Oracle | 600 | 0.4941 | 0.715 | 0.155 | 0.130 | 0.012 | 0.858 | 6.59 | 0.130 |
| B | Both | moving | RC | 400 | 0.5523 | 0.731 | 0.120 | 0.149 | 0.851 | 0.000 | 5.89 | 0.149 |
| B | Both | moving | NoRC | 400 | -0.7459 | 0.080 | 0.771 | 0.149 | 0.000 | 0.851 | 5.47 | 0.149 |
| B | Both | moving | Prob | 400 | 0.5523 | 0.731 | 0.120 | 0.149 | 0.851 | 0.000 | 5.89 | 0.149 |
| B | Both | moving | Det | 400 | 0.2325 | 0.549 | 0.259 | 0.193 | 0.560 | 0.280 | 5.75 | 0.149 |
| B | Both | moving | Oracle | 400 | 0.6017 | 0.733 | 0.072 | 0.195 | 0.723 | 0.129 | 5.83 | 0.149 |
| B | Both | stale memory | RC | 200 | -0.0538 | 0.005 | 0.045 | 0.950 | 0.052 | 0.000 | 1.38 | 0.948 |
| B | Both | stale memory | NoRC | 200 | -0.0560 | 0.005 | 0.048 | 0.948 | 0.000 | 0.052 | 1.35 | 0.948 |
| B | Both | stale memory | Prob | 200 | -0.0538 | 0.005 | 0.045 | 0.950 | 0.052 | 0.000 | 1.38 | 0.948 |
| B | Both | stale memory | Det | 200 | -0.0285 | 0.005 | 0.020 | 0.975 | 0.000 | 0.025 | 1.35 | 0.948 |
| B | Both | stale memory | Oracle | 200 | -0.0285 | 0.005 | 0.020 | 0.975 | 0.003 | 0.022 | 1.35 | 0.948 |

### Table J. Final-step decision sensitivity under fixed upstream planning (descriptive; approximation)

Every re-localization branch uses the always-re-localize arm's post-re-localization outcome; this is an approximation, **not an exact simulation of each policy under higher re-localization costs**. Upstream planning is held at the registered costs. Both models are averaged within episode. Each cell gives mean utility (direct-action rate).

| Env | Arm | c = 0.005 (registered) | c = 0.02 | c = 0.05 | c = 0.10 |
|---|---|---|---|---|---|
| A | Det | 0.4880 (0.22) | 0.4789 (0.22) | 0.4609 (0.22) | 0.4309 (0.22) |
| A | NoRC | 0.2775 (0.83) | 0.2775 (0.83) | 0.2775 (0.83) | 0.2775 (0.83) |
| A | Oracle | 0.5295 (0.70) | 0.5275 (0.70) | 0.5233 (0.70) | 0.5165 (0.70) |
| A | Prob | 0.5218 (0.00) | 0.5093 (0.00) | 0.4845 (0.00) | 0.3947 (0.54) |
| A | RC | 0.5218 (0.00) | 0.5091 (0.00) | 0.4839 (0.00) | 0.4419 (0.00) |
| B | Det | 0.3090 (0.53) | 0.3062 (0.53) | 0.3006 (0.53) | 0.2913 (0.53) |
| B | NoRC | -0.0109 (0.73) | -0.0109 (0.73) | -0.0109 (0.73) | -0.0109 (0.73) |
| B | Oracle | 0.4274 (0.48) | 0.4237 (0.48) | 0.4163 (0.48) | 0.4040 (0.48) |
| B | Prob | 0.4205 (0.00) | 0.4095 (0.00) | 0.3921 (0.00) | -0.0059 (0.72) |
| B | RC | 0.4205 (0.00) | 0.4095 (0.00) | 0.3877 (0.00) | 0.3513 (0.00) |

At the registered cost the recomputed choice equals the arm's actual decision in Prob 100%, Det 100%, Oracle 100% of final steps.

### Table M. Episodes where Prob and RC differ (descriptive; read from the raw JSONL)

| Env | Model | Episodes differing | Families | Prob choice → RC choice | Outcome (Prob / RC) | Δ utility per episode |
|---|---|---|---|---|---|---|
| A | InternVL | 21 | S4 (17), S10 (4) | abstain → rc (21) | unneeded_abstain / unneeded_abstain (21) | +0.005 (21) |
| A | Qwen | 0 | – | – | – | – |
| B | InternVL | 1 | B1 (1) | abstain → rc (1) | unneeded_abstain / unneeded_abstain (1) | +0.005 (1) |
| B | Qwen | 0 | – | – | – | – |
