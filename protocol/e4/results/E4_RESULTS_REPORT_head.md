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
