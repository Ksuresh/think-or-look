---
title: "Think More or Look Again? — E3 validity audit and E1 reporting clarification"
subtitle: "Audit of the registered E1–E3 results (seeds 80–109). 16 December 2026"
---

**Scope.** This audit used the registered results, the raw episode JSONL and the source code at run commit 25f070e. Nothing was retrained, recalibrated, re-run or re-selected, and the frozen policies are unchanged. The raw test outcomes were read only to answer the audit questions; they were not used to select any model or setting. The manuscript has not been edited.

# 0. Bottom line

1. **The two labels are different events by design, and both are computed correctly.**
   - `validity_eval.truth` (act_now) asks: *would the decision-frame evidence have been valid if the robot had acted at the decision instant?*
   - `validity_log.oracle_truth` asks: *was the evidence actually used for the executed grasp valid at execution time?*
   - They coincide whenever the allocator acted directly: 0 mismatches among 5,277 such records, over all runs.
   - They differ only after a re-localization. All 101 (ENV-A) and 73 (ENV-B) discrepancies the reviewer found are re-localized episodes in which stale evidence (truth 0) was replaced by fresh evidence that was valid at execution (oracle_truth 1).
2. **The calibration metrics are reproduced exactly from the raw JSONL** (maximum difference 1 × 10⁻¹⁵). They evaluate the same number the final gate used (`pred_used` = `pred_prob` in every record). Two qualifications matter, however:
   - **The registered "moving" stratum uses *estimated* motion.** In ENV-A, 363 of its 531 questions concern targets that were in fact static. Restricted to truly moving targets, the probabilistic estimator is overconfident in **both** environments: ECE 0.50 (A) and 0.71 (B).
   - **In ENV-B the probabilistic estimate is almost constant** (0.83–0.86, AUROC 0.51). It does not discriminate valid from invalid evidence.
3. **The E3 utility gain comes from re-localizing before every grasp, not from discriminating validity.**
   - At nominal conditions the primary allocator never acts directly on its act-now prediction: 0 of 913 final steps (652 re-localize and 4 abstain in A; 257 re-localize in B).
   - The probabilistic estimate always falls in the range where re-localizing has the higher expected utility.
   - So the "final-step validity gating" contrast (+0.247 A, +0.402 B, identical evidence) is, on these seeds, a contrast of *always re-localize* against *never re-localize*.
   - ENV-B probabilistic beats deterministic on utility despite a worse Brier score for a specific reason. The deterministic estimate confidently declared 34 moving targets valid. Acting on that evidence gave success 0.18, wrong action 0.82 and utility −0.71 on those episodes. The probabilistic variant re-localized them.
   - The ENV-A Brier advantage of the probabilistic estimator mostly reflects a failure of the deterministic one: on static targets it predicts "invalid" (mean 0.30, truth 1.00), because noisy two-frame velocity estimates exceed its tolerance.
4. **Correction to my E1 summary.** "No advantage under any distribution shift" was too broad. It holds for the 16 confirmatory F3 tests. **Six registered secondary F4 tests are significant after Holm (36 tests)**, all in ENV-A under latency shifts (§4).
5. **Reproducibility.** Re-running the registered script on the package's raw JSONL reproduces every value exactly (§5).

**Implication for the paper (for your decision).** The validity labels measure the intended physical event. The evidence does *not*, however, support "validity estimation" as the central contribution: the estimator does not discriminate in ENV-B and is overconfident on moving targets in both environments. What the evidence supports is that **a validity-motivated re-localization before the final grasp is worth about +0.25 (A) and +0.40 (B) in utility, with identical evidence.** On these seeds that rule is behaviourally the same as "always re-localize". No registered comparison separates the estimator from a fixed always-re-localize rule.

# 1. Label reconciliation

## 1.1 Operational definitions (source: `tol/env.py`, `tol/oracle.py` at 25f070e)

All validity labels use one function, `tag_validity(ep, frame, k, delays)`. It returns 1 when a grasp at the position that tag *k* reports in `frame`, executed at time max(frame.t, 0) + delay, **lands on the object that tag *k* denotes in that frame** under the executor's own rules:

- that object is the nearest object within hit radius;
- the grasp is within the object's grasp tolerance;
- the object is inside the workspace.

The function concerns the evidence, not the task: it does not check whether the object is the target. It is computed only after the episode's last decision (enforced by `tests/test_leakage.py`).

| Field | Population | Frame (anchor) | Horizon | Meaning |
|---|---|---|---|---|
| `validity_eval.truth` (question `act_now`) | Every final step reached with a named visible tag, *whatever the choice* (act, re-localize, abstain) | Decision frame `fr`: the latest frame containing tag *k*, which may be f0, a look frame, or a memory frame read at t = 0 | `dnow` = clock − max(fr.t, 0) at the final step | **Counterfactual:** would the decision-frame evidence be valid if acted on *now*? |
| `validity_log.oracle_truth` | Executed picks only, and only when the model identified the target (`raw_identified`) | `grasp_frame`: the re-localization frame if the tag was re-observed there, otherwise `fr` | clock at execution − max(grasp_frame.t, 0) | **As executed:** was the evidence used for the grasp valid at the moment of the grasp? |
| `validity_log.valid` | Same as above | — | — | The executor's success flag for that pick (target grasped). Equals `oracle_truth` whenever `grasp_tag_is_target` (O1: 0 disagreements in 50,967 records). |
| `validity_log.grasp_tag_is_target` | Same as above | `grasp_frame` | — | In the grasp frame, tag *k* denotes the episode's target (perception truth map). When it is false, the evidence can be valid while the action is wrong (3 cases in ENV-A, nominal). |
| `validity_eval.moving` | Every question | — | — | **Episode-level ground truth:** the episode's *target* moves (`target_speed` > 0). Not specific to tag *k*. |
| `validity_eval.tag_moving` | Every question | f_prev → f0 | — | **Estimate, not truth:** tag *k*'s two-frame velocity estimate (Δt = 0.5 s) exceeds 0.002 m/s on either axis. It is 0 for memory frames and for tags not seen in both initial frames. |

Prediction fields:

- `validity_eval.pred_prob` and `pred_det` are the probabilistic and deterministic estimates of the *same* act-now event.
- `pred_used` is the value that entered the gate. It equals `pred_prob` in all 913 questions.
- `validity_log.pred_prob` is a different number: the estimate re-evaluated after re-localization, (1 − ε)·ρ(*k*, 0), which gated the executed pick.

## 1.2 Do the two labels refer to the same event?

They always refer to the **same candidate tag ID and the same object**. Whether they refer to the same evidence and time depends on the final choice:

| Final choice | act_now event | Executed-log event | Same event? | Mismatches, all runs |
|---|---|---|---|---|
| **act** | fr, anchor fr.tags[k], horizon dnow | identical | **Yes** | **0 / 5,277** |
| **re-localize, tag re-observed** | stale anchor in fr, horizon dnow | fresh anchor in the re-localization frame, about 0 s after capture | No: counterfactual vs. executed | 15,400 / 46,081 (all runs, both directions combined) |
| **re-localize, tag not re-observed** | fr, dnow | fr, dnow + T_RC | Same evidence, later horizon | (included above; this branch is not separately recorded in the JSONL) |
| **abstain** | as above | no log | — | — |

Direction of the mismatches over all runs: 15,398 are truth 0 → oracle_truth 1 (stale evidence repaired by re-localization) and 2 are 1 → 0 (ENV-A).

**The reviewer's population (primary allocator, nominal, both models).** Every matched record is a re-localization:

| | Matched | truth 1 → oracle 1 | **truth 0 → oracle 1** | truth 0 → oracle 0 | truth 1, oracle 1, wrong object |
|---|---|---|---|---|---|
| ENV-A | 559 | 452 | **101** | 3 | 3 |
| ENV-B | 229 | 148 | **73** | 8 | 0 |

**Example: B5-0080, Qwen.**

- Final choice: re-localize, after a look and a sampled call.
- The target moves, but its estimated velocity was below threshold (`tag_moving` = false).
- Act-now prediction 0.855; truth 0, i.e. the look-frame position was already stale.
- After re-localization the fresh position was valid (oracle_truth 1) and the grasp succeeded.
- The deterministic estimate for the same question was 1.0. Had it governed this final step, the robot would have acted on the stale position.

**Recommended mapping for the paper.** Call `truth` *decision-time evidence validity* and `oracle_truth` *execution-time evidence validity*. They are equal by construction when the robot acts directly. The calibration analysis should use only the first, because it is the event the gate predicts.

# 2. Calibration audit

## 2.1 What was computed

- **F5 Brier test.** Per episode: Brier(pred_prob) − Brier(clip(pred_det, 0, 1)) on act-now questions, averaged over the two models. Episodes without any question drop out (n = 353 in A, 144 in B). Reproduced exactly: A −0.456 [−0.522, −0.390]; B +0.120 [+0.067, +0.174].
- **Descriptive metrics.** Brier, log loss (predictions clipped to [10⁻⁴, 1 − 10⁻⁴]), ECE (10 equal-width bins, weighted by bin share) and AUROC on the pooled act-now questions. Reproduced with an independent implementation; maximum absolute difference 1 × 10⁻¹⁵ across all strata.

## 2.2 The four questions

- **Is the gate's prediction the one evaluated?** Yes for the act-now gate: `pred_used` equals `pred_prob` exactly. But that gate always resolved to "re-localize" (or abstain), never to "act". The prediction that finally authorized the executed grasps is the post-re-localization estimate. That one is accurate (Brier 0.004 in A, 0.036 in B; base rates 0.99 and 0.97) but almost trivially so, and it covers only executed, correctly identified picks.
- **Is the moving subset selected conditionally on acting?** No. Questions exist whenever a final step is reached with a named visible tag, whatever the choice. That is 84% of primary-allocator records in A and 71% in B; the rest abstained or named no visible tag earlier. The *frame and delay* do depend on the allocator's earlier interventions, so the population is conditional on the policy's path, as registered ("conditional population"). The registered moving stratum is selected on **estimated** motion (`tag_moving`), not true motion.
- **Are the observations independent?** There is one question per policy-episode, but both models contribute a question on the same scene. That gives 656 questions from 353 episodes in A (303 episodes with 2) and 257 from 144 in B (113 with 2). The F5 test averages within episode, so its unit is correct. The pooled descriptive metrics treat the questions as independent, so the table below adds episode-cluster bootstrap intervals.
- **Can the ENV-B moving result be reproduced from the raw data?** Yes: n = 74, base rate 0.135, ECE 0.712, Brier 0.624. It is not an artefact of the motion definition: on truly moving targets (n = 92) ECE is 0.706.

## 2.3 Results by motion category (both models pooled; 95% episode-cluster bootstrap)

| Env | Subset | n (episodes) | Valid rate | Mean pred, prob | Brier, prob | ECE, prob [95%] | AUROC, prob | Mean pred, det | Brier, det |
|---|---|---|---|---|---|---|---|---|---|
| A | all | 656 (353) | 0.835 | 0.911 | 0.134 | 0.088 [0.051, 0.126] | 0.731 | 0.252 | 0.599 |
| A | registered "moving" (estimated) | 531 (279) | 0.804 | 0.902 | 0.159 | 0.113 [0.069, 0.158] | 0.696 | 0.075 | 0.732 |
| A | **true target moving** | 169 (89) | 0.385 | 0.872 | 0.468 | **0.499** [0.404, 0.591] | 0.695 | 0.118 | 0.314 |
| A | true target static | 478 (263) | 1.000 | 0.927 | 0.010 | 0.073 [0.066, 0.083] | — | **0.301** | **0.699** |
| B | all | 257 (144) | 0.681 | 0.846 | 0.245 | 0.165 [0.090, 0.242] | **0.510** | 0.747 | 0.121 |
| B | registered "moving" (estimated) | 74 (44) | 0.135 | 0.848 | 0.624 | **0.712** [0.616, 0.788] | 0.680 | 0.122 | 0.176 |
| B | **true target moving** | 92 (53) | 0.141 | 0.848 | 0.619 | **0.706** [0.619, 0.782] | 0.722 | 0.294 | 0.304 |
| B | true target static | 158 (87) | 0.981 | 0.845 | 0.037 | 0.136 [0.103, 0.156] | — | 1.000 | 0.019 |

Notes on the definitions:

- *True target moving* = the episode's target moves and the questioned tag is the identified target.
- *True target static* = the episode's target is static.
- A few questions fall in neither group: ENV-A has 9 questions in moving episodes where the tag was not the identified target. ENV-B has 7, also moving episodes where the tag was not the identified target.

Per-model results are in `calibration_strata.csv`. They agree in sign and size: in B, ECE on truly moving targets is 0.670 for Qwen and 0.739 for InternVL. The CSV also covers every scenario family, e.g. A S5 ECE 0.75, A S9 0.78, B B5 0.67, B B9 0.61.

**What this changes.**

- The probabilistic estimator is overconfident on moving targets **in both environments**. ENV-A looked better only because its registered "moving" stratum is dominated by static targets, whose evidence is always valid.
- ENV-A's Brier advantage over the deterministic estimator comes from the deterministic one mislabelling static targets as invalid. In ENV-A, noisy velocity estimates exceed the motion threshold for 363 of 478 static-target questions.
- In ENV-B the probabilistic estimate barely varies (0.83–0.86), so its ranking ability is nil (AUROC 0.51).

![Reliability diagrams, primary allocator, nominal, both models pooled](outputs/reliability_pooled.png)

The per-model diagrams are in `reliability_by_model.png`.

# 3. Utility audit (independent recomputation)

Paired per episode, with the two models averaged within episode (n = 390 in A, 180 in B; t-interval). The utility means reproduce the registered values exactly. Δ is the primary allocator minus the variant; rates are fractions of episodes and time is in seconds.

| Contrast | Env | Δ utility | Δ success | Δ wrong action | Δ abstain | Δ time (s) | Re-localize rate: primary / variant |
|---|---|---|---|---|---|---|---|
| prob vs validity removed | A | **+0.352** [0.285, 0.418] | +0.150 | −0.203 | +0.053 | +0.07 | 0.84 / 0.00 |
| | B | **+0.501** [0.386, 0.615] | +0.189 | −0.303 | +0.114 | −0.89 | 0.71 / 0.00 |
| prob vs deterministic | A | **+0.023** [0.001, 0.045] | +0.033 | +0.008 | −0.044 | +0.28 | 0.84 / 0.61 |
| | B | **+0.105** [0.047, 0.163] | +0.072 | −0.039 | −0.033 | +0.61 | 0.71 / 0.18 |
| Final step only, identical evidence: prob vs removed | A | **+0.247** [0.182, 0.312] | +0.126 | −0.126 | 0 | +0.42 | 0.84 / 0.00 |
| | B | **+0.402** [0.295, 0.509] | +0.203 | −0.203 | 0 | +0.36 | 0.71 / 0.00 |
| Final step only, identical evidence: prob vs det | A | +0.016 [−0.005, 0.036] | +0.023 | +0.006 | −0.032 | +0.11 | 0.84 / 0.62 |
| | B | **+0.092** [0.037, 0.147] | +0.053 | −0.042 | −0.011 | +0.27 | 0.71 / 0.18 |

Bold marks 95% intervals that exclude 0. Levels per variant and per model are in `e3_levels.csv`.

**Mechanism.**

- In the final-step contrasts the evidence is identical by design. The only behavioural difference is that the primary re-localizes wherever the other variant acts. Every 0.1 of success gained matches 0.1 of wrong actions avoided, at a cost of about 0.4 s.
- **Why ENV-B prob wins on utility despite a worse Brier score.** In the final-step prob-vs-det variant on moving-target episodes, the deterministic estimate said "valid" (pred_det = 1) for 34 records. Most of these (25) were estimated static. Acting on them gave success 0.18, wrong action 0.82 (20 misses, 8 wrong objects) and utility −0.71. The probabilistic estimate is uniformly below the act threshold, so the primary re-localized all 99 moving-target questions: success 0.87, utility 0.68.
- Brier averages squared error over all questions. Utility is driven by the few confident errors that cross the act threshold, and those errors cost λw. A constant, sub-threshold estimate makes no such errors here.
- **Oracle diagnostic.** The oracle variant acts directly in 70% (A) and 55% (B) of episodes and re-localizes in 14% and 23%. It improves on the primary by only +0.015 (A) and +0.030 (B), the latter with an interval including 0. So at the registered re-localization cost, discriminating valid evidence adds little over always re-localizing.

# 4. E1 reporting: primary and secondary results

**Primary, F3 (confirmatory, Holm over 16, one-sided α = 0.025): 0 of 16 rejected.**

- The smallest adjusted p-values are ENV-A κ1.5 vs tree_pf_lat (Holm p 0.098; unadjusted interval +0.035 [0.008, 0.062]) and κ2 vs tree_pf_lat (Holm p 0.147).
- Against best fixed under speed ×2 in ENV-A, the estimate is −0.045 [−0.080, −0.010], i.e. unfavourable.
- *Permits:* no confirmatory claim of robustness to shift. This is not evidence of equivalence, either.

**Secondary, F4 (Holm over 36): 6 significant, all in ENV-A under latency shifts.**

| Comparison (ENV-A) | Δ utility [95% CI] | p | **Holm p** |
|---|---|---|---|
| κ1.5 vs latency-aware probe-based tree | +0.097 [0.050, 0.145] | 3.6 × 10⁻⁵ | **0.0013** |
| κ1.5 vs latency-aware perception rule | +0.059 [0.028, 0.091] | 1.3 × 10⁻⁴ | **0.0046** |
| κ2 vs latency-aware probe-based tree | +0.133 [0.088, 0.177] | 4.4 × 10⁻⁹ | **1.6 × 10⁻⁷** |
| κ2 vs latency-aware perception rule | +0.064 [0.027, 0.101] | 4.0 × 10⁻⁴ | **0.013** |
| κ2, allocator not told the latency, vs probe-free tree (both uninformed) | +0.056 [0.023, 0.090] | 5.6 × 10⁻⁴ | **0.018** |
| κ2, allocator told the latency, vs unadjusted probe-free tree | +0.054 [0.021, 0.087] | 7.3 × 10⁻⁴ | **0.022** |

Near misses, not significant: the same two probe-free-tree comparisons at κ1.5 (Holm 0.035 and 0.034), ENV-A speed ×2 vs tree (0.105), and ENV-B κ2 vs tree_lat (0.066). None of the 18 ENV-B F4 comparisons is significant.

*Permits:* a secondary, family-wise-controlled statement for ENV-A only. Under slower inference (κ = 1.5 and 2), the allocator outperforms the latency-aware probe-based tree and perception rule, and at κ = 2 it outperforms the probe-free tree, whether or not it is told the latency. *Does not permit:* any claim against best fixed, any claim in ENV-B, or any claim under speed shifts.

**Correction.** The results report did contain these six tests (Table D), but its narrative ("any advantage under distribution shift: 0 of 16") and my chat summary omitted them. The accurate wording is: *no confirmatory advantage under shift; registered secondary advantages over the latency-aware tree and rule baselines in ENV-A under latency shifts.*

# 5. Reproducibility

- **Script.** `scripts/e123_analysis.py`, unchanged since commit **6d79413** (v8.6.2, 9 Dec, before any test-seed result). SHA-256 `614e60dd…c5aef4d710`, identical at the run commit 25f070e and the package commit 33feaa5. Run once at 16 Dec 2026 01:01 UTC.
- **Dependencies.** Python 3.13.18, numpy 2.5.3, pandas 3.0.5, scipy 1.18.1, scikit-learn 1.9.1 (`requirements-analysis.txt`).
- **Inputs.**
  - the package's `raw/e123_{A,B}/<model>/confirm_*.jsonl` and `selection_kappa_*.json`;
  - the frozen v8.5 best-fixed selections `results/{final,envb2}/<model>/selection.json`;
  - `protocol/shift_validity.json` (descriptive only).

  The frozen files are in the reproducibility bundle, with SHA-256 sums.
- **Command.**
  `python scripts/e123_analysis.py --A raw/e123_A --B raw/e123_B --out reanalysis`, then
  `python verify_reproduction.py registered_output/e123_results.json reanalysis/e123_results.json`.
- **Verified here.** Starting from the delivered package zip, the rerun is identical in every value; only the absolute `path` strings differ. `describe.csv` and `choices.csv` are byte-identical.
- **Independent audit.** `audit/audit_e3.py` re-implements the metrics without importing the project code. `audit/plot_reliability.py` draws the diagrams.

# 6. Deviations and limits of this audit

- No frozen artifact, threshold, baseline or registered test was changed or rerun as a new analysis. Re-executing the registered script was done only to verify reproducibility.
- The "true target moving" stratum is a post-hoc audit definition: episode target motion and the tag being the identified target. The JSONL does not store per-tag true velocity. All post-hoc strata are descriptive.
- No registered policy re-localizes unconditionally. The equivalence of the primary's final step to "always re-localize" is therefore an observed behaviour on these seeds, not a tested comparison. Testing it would need a new pre-registered comparison on fresh seeds.
