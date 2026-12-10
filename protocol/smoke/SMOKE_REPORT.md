---
title: "Think More or Look Again? — E1–E3 smoke-test report (seeds 110–112)"
date: "10 December 2026"
---

**Verdict: all pre-registered smoke criteria pass for both models (C1, C2, C4, C5, O1–O3).** No outcome from the smoke seeds was analysed, and no test-seed (80–109) episode has been run.

# 1. Runs

| | Qwen3-VL-8B-Instruct | InternVL3.5-8B |
|---|---|---|
| Code | `1e2d605` (v8.6.2) | `68ac6ee` (v8.6.3) |
| Hardware | Kaggle, 2× T4, vLLM, tensor-parallel 2 | same |
| Jobs | 12 of 12 (6 conditions × 2 environments) | 12 of 12 |
| Session wall time | 4.5 h | 2.8 h |

The v8.6.3 change between the two runs is performance only (section 6). Its outputs are identical to v8.6.2, as tested.

# 2. Completion (C1): pass

Every stage and condition is complete for both models in both environments:

- **confirm:** 6 conditions × 2 environments × 2 models = 24 runs, every row present.
- **kselect:** κ = 1.5, κ = 2 and combined, × 2 environments × 2 models = 12 runs, all done.

Each ENV-A confirm run covers 39 episodes (13 families × 3 seeds) on nominal and κ, and 12 episodes on the moving-family conditions. ENV-B confirm runs cover 18 and 6 episodes respectively.

# 3. Failure rates (C2): pass

| | Model calls | Parse failures | Infrastructure failures | Unresolved |
|---|---|---|---|---|
| Qwen | 14,097 | 0 (0.00%) | 0 | 0 |
| InternVL | 14,151 | 2 (0.01%) | 0 | 0 |
| Threshold | | ≤ 5% per condition and model | | 0 after one resume |

The highest parse-failure rate in any single condition and model was 0.03%. Parse failures count as abstentions by the model, not as missing data.

# 4. Frozen artifacts (C4) and test-seed isolation (C5): pass

- **Frozen artifacts:** all 26 hashes match `protocol/frozen_v85_manifest.json` (source commit `d57367b`), and every confirm run recorded the same manifest.
- **Isolation:** zero result rows, cache entries or frames from seeds 80–109.

# 5. Oracle criteria (O1–O3): pass

| Criterion | Checked | Failures |
|---|---|---|
| **O1** executor agreement: grasp success if and only if oracle validity = 1 (grasp tag denotes the target) | 4,940 executed picks | **0** |
| **O2** mode plumbing: validity value used = declared mode's value (prob, det, none, oracle; including the final-step-only variants) | 6,202 final-step questions | **0** |
| **O3** no non-oracle policy used the oracle | all rows | **0** |

The six leakage tests pass at both smoke commits.

# 6. Runtime and the v8.6.3 change

In the Qwen smoke run, 73–89% of session time in the conditions with E3 variants went to `pf_validity_oracle`, a policy that makes no model calls. The cause was a per-time Python loop in the oracle's landing check. The loop is CPU-bound, and that CPU time slowed every other worker thread.

Change v8.6.3 (`68ac6ee`) computes the same rule in one array operation:

- Exact equality was tested in every family, at speeds ×1 and ×2, for every object and with jittered grasps.
- A mock run gives identical rows under the old and new code.
- 210 tests pass, and the frozen hashes are unchanged.

The InternVL smoke run, on v8.6.3, confirms the gain on the GPU:

| ENV-A condition | Qwen, before | InternVL, after |
|---|---|---|
| nominal | 107 min | 12.9 min |
| speed ×1.5 | 33 min | 5.6 min |
| speed ×2 | 35 min | 6.0 min |

**Projected full runs (seeds 80–109).** Confirm time is scaled ×10, from 3 seeds to 30. κ re-selection runs on the fixed validation block and is not scaled. A 15% retry allowance is included.

| Model | Projection | Basis |
|---|---|---|
| InternVL | 9.1 h; **10.4 h with retries** | measured on v8.6.3 |
| Qwen | about 8.4 h; **about 10 h with retries** | measured on v8.6.2 with the oracle CPU time removed; the v8.6.2 measurement itself was 35.7 h |

Each model needs one or two 11 h Kaggle sessions. The two models run in parallel on two accounts.

# 7. Deviations since the pre-registration commit (`9a67004`)

| Commit | Change | Type |
|---|---|---|
| `5a4bbba` v8.6.1 | reviewer clarifications: shift-validity measurements, executor workspace check, E3-A populations, E3 final-step variants, executor-consistent oracle, O1–O3, smoke report | reviewed and accepted |
| `6d79413` v8.6.2 | F3 gate withdrawn (all 16 comparisons confirmatory, Holm over the full family); reporting additions | reviewer decision |
| `1e2d605` | notebook self-test shortened | infrastructure |
| `68ac6ee` v8.6.3 | vectorised oracle landing check | performance only; outputs identical |

No frozen allocator, estimator, prompt, utility weight, selection threshold, baseline or registered statistical test has changed.

# 8. Next step

Full E1–E3 runs on seeds 80–109 with code `68ac6ee`:

- Qwen and InternVL on separate Kaggle accounts, using the pre-registered plan `plan_e123.yaml`.
- `scripts/e123_analysis.py` is then run once.

We will return the raw JSONL, configurations, analysis outputs, confidence intervals and a hypothesis-level interpretation before any manuscript change.
