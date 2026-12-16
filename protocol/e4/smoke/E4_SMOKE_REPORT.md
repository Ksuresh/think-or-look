---
title: "Think More or Look Again? — E4 smoke report (seeds 190–192)"
subtitle: "Code v8.7.0, registration 1f7c859. 16 December 2026. Smoke outcomes are an execution check only and are not interpreted."
---

# Verdict

**The smoke test passes for both models.** All the checks the reviewer listed are met. Per the reviewer's approval of 16 December, the full registered block (ENV-A 200–299, ENV-B 200–399) proceeds next. No registered file has changed: `scripts/e4_register.py --verify` reports REGISTRATION INTACT.

# 1. Job completion and parse failures

| Env / model | Records (got / expected) | Missing | Duplicates | Seeds outside 190–192 | Infrastructure errors | Model calls (primary) | Parse failures |
|---|---|---|---|---|---|---|---|
| A/qwen3vl8b | 195 / 195 | 0 | 0 | 0 | 0 | 33 | 0 |
| A/internvl35-8b | 195 / 195 | 0 | 0 | 0 | 0 | 37 | 0 |
| B/qwen3vl8b | 90 / 90 | 0 | 0 | 0 | 0 | 15 | 0 |
| B/internvl35-8b | 90 / 90 | 0 | 0 | 0 | 0 | 15 | 0 |

Each environment-model pair ran in one session, with no reruns: 39 episodes in ENV-A and 18 in ENV-B, × 5 arms.

# 2. Frozen artifacts, planning fingerprints, cache keys, oracle queries, executor agreement

| Env / model | Manifest hash and code v8.7.0 | Fixed detector latency | Fingerprint mismatches | Cache-key mismatches | Fresh calls outside the primary | Oracle queries upstream | Oracle queries in non-oracle arms | Oracle queries in the oracle arm | Branch vs executed disagreements | Primary-RC vs RC-arm disagreements | RC arm direct acts |
|---|---|---|---|---|---|---|---|---|---|---|---|
| A/qwen3vl8b | ✓ | ✓ | 0 | 0 | 0 | 0 | 0 | 126 | 0 | 0 | 0 |
| A/internvl35-8b | ✓ | ✓ | 0 | 0 | 0 | 0 | 0 | 146 | 0 | 0 | 0 |
| B/qwen3vl8b | ✓ | ✓ | 0 | 0 | 0 | 0 | 0 | 51 | 0 | 0 | 0 |
| B/internvl35-8b | ✓ | ✓ | 0 | 0 | 0 | 0 | 0 | 62 | 0 | 0 | 0 |

How to read the columns:

- **Manifest hash.** The pipeline's `verify_frozen` checked all 26 frozen v8.5 artifacts against `protocol/frozen_v85_manifest.json` before running, and every record carries that manifest hash.
- **Fingerprints and cache keys.** All five arms of every episode share one planning fingerprint (SHA-256) and the same model-call cache keys. The four non-primary arms made no fresh model calls.
- **Oracle queries** are decision-time oracle queries. There were none before the final step in any arm, and none in any arm other than the validity-oracle diagnostic.
- **Executor agreement.** Wherever an arm acted directly or abstained, the logged branch matches the executed outcome and utility. Wherever the primary and the always-re-localize arm both re-localized, their outcomes match.

# 3. A1/A2 analysis dry run (execution check; not interpreted)

`scripts/e4_analysis.py` ran unmodified on the smoke output of both models. The adaptivity rows are produced for every arm, both per model and pooled within episode (the registered analysis), together with the decision × decision-time-validity counts. Rows for the Prob, Det and Oracle arms are shown below; the full table, including RC and NoRC, is in `e4_adaptivity.csv`.

| Env | Arm | Model | Final steps | Act (valid / invalid) | Re-localize (valid / invalid) | Abstain | A1 | A2 evaluable | A2 |
|---|---|---|---|---|---|---|---|---|---|
| A | Prob | both (registered) | 65 | 0 (0 / 0) | 64 (52 / 12) | 1 | False | False | False |
| A | Prob | internvl35-8b | 35 | 0 (0 / 0) | 34 (28 / 6) | 1 | False | False | False |
| A | Prob | qwen3vl8b | 30 | 0 (0 / 0) | 30 (24 / 6) | 0 | False | False | False |
| A | Det | both (registered) | 65 | 15 (15 / 0) | 49 (37 / 12) | 1 | True | True | True |
| A | Det | internvl35-8b | 35 | 8 (8 / 0) | 26 (20 / 6) | 1 | True | True | True |
| A | Det | qwen3vl8b | 30 | 7 (7 / 0) | 23 (17 / 6) | 0 | True | True | True |
| A | Oracle | both (registered) | 65 | 52 (52 / 0) | 12 (0 / 12) | 1 | True | True | True |
| A | Oracle | internvl35-8b | 35 | 28 (28 / 0) | 6 (0 / 6) | 1 | True | True | True |
| A | Oracle | qwen3vl8b | 30 | 24 (24 / 0) | 6 (0 / 6) | 0 | True | True | True |
| B | Prob | both (registered) | 26 | 0 (0 / 0) | 26 (17 / 9) | 0 | False | False | False |
| B | Prob | internvl35-8b | 14 | 0 (0 / 0) | 14 (8 / 6) | 0 | False | False | False |
| B | Prob | qwen3vl8b | 12 | 0 (0 / 0) | 12 (9 / 3) | 0 | False | False | False |
| B | Det | both (registered) | 26 | 20 (17 / 3) | 6 (0 / 6) | 0 | True | True | True |
| B | Det | internvl35-8b | 14 | 10 (8 / 2) | 4 (0 / 4) | 0 | True | False | False |
| B | Det | qwen3vl8b | 12 | 10 (9 / 1) | 2 (0 / 2) | 0 | True | False | False |
| B | Oracle | both (registered) | 26 | 17 (17 / 0) | 9 (0 / 9) | 0 | True | True | True |
| B | Oracle | internvl35-8b | 14 | 8 (8 / 0) | 6 (0 / 6) | 0 | True | True | True |
| B | Oracle | qwen3vl8b | 12 | 9 (9 / 0) | 3 (0 / 3) | 0 | True | False | False |

Per-model rows are produced alongside the pooled rows, as the reviewer requires, so any disagreement between the models stays visible.

# 4. Cost-sensitivity dry run (execution check; not interpreted)

**Final-step decision sensitivity under fixed upstream planning.** This is an approximation: every re-localization branch uses the always-re-localize arm's post-re-localization outcome. It is not an exact simulation of every policy under higher re-localization costs.

At the registered cost (0.005), the recomputed final-step choice reproduces each arm's actual logged decision in **100%** of cases for the Prob, Det and Oracle gates. This validates the recomputation.

| Env | Re-localization cost | Arm | Episodes | Mean utility | Direct-action rate |
|---|---|---|---|---|---|
| A | 0.005 | Det | 39 | 0.626 | 0.192 |
| A | 0.005 | NoRC | 39 | 0.347 | 0.821 |
| A | 0.005 | Oracle | 39 | 0.654 | 0.667 |
| A | 0.005 | Prob | 39 | 0.625 | 0.000 |
| A | 0.005 | RC | 39 | 0.625 | 0.000 |
| A | 0.02 | Det | 39 | 0.617 | 0.192 |
| A | 0.02 | NoRC | 39 | 0.347 | 0.821 |
| A | 0.02 | Oracle | 39 | 0.652 | 0.667 |
| A | 0.02 | Prob | 39 | 0.613 | 0.000 |
| A | 0.02 | RC | 39 | 0.613 | 0.000 |
| A | 0.05 | Det | 39 | 0.598 | 0.192 |
| A | 0.05 | NoRC | 39 | 0.347 | 0.821 |
| A | 0.05 | Oracle | 39 | 0.647 | 0.667 |
| A | 0.05 | Prob | 39 | 0.588 | 0.000 |
| A | 0.05 | RC | 39 | 0.588 | 0.000 |
| A | 0.1 | Det | 39 | 0.567 | 0.192 |
| A | 0.1 | NoRC | 39 | 0.347 | 0.821 |
| A | 0.1 | Oracle | 39 | 0.640 | 0.667 |
| A | 0.1 | Prob | 39 | 0.495 | 0.500 |
| A | 0.1 | RC | 39 | 0.546 | 0.000 |
| B | 0.005 | Det | 18 | 0.445 | 0.556 |
| B | 0.005 | NoRC | 18 | 0.113 | 0.722 |
| B | 0.005 | Oracle | 18 | 0.500 | 0.472 |
| B | 0.005 | Prob | 18 | 0.498 | 0.000 |
| B | 0.005 | RC | 18 | 0.498 | 0.000 |
| B | 0.02 | Det | 18 | 0.443 | 0.556 |
| B | 0.02 | NoRC | 18 | 0.113 | 0.722 |
| B | 0.02 | Oracle | 18 | 0.496 | 0.472 |
| B | 0.02 | Prob | 18 | 0.487 | 0.000 |
| B | 0.02 | RC | 18 | 0.487 | 0.000 |
| B | 0.05 | Det | 18 | 0.438 | 0.556 |
| B | 0.05 | NoRC | 18 | 0.113 | 0.722 |
| B | 0.05 | Oracle | 18 | 0.489 | 0.472 |
| B | 0.05 | Prob | 18 | 0.465 | 0.000 |
| B | 0.05 | RC | 18 | 0.465 | 0.000 |
| B | 0.1 | Det | 18 | 0.429 | 0.556 |
| B | 0.1 | NoRC | 18 | 0.113 | 0.722 |
| B | 0.1 | Oracle | 18 | 0.476 | 0.472 |
| B | 0.1 | Prob | 18 | 0.113 | 0.722 |
| B | 0.1 | RC | 18 | 0.429 | 0.000 |

# 5. Runtime projection for the full block

| Env / model | Smoke wall time (s) | s per episode (5 arms) | Test episodes | Projected hours |
|---|---|---|---|---|
| A/qwen3vl8b | 351 | 9.0 | 1300 | 3.25 |
| A/internvl35-8b | 369 | 9.47 | 1300 | 3.42 |
| B/qwen3vl8b | 87 | 4.81 | 1200 | 1.6 |
| B/internvl35-8b | 120 | 6.65 | 1200 | 2.22 |

Projected total per model: **Qwen 4.85 h, InternVL 5.64 h**, plus about 25 minutes of setup each. Each fits in one 12-hour Kaggle session; the pipeline also resumes automatically if a session ends.

# 6. Test seeds 200–399 untouched

A scan of the repository, the Kaggle input dataset, all E1–E3 outputs and both smoke result packages (2,063 files) found **no seed ≥ 200**. The smoke outputs contain only seeds 190–192.

# 7. Operator note (no effect on E4)

The first Qwen session on 16 December was accidentally started with the previous plan file (`plan_e123.yaml`). It re-ran the E1–E3 nominal job on the old test seeds 80–109 with code v8.7.0. It was stopped after about 1.5 hours, before completion; its output was not downloaded and will not be used. It touched no E4 seed (190–399) and has no effect on any registered result.

# 8. Files

The smoke check outputs, the integrity JSON and the dry-run tables are in `protocol/e4/smoke/` (commit recorded in the cover message).
