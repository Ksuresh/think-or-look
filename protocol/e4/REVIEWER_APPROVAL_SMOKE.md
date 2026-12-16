# Reviewer approval for the E4 smoke test (16 Dec 2026, 13:37 IST)

The registered protocol v8.7.0 (E4_REGISTRATION.json, commit 1f7c859) is approved for the Kaggle smoke test (seeds 190-192,
both models). The full registered block (A 200-299, B 200-399) follows once the smoke test passes. No further conceptual
protocol revisions are required.

## Reporting qualifications (apply in all E4 reports; the registered files are unchanged)
1. Offline cost sensitivity: it uses the RC arm's post-re-localization outcome for every re-localization branch. Report this
   explicitly as an approximation. Label the analysis "final-step decision sensitivity under fixed upstream planning". Never
   describe it as an exact simulation of every policy under higher re-localization costs.
2. Report Qwen and InternVL separately, particularly A1/A2 and the decision-time validity contingency tables
   (e4_adaptivity.csv already holds per-model rows). The pooled-within-episode analysis must not conceal model disagreement.

## Required before full execution (smoke report)
- Job completion and parse-failure report.
- Identical planning fingerprints and model-call cache-key verification.
- Frozen artifact hash verification.
- Oracle query counts by arm.
- Executor agreement checks.
- A1/A2 analysis dry-run output (smoke seeds; execution check only, not interpreted).
- Cost-sensitivity dry-run output (same status).
- Runtime projections.
- Confirmation that test seeds 200-399 remain untouched.

No change to the frozen estimators, allocator, prompts, thresholds, utility weights, baselines or registered analysis.
