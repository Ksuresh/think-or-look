# Reviewer authorization: full E4 execution (17 Dec 2026, 04:52 IST)

The smoke test (seeds 190-192, both models) passed. Full registered execution is authorized with code v8.7.0 and
registration 1f7c859:

- Qwen3-VL-8B and InternVL3.5-8B: ENV-A seeds 200-299, ENV-B seeds 200-399.
- All five arms and the shared upstream planning preserved; the 26 frozen artifacts and registered policies unchanged.
- No inspection of intermediate test outcomes for tuning or selection.
- The registered analysis script (scripts/e4_analysis.py, SHA-256 in E4_REGISTRATION.json) is not changed after test
  execution begins.

## Quarantine
The accidental, incomplete session of 16 Dec (code v8.7.0, plan_e123.yaml: an E1-E3 nominal rerun on seeds 80-109,
stopped after about 1.5 h) stays quarantined. Its output was never downloaded. It is not merged with the original
E1-E3 results and is not used in any analysis.

## After both models finish
1. Verify completeness, seed isolation and all registered hashes (scripts/e4_register.py --verify, scripts/e4_integrity.py).
2. Verify identical planning fingerprints and model-call keys across the five arms.
3. Verify oracle query isolation and executor agreement.
4. Run scripts/e4_analysis.py exactly once.
5. Return the raw data, manifests, integrity report, A1/A2 results, per-model and per-environment comparisons,
   confidence intervals, TOST results and the cost-sensitivity analysis (labelled as approved on 16 Dec).

No manuscript edits until the reviewer has reviewed the complete E4 results.
