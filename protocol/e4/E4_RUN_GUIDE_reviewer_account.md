---
title: "E4 full run on Kaggle: instructions"
subtitle: "Think More or Look Again? Code v8.7.0, registration 1f7c859. Smoke test passed 16 Dec; full run authorized 17 Dec."
---

**Total GPU needed:** about 12 hours, i.e. two sessions of 5–6 hours each. The Kaggle weekly GPU quota is 30 hours. The account must be phone-verified so that GPU and Internet can be enabled.

# Files (3)

| File | What it is |
|---|---|
| `think-or-look-code.zip` | Code v8.7.0: the registered commit, with the frozen policies and the E4 plan. |
| `think-or-look-e123-input.zip` | The frozen v8.5 artifacts (estimators, calibration, request caches) that the pipeline verifies against its hash manifest. |
| `tol_kaggle_e4_full.ipynb` | The run notebook. It is identical to the registered notebook except that the plan is preset to the full E4 block. |

# One-time setup (about 10 minutes)

1. **Kaggle → Datasets → New Dataset.** Upload `think-or-look-code.zip`, name it `think-or-look-code`, and create it. Kaggle unzips it automatically.
2. **New Dataset** again: upload `think-or-look-e123-input.zip` and name it `think-or-look-e123-input`.
3. **Kaggle → Code → New Notebook → File → Import Notebook** and choose `tol_kaggle_e4_full.ipynb`.
4. In the notebook's right-hand panel:
   - **Add Input:** add both datasets, and only these two.
   - **Accelerator:** GPU T4 × 2.
   - **Internet:** On.

The notebook finds both datasets automatically, whatever their names. No tokens or secrets are needed.

# Run 1: Qwen (about 5–5.5 h)

1. In the first code cell, keep `ACCOUNT = 'A'` and check that `PLAN = 'kaggle_run/plan_e4.yaml'`. Change nothing else.
2. Click **Save Version → Save & Run All (Commit)**. This runs in the background, so the browser can be closed.
3. **Check after about 25 minutes** (open the version → Logs):
   - an early line shows `version v8.7.0 2026-12-16 E4`;
   - the line `... -m tol.pipeline /kaggle/working/code/configs/e4/A_nominal.yaml --stage confirm --model qwen3vl8b` appears;
   - progress shows `25/1300 done (0 errors)`.

   Later it switches to `configs/e4/B_nominal.yaml`, with progress out of **1200**.

   **If you see `configs/e123` or `/390`, cancel the run immediately.** It would be the wrong plan.
4. When it finishes, download `results_A_<date>.zip` from the version's **Output** tab and send it to Elavarasan.

# Run 2: InternVL (about 6 h)

The same notebook with `ACCOUNT = 'B'`, then **Save & Run All** again. The log should show `--model internvl35-8b`. Download `results_B_<date>.zip` and send it.

The two runs may be started one after the other or, if the account allows two GPU sessions at once, in parallel.

# If a session stops early (time limit or error)

Add that run's output (the `results_…zip`) as an extra **Input** to the notebook, then run again with the same `ACCOUNT`. The pipeline resumes from where it stopped. **Please note every restart**; each one is recorded in the integrity report.

# Rules for the record

- Do not change any setting other than `ACCOUNT`.
- Do not open or look at results inside the zips. They are analysed once, after both models finish (registered analysis).
- The earlier accidental `plan_e123` session stays quarantined and is not used.
