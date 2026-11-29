# Running the Env-A experiments on Kaggle (one account: `solo`; A/B split optional)

## 0. One-time setup (each account)
1. Upload this repo as a **Kaggle dataset** named `think-or-look-code` (zip upload is fine).
   You: upload. Friend: add your dataset (share it with them) or upload the same zip.
2. New notebook → *File → Import notebook* → `kaggle_run/tol_kaggle.ipynb`.
3. Notebook settings: **GPU T4 x2**, **Internet On**, add input `think-or-look-code`.
4. Set `ACCOUNT` in cell 1: **you = `A`**, **friend = `B`**.

## 1. Who runs what (`kaggle_run/plan.yaml`)
| Account | Model (served by vLLM) | Stages |
|---|---|---|
| A (you) | Qwen3-VL-8B-Instruct | smoke, latency, factorial, collect, fit, stage3, validate, test, sweep |
| A (you) | Qwen3-VL-8B-Thinking | smoke, latency, factorial (configuration-level comparison only) |
| B (friend) | InternVL3.5-8B | full chain as Qwen |

The accounts never depend on each other until analysis. Rough pilot budget (20 seeds x 13 families):
A ≈ 9–13 GPU-h, B ≈ 6–9 GPU-h. These are estimates: the `latency` stage prints the real per-call
cost after ~30 min; check it before committing the week's quota.

## 2. A session
*Save Version → Save & Run All (commit)*. The last cell:
- starts vLLM (tries 5 fallback flag sets for T4; the one that worked is in `serve_info_<model>.json`),
- runs the remaining stages of your account in order, each resumable,
- stops starting new work at `HOURS` (default 11 h), and writes `results_<ACCOUNT>_<time>.zip`
  after **every** stage (checkpoint).

## 3. Next session (resume)
1. From the finished version's *Output*, click **New Dataset** (e.g. `tol-results-a`).
   (Or add the notebook output itself as input.)
2. Add it as input, set `RESUME = '/kaggle/input/tol-results-a'`, Save & Run All.
Repeat until the log says `ALL DONE for this account`.

## 4. If a stage FAILS on the very first session (smoke)
- `smoke` prints the parse-fail rate and evidence-flag use per reasoning mode. Parse-fail > 5 % or
  empty answers → stop and send me `session_<ACCOUNT>.log` and `vllm_*.log`.
- `[serve] no working vLLM configuration`: vLLM could not run the model on T4. Fallback model for the
  pilot: `Qwen/Qwen2.5-VL-7B-Instruct` (known to serve on T4 with `--dtype half`); change `serve:` and
  the `model_id`s in `configs/kaggle_pilot.yaml`. This changes the Models paragraph of the paper.

## 5. After both accounts finish
Download both `results_*.zip`, unzip to two folders, then:
```
python scripts/merge_results.py results/pilot unzipA/results/pilot unzipB/results/pilot
python -m tol.analysis configs/kaggle_pilot.yaml --power      # local paths: edit `out:` first
```
`results/pilot/analysis/power.json` gives the seed counts per hypothesis → final seed blocks in the config.

## Rules (keep the study valid)
- Never edit `configs/kaggle_pilot.yaml` between sessions of the same run except `out`/paths.
- Never delete `call_cache_*.jsonl`: identical requests across policies must get identical answers.
- The latency stage must run alone (it does: one request at a time).
