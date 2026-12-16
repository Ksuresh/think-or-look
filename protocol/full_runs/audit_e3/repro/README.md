# Reproducing the registered E1–E3 analysis (Think More or Look Again?)

Registered analysis: `scripts/e123_analysis.py`, unchanged since commit **6d79413** (v8.6.2, before any test-seed result).
SHA-256 `614e60ddbadd9f1b2ab18ce58745435bb77b663ce85e7199c35385c5aef4d710`; identical at the run commit 25f070e and the package commit 33feaa5.
Single registered run: 16 Dec 2026, 01:01 UTC (`registered_output/analysis_run_utc.txt`).

## Inputs
1. Raw episode JSONL from `think_or_look_E1-E3_results_package.zip`: `raw/e123_A`, `raw/e123_B`
   (per model: `confirm_*.jsonl`, `selection_kappa_*.json`).
2. Frozen v8.5 best-fixed selections (in this bundle): `results/final/<model>/selection.json` (ENV-A),
   `results/envb2/<model>/selection.json` (ENV-B).
3. `protocol/shift_validity.json`: descriptive graspability reference only (no test depends on it).
Hashes: `SHA256SUMS`.

## Steps
```
python3.13 -m venv .venv && . .venv/bin/activate
pip install -r requirements-analysis.txt
unzip think_or_look_E1-E3_results_package.zip            # gives think_or_look_E1-E3_results_package/raw
P=think_or_look_E1-E3_results_package/raw
python scripts/e123_analysis.py --A $P/e123_A --B $P/e123_B --out reanalysis     # ~25 s
python verify_reproduction.py registered_output/e123_results.json reanalysis/e123_results.json
cmp reanalysis/describe.csv registered_output/describe.csv && cmp reanalysis/choices.csv registered_output/choices.csv
```
Expected: `IDENTICAL` (bootstrap seeds are fixed; only absolute `path` strings differ between machines).
Run from this folder: the script resolves the frozen inputs relative to its own location.

## Independent E3 audit (does not import the project code)
```
python audit/audit_e3.py --raw $P --registered registered_output/e123_results.json --out audit_out   # ~4 min
python audit/plot_reliability.py audit_out/reliability_bins.csv audit_out
```
