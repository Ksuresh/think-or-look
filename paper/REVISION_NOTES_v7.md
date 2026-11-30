# Revision notes v7 (30 Nov 2026) — InternVL3.5 allocator results, pooled tests, robustness checks

Source of every number: results/final (merge of account A and account B, code v7).

## Data
- Account B (InternVL3.5-8B) finished all stages (latency_refit, factorial, collect, fit, stage3, validate, test,
  sweep, lamsweep). Merged with `scripts/merge_results.py results/final(A) results_B`; every InternVL file equals
  account B's output, call caches have the same keys and answers. Qwen files unchanged.
- `python -m tol.analysis` re-run on both families: Qwen-only numbers unchanged; pooled H4, H6, H7, H8 updated.

## Results changed or added
- H8 (pooled, 780 episode-model pairs): vs best fixed −0.013 [−0.029, 0.003], non-inferiority p 3e-25;
  vs budget-matched +0.269 [0.212, 0.326], p 7e-20. Holm-significant. Superiority as registered: p 0.94.
  InternVL alone: best fixed = always look; −0.014 [−0.040, 0.012]; vs budget-matched +0.312 [0.228, 0.396].
- Price of time, InternVL: 0 −0.026; .01 −0.014; .03 +0.012; .05 +0.065 [0.017, 0.114]; .1 +0.140 [0.062, 0.218]
  (best fixed becomes cheap at 0.1).
- H6: 50/50 cells agree (25 per family), p 9e-16. Static-scene re-localization effect now −0.012 [−0.022, −0.002]
  (was −0.009, n.s.); text changed from "no effect" to "slightly lowered, as Prop. 3 predicts (ε* = 0)".
- H4 pooled: log loss 0.288 vs 0.193 (still not supported); utility difference −0.000 [−0.016, 0.015].
- H7 pooled: agreement 0.75 (Qwen 0.87, InternVL 0.63), not supported.
- Table V: InternVL columns (U, G, W, A, T) for every policy; table/tree rows split; now a full-width table.
- Table VI: InternVL rows added.
- C4: mixed-effects logistic regression (family fixed effect, random intercept per episode) and GEE check,
  `scripts/robustness.py` → results/final/analysis/robustness.json. View OR 2.7, view×physical uncertainty OR 169,
  reasoning OR 0.78, voting 1.06, family 0.96 (GEE p 0.82).
- Statistics paragraph now states what is computed: one-sided paired t-tests with normal 95% intervals (primary),
  episode bootstrap and sign-flip permutation (10,000 each) as a check; unit for H8 = episode x model.
- Fig. 1 regenerated with all twelve families (`scripts/render_gallery.py --seed 3 --cols 6`), rendered with
  MuJoCo 4.0.1.
- Abstract, findings in brief, Discussion and Conclusion state the two-family result.

## Remaining before submission
- Authors and affiliations, short author list, journal name (red placeholders on page 1).
- Length: 14 pages in IEEEtran journal format; RA-L allows 6 + 2 paid pages, so RA-L needs a short version or
  choose T-RO / a journal without a tight page limit.
- Repeat the related-work audit (stated in the paper).

## v7.1 check (30 Nov 2026) — independent re-verification against results/final
All numbers in v7 recomputed from the released result files (tol.analysis + scripts/robustness.py): match.
Wording fixes (no numbers changed):
1. Abstract: the 0.10 non-inferiority margin was an amendment (A10), not pre-registered → "a 0.10 margin set on pilot data before the final runs".
2. Intro findings + Conclusion: "best fixed configuration chosen in hindsight" → "selected on validation seeds" (it was not an oracle).
3. Protocol/Splits: leave-one-scenario-out and ENV-B split sentences now behind \ifenvb (not run in this version).
4. Threats: "Both environments use a scripted executor" → "The executor is scripted"; weight grid → sweep over the price of time only.
