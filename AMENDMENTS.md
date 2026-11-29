# Protocol amendments (to be reported in the manuscript, Sec. "Deviations from the pre-registered protocol")

All amendments were made on pilot data (seeds 0-19). The final validation and test blocks (seeds 40-79) were
never used during design. The pilot's seeds 0-19 are reused only for fitting estimators (calibration block).

| # | Change | Reason (pilot evidence) |
|---|--------|-------------------------|
| A1 | Gemma-3 replaced by InternVL3.5-8B as second model family | Gemma-3 fp16 numerically unstable on T4 GPUs |
| A2 | Calibration branches collected live (cheap probe, then each intervention from the same state) | Needed for stage-1/2 estimators without off-policy correction |
| A3 | Latency model L = a + b·prompt + c·completion fitted with non-negative least squares | Ordinary least squares gave a negative prompt coefficient |
| A4 | Factorial uses clean perception and raw execution; allocator experiments use perturbed perception | Separates model identification (C3) from execution effects (C1/C2) |
| A5 | Evidence validity uses an empirical-Bayes speed prior (Rice likelihood) | Flat prior was badly pessimistic for long calls |
| A6 | Belt speeds varied per family (S5 {1,2,3,4}, S9 {1,1.5,2}, S5D/S5D0 {1,3} cm/s) | Single speed gave no signal for the swap sweep (H6) |
| A7 | Cost-aware tie-break: among interventions within δ of the best predicted utility take the cheapest; δ chosen on validation from {0,.01,.02,.05,.1,.2} | Allocator chased estimation noise |
| A8 | Memory-frame → fresh-frame hand-off associates tags by position (5 cm gate) | Identity-following tags leaked ground truth across the memory gap |
| A8b | Identity-swap rate ε excludes memory-gap hand-offs (those are modelled by the memory rate h) | ε inflated ~10× (0.047 vs 0.005) |
| A9 | Re-localization of a tag decided on a memory frame keeps the memory decay exp(−hM) | Allocator believed re-localization repaired stale memory (predicted validity 0.995); with A8 it grasps the object now at the remembered spot |
| A10 | Primary allocator = probe-free variant (decides from scene features and physics, without first asking the model); the probe-based allocator is reported as an ablation. H8 vs best fixed policy becomes non-inferiority with margin 0.10 utility (IUT with superiority vs budget-matched escalation unchanged) | Pilot: the cheap single-view answer is confidently wrong in occlusion/ambiguity scenes (verbal confidence ≈0.98), which misled the probe-based allocator; superiority vs the best fixed policy needed ~3,200 episodes, non-inferiority ~190 |

Other final-run settings changed from the pilot: calibration 40 seeds/family (was 10); Thinking max tokens 4096
(17% truncation at 3072); factorial on the test block only; secondary λ_t sweep {0, .01, .03, .05, .1}.
H7 is kept as pre-registered (pilot agreement 0.5–0.83 against an equivalence bound of 0.90; expected not supported).
