# Revision notes v6 (29 Nov 2026) — results from the final runs (code v7)

Source of every number: results/final (repo Ksuresh/think-or-look).

## Scope changes
- Models: Gemma-3-12B replaced by InternVL3.5-8B (A1); two families + Qwen3-VL-8B-Thinking checkpoint.
- ENV-B text kept behind `\ifenvb` (off): arXiv v1 is ENV-A only; ENV-B + leave-one-scenario-out = phase 2.
- S5-D0 described as a matched control (not a 13th family). Perception defaults stated (6 mm, 0.03, 0.02).
- New paragraph "Memory frames" (positional tag association, A8).

## Method
- New subsection "Primary form: deciding before any model call" (probe-free allocator, A10); Algorithm 1 line 2 probe optional.
- Tie-break δ paragraph (A7). Alternative allocator (v) is now the probe-based form.

## Protocol
- Seed blocks 0–39 / 40–49 / 50–79; factorial on test; Thinking + H6 sweep on seeds 50–64; δ=0.05, m_eq=0.10.
- Temperature×count ablation, episode oracle and full weight grid dropped; λ_t sweep instead.
- New subsection "Deviations from the pre-registered protocol" + Table (A1–A10).

## Results/Discussion/Conclusion written. Remaining TBD (red):
- Abstract last sentence and Table V column: InternVL3.5 allocator results (account B running).
- C4: InternVL allocator, mixed-effects regression.
- Fig. 1: add the four variants.
- Authors, journal name.
