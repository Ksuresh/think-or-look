"""Render the E1-E3 results tables (markdown) directly from e123_results.json, so no number is transcribed by hand.

    python scripts/make_results_report.py --results <analysis>/e123_results.json --integrity-dir protocol/full_runs \
        --out protocol/full_runs/RESULTS_TABLES.md
"""
import argparse
import json
from pathlib import Path

M = ["qwen3vl8b", "internvl35-8b"]
MN = {"qwen3vl8b": "Qwen", "internvl35-8b": "InternVL"}


def ci(v, nd=3):
    return f"{v['mean']:+.{nd}f} [{v['ci95'][0]:+.{nd}f}, {v['ci95'][1]:+.{nd}f}]"


def pv(p):
    return "—" if p is None else ("<0.001" if p < 0.001 else f"{p:.3f}")


def verdict(v):
    return {True: "**reject H0**", False: "not rejected", None: "—"}[v.get("reject")]


def fam_table(F, name, per_model=True):
    rows = ["| Comparison | n | Δ utility, 95% CI (both models) | d_z | p | p (Holm) | Decision |"
            + (" Qwen Δ [CI] | InternVL Δ [CI] |" if per_model else ""),
            "|---|---|---|---|---|---|---|" + ("---|---|" if per_model else "")]
    for k, v in F[name].items():
        line = f"| {k} | {v['n']} | {ci(v)} | {v['d_z']:+.2f} | {pv(v['p'])} | {pv(v.get('p_holm'))} | {verdict(v)} |"
        if per_model and v.get("per_model"):
            line += "".join(f" {ci(v['per_model'][m])} |" for m in M)
        elif per_model:
            line += " — | — |"
        rows.append(line)
    return "\n".join(rows)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", required=True)
    ap.add_argument("--integrity-dir", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    r = json.loads(Path(a.results).read_text())
    F = r["families"]
    out = []

    out.append("## A. Data integrity and completeness\n")
    out.append("| Model | Runs | Policy-episodes (got / expected) | Seeds | Code | Frozen hashes | Infra failures | Parse failures / model calls |")
    out.append("|---|---|---|---|---|---|---|---|")
    for m in M:
        it = json.loads((Path(a.integrity_dir) / f"integrity_{m}.json").read_text())
        e = [v for k, v in it.items() if k != "all_pass"]
        got = sum(x["unique"] for x in e); exp = sum(x["expected"] for x in e)
        pf = sum(x["parse_failures"] for x in e); calls = sum(x["model_calls"] for x in e)
        out.append(f"| {MN[m]} | {len(e)} | {got:,} / {exp:,} | 80–109 only | "
                   f"{'v8.6.4' if all(x['code_version']=='v8.6.4' for x in e) else 'MIXED'} | "
                   f"{'all match' if all(x['manifest_ok'] for x in e) else 'MISMATCH'} | "
                   f"{sum(x['infra_errors_logged'] for x in e)} | {pf} / {calls:,} |")
    out.append(f"\nMissing-data rule (>5% missing → incomplete): incomplete conditions = {r['completeness']['incomplete'] or 'none'}. "
               f"Registered test counts: {r['counts']}.\n")

    out.append("## B. E2 — nominal conditions (F1 primary, F2 secondary)\n")
    out.append("Δ = probe-free allocator minus comparator, realised utility per episode, the two models averaged within episode. "
               "Non-inferiority (NI): H0 Δ ≤ −margin; superiority: H0 Δ ≤ 0; one-sided α = 0.025.\n")
    out.append(fam_table(F, "F1_E2_primary"))
    out.append("")
    out.append(fam_table(F, "F2_E2_secondary"))

    out.append("\n## C. E1 — distribution shifts, all 16 confirmatory comparisons (F3, Holm over 16)\n")
    out.append("Under κ the comparators are the latency-aware versions (trees adjusted for expected extra latency; best fixed and "
               "rule re-selected on validation seeds). The final column is the descriptive graspability reference "
               "(both policies ≥ 95% of moving targets graspable at their own median decision time, geometric pre-check); "
               "it did not affect the test.\n")
    rows = ["| Comparison | n | Δ (both models) | p (Holm) | Decision | Qwen Δ | InternVL Δ | ≥95% reference |", "|---|---|---|---|---|---|---|---|"]
    for k, v in F["F3_E1_primary"].items():
        rows.append(f"| {k} | {v['n']} | {ci(v)} | {pv(v.get('p_holm'))} | {verdict(v)} | {ci(v['per_model']['qwen3vl8b'])} | "
                    f"{ci(v['per_model']['internvl35-8b'])} | {'yes' if v['graspability_reference']['all_at_or_above_95'] else 'no'} |")
    out.append("\n".join(rows))

    out.append("\n## D. E1 secondary (F4, Holm over 36)\n")
    out.append(fam_table(F, "F4_E1_secondary"))

    out.append("\n## E. Pooled (supplementary; equal weight per environment; intervals only, no tests)\n")
    out.append("| Comparison | Pooled Δ [95% CI] |\n|---|---|")
    for k, v in r["pooled_supplementary"].items():
        out.append(f"| {k} | {ci(v)} |")
    out.append(f"\nEnvironments disagreeing on a registered claim: {r['environments_disagree_on'] or 'none'}.\n")

    out.append("## F. Where E1 differences come from: earlier action vs intervention selection (descriptive)\n")
    out.append("Per model and comparison: share of episodes / contribution to the mean Δ. timing = target graspable at action for "
               "only one policy, same interventions; selection = different interventions, same graspability; both; neither. "
               "Contributions sum to the mean. Associations, not causal effects.\n")
    out.append("| Comparison [model] | Mean Δ | Δ decision time (s) | timing | selection | both | neither |")
    out.append("|---|---|---|---|---|---|---|")
    for k, v in r["difference_decomposition"].items():
        if any(s in k for s in ("speed", "kappa")):
            c = lambda s: f"{v[s]['share']:.2f} / {v[s]['contribution']:+.3f}"
            out.append(f"| {k} | {v['mean_diff']:+.3f} | {v['mean_decision_time_diff']:+.2f} | {c('timing')} | {c('selection')} | {c('both')} | {c('neither')} |")

    out.append("\n## G. ENV-B speed ×2 and κ = 2 against the best fixed configuration (moving-target episodes)\n")
    out.append("| Comparison [model] | Policy | Graspable at action | Task success | Out of reach | Utility | Decision time (s) |")
    out.append("|---|---|---|---|---|---|---|")
    for k, v in r["envb_best_fixed_focus"].items():
        for lab in ("allocator", "best_fixed"):
            x = v[lab]
            out.append(f"| {k} | {x['policy']} | {x['graspable_at_action']:.3f} | {x['task_success']:.3f} | {x['out_of_reach']:.3f} | {x['utility']:+.3f} | {x['decision_time']:.2f} |")
        out.append(f"| {k} | best fixed at nominal speed | {v['best_fixed_nominal_graspable_at_action']:.3f} | | | | |")

    out.append("\n## H. E3 — validity estimation (F5, Holm over 6)\n")
    out.append(fam_table(F, "F5_E3"))
    out.append("\nTwo-sided F5 p-values are halved onto the one-sided α = 0.025 scale before Holm, as registered; "
               "Brier Δ < 0 means the probabilistic estimate is better.\n")
    out.append("### H.1 Decision-level ablation (descriptive)\n")
    out.append("total = U(prob) − U(X); final-step = U(prob) − U(prob planning, X final step), identical evidence; selection = total − final-step.\n")
    out.append("| Env / mode X | Total | Final-step effect | Selection effect | Same evidence (full variant) | Same evidence (final-step variant) |")
    out.append("|---|---|---|---|---|---|")
    for k, v in r["e3_decomposition"].items():
        out.append(f"| {k} | {ci(v['total'])} | {ci(v['final_step'])} | {ci(v['selection'])} | {v['same_evidence_full_variant']:.2f} | {v['same_evidence_final_variant']:.2f} |")
    out.append("\n### H.2 Calibration (E3-A, primary allocator, nominal; descriptive)\n")
    out.append("| Population | Stratum | n | Base rate | Brier prob / det | ECE prob / det | AUROC prob / det |")
    out.append("|---|---|---|---|---|---|---|")
    for k, v in r["e3a_populations"].items():
        if k.endswith("act_now"):
            for s, m in v["strata"].items():
                p, d = m["pred_prob"], m["pred_det"]
                out.append(f"| {k} (eligible {v['eligible_fraction']:.2f}) | {s} | {p['n']} | {p['base_rate']:.3f} | {p['brier']:.3f} / {d['brier']:.3f} | "
                           f"{p['ece']:.3f} / {d['ece']:.3f} | {p['auroc'] if p['auroc'] is None else round(p['auroc'],3)} / {d['auroc'] if d['auroc'] is None else round(d['auroc'],3)} |")
        else:
            for h, st in v.items():
                for s, m in st.items():
                    p, d = m["pred_prob"], m["pred_det"]
                    out.append(f"| {k} {h} | {s} | {p['n']} | {p['base_rate']:.3f} | {p['brier']:.3f} / {d['brier']:.3f} | "
                               f"{p['ece']:.3f} / {d['ece']:.3f} | {p['auroc'] if p['auroc'] is None else round(p['auroc'],3)} / {d['auroc'] if d['auroc'] is None else round(d['auroc'],3)} |")

    out.append("\n## I. Per-policy outcomes, nominal condition (full table for all conditions: policy_outcomes.csv)\n")
    out.append("| Env | Model | Policy | Utility | Task success | Correct abstain | Unneeded abstain | Wrong action | Decision time (s) | Graspable at action |")
    out.append("|---|---|---|---|---|---|---|---|---|---|")
    keep = ("allocator_probe_free", "allocator", "allocator_tree_pf", "allocator_tree", "rule", "budget_matched_escalation",
            "fixed_none", "fixed_look", "fixed_look_sample", "fixed_look_think")
    for x in r["policy_outcomes"]:
        if x["condition"] == "nominal" and x["policy"] in keep:
            g = x.get("graspable_at_action")
            out.append(f"| {x['env']} | {MN[x['model']]} | {x['policy']} | {x['utility']:+.3f} | {x['task_success']:.2f} | {x['correct_abstain']:.2f} | "
                       f"{x['unneeded_abstain']:.2f} | {x['wrong_action']:.2f} | {x['decision_time']:.1f} | {'' if g is None else f'{g:.3f}'} |")
    Path(a.out).write_text("\n".join(out) + "\n")
    import csv
    po = r["policy_outcomes"]
    with open(Path(a.out).with_name("policy_outcomes.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(po[0].keys())); w.writeheader(); w.writerows(po)
    print("written", a.out)


if __name__ == "__main__":
    main()
