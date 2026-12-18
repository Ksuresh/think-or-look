"""Render the E4 report tables (markdown) from the registered analysis outputs. Reporting only: reads
protocol/e4/results/analysis/* and the integrity JSON; computes nothing new except formatting and, in table M,
a descriptive count of episodes where Prob and RC differ (read from the raw JSONL).
    python scripts/make_e4_tables.py <analysis_dir> <integrity_json> <raw_dir_with_e4_A_e4_B> <out_md>
"""
import glob
import json
import sys
from collections import Counter
from pathlib import Path

import pandas as pd

A, I, RAW, OUT = sys.argv[1:5]
R = json.loads(Path(A, "e4_results.json").read_text())
integ = json.loads(Path(I).read_text())
ad = pd.read_csv(Path(A, "e4_adaptivity.csv"))
oc = pd.read_csv(Path(A, "e4_outcomes.csv"))
se = pd.read_csv(Path(A, "e4_sensitivity.csv"))
MOD = {"qwen3vl8b": "Qwen", "internvl35-8b": "InternVL", "both (registered)": "Both (registered)", "both": "Both"}
L = []


def f(x, d=3, sign=True):
    if x is None or (isinstance(x, float) and x != x):
        return "–"
    return f"{x:+.{d}f}" if sign else f"{x:.{d}f}"


def ci(c, d=3):
    return f"[{c[0]:+.{d}f}, {c[1]:+.{d}f}]"


def p(x):
    return "<1e-12" if x < 1e-12 else (f"{x:.2g}" if x < 0.001 else f"{x:.3f}")


# ---- A integrity
L.append("### Table A. Completeness and verification\n")
L.append("| Env / model | Records | Missing / dup / outside block | Infra errors | Parse failures / calls | Sessions (wall h) | Fingerprint / key mismatches | Fresh calls outside primary | Oracle queries: upstream / non-oracle arms / oracle arm | Executor disagreements | RC-arm direct acts | Pass |\n|---|---|---|---|---|---|---|---|---|---|---|---|")
for k, v in integ.items():
    if k == "all_pass":
        continue
    env, m = k.split("/")
    L.append(f"| {env} / {MOD[m]} | {v['rows']:,} / {v['expected']:,} | {v['missing']} / {v['duplicates']} / {len(v['seeds_outside_block'])} | "
             f"{v['infra_errors_logged']} | {v['parse_failures']} / {v['model_calls_primary']:,} | {v['sessions']} ({sum(v['session_wall_s'])/3600:.2f}) | "
             f"{v['upstream_sha_mismatch_episodes']} / {v['call_key_mismatch_episodes']} | {v['fresh_calls_in_non_primary_arms']} | "
             f"{v['oracle_queries_upstream']} / {v['oracle_queries_non_oracle_arms']} / {v['oracle_queries_oracle_arm']:,} | "
             f"{v['branch_disagreements'] + v['prob_rc_vs_rc_arm_disagreements']} | {v['rc_arm_direct_acts']} | {'✓' if v['pass'] else '✗'} |")

# ---- B confirmatory
L.append("\n### Table B. Confirmatory tests (per environment; Holm over 2, one-sided α = 0.025; both models averaged within episode)\n")
L.append("| Env | Test | Contrast | n | Mean Δ utility | 95% CI (t) | 95% CI (bootstrap) | p (one-sided) | Holm p | Rejected |\n|---|---|---|---|---|---|---|---|---|---|")
for env in "AB":
    for r in R["confirmatory"][env]:
        d = 5 if r["test"] == "C1" else 4
        L.append(f"| {env} | {r['test']} | {r['contrast']} | {r['n']} | {f(r['mean'], d)} | {ci(r['ci95'], d)} | {ci(r['boot_ci95'], d)} | {p(r['p_one_sided_greater'])} | {p(r['p_holm'])} | **{'yes' if r['reject'] else 'no'}** |")

# ---- C secondary
L.append("\n### Table C. Secondary tests (per environment; Holm over 4, α = 0.05)\n")
L.append("| Env | Test | Mean Δ utility | 95% CI | 90% CI (TOST) | p | Holm p | Rejected |\n|---|---|---|---|---|---|---|---|")
for env in "AB":
    for r in R["secondary"][env]:
        tost = r.get("ci90")
        d = 5 if "TOST" in r["test"] else 4
        L.append(f"| {env} | {r['test']}{' (±0.01)' if tost else ''} | {f(r['mean'], d)} | {ci(r['ci95'], d)} | {ci(tost, 5) if tost else '–'} | {p(r['p'])} | {p(r['p_holm'])} | **{'yes' if r['reject'] else 'no'}** |")

# ---- D per model
L.append("\n### Table D. Per-model paired comparisons (descriptive; 95% t-intervals)\n")
L.append("| Env | Model | Prob − RC | Oracle − RC | Det − RC | NoRC − RC | Prob − Det |\n|---|---|---|---|---|---|---|")
for k, v in R["per_model"].items():
    env, m = k.split("/")
    byc = {x["contrast"]: x for x in v}
    cells = []
    for c in ["Prob - RC", "Oracle - RC", "Det - RC", "NoRC - RC", "Prob - Det"]:
        x = byc[c]
        d = 5 if c == "Prob - RC" else 3
        cells.append(f"{f(x['mean'], d)} {ci(x['ci95'], d)}")
    L.append(f"| {env} | {MOD[m]} | " + " | ".join(cells) + " |")

# ---- E adaptivity
L.append("\n### Table E. Adaptivity (A1, A2) and decision × decision-time validity counts\n")
L.append("Denominator: final steps with a pick and a visible tag. Validity label: decision-time evidence validity (for re-localization decisions, the counterfactual validity of the original decision-frame evidence). A2 uses the episode-cluster bootstrap, with both models' steps of an episode resampled together.\n")
L.append("| Env | Arm | Model | Final steps | Act: valid / invalid | Re-localize: valid / invalid | Abstain: valid / invalid | Act rate | RC rate | P(valid \\| act) | P(valid \\| RC) | A2 diff [95% CI] | A1 | A2 | Adaptive |\n|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|")
order = {"Prob": 0, "Det": 1, "Oracle": 2, "RC": 3, "NoRC": 4}
for _, r in ad.sort_values(["env", "arm"], key=lambda s: s.map(order) if s.name == "arm" else s).iterrows():
    a2 = f"{r.A2_diff:+.3f} {ci(json.loads(r.A2_ci95))}" if isinstance(r.A2_ci95, str) else "not evaluable"
    L.append(f"| {r.env} | {r.arm} | {MOD[r.model]} | {r.final_steps} | {r.n_act_valid} / {r.n_act_invalid} | {r.n_rc_valid} / {r.n_rc_invalid} | "
             f"{r.n_abstain_valid} / {r.n_abstain_invalid} | {r.rate_act:.3f} | {r.rate_rc:.3f} | {f(r.p_valid_given_act, 3, False)} | "
             f"{f(r.p_valid_given_rc, 3, False)} | {a2} | {'✓' if r.A1 else '✗'} | {'✓' if r.A2 else '✗'} | **{'yes' if r.adaptive else 'no'}** |")

# ---- F strata
L.append("\n### Table F. Paired differences by stratum (descriptive; both models averaged within episode; 95% t-intervals)\n")
L.append("| Env | Stratum | n | Prob − RC | Oracle − RC | Det − RC | NoRC − RC |\n|---|---|---|---|---|---|---|")
for k, v in R["strata"].items():
    env, st = k.split("/")
    byc = {x["contrast"]: x for x in v}
    n = next(iter(byc.values()))["n"]
    cells = [f"{f(byc[c]['mean'], 5 if c == 'Prob - RC' else 3)} {ci(byc[c]['ci95'], 5 if c == 'Prob - RC' else 3)}" for c in
             ["Prob - RC", "Oracle - RC", "Det - RC", "NoRC - RC"]]
    L.append(f"| {env} | {st.replace('_', ' ')} | {n} | " + " | ".join(cells) + " |")

# ---- G outcomes
for title, mask in [("Table G. Outcomes per arm, both models (all episodes)", (oc.model == "both") & (oc.stratum == "all")),
                    ("Table H. Outcomes per arm and model (all episodes)", (oc.model != "both") & (oc.stratum == "all")),
                    ("Table I. Outcomes per arm by stratum, both models", (oc.model == "both") & (oc.stratum != "all"))]:
    L.append(f"\n### {title}\n")
    L.append("| Env | Model | Stratum | Arm | Episodes | Utility | Success | Wrong action | Abstention | Re-localize rate | Direct-act rate | Decision time (s) | No final pick |\n|---|---|---|---|---|---|---|---|---|---|---|---|---|")
    for _, r in oc[mask].iterrows():
        L.append(f"| {r.env} | {MOD[r.model]} | {r.stratum.replace('_', ' ')} | {r.arm} | {r.n_episodes} | {r.utility:.4f} | {r.success:.3f} | {r.wrong:.3f} | {r.abstained:.3f} | "
                 f"{r.rc:.3f} | {r.act:.3f} | {r.decision_time:.2f} | {r.no_final_q:.3f} |")

# ---- J sensitivity
L.append("\n### Table J. Final-step decision sensitivity under fixed upstream planning (descriptive; approximation)\n")
L.append("Every re-localization branch uses the always-re-localize arm's post-re-localization outcome; this is an approximation, **not an exact simulation of each policy under higher re-localization costs**. Upstream planning is held at the registered costs. Both models are averaged within episode. Each cell gives mean utility (direct-action rate).\n")
L.append("| Env | Arm | c = 0.005 (registered) | c = 0.02 | c = 0.05 | c = 0.10 |\n|---|---|---|---|---|---|")
for (env, arm), g in se.groupby(["env", "arm"]):
    g = g.set_index("cost")
    L.append(f"| {env} | {arm} | " + " | ".join(f"{g.loc[c, 'utility']:.4f} ({g.loc[c, 'direct_act_rate']:.2f})" for c in [0.005, 0.02, 0.05, 0.10]) + " |")
L.append(f"\nAt the registered cost the recomputed choice equals the arm's actual decision in {', '.join(f'{k} {v:.0%}' for k, v in R['sensitivity_recomputed_choice_agreement_at_registered_cost'].items())} of final steps.")

# ---- M mechanism of Prob - RC differences (descriptive)
L.append("\n### Table M. Episodes where Prob and RC differ (descriptive; read from the raw JSONL)\n")
L.append("| Env | Model | Episodes differing | Families | Prob choice → RC choice | Outcome (Prob / RC) | Δ utility per episode |\n|---|---|---|---|---|---|---|")
for env in "AB":
    for fp in sorted(glob.glob(f"{RAW}/e4_{env}/*/confirm_e4_nominal.jsonl")):
        recs = {}
        for line in open(fp):
            r = json.loads(line)
            if r["policy"] in ("allocator_probe_free", "pf_final_always_rc"):
                recs.setdefault(r["key"], {})[r["policy"]] = r
        diffs = [(a["allocator_probe_free"], a["pf_final_always_rc"]) for a in recs.values()
                 if a["allocator_probe_free"]["final_choice"] != a["pf_final_always_rc"]["final_choice"]
                 or abs(a["allocator_probe_free"]["utility"] - a["pf_final_always_rc"]["utility"]) > 1e-12]
        m = Path(fp).parent.name
        if not diffs:
            L.append(f"| {env} | {MOD[m]} | 0 | – | – | – | – |")
            continue
        fam = Counter(p_["scenario"] for p_, _ in diffs)
        ch = Counter(f"{p_['final_choice']} → {c_['final_choice']}" for p_, c_ in diffs)
        out = Counter(f"{p_['outcome']} / {c_['outcome']}" for p_, c_ in diffs)
        du = Counter(round(p_["utility"] - c_["utility"], 5) for p_, c_ in diffs)
        L.append(f"| {env} | {MOD[m]} | {len(diffs)} | {', '.join(f'{k} ({v})' for k, v in fam.items())} | {', '.join(f'{k} ({v})' for k, v in ch.items())} | "
                 f"{', '.join(f'{k} ({v})' for k, v in out.items())} | {', '.join(f'{k:+.3f} ({v})' for k, v in du.items())} |")

Path(OUT).write_text("\n".join(L) + "\n")
print("wrote", OUT)
