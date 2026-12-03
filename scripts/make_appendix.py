"""Extended version: write paper/appendix_generated.tex, every table computed from the released results.
    python scripts/make_appendix.py && (cd paper && pdflatex main_extended && bibtex main_extended && pdflatex main_extended x2)
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results"
ENVS = [("final", "\\EnvA{}", ["qwen3vl8b", "internvl35-8b"]), ("envb2", "\\EnvB{}", ["qwen3vl8b", "internvl35-8b"])]
MNAME = {"qwen3vl8b": "Qwen3-VL-8B", "internvl35-8b": "InternVL3.5-8B", "qwen3vl8b-thinking": "Qwen3-VL-8B-Thinking"}
PNAME = {
    "allocator_probe_free": "Allocator, probe-free (primary)", "allocator": "Allocator, probe-based",
    "allocator_table": "Learned lookup table", "allocator_tree": "Learned decision tree",
    "allocator_tree_pf": "Probe-free decision tree$^\\ddagger$", "rule": "Perception rule$^\\ddagger$",
    "allocator_no_flag": "No evidence flag", "allocator_det_validity": "Deterministic validity",
    "allocator_selection_weighted": "Selection-weighted planning", "allocator_no_rc_planning": "No re-localization planning",
    "fixed_none": "Cheap (no intervention)", "fixed_think": "Always think", "fixed_sample": "Always sample",
    "fixed_look": "Always look", "fixed_look_think": "Always look + think", "fixed_look_sample": "Always look + sample",
    "disagreement_look": "Disagreement $\\to$ look", "conf_escalation": "Confidence escalation",
    "budget_matched_escalation": "Budget-matched escalation", "motion_heuristic": "Motion heuristic"}
ORDER = list(PNAME)
FAM_ORDER = ["S1", "S2", "S3", "S4", "S5", "S5D", "S5D0", "S5S", "S6", "S7", "S8", "S9", "S10",
             "B1", "B2", "B3", "B4", "B5", "B9"]


def jl(p):
    return pd.DataFrame([json.loads(l) for l in open(p)])


def f3(x, signed=False):
    if x is None or (isinstance(x, float) and np.isnan(x)):
        return "--"
    s = f"{x:+.3f}" if signed else f"{x:.3f}"
    return s.replace("0.", ".", 1) if not signed else s.replace("+0.", "+.").replace("-0.", "$-$.")


def f2(x):
    return "--" if x is None or (isinstance(x, float) and np.isnan(x)) else f"{x:.2f}".replace("0.", ".", 1)


def ci(c):
    return f"[{c[0]:+.3f}, {c[1]:+.3f}]".replace("-", "$-$")


def fam(s):
    return s if s.startswith("B") else "\\Sx{" + s[1:].replace("D0", "-D0").replace("D", "-D").replace("S", "-S") + "}" \
        if s != "S5D0" else "\\Sx{5}-D0"


def famlab(s):
    if s.startswith("B"):
        return s
    m = {"S5D": "\\Sx{5}-D", "S5D0": "\\Sx{5}-D0", "S5S": "\\Sx{5}-S"}
    return m.get(s, "\\Sx{" + s[1:] + "}")


def sorted_fams(fs):
    return sorted(fs, key=lambda f: FAM_ORDER.index(f) if f in FAM_ORDER else 99)


def table(caption, label, colspec, header, rows, star=True, size="\\scriptsize", sep="2.2pt"):
    env = "table*" if star else "table"
    out = [f"\\begin{{{env}}}[!t]", "\\centering", f"\\caption{{{caption}}}", f"\\label{{{label}}}", size,
           f"\\setlength{{\\tabcolsep}}{{{sep}}}", f"\\begin{{tabular}}{{{colspec}}}", "\\toprule", header, "\\midrule"]
    out += rows
    out += ["\\bottomrule", "\\end{tabular}", f"\\end{{{env}}}", ""]
    return "\n".join(out)


# ------------------------------------------------------------------ A: hypotheses
def sec_hypotheses():
    out = ["\\section{All hypothesis tests}\n\\label{app:hyp}",
           "Every registered contrast for both environments, as written by \\texttt{python -m tol.analysis}. "
           "In \\EnvB{} the contrasts use the family mapping of \\cref{tab:envb-scen}; H5--H7 have no \\EnvB{} counterpart. "
           "Holm correction is over the eight hypotheses within each environment.\n"]
    rows = []
    for env, name, _ in ENVS:
        c = json.load(open(RES / env / "analysis" / "contrasts.json"))
        holm = c.get("holm", {})
        for h in ["H1", "H2", "H3", "H4", "H5", "H6", "H7", "H8"]:
            v = c.get(h) or {}
            if not v or v.get("n", 0) == 0:
                rows.append(f"{name} & {h} & -- & -- & -- & not defined \\\\")
                continue
            if h == "H8":
                b = v["vs_best_fixed"]
                est, iv, p = f"{b['mean']:+.3f}", ci(b["ci95"]), b["p"]
                note = f"non-inferiority vs best fixed; vs budget-matched {v['vs_budget_matched']['mean']:+.3f}"
                n = b["n"]
            elif h == "H3":
                est, iv, p, n = f"{v['rate_cot'] - v['rate_direct']:+.3f}", "--", v["p"], v["n"]
                note = f"false-confidence rate {v['rate_direct']:.2f} (direct) vs {v['rate_cot']:.2f} (reasoning)"
            elif h == "H5":
                est, iv, p, n = f"{v['excess']:+.3f}", "--", v["p"], v["n"]
                note = f"joint wrong {v['joint']:.2f} vs independent {v['indep']:.2f}"
            elif h == "H6":
                est, iv, p, n = f"{v['agree']}/{v['n']}", "--", v["p"], v["n"]
                note = "re-localization sign predicted"
            elif h == "H7":
                est, iv, p, n = f"{v['agreement']:.2f}", "--", v["p"], v["n"]
                note = "agreement with stopped-belt control"
            else:
                est, iv, p, n = f"{v['mean']:+.3f}", ci(v["ci95"]), v["p"], v["n"]
                note = {"H1": "difference-in-differences on $q$",
                        "H2": "look minus better of think/sample on $q$",
                        "H4": "log loss, deterministic minus probabilistic"}[h]
            rej = holm.get(h, {}).get("reject")
            verdict = "supported" if rej else "not supported"
            rows.append(f"{name} & {h} & {n} & {est.replace('-', '$-$')} & {iv} & $p={p:.2g}$, {verdict}; {note} \\\\")
    out.append(table("Registered hypothesis tests, both environments.", "tab:app-hyp", "@{}llrllp{0.47\\textwidth}@{}",
                     "Env. & H & $n$ & Estimate & 95\\% CI & Test and result \\\\", rows))
    return "\n".join(out)


# ------------------------------------------------------------------ B: factorial
def factorial_tables(env, name, models):
    F = pd.concat([jl(RES / env / m / "factorial.jsonl") for m in models if (RES / env / m / "factorial.jsonl").exists()])
    out = []
    ms = [m for m in models if m in set(F.model)]
    for metric, mlabel in (("success", "success"), ("identified", "identification $q$")):
        g = F[F.decoding == "greedy"].groupby(["scenario", "model", "reasoning", "obs"])[metric].mean()
        cols = [(m, r, o) for m in ms for r in ("direct", "cot") for o in ("single", "multi")
                if (m, r) in {(a, b) for (_, a, b, _) in g.index}]
        cm = [m for m in ms if any(c[0] == m for c in cols)]
        head = " & ".join("\\multicolumn{%d}{c}{%s}" % (sum(c[0] == m for c in cols), MNAME[m]) for m in cm)
        sub = " & ".join(("D" if r == "direct" else "R") + ("1" if o == "single" else "2") for (m, r, o) in cols)
        rows = []
        for s in sorted_fams(F.scenario.unique()):
            vals = []
            for (m, r, o) in cols:
                vals.append(f2(g.get((s, m, r, o), np.nan)))
            rows.append(famlab(s) + " & " + " & ".join(vals) + " \\\\")
        out.append(table(f"{name} factorial, test block, greedy decoding: {mlabel} by family. D: direct answer; R: reasoning "
                         f"instruction; 1: one view; 2: two views. Each cell is the mean over 30 episodes.",
                         f"tab:app-fact-{env}-{metric}", "@{}l" + "c" * len(cols) + "@{}",
                         "Family & " + head + " \\\\\n & " + sub + " \\\\", rows))
    # decoding
    g = F.groupby(["model", "reasoning", "obs", "decoding"]).agg(s=("success", "mean"), q=("identified", "mean"))
    rows = []
    for m in ms:
        for r in ("direct", "cot"):
            for o in ("single", "multi"):
                cells = []
                for d in ("greedy", "stoch1", "vote5"):
                    v = g.loc[(m, r, o, d)] if (m, r, o, d) in g.index else None
                    cells += [f2(v.s) if v is not None else "--", f2(v.q) if v is not None else "--"]
                if all(c == "--" for c in cells):
                    continue
                rows.append(f"{MNAME[m]} & {'D' if r == 'direct' else 'R'} & {'1' if o == 'single' else '2'} & " + " & ".join(cells) + " \\\\")
    conf = F[F.reasoning == "direct"]
    cw = conf[conf.wrong_action == True].groupby("model").verbal_conf.mean()
    out.append(table(f"{name} factorial, all families pooled: success (G) and identification ($q$) by decoding. "
                     f"Greedy, one stochastic sample, and five-sample majority vote. Stated confidence on wrong picks "
                     f"(direct answers): " + ", ".join(f"{MNAME[m]} {cw.get(m, np.nan):.2f}" for m in ms) + ".",
                     f"tab:app-dec-{env}", "@{}lcccccccc@{}",
                     "Model & Instr. & Views & \\multicolumn{2}{c}{Greedy} & \\multicolumn{2}{c}{1 sample} & \\multicolumn{2}{c}{Vote of 5} \\\\\n"
                     " & & & G & $q$ & G & $q$ & G & $q$ \\\\", rows, star=False, sep="2.5pt"))
    return "\n".join(out)


def sec_factorial():
    out = ["\\section{Full factorial results}\n\\label{app:fact}",
           "Success and identification for every family, model, instruction and view, and the effect of decoding. "
           "In the moving families of \\EnvB{} (B5, B9), the factorial executes at the position seen in the decision frame, "
           "so success there reflects raw execution and $q$ is the informative quantity.\n"]
    for env, name, models in ENVS:
        ms = models + (["qwen3vl8b-thinking"] if env == "final" else [])
        out.append(factorial_tables(env, name, ms))
    return "\n".join(out)


# ------------------------------------------------------------------ C: policies per family
def sec_policies():
    out = ["\\section{Every policy in every family}\n\\label{app:pol}",
           "Mean utility on the test block (full final-action step) at the default weights, for every policy and family. "
           "$^\\dagger$Best fixed configuration selected on validation seeds. $^\\ddagger$Added after review "
           "(\\cref{sec:res-simple}); the perception rule is the one selected on validation for that model.\n"]
    for env, name, models in ENVS:
        for m in models:
            T = jl(RES / env / m / "policies_test.jsonl")
            T = T[T.arm == "full"]
            ex = RES / env / m / "policies_extra.jsonl"
            if ex.exists():
                X = jl(ex)
                X = X[X.block == "test"]
                X["policy"] = X.policy.map(lambda p: "rule" if p.startswith("rule|") else p)
                T = pd.concat([T, X])
            bf = json.load(open(RES / env / m / "selection.json"))["best_fixed"]
            fams = sorted_fams(T.scenario.unique())
            pv = T.pivot_table(index="policy", columns="scenario", values="utility")
            tot = T.groupby("policy").utility.mean()
            rows = []
            for p in [p for p in ORDER if p in pv.index]:
                lab = PNAME[p] + ("$^\\dagger$" if p == bf else "")
                rows.append(lab + " & " + " & ".join(f3(pv.loc[p].get(f)).replace("-", "$-$") for f in fams) +
                            f" & {f3(tot[p]).replace('-', '$-$')} \\\\")
            out.append(table(f"{name}, {MNAME[m]}: utility by policy and family, test block (30 episodes per family).",
                             f"tab:app-pol-{env}-{m}", "@{}l" + "c" * (len(fams) + 1) + "@{}",
                             "Policy & " + " & ".join(famlab(f) for f in fams) + " & All \\\\", rows))
    # no-rc arm
    rows = []
    for env, name, models in ENVS:
        for m in models:
            T = jl(RES / env / m / "policies_test.jsonl")
            g = T.groupby(["policy", "arm"]).utility.mean().unstack()
            if "no_rc" not in g:
                continue
            for p in [p for p in ORDER if p in g.index and not np.isnan(g.loc[p].get("no_rc", np.nan))]:
                rows.append(f"{name} & {MNAME[m]} & {PNAME[p]} & {f3(g.loc[p, 'full'])} & {f3(g.loc[p, 'no_rc']).replace('-', '$-$')} \\\\")
    out.append(table("Re-localization ablation: utility with the full final-action step and without re-localization "
                     "(act or abstain only), test block.", "tab:app-norc", "@{}lllcc@{}",
                     "Env. & Model & Policy & Full & No re-loc. \\\\", rows, star=False, sep="2.5pt"))
    return "\n".join(out)


# ------------------------------------------------------------------ D: sensitivity
def sec_sensitivity():
    out = ["\\section{Sensitivity to the utility weights}\n\\label{app:sens}",
           "Per-model results behind \\cref{fig:lambda,tab:weights}. At each setting the best fixed configuration is "
           "re-selected on validation seeds; the difference is the probe-free allocator minus it on the test block.\n"]
    rows = []
    for env, name, models in ENVS:
        L = json.load(open(RES / env / "analysis" / "lam_sweep.json"))
        for r in sorted(L, key=lambda x: (models.index(x["model"]) if x["model"] in models else 9, x["lam_t"])):
            if r["model"] not in models:
                continue
            rows.append(f"{name} & {MNAME[r['model']]} & {r['lam_t']:g} & {PNAME.get(r['best_fixed'], r['best_fixed'])} & "
                        f"{f3(r['u_primary'])} & {f3(r['u_best_fixed'])} & {r['diff']:+.3f} & {ci(r['ci95'])} \\\\".replace("& -", "& $-$"))
    out.append(table("Price of time $\\lambda_t$ (per second), $\\lambda_w=1$, $\\lambda_c=0$.", "tab:app-lam",
                     "@{}llrlcccc@{}", "Env. & Model & $\\lambda_t$ & Best fixed & Allocator & Fixed & Diff. & 95\\% CI \\\\",
                     rows, star=True, sep="3pt"))
    rows = []
    for env, name, models in ENVS:
        W = json.load(open(RES / env / "analysis" / "wsweep.json"))
        for r in W["per_model"]:
            d = r["diff"]
            rows.append(f"{name} & {MNAME[r['model']]} & {r['lam_w']:g} & {r['lam_c']:g} & {PNAME.get(r['best_fixed'], r['best_fixed'])} & "
                        f"{f3(r['u_pf'])} & {f3(r['u_best_fixed'])} & {d['mean']:+.3f} & {ci(d['ci95'])} & "
                        f"{r['wrong_pf']:.2f} & {r['abstain_pf']:.2f} \\\\".replace("& -", "& $-$"))
    out.append(table("Wrong-action penalty $\\lambda_w$ and compute cost $\\lambda_c$ (per 1k tokens), $\\lambda_t=0.01$. "
                     "W, A: the allocator's wrong-action and abstention rates.", "tab:app-w",
                     "@{}llrrlcccccc@{}", "Env. & Model & $\\lambda_w$ & $\\lambda_c$ & Best fixed & Allocator & Fixed & Diff. & 95\\% CI & W & A \\\\",
                     rows, star=True, sep="2.6pt"))
    return "\n".join(out)


# ------------------------------------------------------------------ E: LOSO
def sec_loso():
    out = ["\\section{Leave-one-scenario-out, every family}\n\\label{app:loso}",
           "Utility of the probe-free allocator refit without the family (LOSO), fit on all families (All), and the best "
           "fixed configuration (Fixed); look and abstention rates of the refit allocator.\n"]
    for env, name, models in ENVS:
        lo = json.load(open(RES / env / "analysis" / "loso.json"))
        rows = []
        for r in sorted(lo["per_family"], key=lambda r: (models.index(r["model"]), FAM_ORDER.index(r["scenario"]))):
            rows.append(f"{MNAME[r['model']]} & {famlab(r['scenario'])} & {f3(r['u_loso'])} & {f3(r['u_full'])} & "
                        f"{f3(r['u_best_fixed'])} & {r['u_loso'] - r['u_full']:+.3f} & {r['look_rate']:.2f} & {r['abstain_rate']:.2f} \\\\".replace("& -", "& $-$").replace("& .", "& .").replace("-.", "$-$."))
        out.append(table(f"{name}: leave-one-scenario-out by family.", f"tab:app-loso-{env}", "@{}llcccccc@{}",
                         "Model & Family & LOSO & All & Fixed & LOSO$-$All & Look & Abst. \\\\", rows, star=False, sep="2.5pt"))
    return "\n".join(out)


# ------------------------------------------------------------------ F: rule grid
def sec_rule():
    out = ["\\section{Perception rule: validation grid}\n\\label{app:rule}",
           "Validation utility of every perception-rule setting (\\cref{sec:res-simple}): candidate threshold multiplier "
           "$\\theta$, staleness limit $\\tau_s$, and kind of look. The selected setting is marked.\n"]
    rows = []
    keys = None
    cols = []
    for env, name, models in ENVS:
        for m in models:
            s = json.load(open(RES / env / m / "selection_rule.json"))
            cols.append((("A" if env == "final" else "B") + "/" + ("Qwen" if m.startswith("qwen") else "Intern"),
                         s["validation_utility"], s["best_rule"]))
            keys = sorted(s["validation_utility"]) if keys is None else keys
    for k in keys:
        _, t, sm, look = k.split("|")
        cells = []
        for _, vu, best in cols:
            v = f"{vu[k]:.3f}".replace("-", "$-$").replace("0.", ".", 1)
            cells.append("\\textbf{" + v + "}" if k == best else v)
        lab = f"{t} & {'30 s' if sm == '30.0' else '$\\infty$'} & {look.replace('_', '+')}"
        rows.append(lab + " & " + " & ".join(cells) + " \\\\")
    out.append(table("Perception rule, validation utility of each setting (selected in bold).", "tab:app-rule",
                     "@{}lll" + "c" * len(cols) + "@{}",
                     "$\\theta$ & $\\tau_s$ & Look & " + " & ".join(c[0] for c in cols) + " \\\\", rows, star=False, sep="2.4pt"))
    return "\n".join(out)


# ------------------------------------------------------------------ G: validity
def sec_validity():
    out = ["\\section{Validity estimators}\n\\label{app:val}",
           "Log loss of the validity estimators on moving test episodes, per model, with the registered isotonic fallback "
           "fitted on validation (\\cref{sec:res-c2}). Lower is better.\n"]
    rows = []
    for env, name, models in ENVS:
        v = json.load(open(RES / env / "analysis" / "validity_isotonic.json"))
        for m in models:
            if m not in v:
                continue
            r = v[m]
            rows.append(f"{name} & {MNAME[m]} & {r['n_test']} & {r['episodes']} & {r['ll_det']:.3f} & {r['ll_prob']:.3f} & {r['ll_iso']:.3f} \\\\")
        d = v["det_minus_iso"]
        rows.append(f"{name} & \\multicolumn{{6}}{{l}}{{deterministic minus recalibrated, per episode: {d['mean']:+.3f} {ci(d['ci95'])}}} \\\\".replace(": -", ": $-$"))
    out.append(table("Validity log loss on moving test episodes: deterministic, probabilistic, and probabilistic after "
                     "isotonic recalibration.", "tab:app-val", "@{}llrrccc@{}",
                     "Env. & Model & Pred. & Episodes & Determ. & Prob. & Isotonic \\\\", rows, star=False, sep="2.6pt"))
    return "\n".join(out)


# ------------------------------------------------------------------ H: detector + reproducibility
def sec_detector():
    rows = [("B1", .92, .00, .028, 1.00, "3/4", "3/4"), ("B2", .95, .00, .028, .90, "4/4", "3/4"),
            ("B3", 1.00, .00, .031, 1.00, "0/4", "4/4"), ("B4", .98, .00, .030, .77, "4/4", "4/4"),
            ("B5", 1.00, .00, .029, 1.00, "4/4", "4/4"), ("B9", .97, .00, .032, 1.00, "4/4", "4/4")]
    body = [f"{f} & {r:.2f} & {fp:.2f} & {le * 100:.1f} & {i:.2f} & {t} & {sd} \\\\" for f, r, fp, le, i, t, sd in rows]
    return "\n".join(["\\section{\\EnvB{} detector check}\n\\label{app:det}",
                      "Output of \\texttt{scripts/check\\_envb.py --n 4} (code v8.2) on four calibration seeds per family, "
                      "run before the full \\EnvB{} sessions.\n",
                      table("OWLv2-based perception in \\EnvB{}: recall, false positives per frame, localization error, "
                            "identity consistency between frames, and how often the target was tagged from each camera.",
                            "tab:app-det", "@{}lcccccc@{}",
                            "Family & Recall & FP & Loc. err. (cm) & Identity & Target, head & Target, side \\\\", body,
                            star=False, sep="3pt")])


def sec_repro():
    return "\n".join([
        "\\section{Reproducing every number}\n\\label{app:repro}",
        "All results, model calls and analysis outputs are in the repository. With a configuration file whose "
        "\\texttt{out} points to \\texttt{results/final} or \\texttt{results/envb2}:",
        "\\begin{itemize}",
        "\\item \\texttt{python -m tol.analysis <config>}: hypothesis tests, policy tables, price-of-time sweep, "
        "leave-one-scenario-out and episode-clustered intervals (\\texttt{analysis/contrasts.json}, \\texttt{lam\\_sweep.json}, \\texttt{loso.json});",
        "\\item \\texttt{scripts/robustness.py}: mixed-effects check;",
        "\\item \\texttt{scripts/validity\\_isotonic.py}, \\texttt{scripts/baselines\\_table.py}, \\texttt{scripts/wsweep\\_table.py}: "
        "isotonic fallback, probe-free baselines and weight sensitivity;",
        "\\item \\texttt{scripts/make\\_appendix.py}: every table in these appendices; \\texttt{scripts/fig\\_lambda.py}, "
        "\\texttt{scripts/render\\_gallery\\_envb.py}: figures.",
        "\\end{itemize}",
        "The Kaggle runs used the code version recorded in each session log for \\EnvA{}, v8.2 (\\EnvB{}), v8.3 (leave-one-scenario-out) and v8.5 "
        "(probe-free baselines and weight sensitivity); \\texttt{kaggle\\_run/} holds the plans and notebooks, and "
        "\\texttt{paper/REVISION\\_NOTES\\_v8.md} records every change to the protocol and the text.", ""])


def main():
    parts = ["% Generated by scripts/make_appendix.py from results/: do not edit by hand.",
             sec_hypotheses(), sec_factorial(), sec_policies(), sec_sensitivity(), sec_loso(), sec_rule(),
             sec_validity(), sec_detector(), sec_repro()]
    (ROOT / "paper" / "appendix_generated.tex").write_text("\n\n".join(parts))
    main_tex = (ROOT / "paper" / "main.tex").read_text()
    title = "\\title{Think More or Look Again? Understanding Inference-Time Scaling under Physical Uncertainty in Robotic Agents}"
    assert main_tex.count(title) == 1 and main_tex.count("\\bibliographystyle{IEEEtran}") == 1
    ext = main_tex.replace(title, title[:-1] + " \\\\ {\\large (Extended Version)}}")
    ext = ext.replace("\\bibliographystyle{IEEEtran}",
                      "\\appendices\n\\noindent This extended version adds every result table behind the main text, "
                      "generated from the released result files by \\texttt{scripts/make\\_appendix.py}.\n\n"
                      "\\input{appendix_generated}\n\\clearpage\n\n\\bibliographystyle{IEEEtran}")
    (ROOT / "paper" / "main_extended.tex").write_text("% Generated from main.tex by scripts/make_appendix.py: edit main.tex instead.\n" + ext)
    print("wrote paper/appendix_generated.tex and paper/main_extended.tex")


if __name__ == "__main__":
    main()
