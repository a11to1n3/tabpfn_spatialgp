"""Tables C.8 and C.9 (exploratory robustness checks and further methods) from the study's reports.

Run from figs/source:  python make_tab_robust.py   -> ../../tab_robust.tex, ../../tab_further.tex
Inputs in data/: report.txt (the study), report_k110.txt (kappa = 1.10), report_once.txt (factors by one rule), report5.csv
(datasets, further methods, factors for each n), report7.csv (TabPFN-GP without its factor), report8.csv (comparators' variogram settings from fewer fields), and report_seed1..4.txt
(seeds 1-4) when present.
"""
import csv
import math
import re
from pathlib import Path

HERE = Path(__file__).resolve().parent
DATA = HERE / "data"
COMP = ("TabPFN", "TabPFN-KpR", "Block RK", "WH", "Sample mean")
NUM = r"([+-]?[0-9.]+)"


def parse(path):
    """{quantity: (estimate, lo, hi)} from the endpoints of a study report."""
    out = {}
    for line in Path(path).read_text().splitlines():
        m = re.match(rf"H1 (\S+(?: \S+)?)\s+field-mean D = {NUM}, 95 % \[{NUM}, {NUM}\]", line)
        if m:
            out[f"t1 {m.group(1).strip()}"] = tuple(map(float, m.groups()[1:]))
        m = re.match(rf"H2 TabPFN-GP (field|zone)-mean D = {NUM}, 90 % \[{NUM}, {NUM}\]", line)
        if m:
            out[f"t2 {m.group(1)}"] = tuple(map(float, m.groups()[1:]))
        m = re.match(rf"H3 TabPFN-GP (field|zone)-mean coverage {NUM} \[{NUM}, {NUM}\]", line)
        if m:
            out[f"t3 {m.group(1)}"] = tuple(map(float, m.groups()[1:]))
        m = re.match(rf"H4\(a\) shared-error-only field-mean coverage {NUM} \[{NUM}, {NUM}\]; CRPS ratio to TabPFN-GP {NUM} \[{NUM}, {NUM}\]", line)
        if m:
            g = list(map(float, m.groups())); out["t4a cov"] = tuple(g[:3]); out["t4a crps"] = tuple(g[3:])
        m = re.match(rf"H4\(b\) TabPFN-GP minus shared-error-only zone-mean coverage {NUM}, 95 % \[{NUM}, {NUM}\]", line)
        if m:
            out["t4b"] = tuple(map(float, m.groups()))
        m = re.match(rf"H5 (field|zone)\s+TabPFN-GP / (.+?)\s+CRPS ratio {NUM} \[{NUM}, {NUM}\].*: (better|no worse|not met)", line)
        if m:
            out[f"t5 {m.group(1)} {m.group(2).strip()}"] = tuple(map(float, m.groups()[2:5])) + (m.group(6),)
    return out


ROWS = ([(f"t1 {c}", f"1: $D$, {c}") for c in COMP[:4]] +
        [("t2 field", "2: $D$, field"), ("t2 zone", "2: $D$, zone"),
         ("t3 field", "3: coverage, field"), ("t3 zone", "3: coverage, zone"),
         ("t4a cov", "4a: coverage"), ("t4a crps", "4a: CRPS ratio"),
         ("t4b", "4b: coverage diff.")] +
        [(f"t5 field {c}", f"5, field: {c}") for c in COMP] + [(f"t5 zone {c}", f"5, zone: {c}") for c in COMP])


def cell(v, signed=False, mark=""):
    """Estimate and inline interval on one line."""
    if v is None:
        return "--"
    e, lo, hi = v[:3]
    f = (lambda x: f"{x:+.3f}") if signed else (lambda x: f"{x:.3f}")
    return f"${f(e)}${mark}\\,$[{f(lo)}, {f(hi)}]$"


def main():
    base, k110, once = parse(DATA / "report.txt"), parse(DATA / "report_k110.txt"), parse(DATA / "report_once.txt")
    r5 = list(csv.DictReader(open(DATA / "report5.csv")))
    ds = {}
    for r in r5:
        if r["analysis"] != "E9.1":
            continue
        w, k = r["what"], r["kind"]
        key = {"t1": f"t1 {r['model']}", "t2": f"t2 {k}", "t3": f"t3 {k}", "t4a_cov": "t4a cov", "t4a_crps": "t4a crps", "t4b": "t4b",
               "t5": f"t5 {k} {r['model']}"}[w]
        holm = float(r["n"]) if w == "t5" and r["n"] else None
        ds[key] = (float(r["est"]), float(r["lo"]), float(r["hi"]), holm)
    seeds = [parse(DATA / f"report_seed{s}.txt") for s in (1, 2, 3, 4) if (DATA / f"report_seed{s}.txt").exists()]
    two = lambda a, b: r"\begin{tabular}[b]{@{}c@{}}" + a + r"\\" + b + r"\end{tabular}"
    cols = [two("$17$ source", "datasets"), "$\\kappa = 1.10$", two("One factor", "rule")] + ([two("Five seeds", "(mean; range)")] if seeds else [])
    out = [r"\begin{table}[!htbp]", r"\centering",
           r"\caption{\textbf{Robustness of the five tests} (exploratory; baseline values in Table~\ref{tab:tests}). Estimates with $95\,\%$ bootstrap intervals ($90\,\%$ for test~2) over the $17$ source datasets or the $43$ fields ($\kappa = 1.10$ under the comparators' factor-setting weighting; ``One factor rule'' with each task counted once: TabPFN $2.45$, TabPFN-KpR $4.35$, block RK $1.60$, WH $1.60$, sample mean $1.05$, shared-error-only $1.20$, TabPFN-GP $\kappa = 1.15$, and lower-CRPS versions from Section~\ref{sec:factors})."
           + (r" Five seeds: every method rerun for seeds $0$--$4$ (mean, or geometric mean for ratios, and range)."
              if seeds else "") +
           r" Rows follow Section~\ref{sec:evaluation} (4a: shared-error-only model and its CRPS ratio to TabPFN-GP). $^{\circ}$: test criterion not met; $^{\ast}$: no worse rather than better (test~5).}",
           r"\label{tab:robust}", r"\fontsize{6}{7.2}\selectfont", r"\setlength{\tabcolsep}{1.3pt}", r"\renewcommand{\arraystretch}{1.05}",
           r"\begin{tabular}{@{}l" + "c" * len(cols) + "@{}}", r"\toprule", "Test and quantity & " + " & ".join(cols) + r" \\", r"\midrule"]

    def met(key, v, sig):
        if v is None:
            return ""
        e, lo, hi = v[:3]
        if key.startswith("t1"):
            return "" if lo > 0 else "$^{\\circ}$"
        if key.startswith("t2"):
            return "" if -0.10 < lo and hi < 0.10 else "$^{\\circ}$"
        if key.startswith("t3") or key == "t4a cov":
            return "" if lo >= 0.75 and hi <= 0.85 else "$^{\\circ}$"
        if key == "t4a crps":
            return "" if hi < 1.02 else "$^{\\circ}$"
        if key == "t4b":
            return "" if lo > 0 else "$^{\\circ}$"
        if key.startswith("t5"):
            verdict = sig
            return "" if verdict == "better" else ("$^{\\ast}$" if verdict == "no worse" else "$^{\\circ}$")
        return ""

    for key, label in ROWS:
        signed = key.startswith(("t1", "t2", "t4b"))
        cells = []
        for src in (ds, k110, once):
            v = src.get(key)
            sig = None
            if key.startswith("t5") and v is not None:
                sig = v[3] if isinstance(v[3], str) else ("better" if (v[3] is not None and v[3] < 0.05 and v[0] < 1) else
                                                         ("no worse" if v[2] < 1.02 else "not met"))
            cells.append(cell(v, signed, met(key, v, sig)))
        if seeds:
            vals = [base.get(key)] + [s.get(key) for s in seeds]
            es = [v[0] for v in vals if v is not None]
            ratio = key.startswith(("t5", "t4a crps"))
            m = math.exp(sum(math.log(x) for x in es) / len(es)) if ratio else sum(es) / len(es)
            f = (lambda x: f"{x:+.3f}") if signed else (lambda x: f"{x:.3f}")
            marks = [met(key, v, (v[3] if key.startswith("t5") else None)) for v in vals if v is not None]
            nmet = sum(1 for mk in marks if mk == "")
            met_note = "" if nmet == len(es) else f" (${nmet}/{len(es)}$ met)"
            cells.append(f"${f(m)}${met_note};\\,${f(min(es))}$--${f(max(es))}$")
        out.append(f"{label} & " + " & ".join(cells) + r" \\")
    out += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    (HERE.parent.parent / "tab_robust.tex").write_text("\n".join(out) + "\n")

    # ---- further methods (tab_further)
    get = {}
    for r in r5:
        if r["analysis"] == "E11":
            get[(r["analysis"], r["variant"], r["what"], r["kind"])] = (float(r["est"]), float(r["lo"]), float(r["hi"]))
        if r["analysis"] == "E10":
            get[("E10", r["variant"], "factor", "")] = (float(r["est"]),)
    for r in csv.DictReader(open(DATA / "report7.csv")):
        if r["analysis"] == "E15" and r["what"] in ("coverage", "D", "crps_ratio"):
            get[("E15", r["variant"], r["what"], r["kind"])] = (float(r["est"]), float(r["lo"]), float(r["hi"]))
    for r in csv.DictReader(open(DATA / "report8.csv")):
        if r["set"] in ("X2", "X3") and r["comparator"] in ("Block RK", "WH"):
            if r["what"] == "factor":
                get[("E18", r["set"] + r["comparator"], "factor", "")] = (float(r["est"]),)
            elif r["what"] in ("coverage", "D", "crps_ratio"):
                get[("E18", r["set"] + r["comparator"], r["what"], r["kind"])] = (float(r["est"]), float(r["lo"]), float(r["hi"]))
    groups = [("Other methods, each with its own factor", "E11",
               [("DE", "Difference estimator (field means)"), ("DEz", "Difference estimator (zone means)"),
                ("RK_oof_fix_v", r"Block RK of held-out errors (with $v_T$ added)"), ("WH_loc", "WH with each field's own correlogram"),
                ("Z", "Zone-effect model")]),
              ("TabPFN-GP without some components, each with its own factor", "E11",
               [("GPx", "Prior refitted without SL.125, UL.120"), ("GPnp", "No cross-field prior"), ("GPna", "No averaging"),
                ("GPnn", "Neither"), ("J1p_1", r"Without its factor$^{\ddagger}$", "E15")]),
              ("Block RK and WH with variogram settings from fewer development fields; | factors and CRPS versions by the rule of the main comparison", "E18",
               [("X2Block RK", "Block RK, without SL.125, UL.120"), ("X2WH", "WH, without SL.125, UL.120")])]
    x3_wh_f = get[("E18", "X3WH", "factor", "")][0]
    x3_rk_f = get[("E18", "X3Block RK", "factor", "")][0]
    x3_dcov = max(abs(round(get[("E18", "X3" + c, "coverage", k)][0], 3) - round(get[("E18", "X2" + c, "coverage", k)][0], 3))
                  for c in ("Block RK", "WH") for k in ("field", "zone"))
    x3_dd = max(abs(round(get[("E18", "X3" + c, "D", k)][0], 3) - round(get[("E18", "X2" + c, "D", k)][0], 3))
                for c in ("Block RK", "WH") for k in ("field", "zone"))
    x3_dcrps = max(abs(round(get[("E18", "X3" + c, "crps_ratio", k)][0], 3) - round(get[("E18", "X2" + c, "crps_ratio", k)][0], 3))
                   for c in ("Block RK", "WH") for k in ("field", "zone"))
    out = [r"\begin{table}[!htbp]", r"\centering",
           r"\caption{\textbf{Further methods and components} (exploratory). Factors follow Section~\ref{sec:factors} with each task counted once (last block: rule of the main comparison); columns give $80\,\%$ interval coverage, coverage rise $D$ (Section~\ref{sec:evaluation}) and CRPS ratio TabPFN-GP / method (lower-CRPS version on the $20$ factor-setting fields, which selects unscaled $\phi = 1$ for TabPFN-GP and every comparator in the first two blocks; last block follows Table~\ref{tab:tests}). Footnotes: $^{\dagger}$, $95\,\%$ interval excludes $0$; $^{\circ}$, $95\,\%$ interval includes $1$ before rounding; $^{\ddagger}$, no factor ($\kappa = 1$), against TabPFN-GP at $\kappa = 1.15$ (Table~\ref{tab:tests})."
           + f" Also excluding SP.231 from the variogram-setting fields changed WH's factor to ${x3_wh_f:.2f}$ (block RK unchanged at ${x3_rk_f:.2f}$) and shifted coverage by at most ${x3_dcov:.3f}$, $D$ by at most ${x3_dd:.3f}$ and CRPS ratios by at most ${x3_dcrps:.3f}$ relative to the two rows above.}}",
           r"\label{tab:further}", r"\scriptsize", r"\setlength{\tabcolsep}{3pt}", r"\renewcommand{\arraystretch}{0.95}",
           r"\begin{tabular}{@{}lrrrrrrr@{}}", r"\toprule",
           r" & & \multicolumn{2}{c}{Coverage} & \multicolumn{2}{c}{$D$} & \multicolumn{2}{c}{CRPS ratio} \\",
           r"\cmidrule(lr){3-4} \cmidrule(lr){5-6} \cmidrule(lr){7-8}",
           r"Method & Factor & field & zone & field & zone & field & zone \\", r"\midrule"]
    for title, an, items in groups:
        out += [r"\multicolumn{8}{@{}l}{\emph{" + part + r"}} \\" for part in title.split(" | ")]        # a long heading takes two lines
        for item in items:
            v, label, a = item if len(item) == 3 else (*item, an)
            fac = (1.0,) if a == "E15" else get.get(("E18" if a == "E18" else "E10", v, "factor", ""))
            ftxt = f"${fac[0]:.2f}$" if fac else "--"
            row = [ftxt]
            for what in ("coverage", "D", "crps_ratio"):
                for k in ("field", "zone"):
                    x = get.get((a, v, what, k))
                    if x is None:
                        row.append("--"); continue
                    if what == "D":
                        row.append(f"${x[0]:+.3f}$" + ("$^{\\dagger}$" if x[1] > 0 or x[2] < 0 else ""))
                    elif what == "crps_ratio":
                        row.append(f"${x[0]:.3f}$" + ("$^{\\circ}$" if x[1] <= 1 <= x[2] else ""))
                    else:
                        row.append(f"${x[0]:.3f}$")
            out.append(f"\\quad {label} & " + " & ".join(row) + r" \\")
    out += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    (HERE.parent.parent / "tab_further.tex").write_text("\n".join(out) + "\n")
    print("written")


if __name__ == "__main__":
    main()
