"""The table of zones formed from covariates and from the property (exploratory), from data/report12.csv and data/report13.csv
(expected/exploratory/report12.csv, report13.csv).

Run from figs/source:  python make_tab_covzones.py   -> ../../tab_covzones.tex
"""
import csv
from pathlib import Path

HERE = Path(__file__).resolve().parent
PANELS = [("(a) Zones formed from covariates", list(csv.DictReader(open(HERE / "data" / "report12.csv")))),
          ("(b) Zones formed from the property", list(csv.DictReader(open(HERE / "data" / "report13.csv"))))]
METHODS = ["TabPFN-GP", "Shared-error-only", "TabPFN", "TabPFN-KpR", "Block RK", "WH", "Sample mean", "Difference estimator",
           "Zone-effect model"]
LABEL = {}


def row(R, section, method, subset):
    for r in R:
        if r["section"] == section and r["method"] == method and r["subset"] == subset:
            return r
    return None


def num(x, bold=False, sign=False):
    if x in (None, "", "nan"):
        return "--"
    v = float(x); v = 0.0 if abs(v) < 5e-4 else v                             # no negative zero
    s = f"{v:+.3f}" if sign and v != 0 else f"{v:.3f}"
    return f"$\\mathbf{{{s}}}$" if bold and 0.75 <= v <= 0.85 else f"${s}$"


def main():
    out = [r"\begin{table}[!htbp]", r"\centering",
           r"\caption{\textbf{Zones formed from covariates and from the property} (exploratory; Section~\ref{sec:explore}, \ref{app:results}). $80\,\%$ coverage for zone means ($4$ zones per field) with each method's single factor on the $43$ fields, compared with compact zones (paired change) and split by revealed samples in the zone, plus rise $D$ (Section~\ref{sec:evaluation}) and CRPS ratio (TabPFN-GP / method; below $1$ favours TabPFN-GP). Sample mean and within-zone difference estimator require $\ge 2$ samples in the zone ($\ge 3$ for CRPS). All columns except Compact refer to the panel's zones; bold lies within $[0.75, 0.85]$.}",
           r"\label{tab:covzones}", r"\scriptsize", r"\setlength{\tabcolsep}{3pt}", r"\renewcommand{\arraystretch}{0.95}", r"\begin{tabular}{@{}lrrrrrrrr@{}}", r"\toprule",
           r" & \multicolumn{3}{c}{Coverage} & \multicolumn{3}{c}{Revealed samples in zone} & & \\",
           r"\cmidrule(lr){2-4} \cmidrule(lr){5-7}",
           r"Method & Zones & Compact & Change & None & $1$--$2$ & $\ge 3$ & $D$ & CRPS ratio \\"]
    for title, R in PANELS:
        out += [r"\midrule", rf"\multicolumn{{9}}{{@{{}}l}}{{\emph{{{title}}}}} \\"]
        for m in METHODS:
            c = row(R, "coverage", m, "all")
            cells = [num(c["coverage"], True), num(c["compact"], True), num(c["change"], sign=True)]
            for sub in ("none", "one or two", "three or more"):
                r = row(R, "revealed", m, sub); cells.append(num(None if r is None else r["coverage"], True))
            r = row(R, "rise", m, "D"); cells.append(num(r["coverage"], sign=True))
            r = row(R, "crps_ratio", m, "all"); cells.append("--" if r is None else num(r["coverage"]))
            out.append(rf"\quad {LABEL.get(m, m)} & " + " & ".join(cells) + r" \\")
    out += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    (HERE.parent.parent / "tab_covzones.tex").write_text("\n".join(out) + "\n")
    print("written", HERE.parent.parent / "tab_covzones.tex")


if __name__ == "__main__":
    main()
