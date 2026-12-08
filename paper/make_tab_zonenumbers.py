"""The table of other numbers of zones per field (exploratory), from data/report14.csv (expected/exploratory/report14.csv).

Run from figs/source:  python make_tab_zonenumbers.py   -> ../../tab_zonenumbers.tex
"""
import csv
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROWS = list(csv.DictReader(open(HERE / "data" / "report14.csv")))
METHODS = ["TabPFN-GP", "Shared-error-only", "TabPFN", "TabPFN-KpR", "Block RK", "WH", "Sample mean"]
ZONES = ["2", "3", "4", "6"]


def cell(section, zones, method, subset, column="value"):
    for r in ROWS:
        if r["section"] == section and r["zones"] == zones and r["method"] == method and r["subset"] == subset:
            return r[column]
    return None


def num(x, bold=False, sign=False):
    if x in (None, "", "nan"):
        return "--"
    v = float(x); v = 0.0 if abs(v) < 5e-4 else v                             # no negative zero
    s = f"{v:+.3f}" if sign and v != 0 else f"{v:.3f}"
    return f"$\\mathbf{{{s}}}$" if bold and 0.75 <= v <= 0.85 else f"${s}$"


def count(x):
    return "$" + f"{int(float(x)):,}".replace(",", "{,}") + "$"


def main():
    out = [r"\begin{table}[!htbp]", r"\centering",
           r"\caption{\textbf{Other numbers of zones per field} (exploratory; Section~\ref{sec:explore}, \ref{app:results}). Fields divided into $2$, $3$, $4$ (the"
           r" study) or $6$ compact zones, each method with its single factor: $80\,\%$ coverage of zone means and its rise $D$ with"
           r" sample size (Section~\ref{sec:evaluation}). Difference: TabPFN-GP's coverage minus the shared-error-only model's on the zone"
           r" means scored by both. Zone means: number scored for TabPFN-GP and the four TabPFN-based comparators. Bold: within"
           r" $[0.75, 0.85]$.}",
           r"\label{tab:zonenumbers}", r"\scriptsize", r"\setlength{\tabcolsep}{3pt}", r"\renewcommand{\arraystretch}{0.95}",
           r"\begin{tabular*}{\linewidth}{@{\extracolsep{\fill}}lrrrrrrrr@{}}", r"\toprule",
           r" & \multicolumn{4}{c}{Coverage} & \multicolumn{4}{c}{Rise $D$} \\",
           r"\cmidrule(lr){2-5} \cmidrule(lr){6-9}",
           r"Zones per field & $2$ & $3$ & $4$ & $6$ & $2$ & $3$ & $4$ & $6$ \\", r"\midrule"]
    for m in METHODS:
        cells = [num(cell("coverage", z, m, "all"), True) for z in ZONES] + [num(cell("rise", z, m, "D"), sign=True) for z in ZONES]
        out.append(f"{m} & " + " & ".join(cells) + r" \\")
    out.append(r"\midrule")
    blank = " &" * 4 + r" \\"
    out.append("Difference & " + " & ".join(num(cell("gp_minus_shared", z, "TabPFN-GP", "zone coverage difference"), sign=True) for z in ZONES)
               + blank)
    out.append("Zone means & " + " & ".join(count(cell("coverage", z, "TabPFN-GP", "all", "means")) for z in ZONES) + blank)
    out.append("Share without a revealed sample & " + " & ".join(num(cell("share_revealed", z, "TabPFN-GP", "none")) for z in ZONES) + blank)
    out += [r"\bottomrule", r"\end{tabular*}", r"\end{table}"]
    (HERE.parent.parent / "tab_zonenumbers.tex").write_text("\n".join(out) + "\n")
    print("written", HERE.parent.parent / "tab_zonenumbers.tex")


if __name__ == "__main__":
    main()
