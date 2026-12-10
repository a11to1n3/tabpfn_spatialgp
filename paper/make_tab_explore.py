"""The table of factors for each sample size, evaluation-tuned pooled ratios, and unsampled-zone coverage
(exploratory analyses E2, E13, and main study unsampled-zone coverage), from data/explore_by_n.csv,
data/report5.txt and data/report.txt.

Run from figs/source:  python make_tab_explore.py   -> ../../tab_explore.tex
"""
import csv
import re
from pathlib import Path

HERE = Path(__file__).resolve().parent
NS = (5, 10, 15, 20, 30, 50, 75, 100)
METHODS = ("TabPFN", "TabPFN-KpR", "Block RK", "WH", "Sample mean")
ALL_METHODS = ("TabPFN-GP",) + METHODS
rows, pooled = {}, {}
with open(HERE / "data" / "explore_by_n.csv") as f:
    for r in csv.DictReader(f):
        if r["analysis"] == "E2":
            if int(r["n"]) > 0:
                rows[(r["kind"], r["method"], int(r["n"]))] = r
            else:
                pooled[(r["kind"], r["method"])] = r
ext = {}                                                                      # E13: factor for each n, set on the factor-setting data
e13 = (HERE / "data" / "report5.txt").read_text().split("-- E13:")[1]
for m in METHODS:
    line = re.search(rf"^  {re.escape(m)}\s+factors: (.+)$", e13, re.M).group(1)
    ext[m] = {int(a): float(b) for a, b in re.findall(r"n=(\d+): ([0-9.]+)", line)}
    assert set(ext[m]) == set(NS), m

unsamp_line = re.search(r"^coverage in zones without a sample \[.*?\]: (.+)$",
                        (HERE / "data" / "report.txt").read_text(), re.M).group(1)
unsamp = {}
for part in unsamp_line.split("; "):
    m_obj = re.match(r"(.+?) ([0-9.]+) \[", part)
    if m_obj:
        unsamp[m_obj.group(1)] = float(m_obj.group(2))


def fmt_pair(rf, rz, col):
    vf, vz = float(rf[col]), float(rz[col])
    mf = r"^{\dagger}" if col == "cov_factor" and float(rf["cov_at_factor"]) < 0.80 else ""
    mz = r"^{\dagger}" if col == "cov_factor" and float(rz["cov_at_factor"]) < 0.80 else ""
    return f"${vf:.2f}{mf}/{vz:.2f}{mz}$"


out = [r"\begin{table}[!htbp]", r"\centering",
       r"\caption{\textbf{Per-sample-size scale factors and evaluation-tuned summary} (exploratory, except unsampled-zone coverage, which is a planned secondary analysis). (a) Standard-deviation scale factors (field/zone) over the grid $0.05, 0.10, \dots, 20$ tuned on the evaluation results for lowest CRPS or $0.80$ coverage, plus per-$n$ factors from the factor-setting data (Section~\ref{sec:factors}, each task counted once; grid $0.50, 0.55, \dots, 5.00$; single factors in Table~\ref{tab:methods}). $^{\dagger}$Grid limit $20$ reached without attaining $0.80$ coverage for TabPFN-KpR ($0.748$ and $0.739$ for field means at $n = 5, 10$; $0.751$ for zone means at $n = 10$). $^{\ddagger}$Grid limit $5.00$ reached on the factor-setting data without attaining $0.80$ coverage. (b) Pooled CRPS ratios (using the lowest-CRPS per-$n$ factors from (a)) and interval-width ratios (using the $0.80$-coverage per-$n$ factors from (a)) of TabPFN-GP at $\kappa = 1.15$ over each comparator (below $1$ favours TabPFN-GP), plus $80\,\%$ coverage in zones without a revealed sample under each method's single factor.}",
       r"\label{tab:explore}", r"\scriptsize", r"\setlength{\tabcolsep}{1.5pt}", r"\renewcommand{\arraystretch}{0.95}",
       r"\begin{tabular}{@{}l" + "c" * len(NS) + "@{}}",
       r"\multicolumn{" + str(len(NS) + 1) + r"}{@{}l}{\textbf{(a) Scale factors by sample size $n$}} \\",
       r"\toprule",
       r" & \multicolumn{" + str(len(NS)) + r"}{c}{$n$} \\ \cmidrule(l){2-" + str(len(NS) + 1) + "}",
       "Method & " + " & ".join(f"${n}$" for n in NS) + r" \\", r"\midrule"]
for label, col in (("Lowest CRPS (field/zone), tuned on evaluation results", "factor"),
                   ("Coverage $0.80$ (field/zone), tuned on evaluation results", "cov_factor")):
    out.append(r"\multicolumn{" + str(len(NS) + 1) + r"}{@{}l}{\emph{" + label + r"}} \\")
    for m in METHODS:
        cells = [fmt_pair(rows[("field", m, n)], rows[("zone", m, n)], col) for n in NS]
        out.append(f"\\hspace{{0.4em}}{m} & " + " & ".join(cells) + r" \\")
out.append(r"\multicolumn{" + str(len(NS) + 1) + r"}{@{}l}{\emph{Coverage $0.80$ on factor-setting data (field and zone means)}} \\")
for m in METHODS:
    out.append(f"\\hspace{{0.4em}}{m} & " + " & ".join(
        f"${ext[m][n]:.2f}" + (r"^{\ddagger}" if m == "TabPFN-KpR" and ext[m][n] >= 5.0 else "") + "$" for n in NS) + r" \\")
out += [r"\bottomrule", r"\end{tabular}", "", r"\vspace{1.0ex}",
        r"\setlength{\tabcolsep}{2.0pt}",
        r"\begin{tabular}{@{}l" + "c" * len(ALL_METHODS) + "@{}}",
        r"\multicolumn{" + str(len(ALL_METHODS) + 1) + r"}{@{}l}{\textbf{(b) Evaluation-tuned pooled ratios (field/zone) and unsampled-zone coverage}} \\",
        r"\toprule",
        "Quantity & " + " & ".join(ALL_METHODS) + r" \\", r"\midrule",
        r"\multicolumn{" + str(len(ALL_METHODS) + 1) + r"}{@{}l}{\emph{Evaluation-tuned per-$n$ factors (TabPFN-GP / method, field/zone)}} \\",
        r"\hspace{0.4em}CRPS ratio & -- & " + " & ".join(
            f"${float(pooled[('field', m)]['crps_ratio']):.3f}/{float(pooled[('zone', m)]['crps_ratio']):.3f}$"
            for m in METHODS) + r" \\",
        r"\hspace{0.4em}Width ratio & -- & " + " & ".join(
            f"${float(pooled[('field', m)]['width_ratio']):.3f}/{float(pooled[('zone', m)]['width_ratio']):.3f}$"
            for m in METHODS) + r" \\",
        r"\multicolumn{" + str(len(ALL_METHODS) + 1) + r"}{@{}l}{\emph{Coverage of $80\,\%$ intervals in zones without a revealed sample (single factor; planned)}} \\",
        r"\hspace{0.4em}Unsampled zones & " + " & ".join(
            f"${unsamp[m]:.3f}$" if m in unsamp else "--" for m in ALL_METHODS) + r" \\",
        r"\bottomrule", r"\end{tabular}", r"\end{table}"]
(HERE.parent.parent / "tab_explore.tex").write_text("\n".join(out) + "\n")
print("written", HERE.parent.parent / "tab_explore.tex")
