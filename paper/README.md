# Paper figure and table scripts

Scripts that generate the main-study and exploratory LaTeX tables and figures from the outputs in `expected/`.

All table scripts expect to run from the manuscript's figure-source directory (`figs/source/`), reading CSV and report inputs from `data/` (populated from `expected/study/` and `expected/exploratory/`) and writing `.tex` files two directories up.

## Appendix C tables (included directly in `main2`)

- `make_tab_robust.py` -> `tab_robust.tex` (Table C.3), `tab_further.tex` (Table C.4 in `main2`, with the held-out error comparators moved to Table C.2)
- `make_tab_designs.py` -> `tab_designs.tex` (Table C.5, other sampling designs; reads `expected/exploratory/report11.csv`)
- `make_tab_covzones.py` -> `tab_covzones.tex` (Table C.6, covariate and property zones; reads `expected/exploratory/report12.csv` and `report13.csv`)
- `make_tab_zonenumbers.py` -> `tab_zonenumbers.tex` (Table C.7, two, three and six compact zones per field; reads `expected/exploratory/report14.csv`)

## Extended exploratory tables (summarised in `main2` text)

These scripts reproduce full tables from the extended exploratory runs whose results are summarised inline in Sections 3.4, 4.1, and Appendix C of `main2` (also included in full in the initial `main.tex` draft):

- `make_tab_explore.py` -> `tab_explore.tex` (per-$n$ factors, evaluation-tuned CRPS ratios, and unsampled-zone coverage)
- `make_tab_explore2.py` -> `tab_bygroup_rise.tex` (rise $D$ by field group and property), `tab_levels.tex` (50%, 80%, 90%, and 95% interval coverage)
- `make_tab_explore3.py` -> `tab_tshape.tex` (normal vs. Student-$t$ interval shape)
- `make_tab_dense.py` -> `tab_dense.tex` (means over fewer and more locations, matching `expected/exploratory/dense_report.txt`)
- `make_tab_timing.py` -> `tab_timing.tex` (GPU and CPU per-split runtimes from `expected/exploratory/timing_methods.csv`)

## Figures and shared styling

- `fig_coverage_by_n.py` -> `fig_coverage_by_n.pdf` (coverage across sample sizes $n = 5\dots 100$)
- `fig_explore.py` -> `fig_crps_by_n.pdf`, `fig_crps_by_group.pdf`, `fig_coverage_by_field.pdf`
- `orx_figstyle.py` -> shared matplotlib publication style vendored alongside the figure scripts
