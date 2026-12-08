# E24: two, three and six zones per field on the 43 fields (written 2026-12-07, before running it)

**Status.** Specified after the study's results and after the analyses of sampling designs (E21), of zones from covariates (E22) and
of zones from the property (E23) had been seen. The study fixed four zones per field by design and evaluated no other number; E22 and
E23 changed how the zones are formed, not how many there are. No earlier check of another number of zones exists. Two results of the
study bear on what to expect, in opposite directions: TabPFN-GP's coverage of zone means fell with the number of locations in the zone
(0.821 for zones of 3 to 9 unrevealed locations, 0.776 for 30 to 99; `expected/exploratory/dense_report.txt`) and was lower in zones
without a revealed sample (0.756; `expected/study/report.txt`). Fewer zones are larger; more zones are smaller and more often hold no
sample; so either change may lower the coverage. The numbers of zones below were fixed before any run, without trying another.
Exploratory; run once and reported whatever it shows. The method stays as it is: TabPFN-GP as released (0.0.1), kappa = 1.15, mean
correction from 25 samples, and every comparator with its version and factor of `configs/fixed/calibration.json`. No factor is set
again (every factor was set with four zones), and the five tests of the study are not affected.

**Question.** Do the 80 % intervals of TabPFN-GP and of the comparators still cover about 80 % of zone means, and does TabPFN-GP keep
its standing against the comparators, when a field is divided into fewer or more zones than four? And is the spatial part of TabPFN-GP
still needed when the zones are few and large?

**Zones.** As in the study: the clusters of a k-means partition of the coordinates of all N locations of the field (random seed 0,
best of ten starts), with K = 2, 3 and 6 clusters in place of 4. K = 4 is the study itself (stored rows). These three numbers give
zones about twice and 1.3 times as large as the study's, and two thirds as large. More zones than six are not run: the median field
has 80 measured locations, so eight zones would hold 10 locations each on average, and on 17 of the 43 fields fewer than 10, too few
unrevealed values to form a zone's mean at the larger sample sizes. As in the study, a zone is evaluated where it holds at least 3
unrevealed locations, and its target is the mean over its unrevealed locations.

**Splits and outputs.** Every split of the study (all sample sizes, repeats 300-319), with the study's stored point outputs of TabPFN,
the cross-fitted residuals and TabPFN-KpR; no TabPFN fit is repeated. Only the zones change; field means are the study's and are not
reported again.

**Methods.** The seven methods of the study, each with its study factor and CRPS version: TabPFN-GP, the shared-error-only model,
TabPFN, TabPFN-KpR, block RK, WH and the sample mean of the zone's revealed values. The further methods of E22 and E23 are left out:
the zone-effect model's factor was set for four zones, and the question here is about the study's methods.

**Code and data.** A new module `experiments/exploratory/zone_numbers.py` uses the functions of E22's
`experiments/exploratory/covariate_zones.py` (replacing the zones of `block_cases.blocks_of`), with the zones keyed by the number of
zones and the field, and otherwise calls the study's own functions, so every method is computed exactly as in the study. Every
method's result for an area comes from per-location quantities of one fit and does not depend on the other areas, so the zones of all
four numbers (2, 3, 4 and 6) are computed in one pass per split, and the four-zone rows of that pass must equal the stored rows
(checks 1 and 4). No existing module is changed. Inputs: the study's field files, stored point outputs and stored rows. Outputs go to a new folder; no stored file
is overwritten. CPU only, at low priority, at most 12 workers; estimate about 30-45 min with 12 workers on free cores (E22 took 27 min
for one set of zones), longer beside other jobs.

**Check first. If check 1, 3 or 4 fails, stop.**
1. Computed in one pass with the zones of the other numbers, the field rows and the four-zone rows of the seven methods (M and V)
   reproduce the stored rows on three fields with different layouts (DK_FAA regular, PO_NE irregular, DR_AUZ clustered), at n = 20,
   repeats 300 and 301 (relative difference below 1e-6).
2. For every field and K: the sizes of the zones; zones never evaluated (fewer than 3 locations); the share of each property's
   variance between zones. For every K, pooled: the number of zone means scored by sample size, and their shares with no, one or two,
   and three or more revealed samples, and with 3 to 9, 10 to 29, 30 to 99 and 100 or more unrevealed locations.
3. A check against theory, before any other result is read: under simple random sampling the sample mean of a zone's revealed values
   is unbiased for the zone's mean whatever the number of zones, so its coverage should stay near the stated level. If its pooled
   coverage lies below 0.75 for any K, look for an error before reading anything else.
4. Over all splits, the field rows and the four-zone rows of every method, computed in the same pass as the other numbers of zones,
   are the stored ones (relative difference below 1e-6).

## Reported

For K = 2, 3 and 6 and, on the same splits, the study's K = 4:
- coverage of 80 % intervals of zone means for every method, with 95 % bootstrap intervals over fields, and the change from K = 4
  (paired by field); also by the zone's number of revealed samples (none, one or two, three or more), by the zone's number of
  unrevealed locations (3 to 9, 10 to 29, 30 to 99, 100 or more), by sample size and by group of fields;
- the rise in coverage D for zone means (n >= 30 minus n <= 10) for every method, with 90 % and 95 % intervals;
- TabPFN-GP's zone-mean coverage minus that of the shared-error-only model on the zone means scored by both, with a 95 % bootstrap
  interval over fields (the quantity of test 4b);
- the CRPS ratio of TabPFN-GP to each method and the interval-width ratio, with 95 % bootstrap intervals over fields and the number of
  fields where TabPFN-GP's CRPS was lower;
- the descriptions of check 2.

The full report goes to `expected/exploratory/report14.txt`, the summary to `report14.csv`.

## Reading (fixed before running)

A method **keeps its coverage** at a number of zones if its pooled coverage lies within [0.75, 0.85], the band of test 3. It **covers
too few** (or **too many**) if the 95 % interval lies wholly below 0.75 (or above 0.85); otherwise its coverage is given as it is.

- **In every case.** In the Methods, the sentence that no other number of zones was evaluated is replaced by what was found for two,
  three and six zones (exploratory). One short paragraph in the appendix of results, with one small table, gives the coverage of every
  method at each number of zones, the change from four, the difference from the shared-error-only model and the CRPS ratios. The
  repository's README says what was tested. The method, the factors and the five tests stay as they are.
- **If TabPFN-GP keeps its coverage at two, three and six zones:** the Methods sentence says so; nothing else changes.
- **If TabPFN-GP covers too few zone means at some number of zones:** the abstract's caveat sentence, the second conclusion, the
  limitations and the table of estimators name that number; the Discussion relates it to what the report shows by zone size and by
  revealed samples, and, where another evaluated method kept its coverage there, names it in the table of estimators.
- **If TabPFN-GP's coverage at some number is given as it is:** the appendix gives it, without a verdict.
- **The spatial part.** If, at two zones, the 95 % interval of TabPFN-GP's coverage minus the shared-error-only model's includes 0
  and the shared-error-only model keeps its coverage, the Discussion's statement that zone means need the spatial part says that with
  two zones per field the field-wide correction sufficed (exploratory). Otherwise that statement stays as it is.
- **CRPS:** reported as found. If TabPFN-GP's zone-mean CRPS is worse than a comparator's at some number of zones (95 % interval of
  the ratio wholly above 1), the appendix paragraph and the table of estimators say so.

## Optional second part: the number of zones chosen for each field (run only if wanted)

On farms the number of management zones is not fixed but chosen for each field, commonly with a clustering index. As a stand-in, the
covariate zones of E22 are formed with K = 2, ..., 6 (same covariates, components and k-means settings), and each field takes the K
with the largest mean silhouette width over its locations (the smallest such K if several tie). Splits, outputs, methods, checks 3 and
4 and the reading rules are those above; the reference is E22's stored rows (covariate zones, K = 4), paired by field. Reported: the
chosen K of every field and the same quantities as above. In the paper: one sentence added to the paragraph on zones formed from
covariates. About 30 min more.
