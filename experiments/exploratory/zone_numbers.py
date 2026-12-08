"""E24 of docs/exploratory/plan_E24.md: two, three and six zones per field on the 43 fields (exploratory).

Each field's zones are the study's compact zones (k-means of the coordinates of all its locations, random seed 0, best of ten starts) with
K = 2, 3 and 6 clusters in place of 4. The study's splits and stored point outputs are used; only the zones change. The zones of
block_cases.blocks_of are replaced, as in covariate_zones.py (E22), and the study's own functions compute the seven methods of the study
(block_cases.case_rows; further_models.case_rows for the shared-error-only model). Every method's result for an area is computed from
per-location quantities of one fit and does not depend on the other areas, so the zones of all numbers (2, 3, 4 and 6) are computed in
one pass per split; the four-zone rows of that pass must equal the study's stored rows (checks 1 and 4). No existing module is changed.

  python -m experiments.exploratory.zone_numbers zones --out DIR                    (CPU)    zones and check 2 by field -> DIR/zones/, DIR/check2.txt
  python -m experiments.exploratory.zone_numbers check --out DIR --study-rows ST    (CPU, R) check 1 -> DIR/check1.txt
  python -m experiments.exploratory.zone_numbers rows --out DIR [--workers 12]      (CPU, R) DIR/rows/rows_e24_<field>_<design>.csv
  python -m experiments.exploratory.zone_numbers report --out DIR --study-rows ST   -> DIR/report14.txt, DIR/report14.csv
Run from the repository root with SOILGP_DATA and SOILGP_RUN set to the study's data and run folders. ST: the study's stored rows
(rows_study_<field>.csv; models_study_<field>.csv or revision_study_<field>.csv).
"""
import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):     # one thread, as in the study's runs
    os.environ[_v] = "1"

import argparse                                                               # noqa: E402
import json                                                                   # noqa: E402
import sys                                                                    # noqa: E402
import time                                                                   # noqa: E402
from multiprocessing import Pool                                              # noqa: E402
from pathlib import Path                                                      # noqa: E402

import numpy as np                                                            # noqa: E402
import pandas as pd                                                           # noqa: E402
from sklearn.cluster import KMeans                                            # noqa: E402

from experiments.core import config as F                                      # noqa: E402
from experiments.exploratory import covariate_zones as CZ                     # noqa: E402
from experiments.paths import CONFIGS                                         # noqa: E402
from experiments.study import run as R                                        # noqa: E402
from tabpfn_spatialgp import settings as S_                                   # noqa: E402

SET = "e24"
KS = (2, 3, 6)                                                                # numbers of zones run here
K0 = S_.ZONE_K                                                                # the study's number (stored rows)
ALL_K = tuple(sorted(KS + (K0,)))
CHECK_FIELDS = CZ.CHECK_FIELDS
KEEP, COMPS, NAMES = CZ.KEEP, CZ.COMPS, CZ.NAMES
METHODS = ["J1p", "O1"] + COMPS + ["DB"]                                      # the seven methods of the study
REVEALED = (("none", lambda q: q.nB == 0), ("one or two", lambda q: q.nB.isin([1, 2])), ("three or more", lambda q: q.nB >= 3))
SIZES = (("3 to 9", 3, 9), ("10 to 29", 10, 29), ("30 to 99", 30, 99), ("100 or more", 100, 10 ** 9))
lines, csv_rows = [], []


def say(s=""):
    lines.append(s); print(s, flush=True)


def fmt(e, ci):
    return f"{e:.3f} [{ci[0]:.3f}, {ci[1]:.3f}]"


# ------------------------------------------------------------------------------------------------------------------------- zones
def labels_of(data, k):
    """The study's zone rule with k clusters (block_cases.blocks_of: k-means of the coordinates, random seed 0, best of ten starts)."""
    return KMeans(k, random_state=0, n_init=10).fit_predict(np.asarray(data["coordinates"], float))


ZONES = {}                                                                    # field -> {number of zones: label of every location}


def name(k, j):
    return f"z{k}_{j}"


def zones_of(block):
    """Number of zones a block belongs to (0: the field)."""
    return np.where(block == "field", 0, block.str.extract(r"^z(\d+)_", expand=False).fillna(0).astype(int))


def blocks_of(case):
    """block_cases.blocks_of for several numbers of zones at once: the field and, for every number K, its zones (indices into te; a zone
    where it holds at least 3 unrevealed locations) and, per block, the revealed rows in the same area."""
    zones = ZONES[case["field"]]; tr, te = case["tr"], case["te"]
    blocks, revealed = {"field": np.arange(len(te))}, {"field": tr}
    for k in sorted(zones):
        lab = zones[k]
        for j in range(k):
            idx = np.flatnonzero(lab[te] == j)
            if len(idx) >= S_.ZONE_MIN_POINTS:
                blocks[name(k, j)] = idx; revealed[name(k, j)] = tr[lab[tr] == j]
    return blocks, revealed


def install(field, zones):
    """Use these zones in the study's code (this process only)."""
    from experiments.core import block_cases
    ZONES[field] = zones
    if block_cases.blocks_of is not blocks_of:
        CZ.install(field, zones[K0])                                          # skips the local-variogram R part, which no study method uses
        block_cases.blocks_of = blocks_of
    return block_cases


def load_zones(out, field):
    d = json.loads((Path(out) / "zones" / f"{field}.json").read_text())
    return {int(k): np.asarray(v, int) for k, v in d.items()}


def stage_zones(out, fields):
    """The zones of every field for every number of zones, and the per-field part of check 2."""
    from experiments.core.common import load_field
    say("=== E24 zones and check 2 by field (docs/exploratory/plan_E24.md) ===")
    say("field, K: zone sizes (all locations); zones never evaluated (fewer than 3 locations); per property the share of its variance "
        "between zones")
    (Path(out) / "zones").mkdir(parents=True, exist_ok=True)
    desc = []
    for f in fields:
        data = load_field(f); zones = {}
        for k in ALL_K:
            lab = labels_of(data, k); zones[k] = lab; sizes = np.bincount(lab, minlength=k)
            small = [int(j) for j in range(k) if sizes[j] < S_.ZONE_MIN_POINTS]; shares = []
            for t in R.tasks(f):
                sh = CZ.between_share(data["Y"][:, F.C.TARGETS.index(t)], lab); shares.append(f"{t.replace('_target', '')} {sh:.3f}")
                desc.append(dict(field=f, zones=k, target=t, share=sh, min_size=int(sizes.min()), median_size=float(np.median(sizes)),
                                 never=len(small), N=len(lab)))
            say(f"  {f} K={k}: sizes {'/'.join(map(str, sizes))}; " + "; ".join(shares)
                + (f"; zone(s) {small} never evaluated" if small else ""))
        (Path(out) / "zones" / f"{f}.json").write_text(json.dumps({str(k): v.tolist() for k, v in zones.items()}))
    d = pd.DataFrame(desc); d.to_csv(Path(out) / "zones" / "zones.csv", index=False)
    say("")
    for k in ALL_K:
        q = d[d.zones == k]; g = q.drop_duplicates("field")
        say(f"K={k}: {g.field.nunique()} fields; smallest zone median {g.min_size.median():.0f} locations (range {g.min_size.min()}-"
            f"{g.min_size.max()}); fields with a zone never evaluated {int((g.never > 0).sum())}; share of a property's variance between "
            f"zones, median over {len(q)} field-property pairs {q.share.median():.3f}")
    (Path(out) / "check2.txt").write_text("\n".join(lines) + "\n")


# ------------------------------------------------------------------------------------------------------------------------- rows
def case_rows(case, shapes):
    """The seven methods' rows for one case: the field and the zones of every number installed for the case's field."""
    from experiments.core import block_cases
    from experiments.pipeline import further_models
    rows = [x for x in block_cases.case_rows(case, shapes, ours=True) if x["variant"] in KEEP]
    rows += [x for x in further_models.case_rows(case)[0] if x["variant"] == "O1"]
    for x in rows:
        x["set"] = SET
    return rows


def job_rows(job):
    """Rows of one field and design (all repeats and properties), for every number of zones."""
    out, field, design = job
    R.setup(R.CODES); shapes = json.loads((CONFIGS / "fixed" / "shapes.json").read_text())
    block_cases = install(field, load_zones(out, field))
    rows, missing, t0 = [], 0, time.monotonic()
    for f, data, d, rep, tr in block_cases.iter_splits("study", [field]):
        if d != design:
            continue
        for target in R.tasks(field):
            case = block_cases.load_case("study", field, data, d, rep, tr, target)
            if case is None:
                missing += 1; continue
            rows += case_rows(case, shapes)
    p = Path(out) / "rows"; p.mkdir(parents=True, exist_ok=True)
    tmp = p / f".rows_{SET}_{field}_{design}.tmp"
    pd.DataFrame(rows).to_csv(tmp, index=False); os.replace(tmp, p / f"rows_{SET}_{field}_{design}.csv")   # no partial file is left
    return field, design, len(rows), missing, time.monotonic() - t0


def stage_rows(out, fields, workers):
    from experiments.core.common import load_field
    jobs = []
    for f in fields:
        N = len(load_field(f)["coordinates"])
        for d in F.C.N_DESIGNS:
            if N - int(d[1:]) >= F.MIN_TEST and not (Path(out) / "rows" / f"rows_{SET}_{f}_{d}.csv").exists():
                jobs.append((out, f, d))
    jobs.sort(key=lambda j: -int(j[2][1:]) * len(load_field(j[1])["coordinates"]))              # the largest first
    print(f"{len(jobs)} field x design jobs", flush=True)
    if not jobs:
        return
    with Pool(min(workers, len(jobs))) as pool:
        for field, design, n, missing, sec in pool.imap_unordered(job_rows, jobs):
            print(f"rows {field} {design}: {n} rows, {missing} cases without point outputs, {sec:.0f} s", flush=True)


# ------------------------------------------------------------------------------------------------------------------------- check 1
def stored_rows(study_rows, fields=None):
    """The study's stored rows of the seven methods (four zones)."""
    parts = []
    for f in sorted(Path(study_rows).glob("rows_study_*.csv")):
        q = pd.read_csv(f, low_memory=False); parts.append(q[q.variant.isin(KEEP)])
    for pat in ("models_study_*.csv", "revision_study_*.csv"):                # the shared-error-only rows, under either name
        for f in sorted(Path(study_rows).glob(pat)):
            q = pd.read_csv(f, low_memory=False); parts.append(q[q.variant == "O1"])
    r = pd.concat(parts, ignore_index=True).drop_duplicates(R.KEYS + ["variant"]); r["failed"] = r.failed.astype(bool)
    return r[r.field.isin(fields)] if fields else r


def largest_difference(a, b):
    j = a.join(b, lsuffix="_new", rsuffix="_old", how="inner")
    rel = max(float((np.abs(j.M_new - j.M_old) / np.maximum(np.abs(j.M_old), 1e-12)).max()),
              float((np.abs(j.V_new - j.V_old) / np.maximum(np.abs(j.V_old), 1e-12)).max())) if len(j) else np.inf
    return len(j), rel


def as_stored(q):
    """The field rows and the four-zone rows of this module, with the study's block names."""
    q = q[(q.block == "field") | (zones_of(q.block) == K0)].copy()
    q["block"] = q.block.str.replace(rf"^z{K0}_", "zone", regex=True)
    return q


def stage_check(out, study_rows):
    """Check 1: computed in one pass with the zones of the other numbers, the field rows and the four-zone rows of the seven methods
    reproduce the stored rows."""
    from experiments.core.common import load_field, training_rows
    R.setup(R.CODES); shapes = json.loads((CONFIGS / "fixed" / "shapes.json").read_text())
    rows = []
    for field in CHECK_FIELDS:
        data = load_field(field); block_cases = install(field, {k: labels_of(data, k) for k in ALL_K})
        for rep in (300, 301):
            tr = training_rows(data, field, "n20", rep)
            for target in R.tasks(field):
                rows += case_rows(block_cases.load_case("study", field, data, "n20", rep, tr, target), shapes)
    new = pd.DataFrame(rows); blocks_all = new.block.nunique(); new = as_stored(new)
    old = stored_rows(study_rows, list(CHECK_FIELDS)); old = old[(old.design == "n20") & old.rep.isin([300, 301])]
    say("=== E24 check 1: the field and four-zone rows of this module, computed in one pass with the zones of the other numbers "
        f"({blocks_all} block names in all), against the stored rows ===")
    worst = 0.0
    for v in METHODS:
        a = new[new.variant == v].set_index(R.KEYS)[["M", "V"]]; b = old[old.variant == v].set_index(R.KEYS)[["M", "V"]]
        k, rel = largest_difference(a, b); complete = k == len(b) == len(a) and k > 0
        worst = max(worst, rel if complete else np.inf)
        say(f"  {NAMES[v]:18s} {k} of {len(b)} stored blocks matched ({len(a)} new); largest relative difference in M or V {rel:.2e}")
    say(f"check 1 {'passed' if worst < 1e-6 else 'FAILED: stop'} (largest {worst:.2e})")
    (Path(out) / "check1.txt").write_text("\n".join(lines) + "\n")
    if not worst < 1e-6:
        sys.exit(2)


# ------------------------------------------------------------------------------------------------------------------------- report
def scored(raw):
    from experiments.core import scoring
    _, factors, crps_f, _ = R.methods()
    sc = scoring.score(raw, factors); sc["crps"] = scoring.score(raw, crps_f)["crps"].to_numpy()
    return sc, factors


def gp_minus_shared(s):
    """TabPFN-GP's zone-mean coverage minus the shared-error-only model's on the zone means scored by both (the quantity of test 4b)."""
    from experiments.core import scoring
    pair = scoring.common_blocks(s, ["J1p", "O1"]); pair = pair[pair.variant.isin(["J1p", "O1"]) & (pair.block != "field")]
    z = pair.pivot_table(index=R.KEYS, columns="variant", values="cov80").dropna().reset_index()
    g = z.groupby("field").agg(gp=("J1p", "sum"), o1=("O1", "sum"), m=("J1p", "size")); idx = R.boot_idx(len(g))
    a, o, m = (g[x].to_numpy(float) for x in ("gp", "o1", "m"))
    b = (a[idx].sum(1) - o[idx].sum(1)) / m[idx].sum(1)
    return float((a.sum() - o.sum()) / m.sum()), tuple(np.percentile(b, [2.5, 97.5])), len(g), int(m.sum())


def add(section, k, v, subset, e, ci=(np.nan, np.nan), **more):
    csv_rows.append(dict(section=section, zones=k, method=NAMES.get(v, v), variant=v, subset=subset, value=e, lo=ci[0], hi=ci[1], **more))


def stage_report(out, study_rows):
    from experiments.core import scoring
    R.setup(R.CODES)
    files = sorted((Path(out) / "rows").glob(f"rows_{SET}_*.csv"))
    new = pd.concat([pd.read_csv(f, low_memory=False) for f in files], ignore_index=True); new["failed"] = new.failed.astype(bool)
    new["zones"] = zones_of(new.block); fields = sorted(new.field.unique())
    raw = {k: new[new.zones == k] for k in KS}; raw[K0] = stored_rows(study_rows, fields)
    sc = {}
    for k in ALL_K:
        sc[k], factors = scored(raw[k])
    sets = {k: {v: CZ.method_set(sc[k], v) for v in METHODS} for k in ALL_K}  # each method's scored zone means, as in the study
    for name in ("check1.txt", "check2.txt"):                                # checks 1 and 2 (by field), as written by their stages
        p = Path(out) / name
        if p.exists():
            say(p.read_text().rstrip() + "\n")
    say("=== E24: two, three and six zones per field on the 43 fields (docs/exploratory/plan_E24.md; exploratory) ===")
    say("80 % intervals with each method's study factor (" + ", ".join(f"{NAMES[v]} {factors[v]:.2f}" for v in METHODS) + "); "
        f"[95 % interval over fields] (fields); K = {K0}: the study's stored rows, on the same splits; changes are paired by field")
    say(f"fields: {len(fields)}; rows files: {len(files)}")

    say(f"\n-- check 4: the field rows and the K = {K0} zone rows of every method, computed in the same pass, against the stored ones --")
    same = as_stored(new); ok4 = True
    for lab, sel in (("field rows", lambda q: q.block == "field"), (f"K = {K0} zone rows", lambda q: q.block != "field")):
        a = same[sel(same)].set_index(R.KEYS + ["variant"])[["M", "V"]]; b = raw[K0][sel(raw[K0])].set_index(R.KEYS + ["variant"])[["M", "V"]]
        j, rel = largest_difference(a, b); good = j == len(a) == len(b) and rel < 1e-6; ok4 = ok4 and good
        say(f"  {lab}: {j} of {len(b)} matched ({len(a)} new); largest relative difference in M or V {rel:.2e} -> {'passed' if good else 'FAILED'}")

    say("\n-- check 3: the sample mean's coverage of zone means (theory: near 0.80 under simple random sampling, whatever the number of zones) --")
    ok3 = True
    for k in ALL_K:
        e, ci, n = R.coverage(sets[k]["DB"], "DB", "zone"); ok3 = ok3 and e >= R.BAND[0]
        say(f"  K={k}: {fmt(e, ci)} ({n} fields; {len(sets[k]['DB'])} zone means)")
    say(f"check 3 {'passed' if ok3 else 'FAILED: look for an error'}; check 4 {'passed' if ok4 else 'FAILED: stop'}")
    if not (ok3 and ok4):
        (Path(out) / "report14.txt").write_text("\n".join(lines) + "\n"); sys.exit(2)

    say("\n-- check 2, pooled: zone means where TabPFN-GP is scored --")
    for k in ALL_K:
        q = sets[k]["J1p"]; tot = len(q)
        say(f"  K={k}: {tot} zone means; by n: " + ", ".join(f"{n}: {int((q.n == n).sum())}" for n in sorted(q.n.unique())))
        say(f"        revealed samples in the zone: " + ", ".join(f"{lab} {sel(q).mean():.3f}" for lab, sel in REVEALED)
            + "; unrevealed locations in the zone: " + ", ".join(f"{lab} {((q.mB >= lo) & (q.mB <= hi)).mean():.3f}" for lab, lo, hi in SIZES)
            + f"; median {q.mB.median():.0f}")
        for lab, sel in REVEALED:
            add("share_revealed", k, "J1p", lab, float(sel(q).mean()), means=tot)
        for lab, lo, hi in SIZES:
            add("share_size", k, "J1p", lab, float(((q.mB >= lo) & (q.mB <= hi)).mean()), means=tot)
    say("  failed zone predictions: " + "; ".join(f"K={k}: " + ", ".join(
        f"{NAMES[v]} {int(raw[k][(raw[k].variant == v) & (raw[k].block != 'field')].failed.sum())}/"
        f"{int(((raw[k].variant == v) & (raw[k].block != 'field')).sum())}" for v in METHODS) for k in KS))

    say(f"\n-- coverage of zone means by number of zones: coverage | K = {K0} | change from K = {K0}; reading (band [0.75, 0.85]) --")
    for v in METHODS:
        say(f"  {NAMES[v]}")
        e0, ci0, n0 = R.coverage(sets[K0][v], v, "zone")
        say(f"    K={K0}: {fmt(e0, ci0)} ({n0}; {len(sets[K0][v])} means) -> {CZ.verdict(e0, ci0)}")
        add("coverage", K0, v, "all", e0, ci0, fields=n0, means=len(sets[K0][v]), reading=CZ.verdict(e0, ci0))
        for k in KS:
            e, ci, n = R.coverage(sets[k][v], v, "zone"); d, dci = CZ.paired_change(sets[k][v], sets[K0][v])
            say(f"    K={k}: {fmt(e, ci)} ({n}; {len(sets[k][v])} means) | {e0:.3f} | {d:+.3f} [{dci[0]:+.3f}, {dci[1]:+.3f}] -> {CZ.verdict(e, ci)}")
            add("coverage", k, v, "all", e, ci, fields=n, means=len(sets[k][v]), ref=e0, change=d, change_lo=dci[0], change_hi=dci[1],
                reading=CZ.verdict(e, ci))

    say("\n-- by the zone's number of revealed samples --")
    for lab, sel in REVEALED:
        say(f"  zones with {lab} revealed samples")
        for v in METHODS:
            parts = []
            for k in ALL_K:
                q = sets[k][v]; q = q[sel(q)]; e, ci, n = R.coverage(q, v, "zone")
                if np.isfinite(e):
                    parts.append(f"K={k} {fmt(e, ci)} ({len(q)})"); add("revealed", k, v, lab, e, ci, fields=n, means=len(q))
            if parts:
                say(f"    {NAMES[v]:18s} " + "; ".join(parts))

    say("\n-- by the zone's number of unrevealed locations --")
    for lab, lo, hi in SIZES:
        say(f"  zones of {lab} unrevealed locations")
        for v in METHODS:
            parts = []
            for k in ALL_K:
                q = sets[k][v]; q = q[(q.mB >= lo) & (q.mB <= hi)]; e, ci, n = R.coverage(q, v, "zone")
                if np.isfinite(e):
                    parts.append(f"K={k} {fmt(e, ci)} ({n} fields)"); add("size", k, v, lab, e, ci, fields=n, means=len(q))
            if parts:
                say(f"    {NAMES[v]:18s} " + "; ".join(parts))

    say("\n-- by sample size --")
    for v in METHODS:
        say(f"  {NAMES[v]}")
        for k in ALL_K:
            parts = []
            for n_ in sorted(sets[k][v].n.unique()):
                q = sets[k][v]; q = q[q.n == n_]; e, ci, n = R.coverage(q, v, "zone")
                if np.isfinite(e):
                    parts.append(f"{n_}: {e:.3f}"); add("by_n", k, v, f"n={n_}", e, ci, fields=n, means=len(q))
            say(f"    K={k}: " + "; ".join(parts))

    say("\n-- by group of fields: TabPFN-GP and the sample mean --")
    for g in ("Uniformity trials", "SensRes", "Midwest", "New fields", "Further fields"):
        fl = [f for f in fields if R.group(f) == g]
        for v in ("J1p", "DB"):
            parts = []
            for k in ALL_K:
                q = sets[k][v]; q = q[q.field.isin(fl)]; e, ci, n = R.coverage(q, v, "zone")
                if np.isfinite(e):
                    parts.append(f"K={k} {fmt(e, ci)}"); add("group", k, v, g, e, ci, fields=n, means=len(q))
            say(f"  {g} ({len(fl)} fields) {NAMES[v]:12s} " + "; ".join(parts))

    say("\n-- rise in coverage D of zone means (n >= 30 minus n <= 10): D [90 %] [95 %] (fields) --")
    for v in METHODS:
        parts = []
        for k in ALL_K:
            e, bs, nf = R.rise(sets[k][v], v, "zone"); c90, c95 = np.percentile(bs, [5, 95]), np.percentile(bs, [2.5, 97.5])
            parts.append(f"K={k} {e:+.3f} [{c90[0]:+.3f}, {c90[1]:+.3f}] [{c95[0]:+.3f}, {c95[1]:+.3f}] ({nf})")
            add("rise", k, v, "D", e, c95, lo90=c90[0], hi90=c90[1], fields=nf)
        say(f"  {NAMES[v]:18s} " + "; ".join(parts))

    say("\n-- TabPFN-GP minus the shared-error-only model, zone-mean coverage on the zone means scored by both (as in test 4b) --")
    for k in ALL_K:
        e, ci, nf, m = gp_minus_shared(sc[k])
        say(f"  K={k}: {e:+.3f} [{ci[0]:+.3f}, {ci[1]:+.3f}] ({nf} fields; {m} zone means)"
            + ("" if ci[0] > 0 else " -> the interval includes 0"))
        add("gp_minus_shared", k, "J1p", "zone coverage difference", e, ci, fields=nf, means=m)

    say("\n-- CRPS and interval-width ratio TabPFN-GP / method for zone means --")
    for v in METHODS[1:]:
        for col in ("crps", "width"):
            parts = []
            for k in ALL_K:
                s = sc[k]; common = scoring.common_blocks(s, ["J1p"] + COMPS)  # the study's sets: comparators where all five are scored,
                q = (common if v in COMPS else s if v == "O1"                 # the shared-error-only model wherever both are scored,
                     else pd.concat([common[common.variant == "J1p"], s[s.variant == v]]))   # the sample mean against TabPFN-GP on that set
                c = scoring.contrast(q, "J1p", v, "zone", col=col)
                if c is None:
                    continue
                flag = " WORSE" if col == "crps" and c["ci"][0] > 1 else ""
                parts.append(f"K={k} {fmt(c['ratio'], c['ci'])}, lower on {c['better']} of {c['fields']}{flag}")
                add(f"{col}_ratio", k, v, "all", c["ratio"], c["ci"], fields=c["fields"], better=c["better"])
            say(f"  {col:5s} TabPFN-GP / {NAMES[v]:18s} " + "; ".join(parts))

    say("\n-- coverage by field, TabPFN-GP: " + " | ".join(f"K={k}" for k in ALL_K) + " --")
    for f in fields:
        say(f"  {f:8s} " + " | ".join(f"{R.coverage(sets[k]['J1p'], 'J1p', 'zone', [f])[0]:.3f} ({int((sets[k]['J1p'].field == f).sum())})"
                                      for k in ALL_K))
    (Path(out) / "report14.txt").write_text("\n".join(lines) + "\n")
    pd.DataFrame(csv_rows).to_csv(Path(out) / "report14.csv", index=False)


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("stage", choices=["zones", "check", "rows", "report"])
    ap.add_argument("--out", required=True); ap.add_argument("--fields", nargs="*"); ap.add_argument("--workers", type=int, default=12)
    ap.add_argument("--study-rows")
    a = ap.parse_args(); Path(a.out).mkdir(parents=True, exist_ok=True)
    R.setup(R.CODES); fields = list(a.fields or R.evaluated())
    if a.stage == "zones":
        stage_zones(a.out, fields)
    elif a.stage == "check":
        stage_check(a.out, a.study_rows)
    elif a.stage == "rows":
        stage_rows(a.out, fields, a.workers)
    else:
        stage_report(a.out, a.study_rows)


if __name__ == "__main__":
    main()
