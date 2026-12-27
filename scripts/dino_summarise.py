#!/usr/bin/env python
"""dino_summarise.py — condense report/dino/dino_validated.csv and report/dino/export_*.csv into three small files
that carry everything needed for the paper (no per-concept rows leave your machine):
  report/dino/dino_summary_models.csv   one row per corpus x student: R@1, R@10, mAP@R (mean over concepts, averaged
                                        over the three seeds' concept sets), teacher values and ratios
  report/dino/dino_summary_ncr.csv      validator rows (all levels): CC, b_T, CRR, NCR with 95% bootstrap intervals
  report/dino/dino_summary_effects.csv  Table-3-style regression per student at the leaf: student-minus-reference
                                        R@1 (and mAP@R) on lost + reference metric + log support, 1,000 concept
                                        bootstraps (seed 20261224); lost = reference-resolved in a majority of seeds
                                        and student-resolved in at most a minority
Usage:  python scripts/dino_summarise.py            (run from the KEPT root; read-only apart from the three outputs)
"""
import csv, glob, os, math, sys
from collections import defaultdict
import numpy as np

R = sys.argv[1] if len(sys.argv) > 1 else "report/dino"      # e.g. python scripts/dino_summarise.py report/deit
LEAF = {"stanford_cars": 3, "fgvc_aircraft": 3, "imagenetv2": 4, "sop": 2}


def fl(x):
    try: return float(x)
    except (TypeError, ValueError): return math.nan


def regress(lost, t, y, n, seed=20261224, draws=1000, min_lost=18):
    m = len(y); cols = [np.ones(m), lost.astype(float)]
    if np.ptp(t) > 0: cols.append(t)
    log = np.log(n.astype(float))
    if np.ptp(log) > 0: cols.append(log)
    X = np.column_stack(cols); rank = X.shape[1]
    if np.linalg.matrix_rank(X) < rank: return math.nan, math.nan, math.nan, 0
    coef = np.linalg.lstsq(X, y, rcond=None)[0][1] * 100
    if lost.sum() < min_lost or (~lost).sum() == 0: return coef, math.nan, math.nan, 0
    rng = np.random.default_rng(seed); d = []
    for _ in range(draws):
        idx = rng.integers(0, m, m); xx = X[idx]
        if np.linalg.matrix_rank(xx) == rank: d.append(np.linalg.lstsq(xx, y[idx], rcond=None)[0][1] * 100)
    lo, hi = np.percentile(d, [2.5, 97.5]) if d else (math.nan, math.nan)
    return coef, lo, hi, len(d)


# ---- 1. validator rows (already compact) -------------------------------------------------------------------
vfile = [f for f in ("dino_validated.csv", "deit_validated.csv") if os.path.exists(os.path.join(R, f))][0]
vrows = list(csv.DictReader(open(os.path.join(R, vfile))))
keep = ["dataset", "reference", "student", "level", "tau", "match", "n_concepts", "n_seeds", "reference_resolved_counts",
        "cc_reference", "cc_student", "baseline_forward", "baseline_ordered", "crr_macro", "crr_pooled", "crr_ci_lo", "crr_ci_hi",
        "ncr_legacy", "ncr_ordered", "ncr_ci_lo", "ncr_ci_hi", "rcr_macro", "valid_bootstrap_draws", "partition_check"]
keep = [k for k in keep if k in vrows[0]]
with open(os.path.join(R, "dino_summary_ncr.csv"), "w", newline="") as fh:
    w = csv.DictWriter(fh, fieldnames=keep); w.writeheader()
    for r in vrows: w.writerow({k: r[k] for k in keep})
print("== NCR with 95% intervals (leaf rows)")
for r in vrows:
    if int(r["level"]) == LEAF.get(r["dataset"], max(int(x["level"]) for x in vrows if x["dataset"] == r["dataset"])):
        print(f"  {r['dataset']:14s} {r['student']:22s} CC(T) {fl(r.get('cc_reference')):.3f} b_T {fl(r.get('baseline_ordered')):.3f} "
              f"CRR {fl(r.get('crr_macro')):.3f} NCR {fl(r.get('ncr_ordered')):.3f} [{fl(r.get('ncr_ci_lo')):.3f}, {fl(r.get('ncr_ci_hi')):.3f}] "
              f"{r.get('partition_check','')}")

# ---- 2. model-level ranking metrics and 3. regressions, from the exports -----------------------------------
mrows, erows = [], []
for f in sorted(glob.glob(os.path.join(R, "export_*.csv"))):
    rows = list(csv.DictReader(open(f)))
    ds = rows[0]["dataset"]; lvl = str(LEAF.get(ds, max(int(r["level"]) for r in rows)))
    rows = [r for r in rows if r["level"] == lvl]
    by = defaultdict(list)
    for r in rows: by[r["student_checkpoint"]].append(r)
    for s, rs in sorted(by.items()):
        t = rs[0]["reference_checkpoint"]
        # model-level: mean over concepts with valid queries, per seed, then averaged over seeds
        per_seed = defaultdict(lambda: defaultdict(list))
        for r in rs:
            if r["student_r1"] == "" or r["reference_r1"] == "": continue
            for k in ("r1", "r10", "map"):
                per_seed[r["seed"]]["t_" + k].append(fl(r["reference_" + k])); per_seed[r["seed"]]["s_" + k].append(fl(r["student_" + k]))
        agg = {k: float(np.mean([np.mean(v[k]) for v in per_seed.values()])) for k in per_seed[next(iter(per_seed))]}
        mrows.append(dict(dataset=ds, reference=t, student=s, n_concepts=len({r["concept_id"] for r in rs}), seeds=len(per_seed),
                          **{k: round(v, 4) for k, v in agg.items()},
                          **{"ratio_" + k: round(agg["s_" + k] / agg["t_" + k], 4) for k in ("r1", "r10", "map")}))
        # per-concept majority labels across seeds
        votes = defaultdict(lambda: [0, 0, 0]); met = {}
        for r in rs:
            v = votes[r["concept_id"]]; v[2] += 1
            if r["reference_resolved"] == "1": v[0] += 1
            if r["student_resolved"] == "1": v[1] += 1
            if r["seed"] == "0" and r["student_r1"] != "":
                met[r["concept_id"]] = (fl(r["reference_r1"]), fl(r["student_r1"]), fl(r["reference_map"]), fl(r["student_map"]), int(r["n_items"]))
        ids = [c for c, v in votes.items() if 2 * v[0] > v[2] and c in met]
        if not ids: continue
        lost = np.array([2 * votes[c][1] <= votes[c][2] for c in ids])
        tr1 = np.array([met[c][0] for c in ids]); sr1 = np.array([met[c][1] for c in ids])
        tmp = np.array([met[c][2] for c in ids]); smp = np.array([met[c][3] for c in ids]); n = np.array([met[c][4] for c in ids])
        c1, l1, h1, d1 = regress(lost, tr1, sr1 - tr1, n); cm, lm, hm, _ = regress(lost, tmp, smp - tmp, n)
        erows.append(dict(dataset=ds, reference=t, student=s, n=len(ids), lost=int(lost.sum()), kept=int((~lost).sum()),
                          r1_coef_pp=round(c1, 2), r1_lo_pp=round(l1, 2), r1_hi_pp=round(h1, 2), draws=d1,
                          map_coef_pp=round(cm, 2), map_lo_pp=round(lm, 2), map_hi_pp=round(hm, 2),
                          lost_mean_s_r1=round(float(sr1[lost].mean()), 4) if lost.any() else math.nan,
                          kept_mean_s_r1=round(float(sr1[~lost].mean()), 4) if (~lost).any() else math.nan,
                          lost_s_r10_ge90_pct=round(100 * float(np.mean([fl(r["student_r10"]) >= .9 for r in rs if r["seed"] == "0" and r["concept_id"] in set(np.array(ids)[lost])])), 1) if lost.any() else math.nan))
for name, data in (("dino_summary_models.csv", mrows), ("dino_summary_effects.csv", erows)):
    with open(os.path.join(R, name), "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(data[0].keys())); w.writeheader(); w.writerows(data)
print("\n== model-level ranking (mean over concepts; ratio = student/teacher)")
for r in mrows: print(f"  {r['dataset']:14s} {r['student']:22s} R@1 {r['s_r1']:.3f} ({r['ratio_r1']:.3f})  R@10 {r['s_r10']:.3f} ({r['ratio_r10']:.3f})  mAP@R {r['s_map']:.3f} ({r['ratio_map']:.3f})")
print("\n== leaf regressions (pp; positive = non-retained concepts do better)")
for r in erows: print(f"  {r['dataset']:14s} {r['student']:22s} n={r['n']} lost={r['lost']} R@1 {r['r1_coef_pp']:+.1f} [{r['r1_lo_pp']:+.1f},{r['r1_hi_pp']:+.1f}]  mAP@R {r['map_coef_pp']:+.1f} [{r['map_lo_pp']:+.1f},{r['map_hi_pp']:+.1f}]  lost with student R@10>=.9: {r['lost_s_r10_ge90_pct']}%")
print(f"\nshare: {R}/dino_summary_models.csv, dino_summary_ncr.csv, dino_summary_effects.csv (and this printout)")
