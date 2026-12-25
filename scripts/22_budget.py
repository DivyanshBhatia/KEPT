#!/usr/bin/env python3
"""Matched-budget comparison: does KEPT flag anything a per-concept ranking metric would not?

Four diagnostics rank the same teacher-resolved concepts (higher rank = more suspicious):
  R1       : low student Recall@1
  dR1      : large teacher->student Recall@1 drop
  dMAP     : large teacher->student mAP@R drop
  KEPT     : low student max-Jaccard (the audit's continuous score; its binary form is "lost")
  KEPTdeg  : large teacher->student max-Jaccard drop
At inspection budgets of 5/10/20/30 % of concepts we report, per diagnostic: overlap (Jaccard) of the flagged set
with KEPT's set, and the mean of INDEPENDENT outcomes over the flagged set, against the all-concept mean:
  probe   : teacher - student held-out nearest-centroid accuracy (20_probe), i.e. supervised separability loss
  nn10    : 1 - teacher/student top-10 neighbour overlap (neighbourhood change)
  zs      : teacher - student zero-shot accuracy drop (14_zeroshot per-concept file, if given)
Also lists the disagreement populations: ranked-fine-but-KEPT-lost, ranked-poorly-but-KEPT-kept, with their outcomes.

    python scripts/22_budget.py --consequence report/consequence_stanford_cars.csv --probe report/probe_stanford_cars.csv
Writes report/budget_<dataset>.csv
"""
import argparse, csv, os
from collections import defaultdict
import numpy as np


def f(x):
    try: return float(x)
    except Exception: return np.nan


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--consequence", required=True)
    ap.add_argument("--probe", default=None)
    ap.add_argument("--boot", type=int, default=2000, help="bootstrap resamples for probe CIs")
    ap.add_argument("--students", nargs="*", default=None)
    ap.add_argument("--budgets", nargs="+", type=float, default=[0.05, 0.10, 0.20, 0.30])
    ap.add_argument("--min_lost", type=int, default=15)
    ap.add_argument("--out", default="report")
    ap.add_argument("--common_probe", action="store_true",
                    help="common-probe protocol: rank only the probe-covered reference-resolved concepts (same population for every "
                         "diagnostic), budgets as a fraction of that population (k<3 dropped), and a paired KEPT-dR1 contrast whose "
                         "CI jointly resamples the concepts and re-ranks both diagnostics in every draw")
    ap.add_argument("--seed", type=int, default=20261224)
    args = ap.parse_args()
    rows = list(csv.DictReader(open(args.consequence)))
    if args.common_probe:
        return common_probe(args, rows)
    ds = rows[0]["dataset"] if "dataset" in rows[0] else os.path.basename(args.consequence).replace("consequence_", "").replace(".csv", "")
    probe = defaultdict(dict)
    if args.probe and os.path.exists(args.probe):
        for r in csv.DictReader(open(args.probe)):
            probe[r["student"]][r["concept"]] = f(r["teacher_centroid"]) - f(r["student_centroid"])
    out = []
    students = args.students or sorted(set(r["student"] for r in rows))
    for s in students:
        TR = [r for r in rows if r["student"] == s and r["teacher_resolved"] == "1" and r["t_r1"] not in ("", "nan")]
        n = len(TR); lost = np.array([int(r["lost"]) for r in TR])
        if n < 20 or lost.sum() < args.min_lost:
            print(f"\n== {ds} :: {s}: {n} concepts, {lost.sum()} lost -> skipped (min_lost={args.min_lost})"); continue
        sr1 = np.array([f(r["s_r1"]) for r in TR]); dr1 = np.array([f(r["d_r1"]) for r in TR]); dmap = np.array([f(r["d_map"]) for r in TR])
        sj = np.array([f(r["student_jacc"]) for r in TR]); tj = np.array([f(r["teacher_jacc"]) for r in TR])
        nn = np.array([f(r["nn10"]) for r in TR]); ids = [r["concept_id"] for r in TR]
        pr = np.array([probe[s].get(i, np.nan) for i in ids]) if s in probe else np.full(n, np.nan)
        scores = {"R1": -sr1, "dR1": -dr1, "dMAP": -dmap, "KEPT": -sj, "KEPTdeg": tj - sj}
        outcomes = {"probe": pr, "nn10": 1 - nn, "lost": lost.astype(float)}
        base = {k: np.nanmean(v) for k, v in outcomes.items()}
        cov_all = int(np.isfinite(pr).sum())
        rng = np.random.default_rng(0)
        def boot(v):
            """mean and 95% percentile bootstrap CI over the finite entries of v (NaN if < 5 of them)."""
            v = v[np.isfinite(v)]
            if len(v) < 5: return float("nan"), float("nan"), float("nan")
            m = v.mean(); bs = rng.choice(v, size=(args.boot, len(v)), replace=True).mean(1)
            return float(m), float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))
        print(f"\n== {ds} :: {s}   n={n} lost={lost.sum()}   probe coverage {cov_all}/{n} concepts   all-concept means: probe={base['probe']:.3f} nn10change={base['nn10']:.3f}")
        if cov_all < n: print(f"   NOTE: probe covers {100*cov_all/n:.0f}% of concepts (20_probe --min_items); probe means below are over the covered part of each set and sets differ in coverage")
        print(f"   {'budget':6s} {'diag':8s} {'k':>4s} {'ovl KEPT':>9s} {'%lost':>6s} {'probe':>7s} {'  95% CI':>16s} {'cov':>5s} {'nn10chg':>8s}")
        for b in args.budgets:
            k = max(1, int(round(b * n)))
            sets = {name: set(np.argsort(-sc, kind="stable")[:k].tolist()) for name, sc in scores.items()}
            for name in ("R1", "dR1", "dMAP", "KEPT", "KEPTdeg"):
                S = sets[name]; idx = np.array(sorted(S))
                ovl = len(S & sets["KEPT"]) / len(S | sets["KEPT"])
                pm, plo, phi = boot(pr[idx]); cov = int(np.isfinite(pr[idx]).sum())
                rec = dict(dataset=ds, student=s, budget=b, k=k, diagnostic=name, overlap_with_kept=ovl,
                           frac_lost=float(lost[idx].mean()), probe=pm, probe_lo=plo, probe_hi=phi, probe_cov=cov,
                           nn10_change=float(1 - np.nanmean(nn[idx])), base_probe=base["probe"], base_nn10_change=base["nn10"], probe_cov_all=cov_all)
                out.append(rec)
                print(f"   {b:6.0%} {name:8s} {k:4d} {ovl:9.2f} {100*lost[idx].mean():6.0f} {pm:7.3f} [{plo:6.3f},{phi:6.3f}] {cov:5d} {1-np.nanmean(nn[idx]):8.3f}")
            # paired contrast on the SAME concepts is not possible (the sets differ); report the difference of means with a CI from independent bootstraps
            kept_v = pr[np.array(sorted(sets["KEPT"]))]; dr1_v = pr[np.array(sorted(sets["dR1"]))]
            kv = kept_v[np.isfinite(kept_v)]; dv = dr1_v[np.isfinite(dr1_v)]
            if len(kv) >= 5 and len(dv) >= 5:
                d = rng.choice(kv, (args.boot, len(kv))).mean(1) - rng.choice(dv, (args.boot, len(dv))).mean(1)
                print(f"   {b:6.0%} KEPT - dR1 probe difference: {kv.mean()-dv.mean():+.3f} [{np.percentile(d,2.5):+.3f},{np.percentile(d,97.5):+.3f}]")
        # disagreement populations (relative to medians of the ranking metrics)
        hi_rank = (sr1 >= np.median(sr1)) & (dmap >= np.median(dmap))
        lo_rank = (sr1 <= np.quantile(sr1, 0.2))
        A = np.where(hi_rank & (lost == 1))[0]; B = np.where(lo_rank & (lost == 0))[0]
        print(f"   ranked fine (R@1 and mAP drop >= median) but KEPT-lost : {len(A)} concepts  probe={np.nanmean(pr[A]) if len(A) else float('nan'):.3f}  nn10chg={1-np.nanmean(nn[A]) if len(A) else float('nan'):.3f}")
        for i in sorted(A, key=lambda i: sj[i])[:6]:
            print(f"      {ids[i].split(' > ')[-1][:40]:40s} sR@1={sr1[i]:.2f} dR1={dr1[i]:+.2f} dMAP={dmap[i]:+.2f} sJacc={sj[i]:.2f} probe={pr[i]:+.2f} nn10={nn[i]:.2f}")
        print(f"   ranked poorly (bottom 20% R@1) but KEPT-kept           : {len(B)} concepts  probe={np.nanmean(pr[B]) if len(B) else float('nan'):.3f}  nn10chg={1-np.nanmean(nn[B]) if len(B) else float('nan'):.3f}")
        for i in sorted(B, key=lambda i: sr1[i])[:6]:
            print(f"      {ids[i].split(' > ')[-1][:40]:40s} sR@1={sr1[i]:.2f} tR@1={f(TR[i]['t_r1']):.2f} dMAP={dmap[i]:+.2f} sJacc={sj[i]:.2f} probe={pr[i]:+.2f} nn10={nn[i]:.2f}")
    p = os.path.join(args.out, f"budget_{ds}.csv"); os.makedirs(args.out, exist_ok=True)
    if out:
        with open(p, "w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=list(out[0].keys())); w.writeheader(); w.writerows(out)
        print("\nwrote", p)


def common_probe(args, rows):
    ds = rows[0]["dataset"] if "dataset" in rows[0] else os.path.basename(args.consequence).replace("consequence_", "").replace(".csv", "")
    probe = defaultdict(dict)
    for r in csv.DictReader(open(args.probe)):
        probe[r["student"]][r["concept"]] = f(r["teacher_centroid"]) - f(r["student_centroid"])
    out = []
    for s in args.students or sorted(set(r["student"] for r in rows)):
        TR = [r for r in rows if r["student"] == s and r["teacher_resolved"] == "1" and r["t_r1"] not in ("", "nan")]
        lost_all = sum(int(r["lost"]) for r in TR)
        if len(TR) < 20 or lost_all < args.min_lost:
            print(f"== {ds} :: {s}: {len(TR)} concepts, {lost_all} lost -> skipped"); continue
        C = [r for r in TR if np.isfinite(probe[s].get(r["concept_id"], np.nan))]      # the common, probe-covered population
        n = len(C); pr = np.array([probe[s][r["concept_id"]] for r in C]); lost = np.array([int(r["lost"]) for r in C])
        sc = {"R1": -np.array([f(r["s_r1"]) for r in C]), "dR1": -np.array([f(r["d_r1"]) for r in C]),
              "dMAP": -np.array([f(r["d_map"]) for r in C]), "KEPT": -np.array([f(r["student_jacc"]) for r in C]),
              "KEPTdeg": np.array([f(r["teacher_jacc"]) - f(r["student_jacc"]) for r in C])}
        print(f"\n== {ds} :: {s}  common probe-covered population n={n} (of {len(TR)} reference-resolved; {lost.sum()} lost in it)")
        rng = np.random.default_rng(args.seed)
        for b in args.budgets:
            k = int(round(b * n))
            if k < 3: continue
            top = {nm: np.argsort(-v, kind="stable")[:k] for nm, v in sc.items()}
            J = len(set(top["dR1"]) & set(top["KEPT"])) / len(set(top["dR1"]) | set(top["KEPT"]))
            means = {nm: float(pr[idx].mean()) for nm, idx in top.items()}
            diff = means["KEPT"] - means["dR1"]
            bs = []
            for _ in range(args.boot):                     # joint resample + re-rank both diagnostics
                i = rng.integers(0, n, n)
                a = pr[i][np.argsort(-sc["KEPT"][i], kind="stable")[:k]].mean(); d = pr[i][np.argsort(-sc["dR1"][i], kind="stable")[:k]].mean()
                bs.append(a - d)
            lo, hi = np.percentile(bs, [2.5, 97.5])
            rec = dict(dataset=ds, student=s, budget=b, k=k, n_common=n, J=J, **{"def_" + nm: means[nm] for nm in sc},
                       frac_lost_KEPT=float(lost[top["KEPT"]].mean()), frac_lost_dR1=float(lost[top["dR1"]].mean()),
                       diff_KEPT_minus_dR1=diff, diff_lo=float(lo), diff_hi=float(hi))
            out.append(rec)
            print(f"   {b:4.0%} k={k:4d} J={J:.2f}  R1={100*means['R1']:5.1f} dR1={100*means['dR1']:5.1f} dMAP={100*means['dMAP']:5.1f} KEPT={100*means['KEPT']:5.1f} KEPTdeg={100*means['KEPTdeg']:5.1f}  KEPT-dR1={100*diff:+5.1f} [{100*lo:+5.1f},{100*hi:+5.1f}]")
    p = os.path.join(args.out, f"budget_common_{ds}.csv"); os.makedirs(args.out, exist_ok=True)
    if out:
        with open(p, "w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=list(out[0].keys())); w.writeheader(); w.writerows(out)
        print("\nwrote", p)


if __name__ == "__main__":
    main()
