#!/usr/bin/env python3
"""Retrieval consequences of concept loss, from report/export_<dataset>.csv (17_export).

For every (dataset, student):
 1. teacher→student change in R@1 / R@10 / mAP@R for KEPT vs LOST concepts (teacher-resolved only), macro means,
    concept-level bootstrap 95% CIs, group sizes and support; plus the same change for concepts the teacher does not
    resolve; plus an OLS of the change on lost, controlling for the teacher's own recall and log size.
 2. complementarity: lost concepts that still retrieve well (student R@10 >= --hi), listed.
 3. agreement with simpler diagnostics: lost vs worst-decile student recall, lost vs lowest-decile neighbour overlap,
    Spearman between student max-Jaccard and the retrieval columns.
 4. does the audit add predictive value? logistic CV AUC for lost ~ [teacher recall, log n] vs + [tightness, separation],
    and the reverse: does lost predict a large recall drop beyond teacher recall and size?
Labels are seed-majority (resolved in >= 2 of 3 seeds); retrieval columns are seed means (they vary only via subset).
    python scripts/18_consequence.py --exports report/export_stanford_cars.csv report/export_sop.csv
Writes report/consequence_<dataset>.csv (per-concept, seed-merged) and prints a summary per student.
"""
import argparse, csv, os, sys
from collections import defaultdict
import numpy as np
from scipy.stats import spearmanr
from sklearn.linear_model import LogisticRegression, LinearRegression
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.metrics import roc_auc_score


def f(x):
    try:
        return float(x)
    except Exception:
        return np.nan


def boot_mean(x, n=2000, seed=0):
    x = np.asarray(x, float); rng = np.random.default_rng(seed)
    if len(x) == 0: return (np.nan, np.nan, np.nan)
    bs = [x[rng.integers(0, len(x), len(x))].mean() for _ in range(n)]
    return float(x.mean()), float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))


def boot_diff(a, b, n=2000, seed=0):
    a, b = np.asarray(a, float), np.asarray(b, float); rng = np.random.default_rng(seed)
    if len(a) == 0 or len(b) == 0: return (np.nan, np.nan, np.nan)
    bs = [a[rng.integers(0, len(a), len(a))].mean() - b[rng.integers(0, len(b), len(b))].mean() for _ in range(n)]
    return float(a.mean() - b.mean()), float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))


def cv_auc(X, y, seed=0):
    if len(set(y.tolist())) < 2 or min(np.bincount(y)) < 5: return np.nan
    k = min(5, int(min(np.bincount(y))))
    skf = StratifiedKFold(n_splits=k, shuffle=True, random_state=seed)
    aucs = []
    for tr, te in skf.split(X, y):
        m = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000)).fit(X[tr], y[tr])
        if len(set(y[te].tolist())) < 2: continue
        aucs.append(roc_auc_score(y[te], m.decision_function(X[te])))
    return float(np.mean(aucs)) if aucs else np.nan


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--exports", nargs="+", required=True)
    ap.add_argument("--hi", type=float, default=0.9, help="student R@10 at or above which a lost concept counts as 'still retrieves well'")
    ap.add_argument("--out", default="report")
    args = ap.parse_args()
    for path in args.exports:
        rows = list(csv.DictReader(open(path)))
        ds = rows[0]["dataset"]
        by = defaultdict(list)
        for r in rows:
            by[(r["student_checkpoint"], r["concept_id"])].append(r)
        merged = []
        for (s, cid), rs in by.items():
            n_seeds = len(rs)
            tres = [f(r["reference_resolved"]) for r in rs]; sres = [f(r["student_resolved"]) for r in rs]
            if all(np.isnan(tres)): continue
            m = dict(student=s, concept_id=cid, concept_name=rs[0]["concept_name"], n_items=int(rs[0]["n_items"]),
                     teacher_resolved=int(np.nansum(tres) * 2 > n_seeds), student_resolved=int(np.nansum(sres) * 2 > n_seeds),
                     teacher_jacc=np.nanmean([f(r["reference_max_jaccard"]) for r in rs]),
                     student_jacc=np.nanmean([f(r["student_max_jaccard"]) for r in rs]),
                     tightness=np.nanmean([f(r["reference_tightness"]) for r in rs]),
                     separation=np.nanmean([f(r["reference_separation"]) for r in rs]),
                     nn10=np.nanmean([f(r["nn10_overlap"]) for r in rs]))
            for col in ("r1", "r10", "map"):
                m["t_" + col] = np.nanmean([f(r["reference_" + col]) for r in rs])
                m["s_" + col] = np.nanmean([f(r["student_" + col]) for r in rs])
                m["d_" + col] = m["s_" + col] - m["t_" + col]
            m["lost"] = int(m["teacher_resolved"] and not m["student_resolved"])
            m["kept"] = int(m["teacher_resolved"] and m["student_resolved"])
            merged.append(m)
        # name the output after the export file, so export_t2i_<ds>.csv -> consequence_t2i_<ds>.csv and the
        # image-to-image consequence_<ds>.csv is not overwritten
        tag = os.path.basename(path)[len("export_"):-len(".csv")] if os.path.basename(path).startswith("export_") else ds
        os.makedirs(args.out, exist_ok=True)
        out = os.path.join(args.out, f"consequence_{tag}.csv")
        with open(out, "w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=list(merged[0].keys())); w.writeheader(); w.writerows(merged)

        for s in sorted(set(m["student"] for m in merged)):
            M = [m for m in merged if m["student"] == s and not np.isnan(m["t_r10"])]
            kept = [m for m in M if m["kept"]]; lost = [m for m in M if m["lost"]]; unres = [m for m in M if not m["teacher_resolved"]]
            print(f"\n== {ds} :: {s}   concepts with retrieval={len(M)}  teacher-resolved={len(kept)+len(lost)}  kept={len(kept)}  lost={len(lost)}  teacher-unresolved={len(unres)}")
            print(f"   support (median items): kept {np.median([m['n_items'] for m in kept]) if kept else float('nan'):.0f}  lost {np.median([m['n_items'] for m in lost]) if lost else float('nan'):.0f}")
            # 1. recall change
            for col in ("r1", "r10", "map"):
                tk, tl = np.mean([m['t_'+col] for m in kept]) if kept else np.nan, np.mean([m['t_'+col] for m in lost]) if lost else np.nan
                dk = boot_mean([m["d_" + col] for m in kept]); dl = boot_mean([m["d_" + col] for m in lost]); du = boot_mean([m["d_" + col] for m in unres])
                dd = boot_diff([m["d_" + col] for m in lost], [m["d_" + col] for m in kept])
                print(f"   {col:4s} teacher: kept {tk:.3f} lost {tl:.3f} | student-teacher: kept {dk[0]:+.3f} [{dk[1]:+.3f},{dk[2]:+.3f}]  "
                      f"lost {dl[0]:+.3f} [{dl[1]:+.3f},{dl[2]:+.3f}]  unresolved {du[0]:+.3f}  | lost-kept {dd[0]:+.3f} [{dd[1]:+.3f},{dd[2]:+.3f}]")
            # OLS: d_r10 ~ lost + t_r10 + log n  (teacher-resolved concepts)
            TR = kept + lost
            if len(lost) >= 10 and len(kept) >= 10:
                X = np.array([[m["lost"], m["t_r10"], np.log(m["n_items"])] for m in TR]); y = np.array([m["d_r10"] for m in TR])
                rng = np.random.default_rng(0); coefs = []
                for _ in range(1000):
                    idx = rng.integers(0, len(y), len(y)); coefs.append(LinearRegression().fit(X[idx], y[idx]).coef_[0])
                c0 = LinearRegression().fit(X, y).coef_[0]
                print(f"   OLS d_r10 ~ lost + teacher_r10 + log n:  lost coef {c0:+.3f} [{np.percentile(coefs,2.5):+.3f},{np.percentile(coefs,97.5):+.3f}]")
            # 2. complementarity
            hi = [m for m in lost if m["s_r10"] >= args.hi]
            print(f"   lost but student R@10 >= {args.hi}: {len(hi)} of {len(lost)} ({100*len(hi)/max(len(lost),1):.0f}%)")
            for m in sorted(hi, key=lambda m: -m["n_items"])[:8]:
                print(f"      {' > '.join(m['concept_id'].split(' > ')[-2:])[:34]:34s} n={m['n_items']:4d} tR@10={m['t_r10']:.2f} sR@10={m['s_r10']:.2f} sJacc={m['student_jacc']:.2f} nn10={m['nn10']:.2f}")
            # 3. agreement with simpler diagnostics (teacher-resolved concepts)
            if len(TR) >= 20:
                sr10 = np.array([m["s_r10"] for m in TR]); nn = np.array([m["nn10"] for m in TR]); sj = np.array([m["student_jacc"] for m in TR]); L = np.array([m["lost"] for m in TR])
                dec = sr10 <= np.quantile(sr10, 0.1); decn = nn <= np.quantile(nn, 0.1)
                def ct(flag, name):
                    a, b, c, d = int((L & flag).sum()), int((L & ~flag).sum()), int((~L.astype(bool) & flag).sum()), int((~L.astype(bool) & ~flag).sum())
                    print(f"   {name}: lost&flag {a}  lost&not {b}  kept&flag {c}  kept&not {d}   (flag catches {100*a/max(a+b,1):.0f}% of lost; {100*a/max(a+c,1):.0f}% of flagged are lost)")
                ct(dec, "worst-decile student R@10")
                ct(decn, "lowest-decile nn10 overlap  ")
                print(f"   Spearman(student_jacc, student_r10)={spearmanr(sj, sr10).correlation:+.2f}  (student_jacc, nn10)={spearmanr(sj, nn).correlation:+.2f}  "
                      f"(student_jacc, d_r10)={spearmanr(sj, [m['d_r10'] for m in TR]).correlation:+.2f}")
                # 4. predictive value
                Xb = np.array([[m["t_r10"], m["t_map"], np.log(m["n_items"])] for m in TR])
                Xg = np.hstack([Xb, np.array([[m["tightness"], m["separation"]] for m in TR])])
                print(f"   AUC lost ~ teacher recall+size: {cv_auc(Xb, L):.3f}   + geometry: {cv_auc(Xg, L):.3f}")
                big = (np.array([m["d_r10"] for m in TR]) <= np.quantile([m["d_r10"] for m in TR], 0.25)).astype(int)
                Xc = np.array([[m["t_r10"], np.log(m["n_items"])] for m in TR]); Xl = np.hstack([Xc, L[:, None]])
                print(f"   AUC large-drop(d_r10 bottom quartile) ~ teacher recall+size: {cv_auc(Xc, big):.3f}   + lost flag: {cv_auc(Xl, big):.3f}")
        print(f"\nwrote {out}")


if __name__ == "__main__":
    main()
