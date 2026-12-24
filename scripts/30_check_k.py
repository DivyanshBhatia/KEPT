#!/usr/bin/env python
"""Determine, from the stored partitions themselves, which kNN size k each model was clustered with.

For each model directory with items.npy and induced_seed0.npz, rebuild the cosine kNN graph at each candidate k,
run Leiden at the stored leaf resolution with seed 0, and report the k that reproduces the stored leaf partition
exactly.  meta.json's k is only what the last command wrote there; this is the ground truth.

    python scripts/30_check_k.py --runs runs                          # references + everything, slow on SOP/Birds
    python scripts/30_check_k.py --runs runs --only_refs              # the reference models only (fast)
    python scripts/30_check_k.py --runs runs --dirs inat2021_birds sop --models mobileclip2_l14 scratch_vitb16_dfn2b
"""
import argparse, glob, json, os, sys, time
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from audit import hierarchy  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", default="runs")
    ap.add_argument("--dirs", nargs="*", default=None, help="run directory names (default: all)")
    ap.add_argument("--models", nargs="*", default=None, help="model directory names (default: all with partitions)")
    ap.add_argument("--only_refs", action="store_true", help="only models named as teacher in some survival file")
    ap.add_argument("--ks", nargs="+", type=int, default=[8, 15])
    ap.add_argument("--out", default="report/k_check.csv")
    args = ap.parse_args()
    refs = set()
    for sp in glob.glob(os.path.join(args.runs, "*", "survival_*.json")):
        refs.add((os.path.basename(os.path.dirname(sp)), json.load(open(sp))["teacher"]))
    rows = []
    for run in sorted(glob.glob(os.path.join(args.runs, "*"))):
        dn = os.path.basename(run)
        if args.dirs and dn not in args.dirs:
            continue
        for md in sorted(glob.glob(os.path.join(run, "*", "induced_seed0.npz"))):
            m = os.path.basename(os.path.dirname(md))
            if args.models and m not in args.models:
                continue
            if args.only_refs and (dn, m) not in refs:
                continue
            emb = os.path.join(run, m, "items.npy")
            if not os.path.exists(emb):
                continue
            z = np.load(md)
            res = [float(r) for r in z["resolutions"]]
            if not np.isfinite(res[-1]):
                continue
            stored = z["partitions"][-1]
            meta = os.path.join(run, m, "meta.json")
            mk = json.load(open(meta)).get("k") if os.path.exists(meta) else None
            E = np.load(emb)
            found, counts = None, {}
            t0 = time.time()
            for k in args.ks:
                g = hierarchy.knn_graph(E, k=k, seed=0)
                lab = hierarchy.leiden_levels(g, [res[-1]], seed=0)[0]
                counts[k] = int(lab.max()) + 1
                if np.array_equal(lab, stored):
                    found = k
                    break
            print(f"{dn:26s} {m:36s} meta k={str(mk):4s} true k={str(found):4s} stored clusters={int(stored.max())+1} "
                  f"rebuilt={counts} ({time.time()-t0:.0f}s)" + ("   <-- MISMATCH vs meta" if found is not None and mk is not None and found != mk else "")
                  + ("   <-- NO k reproduces it" if found is None else ""))
            rows.append(dict(run=dn, model=m, meta_k=mk, true_k=found, stored_clusters=int(stored.max()) + 1,
                             **{f"rebuilt_k{k}": counts.get(k) for k in args.ks}))
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    import csv
    with open(args.out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys())); w.writeheader(); w.writerows(rows)
    print(f"\nwrote {args.out}: {len(rows)} models; {sum(r['true_k'] is None for r in rows)} not reproduced; "
          f"{sum(r['true_k'] is not None and r['meta_k'] is not None and r['true_k'] != r['meta_k'] for r in rows)} disagree with meta")


if __name__ == "__main__":
    main()
