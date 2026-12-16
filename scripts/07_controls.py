#!/usr/bin/env python3
"""Two controls that bound the survival numbers.

1. --ceiling : clustering-noise ceiling. For the TEACHER, compare induced hierarchies across
   seeds: of nodes resolved at seed i, the fraction also resolved at seed j. A student's
   kept-rate should be read against this, not against 1.0.

2. --pca D   : dimensionality baseline. Project the teacher's embeddings to D dims with PCA,
   write them as a pseudo-student  runs/<ds>/<teacher>_pca<D>/  (with meta.json naming the
   teacher), so 03_cluster / 04_survival can audit it like any student. If the PCA baseline
   loses as much as the distilled student, the loss is projection, not distillation.

    python scripts/07_controls.py --run runs/sop --teacher openclip_vitl14_datacomp --ceiling --seeds 0 1 2 --tau 0.5
    python scripts/07_controls.py --run runs/sop --teacher openclip_vitl14_datacomp --pca 512
    python scripts/03_cluster.py  --run runs/sop --models openclip_vitl14_datacomp openclip_vitl14_datacomp_pca512 --seeds 0 1 2 --match_gt --k 8
    python scripts/04_survival.py --run runs/sop --students openclip_vitl14_datacomp_pca512 --seeds 0 1 2
"""
import argparse, json, os, sys
from collections import defaultdict
from itertools import combinations
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from audit import metrics
from audit.hierarchy import cluster_sets


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--teacher", required=True)
    ap.add_argument("--ceiling", action="store_true")
    ap.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2])
    ap.add_argument("--tau", type=float, default=0.5)
    ap.add_argument("--min_size", type=int, default=5)
    ap.add_argument("--pca", type=int, default=None)
    args = ap.parse_args()

    d = os.path.join(args.run, args.teacher)

    if args.pca:
        from sklearn.decomposition import PCA
        E = np.load(os.path.join(d, "items.npy"))
        P = PCA(n_components=args.pca, random_state=0).fit_transform(E).astype(np.float32)
        P /= np.maximum(np.linalg.norm(P, axis=1, keepdims=True), 1e-8)
        name = f"{args.teacher}_pca{args.pca}"
        out = os.path.join(args.run, name)
        os.makedirs(out, exist_ok=True)
        np.save(os.path.join(out, "items.npy"), P)
        json.dump({"model": {"name": name, "role": "control", "teacher": args.teacher,
                             "notes": f"PCA-{args.pca} projection of the teacher; dimensionality baseline"}},
                  open(os.path.join(out, "meta.json"), "w"), indent=2)
        print(f"wrote {out}/items.npy {P.shape}; now run 03_cluster and 04_survival on '{name}'")

    if args.ceiling:
        corpus = json.load(open(os.path.join(args.run, "corpus.json")))
        lvl = len(corpus["level_names"]) - 1
        surv = {}
        for s in args.seeds:
            z = np.load(os.path.join(d, f"induced_seed{s}.npz"))
            subset, parts = z["subset"], list(z["partitions"])
            paths = [tuple(corpus["items"][i]["path"][: lvl + 1]) for i in subset]
            ns = defaultdict(set)
            for i, p in enumerate(paths):
                ns[p].add(i)
            surv[s] = metrics.node_survival(dict(ns), cluster_sets(parts[-1]), tau=args.tau, min_size=args.min_size)
        sizes = {n: r["size"] for n, r in surv[args.seeds[0]].items()}
        buckets = metrics.bucketize(sizes)
        print(f"clustering-noise ceiling for {args.teacher} (GT level {lvl}, tau={args.tau})")
        print(f"{'seeds':8s} {'head':>8s} {'torso':>8s} {'tail':>8s} {'all':>8s}")
        agg = defaultdict(list)
        for i, j in combinations(args.seeds, 2):
            kept = defaultdict(lambda: [0, 0])
            for n, r in surv[i].items():
                if r["survived"]:
                    kept[buckets[n]][0] += 1; kept["all"][0] += 1
                    k = int(surv[j][n]["survived"])
                    kept[buckets[n]][1] += k; kept["all"][1] += k
            row = {b: kept[b][1] / max(kept[b][0], 1) for b in ("head", "torso", "tail", "all")}
            for b, v in row.items():
                agg[b].append(v)
            print(f"{i}->{j:<5d} " + " ".join(f"{row[b]:8.3f}" for b in ("head", "torso", "tail", "all")))
        print(f"{'mean':8s} " + " ".join(f"{np.mean(agg[b]):8.3f}" for b in ("head", "torso", "tail", "all")))
        json.dump({b: float(np.mean(v)) for b, v in agg.items()},
                  open(os.path.join(args.run, f"ceiling_{args.teacher}.json"), "w"), indent=2)


if __name__ == "__main__":
    main()
