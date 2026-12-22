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
from itertools import permutations
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from audit import metrics
from audit.hierarchy import cluster_sets


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--teacher", required=True)
    ap.add_argument("--ceiling", action="store_true")
    ap.add_argument("--suffix", default=None, help="output suffix for the ceiling file (sweeps)")
    ap.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2])
    ap.add_argument("--tau", type=float, default=0.5)
    ap.add_argument("--min_size", type=int, default=5)
    ap.add_argument("--pca", type=int, default=None)
    ap.add_argument("--min_nodes", type=int, default=20, help="ceiling buckets need this many resolved nodes")
    ap.add_argument("--match", choices=["best", "union"], default="best")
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
        n_levels = len(corpus["level_names"])
        result = {}
        print(f"clustering-noise ceiling for {args.teacher} (tau={args.tau}); kept = resolved at seed i AND seed j / resolved at seed i")
        print(f"{'level':>5s} {'nodes':>6s} {'head':>8s} {'torso':>8s} {'tail':>8s} {'all':>8s}")
        loaded = {s: np.load(os.path.join(d, f"induced_seed{s}.npz")) for s in args.seeds}
        for lvl in range(1, n_levels):
            surv = {}
            for s in args.seeds:
                z = loaded[s]; subset, parts = z["subset"], list(z["partitions"])
                pl = lvl - 1 if len(parts) == n_levels - 1 else len(parts) - 1
                paths = [tuple(corpus["items"][i]["path"][: lvl + 1]) for i in subset]
                ns = defaultdict(set)
                for i, p in enumerate(paths):
                    ns[p].add(i)
                surv[s] = metrics.node_survival(dict(ns), cluster_sets(parts[pl]), tau=args.tau, min_size=args.min_size, match=args.match)
            if len(surv[args.seeds[0]]) < 3:
                continue
            sizes = {n: r["size"] for n, r in surv[args.seeds[0]].items()}
            buckets = metrics.bucketize(sizes)
            agg = defaultdict(list)
            # all ORDERED pairs of distinct seeds (i,j) and (j,i): kept = resolved at i AND j / resolved at i.
            # Directional retention is asymmetric, so the baseline must not depend on seed order (manuscript Eq. 3).
            for i, j in permutations(args.seeds, 2):
                kept = defaultdict(lambda: [0, 0])
                for n, r in surv[i].items():
                    if r["survived"]:
                        k = int(surv[j][n]["survived"])
                        for b in (buckets[n], "all"):
                            kept[b][0] += 1; kept[b][1] += k
                for b in ("head", "torso", "tail", "all"):
                    # no min_nodes filter here: the baseline is the plain ordered-pair mean (undefined only when a seed
                    # resolves nothing); 08_levels hides low-support buckets at display time. Matches KEPT_validate_upstream.
                    if kept[b][0] > 0:
                        agg[b].append(kept[b][1] / kept[b][0])
            row = {b: float(np.mean(agg[b])) if agg[b] else None for b in ("head", "torso", "tail", "all")}
            result[str(lvl)] = row
            print(f"{lvl:5d} {len(sizes):6d} " + " ".join(f"{row[b]:8.3f}" if row[b] is not None else f"{'-':>8s}" for b in ("head", "torso", "tail", "all")))
        # keep the deepest level at the top level of the json for 06_report backward compatibility
        deepest = result[max(result, key=int)]
        sfx = args.suffix if getattr(args, "suffix", None) is not None else ("" if args.match == "best" else f"_{args.match}")
        json.dump({**deepest, "levels": result}, open(os.path.join(args.run, f"ceiling_{args.teacher}{sfx}.json"), "w"), indent=2)

if __name__ == "__main__":
    main()
