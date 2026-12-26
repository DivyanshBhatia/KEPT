#!/usr/bin/env python3
"""Stage-by-stage runtime and memory of one KEPT audit, on precomputed embeddings.

Stages (all on the stored audited subset, so numbers match the archived partitions):
  graph      cosine kNN graph for the reference (faiss flat index + igraph build)
  bisect     resolution bisection on the reference graph (12 iterations per taxonomy rank, one seed)
  leiden     Leiden at the stored resolutions, per seed (reference)
  student    kNN graph + Leiden at the reused resolutions for ONE student, all seeds
  score      best-match Jaccard scoring of every rank (reference and student, all seeds)
Nothing is written to the run directory.

    python scripts/34_timing.py --run runs/inat2021_birds --reference openclip_vitl14_dfn2b --student mobileclip2_s0 --k 8
    python scripts/34_timing.py --run runs/stanford_cars  --reference openclip_vitl14_dfn2b --student mobileclip2_s0 --k 8
"""
import argparse, json, os, resource, sys, time
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.dirname(__file__))
from audit import hierarchy as H
from importlib import import_module
C = import_module("31_collisions")


def rss_gb():
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--reference", required=True)
    ap.add_argument("--student", required=True)
    ap.add_argument("--k", type=int, required=True)
    ap.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2])
    ap.add_argument("--out", default=None, help="append a JSON line here")
    args = ap.parse_args()
    corpus = json.load(open(os.path.join(args.run, "corpus.json")))
    z = np.load(os.path.join(args.run, args.reference, "induced_seed0.npz"))
    subset = z["subset"]; res_stored = [float(r) for r in z["resolutions"]]
    labs = C.gt_labels(corpus, subset)
    targets = [int(l.max()) + 1 for l, _ in labs[1:]]
    print(f"{args.run}: {len(subset)} audited items, ranks {targets}, k={args.k}, stored resolutions {['%.3g' % r for r in res_stored]}, "
          f"{os.cpu_count()} CPUs", flush=True)
    E = {}
    for m in (args.reference, args.student):
        e = np.load(os.path.join(args.run, m, "items.npy"), mmap_mode="r")[subset].astype(np.float32)
        E[m] = e / np.linalg.norm(e, axis=1, keepdims=True)
    T = {}
    t0 = time.time(); g = H.knn_graph(E[args.reference], k=args.k, seed=0); T["graph"] = time.time() - t0
    print(f"graph      {T['graph']:7.1f}s  (n={g.vcount()}, edges={g.ecount()}, rss {rss_gb():.2f} GB)", flush=True)
    leaf_res = [r for r in res_stored if np.isfinite(r)]
    t0 = time.time(); fitted = H.auto_resolutions(g, [targets[-1]] if len(leaf_res) == 1 else targets, seed=0); T["bisect"] = time.time() - t0
    print(f"bisect     {T['bisect']:7.1f}s  fitted {['%.3g' % r for r in fitted]} vs stored {['%.3g' % r for r in leaf_res]} (rss {rss_gb():.2f} GB)", flush=True)
    t0 = time.time()
    partsT = {}
    for s in args.seeds:
        partsT[s] = [H._partition(g, r, s) for r in leaf_res]
    T["leiden"] = time.time() - t0
    print(f"leiden     {T['leiden']:7.1f}s  for {len(args.seeds)} seeds x {len(leaf_res)} rank(s) (rss {rss_gb():.2f} GB)", flush=True)
    t0 = time.time()
    gS = H.knn_graph(E[args.student], k=args.k, seed=0)
    partsS = {s: [H._partition(gS, r, s) for r in leaf_res] for s in args.seeds}
    T["student"] = time.time() - t0
    print(f"student    {T['student']:7.1f}s  graph + Leiden, {len(args.seeds)} seeds (rss {rss_gb():.2f} GB)", flush=True)
    t0 = time.time()
    for s in args.seeds:
        for parts in (partsT[s], partsS[s]):
            for gl in range(1, len(labs)):
                lab, _ = labs[gl]
                if len(parts) == 1 and gl != len(labs) - 1:
                    continue
                C.jaccard_table(lab, parts[-1 if len(parts) == 1 else gl - 1], 5)
    T["score"] = time.time() - t0
    print(f"score      {T['score']:7.1f}s  (rss {rss_gb():.2f} GB)", flush=True)
    tot = sum(T.values())
    print(f"TOTAL      {tot:7.1f}s = {tot/60:.1f} min; peak RSS {rss_gb():.2f} GB; shares " + ", ".join(f"{k} {v/tot:.0%}" for k, v in T.items()))
    rec = dict(run=os.path.basename(args.run), n=int(len(subset)), k=args.k, ranks=targets, cpus=os.cpu_count(), peak_rss_gb=round(rss_gb(), 2), **{k: round(v, 1) for k, v in T.items()})
    print(json.dumps(rec))
    if args.out:
        os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
        open(args.out, "a").write(json.dumps(rec) + "\n")


if __name__ == "__main__":
    main()
