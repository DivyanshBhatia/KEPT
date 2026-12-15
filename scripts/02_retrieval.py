#!/usr/bin/env python3
"""Retrieval sanity check: Recall@K overall and per ground-truth node (if queries exist).

    python scripts/02_retrieval.py --run runs/esci_sqid --models openclip_vitl14_datacomp mobileclip_s0
Writes runs/<dataset>/<model>/retrieval.json
"""
import argparse, json, os, sys
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from audit import metrics


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--models", nargs="+", required=True)
    ap.add_argument("--level", type=int, default=-1, help="hierarchy level for per-node recall (-1 = leaf)")
    args = ap.parse_args()

    corpus = json.load(open(os.path.join(args.run, "corpus.json")))
    if not corpus["queries"]:
        print("no queries in corpus; nothing to do"); return
    relevant = [set(q["relevant"]) for q in corpus["queries"]]
    paths = [tuple(it["path"]) for it in corpus["items"]]
    lvl = args.level if args.level >= 0 else len(corpus["level_names"]) - 1
    # node of a query = node of its first relevant item
    q_node = [paths[next(iter(r))][: lvl + 1] for r in relevant]

    for m in args.models:
        d = os.path.join(args.run, m)
        D = np.load(os.path.join(d, "items.npy"))
        Q = np.load(os.path.join(d, "queries.npy"))
        overall = metrics.recall_at_k(Q, D, relevant, ks=(1, 5, 10, 50))
        per_node = metrics.recall_per_node(Q, D, relevant, q_node, k=10)
        sizes = {n: sum(1 for p in paths if p[: lvl + 1] == n) for n in set(q_node)}
        buckets = metrics.bucketize(sizes)
        by_bucket = {}
        for b in ("head", "torso", "tail"):
            vals = [per_node[n] for n in per_node if buckets[n] == b]
            by_bucket[b] = {"n_nodes": len(vals), "recall@10": float(np.mean(vals)) if vals else None}
        res = {"overall": overall, "by_bucket": by_bucket,
               "per_node": {" > ".join(k): v for k, v in per_node.items()}}
        json.dump(res, open(os.path.join(d, "retrieval.json"), "w"), indent=2)
        print(f"{m:32s} R@1={overall[1]:.3f} R@10={overall[10]:.3f} | "
              + " ".join(f"{b}:{by_bucket[b]['recall@10']:.3f}" for b in by_bucket if by_bucket[b]['recall@10'] is not None))


if __name__ == "__main__":
    main()
