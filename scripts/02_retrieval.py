#!/usr/bin/env python3
"""Retrieval sanity check, two modes.

--mode text   (default)  text queries from corpus.json (ESCI, Flickr/COCO): Recall@K overall + per node.
--mode image             image-to-image retrieval on taxonomy datasets (SOP, iNat): each item is a query,
                         relevant = other items under the same node at --level. Recall@K per bucket uses
                         the SAME head/torso/tail buckets as the survival audit, so the two metrics can be
                         placed side by side.

    python scripts/02_retrieval.py --run runs/sop --models openclip_vitl14_datacomp mobileclip_b --mode image --level 2
Writes runs/<dataset>/<model>/retrieval_<mode>_L<level>.json
"""
import argparse, json, os, sys
from collections import defaultdict
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from audit import metrics


def image_queries(D, paths, lvl, ks, chunk=512, seed=0, max_q=20000):
    node_of = [p[: lvl + 1] for p in paths]
    members = defaultdict(list)
    for i, n in enumerate(node_of):
        members[n].append(i)
    qidx = [i for i in range(len(paths)) if len(members[node_of[i]]) >= 2]
    rng = np.random.default_rng(seed)
    if len(qidx) > max_q:
        qidx = sorted(rng.choice(qidx, max_q, replace=False))
    kmax = max(ks)
    hits = {k: defaultdict(lambda: [0, 0]) for k in ks}     # k -> node -> [hits, n]
    for s in range(0, len(qidx), chunk):
        q = np.array(qidx[s:s + chunk])
        sims = D[q] @ D.T
        sims[np.arange(len(q)), q] = -np.inf                  # leave-one-out
        top = np.argpartition(-sims, kmax, axis=1)[:, :kmax]
        order = np.argsort(-np.take_along_axis(sims, top, 1), axis=1)
        top = np.take_along_axis(top, order, 1)
        for qi, row in zip(q, top):
            n = node_of[qi]
            for k in ks:
                hits[k][n][1] += 1
                if any(node_of[int(t)] == n for t in row[:k]):
                    hits[k][n][0] += 1
    per_node = {k: {n: v[0] / v[1] for n, v in hits[k].items()} for k in ks}
    overall = {k: float(np.mean(list(per_node[k].values()))) for k in ks}
    sizes = {n: len(members[n]) for n in per_node[ks[0]]}
    return overall, per_node, sizes


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--models", nargs="+", required=True)
    ap.add_argument("--mode", choices=["text", "image"], default="text")
    ap.add_argument("--level", type=int, default=-1, help="hierarchy level for per-node recall (-1 = leaf)")
    ap.add_argument("--ks", nargs="+", type=int, default=[1, 5, 10])
    args = ap.parse_args()

    corpus = json.load(open(os.path.join(args.run, "corpus.json")))
    paths = [tuple(it["path"]) for it in corpus["items"]]
    lvl = args.level if args.level >= 0 else len(corpus["level_names"]) - 1

    for m in args.models:
        d = os.path.join(args.run, m)
        D = np.load(os.path.join(d, "items.npy"))
        if args.mode == "text":
            if not corpus["queries"]:
                print("no text queries in corpus; use --mode image"); return
            relevant = [set(q["relevant"]) for q in corpus["queries"]]
            Q = np.load(os.path.join(d, "queries.npy"))
            overall = metrics.recall_at_k(Q, D, relevant, ks=tuple(args.ks))
            q_node = [paths[next(iter(r))][: lvl + 1] for r in relevant]
            per_node = {args.ks[-1]: metrics.recall_per_node(Q, D, relevant, q_node, k=args.ks[-1])}
            sizes = {n: sum(1 for p in paths if p[: lvl + 1] == n) for n in set(q_node)}
        else:
            overall, per_node, sizes = image_queries(D, paths, lvl, tuple(args.ks))
        buckets = metrics.bucketize(sizes)
        by_bucket = {}
        for k in per_node:
            for b in ("head", "torso", "tail"):
                vals = [per_node[k][n] for n in per_node[k] if buckets[n] == b]
                by_bucket[f"R@{k}_{b}"] = float(np.mean(vals)) if vals else None
        res = {"mode": args.mode, "level": lvl, "overall": {str(k): v for k, v in overall.items()},
               "by_bucket": by_bucket, "n_nodes": len(sizes)}
        json.dump(res, open(os.path.join(d, f"retrieval_{args.mode}_L{lvl}.json"), "w"), indent=2)
        kk = max(per_node)
        fmt = lambda v: f"{v:.3f}" if v is not None else "  -  "
        print(f"{m:34s} " + " ".join(f"R@{k}={overall[k]:.3f}" for k in overall)
              + f" | R@{kk} head={fmt(by_bucket[f'R@{kk}_head'])} torso={fmt(by_bucket[f'R@{kk}_torso'])} tail={fmt(by_bucket[f'R@{kk}_tail'])}")


if __name__ == "__main__":
    main()
