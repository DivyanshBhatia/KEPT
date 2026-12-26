#!/usr/bin/env python3
"""Induce a hierarchy (kNN → Leiden at several resolutions) from each model's embeddings.

Same k, resolutions and seeds for every model. Several seeds so clustering variance
can be reported (reviewers will ask).

    python scripts/03_cluster.py --run runs/sop --models openclip_vitb32_laion400m tinyclip_vit63m32 \
        --resolutions 0.1 0.3 1 3 --k 15 --seeds 0 1 2
Writes runs/<dataset>/<model>/induced_seed<s>.npz
"""
COUNT_ALGOS = ("kmeans", "agglo")
import argparse, os, sys, time, json
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from audit import hierarchy


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--models", nargs="+", required=True)
    ap.add_argument("--resolutions", nargs="+", type=float, default=[0.1, 0.3, 1.0, 3.0])
    ap.add_argument("--k", type=int, default=15)
    ap.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2])
    ap.add_argument("--max_items", type=int, default=None, help="subsample for speed (same subset for all models)")
    ap.add_argument("--coarse", choices=["agglomerate", "leiden"], default="agglomerate",
                    help="with --match_gt: build coarse levels by agglomerating leaf clusters (exact nesting) "
                         "or by direct Leiden at a resolution matched to each GT level (cleaner coarse clusters)")
    ap.add_argument("--algo", choices=["leiden", "kmeans", "louvain", "agglo"], default="leiden",
                    help="ablation: 'kmeans' uses spherical k-means with K = GT leaf count instead of a kNN graph + Leiden "
                         "(requires --match_gt; coarse levels by agglomeration)")
    ap.add_argument("--force_reference", action="store_true",
                    help="allow the reference model's existing partitions to be deleted and recomputed when their settings differ")
    ap.add_argument("--match_each", action="store_true",
                    help="with --match_gt: bisect the resolution on EVERY model's own graph (each model lands on the "
                         "GT node counts) instead of reusing the teacher's resolution; sensitivity control for the "
                         "'different number of communities' objection")
    ap.add_argument("--match_gt", action="store_true",
                    help="pick resolutions on the FIRST model (the teacher) so cluster counts match the "
                         "ground-truth node counts per level; reuse them for all other models")
    args = ap.parse_args()
    if args.algo == "louvain":
        hierarchy.PARTITIONER = "louvain"
    resolutions = list(args.resolutions)

    sub = None
    for m in args.models:
        d = os.path.join(args.run, m)
        E = np.load(os.path.join(d, "items.npy"))
        if args.max_items and E.shape[0] > args.max_items:
            if sub is None:
                sub = np.random.default_rng(0).choice(E.shape[0], args.max_items, replace=False)
            E = E[sub]
        if args.match_gt and (m == args.models[0] or args.match_each):
            corpus = json.load(open(os.path.join(args.run, "corpus.json")))
            idx = sub if sub is not None else range(len(corpus["items"]))
            paths = [tuple(corpus["items"][i]["path"]) for i in idx]
            targets = [len({p[: l + 1] for p in paths}) for l in range(1, len(corpus["level_names"]))]
            if args.algo in COUNT_ALGOS:
                matched = (None, targets[:-1], None, targets[-1])
                print(f"{args.algo} inducer: K={targets[-1]} leaves, coarse levels agglomerated to {targets[:-1]}")
                json.dump({"algo": args.algo, "targets": targets, "k": args.k, "coarse": "agglomerate"},
                          open(os.path.join(args.run, "resolutions.json"), "w"))
            # if this reference model already has stored partitions, reuse the resolutions recorded in them
            # rather than re-bisecting: bisection on a rebuilt graph can land a hair away from the stored
            # vector, and students must share the reference's stored resolutions exactly
            stored = None
            ref_npz = os.path.join(d, f"induced_seed{args.seeds[0]}.npz")
            if (args.algo not in COUNT_ALGOS and args.coarse == "leiden" and not args.match_each and m == args.models[0]
                    and os.path.exists(ref_npz)):
                sr = [float(r) for r in np.load(ref_npz)["resolutions"]]
                if len(sr) == len(targets) and np.isfinite(sr[-1]):
                    stored = sr
            g = None if (args.algo in COUNT_ALGOS or stored is not None) else hierarchy.knn_graph(E, k=args.k, seed=args.seeds[0])
            if args.algo in COUNT_ALGOS:
                pass
            elif stored is not None:
                leaf_res = stored[-1]
                # a nan at a coarse level means that level was agglomerated from the leaf partition (nested path)
                all_res = stored if all(np.isfinite(stored)) else None
                print(f"reusing stored resolutions {['%.3g' % r for r in stored]} from {ref_npz} for GT node counts {targets}"
                      + ("" if all_res is not None else " (coarse levels agglomerated)"))
            elif args.coarse == "leiden":
                all_res = hierarchy.auto_resolutions(g, targets, seed=args.seeds[0])
                leaf_res = all_res[-1]
                print(f"matched resolutions {['%.3g' % r for r in all_res]} for GT node counts {targets}")
            else:
                leaf_res = hierarchy.auto_resolutions(g, targets[-1:], seed=args.seeds[0])[0]
                all_res = None
            n_leaf = int(hierarchy.leiden_levels(g, [leaf_res], seed=args.seeds[0])[0].max()) + 1 if g is not None else targets[-1]
            if stored is not None:
                matched = (leaf_res, targets[:-1], all_res)
            if g is not None:
                print(f"leaf resolution {leaf_res:.3g} → {n_leaf} clusters for {targets[-1]} GT leaves "
                      f"(ratio {n_leaf/targets[-1]:.2f}); coarse levels agglomerated to {targets[:-1]}")
                if n_leaf < 0.7 * targets[-1]:
                    print("  WARNING: graph cannot be split finely enough; try a smaller --k (5–8 for ~5-item classes)")
                if m == args.models[0]:
                    json.dump({"leaf_resolution": leaf_res, "targets": targets, "k": args.k, "coarse": args.coarse,
                               "match": "each" if args.match_each else "teacher"},
                              open(os.path.join(args.run, "resolutions.json"), "w"))
                matched = (leaf_res, targets[:-1], all_res)
                if args.match_each:
                    mp0 = os.path.join(d, "meta.json"); meta0 = json.load(open(mp0)) if os.path.exists(mp0) else {}
                    meta0["own_resolutions"] = [float(r) for r in (all_res or [leaf_res])]
                    json.dump(meta0, open(mp0, "w"))
        # fingerprint of what the partitions depend on: embedding content/shape, subset, and the resolutions used
        fp_rows = E[:: max(1, E.shape[0] // 512)]
        emb_fp = f"{E.shape[0]}x{E.shape[1]}:{float(np.abs(fp_rows).sum()):.6e}:{float(fp_rows[:, 0].sum()):.6e}"
        if args.match_gt and args.algo not in COUNT_ALGOS and stored is not None:
            res_used = [float(r) for r in stored]
        else:
            res_used = [float(r) for r in ((matched[2] or [matched[0]]) if args.match_gt and args.algo not in COUNT_ALGOS else resolutions)]
        for s in args.seeds:
            out = os.path.join(d, f"induced_seed{s}.npz")
            mp = os.path.join(d, "meta.json"); meta = json.load(open(mp)) if os.path.exists(mp) else {}
            # staleness: a stored setting that DIFFERS from the requested one (a missing key is unknown, not stale);
            # decided from the meta as it was before this run touched it, so every seed is treated the same way
            if s == args.seeds[0]:
                orig = dict(meta)
                def _differs(a, b):
                    if isinstance(a, list) and isinstance(b, list):
                        return len(a) != len(b) or not np.allclose(np.array(a, float), np.array(b, float), rtol=1e-9, atol=0, equal_nan=True)
                    return a != b
                # when the reference's stored resolutions are reused, they (and the coarse mode they imply) are
                # authoritative, so those two keys are not grounds for staleness
                checks = [("k", args.k), ("algo", args.algo), ("match", "each" if args.match_each else "teacher"),
                          ("emb_fp", emb_fp), ("max_items", args.max_items)]
                if stored is None:
                    checks += [("coarse", args.coarse), ("resolutions_used", res_used)]
                stale_keys = [key for key, val in checks if key in orig and _differs(orig[key], val)]
                # the partitions themselves are the ground truth for the resolutions they were made at
                if stored is not None and os.path.exists(out) and m != args.models[0]:
                    have = [float(r) for r in np.load(out)["resolutions"]]
                    if _differs(have, res_used):
                        stale_keys.append("resolutions(npz)")
                stale_model = bool(stale_keys)
                if stale_model and m == args.models[0] and args.match_gt and not args.force_reference:
                    raise SystemExit(f"{m}: its stored partitions were made with different settings ({', '.join(stale_keys)}: "
                                     f"stored {[orig.get(k) for k in stale_keys]} vs requested). This is the reference model, so "
                                     f"nothing is deleted; re-run with --force_reference to recompute its partitions (every student "
                                     f"audited against it must then be re-clustered and re-scored).")
                if stale_model:
                    print(f"{m}: existing clusterings were made with k={orig.get('k')} algo={orig.get('algo')} "
                          f"coarse={orig.get('coarse')}; recomputing all seeds for k={args.k} algo={args.algo} coarse={args.coarse}")
                    for ss in args.seeds:
                        fp = os.path.join(d, f"induced_seed{ss}.npz")
                        if os.path.exists(fp): os.remove(fp)
            meta.update({"k": args.k, "coarse": ("agglomerate" if (stored is not None and all_res is None) else args.coarse), "algo": args.algo,
                         "match": "each" if args.match_each else "teacher",
                         "emb_fp": emb_fp, "resolutions_used": res_used, "max_items": args.max_items}); json.dump(meta, open(mp, "w"))
            if os.path.exists(out):
                continue
            t0 = time.time()
            if args.match_gt and args.algo == "kmeans":
                ind = hierarchy.induce_kmeans(E, matched[3], matched[1], seed=s)
            elif args.match_gt and args.algo == "agglo":
                ind = hierarchy.induce_agglo(E, matched[3], matched[1], k=args.k, seed=s)
            elif args.match_gt and matched[2] is not None:
                ind = hierarchy.induce(E, resolutions=matched[2], k=args.k, seed=s)
            elif args.match_gt:
                ind = hierarchy.induce_nested(E, matched[0], matched[1], k=args.k, seed=s)
            else:
                ind = hierarchy.induce(E, resolutions=resolutions, k=args.k, seed=s)
            np.savez(out, resolutions=np.array(ind.resolutions),
                     partitions=np.stack(ind.partitions),
                     tree=np.array(sorted(ind.tree), dtype=np.int64).reshape(-1, 4),
                     subset=sub if sub is not None else np.arange(E.shape[0]))
            print(f"{m} seed{s}: clusters per level "
                  f"{[int(p.max())+1 for p in ind.partitions]} in {time.time()-t0:.0f}s")


if __name__ == "__main__":
    main()
