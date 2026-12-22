#!/usr/bin/env python3
"""The audit itself: did ground-truth concept nodes survive in each model's induced hierarchy?

For each (teacher, student) pair and each seed:
  * per-node survival (Jaccard >= tau) at every ground-truth level, by head/torso/tail bucket
  * student-vs-teacher NMI/AMI per induced level, and each vs ground truth
  * taxonomic P/R/F of the induced tree against the ground-truth tree
  * teacher-relative survival: among nodes the TEACHER resolved, fraction the student kept
    (this is the headline number — it controls for the teacher's own weak tail)

    python scripts/04_survival.py --run runs/sop --students tinyclip_vit63m32 --tau 0.5
Writes runs/<dataset>/survival_<student>.json and prints the headline table.
"""
import argparse, json, os, sys
from collections import defaultdict
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from audit import metrics, models
from audit.hierarchy import cluster_sets


def load_induced(d, seed):
    z = np.load(os.path.join(d, f"induced_seed{seed}.npz"))
    tree = {((int(a), int(b)), (int(c), int(e))) for a, b, c, e in z["tree"]}
    return list(z["partitions"]), tree, z["subset"]


def gt_levels_for(corpus, subset):
    paths = [tuple(corpus["items"][i]["path"]) for i in subset]
    n_levels = len(corpus["level_names"])
    levels, labels = [], []
    for l in range(n_levels):
        ns, lab, keys = defaultdict(set), [], {}
        for i, p in enumerate(paths):
            k = p[: l + 1]
            ns[k].add(i)
            lab.append(keys.setdefault(k, len(keys)))
        levels.append(dict(ns)); labels.append(np.array(lab))
    pairs = set()
    for p in paths:
        for l in range(1, len(p)):
            pairs.add((p[:l], p[:l + 1]))
    return levels, labels, pairs


def audit_model(d, seed, levels, labels, gt_pairs, tau, min_size, match="best"):
    parts, tree, _ = load_induced(d, seed)
    res = {"levels": {}, "nmi_vs_gt": {}, "taxonomic": None}
    # survival: for each GT level, match against the induced partition with the closest
    # cluster count (so coarse GT levels are compared to coarse partitions)
    for gl, ns in enumerate(levels):
        n_nodes = sum(1 for v in ns.values() if len(v) >= min_size)
        if n_nodes < 2:
            continue
        if len(parts) == len(levels) - 1 and gl >= 1:      # levels aligned by construction (--match_gt)
            pl = gl - 1
        else:
            pl = min(range(len(parts)), key=lambda i: abs(int(parts[i].max()) + 1 - n_nodes))
        clusters = cluster_sets(parts[pl])
        surv = metrics.node_survival(ns, clusters, tau=tau, min_size=min_size, match=match)
        sizes = {n: r["size"] for n, r in surv.items()}
        buckets = metrics.bucketize(sizes)
        res["levels"][gl] = {"partition_level": pl, "n_nodes": len(surv),
                             "by_bucket": metrics.survival_by_bucket(surv, buckets),
                             "nodes": {" > ".join(n): r for n, r in surv.items()}}
        res["nmi_vs_gt"][gl] = metrics.agreement(labels[gl], parts[pl])
    mapping = metrics.map_clusters_to_nodes(parts, levels)
    res["taxonomic"] = metrics.taxonomic_f(tree, mapping, gt_pairs)
    return res, parts


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--students", nargs="+", required=True)
    ap.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2])
    ap.add_argument("--tau", type=float, default=0.5)
    ap.add_argument("--min_size", type=int, default=5)
    ap.add_argument("--suffix", default=None, help="output suffix (default: '' for best, '_union' for union)")
    ap.add_argument("--match", choices=["best", "union"], default="best",
                    help="survival criterion: best single cluster (default) or union of clusters owned by the node")
    args = ap.parse_args()
    suffix = args.suffix if args.suffix is not None else ("" if args.match == "best" else f"_{args.match}")

    corpus = json.load(open(os.path.join(args.run, "corpus.json")))

    for s_name in args.students:
        t_name = models.teacher_of(s_name, args.run)
        out = {"teacher": t_name, "student": s_name, "tau": args.tau, "match": args.match, "seeds": {}}
        for seed in args.seeds:
            _, _, subset = load_induced(os.path.join(args.run, t_name), seed)
            levels, labels, gt_pairs = gt_levels_for(corpus, subset)
            _, _, s_subset = load_induced(os.path.join(args.run, s_name), seed)
            if not np.array_equal(np.asarray(subset), np.asarray(s_subset)):
                raise SystemExit(f"{s_name} seed{seed}: student partition was computed on a different item subset than the "
                                 f"teacher's ({len(s_subset)} vs {len(subset)} items or different order); re-run 03_cluster")
            T, t_parts = audit_model(os.path.join(args.run, t_name), seed, levels, labels, gt_pairs, args.tau, args.min_size, args.match)
            S, s_parts = audit_model(os.path.join(args.run, s_name), seed, levels, labels, gt_pairs, args.tau, args.min_size, args.match)
            # student vs teacher partition agreement, level by level
            agree = {l: metrics.agreement(t_parts[l], s_parts[l]) for l in range(len(t_parts))}
            # teacher-relative survival
            rel = {}
            for gl in T["levels"]:
                tn, sn = T["levels"][gl]["nodes"], S["levels"][gl]["nodes"]
                kept = {n for n, r in tn.items() if r["survived"]}
                sizes = {n: tn[n]["size"] for n in kept}
                buckets = metrics.bucketize(sizes) if len(sizes) >= 3 else {n: "all" for n in sizes}
                agg = defaultdict(lambda: [0, 0])
                for n in kept:
                    agg[buckets[n]][0] += 1
                    agg[buckets[n]][1] += int(sn[n]["survived"])
                rel[gl] = {b: {"teacher_resolved": v[0], "student_kept": v[1],
                               "rate": v[1] / max(v[0], 1)} for b, v in agg.items()}
            out["seeds"][seed] = {"teacher": T, "student": S, "agreement": agree, "teacher_relative": rel}
        json.dump(out, open(os.path.join(args.run, f"survival_{s_name}{suffix}.json"), "w"), indent=1)

        # headline: deepest GT level, averaged over seeds
        deepest = max(int(k) for k in out["seeds"][args.seeds[0]]["teacher"]["levels"])
        print(f"\n== {t_name}  →  {s_name}   (GT level {deepest}, tau={args.tau}, match={args.match}) ==")
        print(f"{'bucket':8s} {'teacher':>8s} {'student':>8s} {'kept|teacher':>14s}")
        for b in ("head", "torso", "tail"):
            tv = np.mean([out["seeds"][s]["teacher"]["levels"][deepest]["by_bucket"].get(b, {}).get("survival_rate", np.nan) for s in args.seeds])
            sv = np.mean([out["seeds"][s]["student"]["levels"][deepest]["by_bucket"].get(b, {}).get("survival_rate", np.nan) for s in args.seeds])
            rv = np.mean([out["seeds"][s]["teacher_relative"][deepest].get(b, {}).get("rate", np.nan) for s in args.seeds])
            print(f"{b:8s} {tv:8.3f} {sv:8.3f} {rv:14.3f}")
        tf = np.mean([out["seeds"][s]["student"]["taxonomic"]["f"] for s in args.seeds])
        tt = np.mean([out["seeds"][s]["teacher"]["taxonomic"]["f"] for s in args.seeds])
        print(f"taxonomic F  teacher={tt:.3f}  student={tf:.3f}")


if __name__ == "__main__":
    main()
