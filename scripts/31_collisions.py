#!/usr/bin/env python3
"""Community-matching collisions and one-to-one sensitivity.

A concept is *resolved* when its best-match Jaccard against any community is >= tau (Eq. 1). Two concepts can
therefore be resolved through the SAME community (e.g. two equal-sized concepts merged into one community each
score Jaccard 0.5). This script measures, from the stored partitions, how often that happens and what the audit
gives when each community may resolve at most one concept (greedy one-to-one assignment by descending Jaccard).

For every run directory with corpus.json, every primary survival file (survival_<student>.json, no suffix),
every ground-truth level and seed:
  * reference and student resolved sets under best-match (as in 04_survival) and under one-to-one matching
  * collision fraction: share of resolved concepts whose best-match community is also the best match of
    another resolved concept of the same model; size of the largest colliding group
  * CRR, ordered reference repeatability b_T and NCR under both rules

    python scripts/31_collisions.py --runs runs --dirs sop stanford_cars fgvc_aircraft inat2021_birds grocery imagenetv2 cifar100 places365 --out report/collisions.csv
"""
import argparse, csv, glob, json, os, sys
from collections import defaultdict
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))


def load_induced(d, seed):
    z = np.load(os.path.join(d, f"induced_seed{seed}.npz"))
    return list(z["partitions"]), z["subset"]


def gt_labels(corpus, subset):
    paths = [tuple(corpus["items"][i]["path"]) for i in subset]
    n_levels = len(corpus["level_names"])
    out = []
    for l in range(n_levels):
        keys, lab = {}, []
        for p in paths:
            lab.append(keys.setdefault(p[: l + 1], len(keys)))
        out.append((np.asarray(lab), [k for k, _ in sorted(keys.items(), key=lambda kv: kv[1])]))
    return out


def jaccard_table(lab, part, min_size):
    """All (node, cluster) overlaps as a dict node -> list of (cluster, jaccard), for nodes with >= min_size items."""
    nsize = np.bincount(lab); csize = np.bincount(part)
    key = lab.astype(np.int64) * (part.max() + 1) + part
    uniq, cnt = np.unique(key, return_counts=True)
    nodes = uniq // (part.max() + 1); clus = uniq % (part.max() + 1)
    tab = defaultdict(list)
    for n, c, k in zip(nodes, clus, cnt):
        if nsize[n] < min_size:
            continue
        tab[int(n)].append((int(c), k / (nsize[n] + csize[c] - k)))
    return tab, nsize


def resolved_sets(tab, tau):
    best = {n: max(lst, key=lambda t: t[1]) for n, lst in tab.items()}
    R = {n for n, (c, j) in best.items() if j >= tau}
    # collisions among resolved nodes
    by_c = defaultdict(list)
    for n in R:
        by_c[best[n][0]].append(n)
    groups = [v for v in by_c.values() if len(v) > 1]
    n_coll = sum(len(v) for v in groups)
    # greedy one-to-one: descending Jaccard over all pairs >= tau
    pairs = sorted(((j, n, c) for n, lst in tab.items() for c, j in lst if j >= tau), reverse=True)
    used_n, used_c, R1 = set(), set(), set()
    for j, n, c in pairs:
        if n in used_n or c in used_c:
            continue
        used_n.add(n); used_c.add(c); R1.add(n)
    return R, R1, n_coll, (max(len(v) for v in groups) if groups else 1)


def ordered_repeat(sets):
    vals = []
    for i, a in enumerate(sets):
        for j, b in enumerate(sets):
            if i != j and len(a):
                vals.append(len(a & b) / len(a))
    return float(np.mean(vals)) if vals else float("nan")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", default="runs")
    ap.add_argument("--dirs", nargs="+", default=None, help="run directory names (default: all with corpus.json)")
    ap.add_argument("--students", nargs="+", default=None)
    ap.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2])
    ap.add_argument("--min_size", type=int, default=5)
    ap.add_argument("--out", default="report/collisions.csv")
    args = ap.parse_args()

    dirs = args.dirs or sorted(os.path.basename(d) for d in glob.glob(os.path.join(args.runs, "*")) if os.path.exists(os.path.join(d, "corpus.json")))
    rows = []
    for ds in dirs:
        run = os.path.join(args.runs, ds)
        corpus = json.load(open(os.path.join(run, "corpus.json")))
        files = sorted(glob.glob(os.path.join(run, "survival_*.json")))
        files = [f for f in files if "_tau" not in f and not f.endswith("_union.json")]
        cache = {}          # (model, seed) -> per-level (R, R1, coll, maxg, n_nodes)
        for f in files:
            j = json.load(open(f))
            t, s = j["teacher"], j["student"]
            if args.students and s not in args.students:
                continue
            if j.get("match", "best") != "best":
                continue
            if "tau" in j:
                tau = float(j["tau"])
            else:                                   # older survival files: take tau from a sibling file
                sib = [json.load(open(g)).get("tau") for g in files if g != f]
                sib = [x for x in sib if x is not None]
                if not sib:
                    print(f"skip {f}: no tau"); continue
                tau = float(sib[0]); print(f"{os.path.basename(f)}: no tau stored, using {tau} from sibling files")
            per_level = defaultdict(lambda: {"T": [], "S": []})
            ok = True
            for seed in args.seeds:
                for who, m in (("T", t), ("S", s)):
                    if (m, seed) in cache:
                        continue
                    try:
                        parts, subset = load_induced(os.path.join(run, m), seed)
                    except FileNotFoundError:
                        ok = False; break
                    labs = gt_labels(corpus, subset)
                    res = {}
                    for gl in range(1, len(labs)):
                        lab, _ = labs[gl]
                        pl = gl - 1 if len(parts) == len(labs) - 1 else min(range(len(parts)), key=lambda i: abs(int(parts[i].max()) + 1 - int(lab.max()) - 1))
                        tab, nsize = jaccard_table(lab, parts[pl], args.min_size)
                        n_nodes = int((nsize >= args.min_size).sum())
                        if n_nodes < 2:
                            continue
                        R, R1, coll, maxg = resolved_sets(tab, tau)
                        res[gl] = (R, R1, coll, maxg, n_nodes)
                    cache[(m, seed)] = res
                if not ok:
                    break
            if not ok:
                print(f"skip {f}: missing partitions"); continue
            levels = sorted(set.intersection(*[set(cache[(t, sd)].keys()) for sd in args.seeds]))
            for gl in levels:
                RT = [cache[(t, sd)][gl][0] for sd in args.seeds]; RS = [cache[(s, sd)][gl][0] for sd in args.seeds]
                RT1 = [cache[(t, sd)][gl][1] for sd in args.seeds]; RS1 = [cache[(s, sd)][gl][1] for sd in args.seeds]
                n_nodes = cache[(t, args.seeds[0])][gl][4]
                crr = [len(a & b) / len(a) for a, b in zip(RT, RS) if len(a)]
                crr1 = [len(a & b) / len(a) for a, b in zip(RT1, RS1) if len(a)]
                bT, bT1 = ordered_repeat(RT), ordered_repeat(RT1)
                rows.append(dict(run=ds, level=gl, reference=t, student=s, tau=tau, n_nodes=n_nodes,
                    cc_T=np.mean([len(a) for a in RT]) / n_nodes, cc_S=np.mean([len(a) for a in RS]) / n_nodes,
                    coll_frac_T=np.mean([cache[(t, sd)][gl][2] / max(len(cache[(t, sd)][gl][0]), 1) for sd in args.seeds]),
                    coll_frac_S=np.mean([cache[(s, sd)][gl][2] / max(len(cache[(s, sd)][gl][0]), 1) for sd in args.seeds]),
                    max_group_T=max(cache[(t, sd)][gl][3] for sd in args.seeds), max_group_S=max(cache[(s, sd)][gl][3] for sd in args.seeds),
                    crr=np.mean(crr) if crr else np.nan, bT=bT, ncr=(np.mean(crr) / bT) if crr and bT else np.nan,
                    cc_T_1to1=np.mean([len(a) for a in RT1]) / n_nodes, cc_S_1to1=np.mean([len(a) for a in RS1]) / n_nodes,
                    crr_1to1=np.mean(crr1) if crr1 else np.nan, bT_1to1=bT1, ncr_1to1=(np.mean(crr1) / bT1) if crr1 and bT1 else np.nan))
            leaf = rows[-1]
            print(f"{ds:16s} {s:28s} L{leaf['level']}: collisions T {leaf['coll_frac_T']:.3f} S {leaf['coll_frac_S']:.3f} (max group {leaf['max_group_T']}/{leaf['max_group_S']})  "
                  f"NCR {leaf['ncr']:.3f} -> one-to-one {leaf['ncr_1to1']:.3f}  CRR {leaf['crr']:.3f} -> {leaf['crr_1to1']:.3f}", flush=True)
        write(rows, args.out)          # partial results survive a crash
    write(rows, args.out)
    print(f"wrote {args.out}: {len(rows)} rows")


def write(rows, out):
    if not rows:
        return
    os.makedirs(os.path.dirname(out) or ".", exist_ok=True)
    with open(out, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys())); w.writeheader(); w.writerows(rows)


if __name__ == "__main__":
    main()
