#!/usr/bin/env python3
"""Supervised recoverability probe: can a LOST concept still be recognised in the student space when labels are
given, without having to match the teacher's partition?

For every leaf concept with >= --min_items items, items are split in half (seeded). In each model's space a
nearest-centroid classifier (centroids from the training halves of ALL concepts) and a k-NN classifier (k=5, training
halves) classify the held-out halves; per-concept test accuracy is recorded. Concepts are labelled kept / lost by
seed-majority from survival_<student>.json. Reported: teacher and student accuracy on kept vs lost concepts, the gap,
and the difference-in-differences with concept-level bootstrap CIs.

    python scripts/20_probe.py --run runs/inat2021_birds --students mobileclip2_s0 mobileclip2_b --level 7
Writes report/probe_<dataset>.csv
"""
import argparse, csv, json, os, sys
from collections import defaultdict
import numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from audit import models


def l2n(x):
    return x / np.maximum(np.linalg.norm(x, axis=1, keepdims=True), 1e-8)


def boot(a, b=None, n=2000, seed=0):
    rng = np.random.default_rng(seed); a = np.asarray(a, float)
    if b is None:
        bs = [a[rng.integers(0, len(a), len(a))].mean() for _ in range(n)]; return a.mean(), np.percentile(bs, 2.5), np.percentile(bs, 97.5)
    b = np.asarray(b, float)
    bs = [a[rng.integers(0, len(a), len(a))].mean() - b[rng.integers(0, len(b), len(b))].mean() for _ in range(n)]
    return a.mean() - b.mean(), np.percentile(bs, 2.5), np.percentile(bs, 97.5)


def per_concept_acc(E, concept, train_mask, k=5, chunk=1024):
    """Nearest-centroid and kNN accuracy per concept on the test items."""
    cls = np.unique(concept)
    C = np.stack([E[(concept == c) & train_mask].mean(0) for c in cls]); C = l2n(C)
    tr_idx = np.where(train_mask)[0]; te_idx = np.where(~train_mask)[0]
    pred_c = np.empty(len(te_idx), dtype=np.int64); pred_k = np.empty(len(te_idx), dtype=np.int64)
    for s in range(0, len(te_idx), chunk):
        q = te_idx[s:s + chunk]
        pred_c[s:s + len(q)] = cls[np.argmax(E[q] @ C.T, axis=1)]
        sims = E[q] @ E[tr_idx].T
        top = np.argpartition(-sims, k, axis=1)[:, :k]
        for j, row in enumerate(top):
            labs = concept[tr_idx[row]]
            vals, cnt = np.unique(labs, return_counts=True)
            pred_k[s + j] = vals[np.argmax(cnt)]
    acc_c, acc_k = defaultdict(list), defaultdict(list)
    for i, qi in enumerate(te_idx):
        c = int(concept[qi]); acc_c[c].append(pred_c[i] == c); acc_k[c].append(pred_k[i] == c)
    return {c: float(np.mean(v)) for c, v in acc_c.items()}, {c: float(np.mean(v)) for c, v in acc_k.items()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--students", nargs="+", required=True)
    ap.add_argument("--level", type=int, required=True)
    ap.add_argument("--min_items", type=int, default=10)
    ap.add_argument("--seed", type=int, default=0, help="seed for the item split; survival labels use all seeds (majority)")
    ap.add_argument("--out", default="report")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    ds = os.path.basename(args.run.rstrip("/"))
    corpus = json.load(open(os.path.join(args.run, "corpus.json")))
    rows = []
    cache = {}
    for s_name in args.students:
        t_name = models.teacher_of(s_name, args.run)
        surv = json.load(open(os.path.join(args.run, f"survival_{s_name}.json")))
        z = np.load(os.path.join(args.run, t_name, "induced_seed0.npz")); subset = z["subset"]
        paths = [tuple(corpus["items"][i]["path"][: args.level + 1]) for i in subset]
        keys = {}; concept = np.array([keys.setdefault(p, len(keys)) for p in paths]); names = {v: k for k, v in keys.items()}
        counts = np.bincount(concept)
        big = counts[concept] >= args.min_items
        rng = np.random.default_rng(args.seed)
        train = np.zeros(len(concept), bool)
        for c in np.unique(concept[big]):
            idx = np.where(concept == c)[0]; rng.shuffle(idx); train[idx[: len(idx) // 2]] = True
        keep = big
        sub_concept = concept[keep]; sub_train = train[keep]
        # labels by seed majority
        votes_t, votes_s, nseed = defaultdict(int), defaultdict(int), 0
        for sd in surv["seeds"].values():
            nseed += 1
            for key, v in sd["teacher"]["levels"].get(str(args.level), {}).get("nodes", {}).items(): votes_t[key] += int(v["survived"])
            for key, v in sd["student"]["levels"].get(str(args.level), {}).get("nodes", {}).items(): votes_s[key] += int(v["survived"])

        def acc_for(model):
            if model not in cache:
                E = l2n(np.load(os.path.join(args.run, model, "items.npy")).astype(np.float32)[subset])[keep]
                cache[model] = per_concept_acc(E, sub_concept, sub_train)
            return cache[model]
        tc, tk = acc_for(t_name); sc, sk = acc_for(s_name)
        rec = defaultdict(list)
        for c in tc:
            key = " > ".join(names[c])
            tres = votes_t.get(key, 0) * 2 > nseed; sres = votes_s.get(key, 0) * 2 > nseed
            grp = "lost" if (tres and not sres) else "kept" if (tres and sres) else "unresolved"
            rows.append(dict(dataset=ds, student=s_name, concept=key, n_items=int(counts[c]), group=grp,
                             teacher_centroid=tc[c], student_centroid=sc[c], teacher_knn=tk[c], student_knn=sk[c]))
            rec[grp].append((tc[c], sc[c], tk[c], sk[c]))
        print(f"\n== {ds} :: {t_name} -> {s_name}  (level {args.level}, {len(tc)} concepts with >= {args.min_items} items)")
        for name, col in (("centroid", (0, 1)), ("kNN-5", (2, 3))):
            K = np.array(rec["kept"]); L = np.array(rec["lost"])
            if len(K) < 3 or len(L) < 3: print(f"   {name}: too few kept/lost concepts ({len(K)}/{len(L)})"); continue
            print(f"   {name}: kept n={len(K)} teacher {K[:,col[0]].mean():.3f} student {K[:,col[1]].mean():.3f} | "
                  f"lost n={len(L)} teacher {L[:,col[0]].mean():.3f} student {L[:,col[1]].mean():.3f}")
            g = boot(L[:, col[1]], K[:, col[1]])
            dd = boot(L[:, col[0]] - L[:, col[1]], K[:, col[0]] - K[:, col[1]])
            print(f"      student acc lost-kept {g[0]:+.3f} [{g[1]:+.3f},{g[2]:+.3f}]   diff-in-diff (teacher-student on lost minus on kept) {dd[0]:+.3f} [{dd[1]:+.3f},{dd[2]:+.3f}]")
    out = os.path.join(args.out, f"probe_{ds}.csv")
    with open(out, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys())); w.writeheader(); w.writerows(rows)
    print("wrote", out)


if __name__ == "__main__":
    main()
