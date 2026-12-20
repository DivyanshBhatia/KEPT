#!/usr/bin/env python3
"""Per-concept export: retrieval consequences next to the audit, one row per (student, concept, seed).

For the SAME item subset the audit used (teacher's induced_seed*.npz subset), each item is a query against the
rest (leave-one-out, cosine), relevant = other items of the same leaf concept.  Per concept and per model:
Recall@1, Recall@10, mAP@R (R = number of relevant items), and the mean overlap of the top-10 neighbour sets
between teacher and student (nn10_overlap).  Joined with survival_<student>.json (max Jaccard and resolved
flags for teacher and student, every audited concept, resolved or not) and the teacher geometry.

Columns:
 dataset,reference_checkpoint,student_checkpoint,level,concept_id,concept_name,n_items,seed,
 reference_max_jaccard,student_max_jaccard,reference_resolved,student_resolved,
 reference_r1,student_r1,reference_r10,student_r10,reference_map,student_map,
 reference_tightness,reference_separation,n_valid_queries,nn10_overlap

    python scripts/17_export.py --run runs/stanford_cars --students mobileclip2_s0 mobileclip2_s2 mobileclip2_b --level 3
Writes report/export_<dataset>.csv  (one file per run; students appended as rows).
"""
import argparse, csv, json, os, sys
from collections import defaultdict
import numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from audit import metrics, models


def l2n(x):
    return x / np.maximum(np.linalg.norm(x, axis=1, keepdims=True), 1e-8)


def per_concept_retrieval(E, concept, kmax=10, chunk=512, max_r=200):
    """E: (n,d) normalised; concept: int array of leaf ids. Returns per-concept dicts and top-k arrays."""
    n = E.shape[0]
    members = defaultdict(list)
    for i, c in enumerate(concept):
        members[int(c)].append(i)
    valid = np.array([i for i in range(n) if len(members[int(concept[i])]) >= 2], dtype=np.int64)
    topk = np.full((n, kmax), -1, dtype=np.int64)
    hits = {"r1": defaultdict(float), "r10": defaultdict(float), "ap": defaultdict(float), "n": defaultdict(int)}
    for s in range(0, len(valid), chunk):
        q = valid[s:s + chunk]
        sims = E[q] @ E.T
        sims[np.arange(len(q)), q] = -np.inf
        R = np.array([len(members[int(concept[i])]) - 1 for i in q])
        rmax = int(min(max_r, R.max()))
        kk = max(kmax, rmax)
        top = np.argpartition(-sims, kk, axis=1)[:, :kk]
        order = np.argsort(-np.take_along_axis(sims, top, 1), axis=1)
        top = np.take_along_axis(top, order, 1)
        for row, qi, r in zip(top, q, R):
            c = int(concept[qi])
            rel = (concept[row] == c)
            topk[qi] = row[:kmax]
            hits["n"][c] += 1
            hits["r1"][c] += float(rel[0])
            hits["r10"][c] += float(rel[:kmax].any())
            rr = min(int(r), rmax)
            relR = rel[:rr]
            if relR.any():
                prec = np.cumsum(relR) / (np.arange(rr) + 1)
                hits["ap"][c] += float((prec * relR).sum() / rr)
    out = {}
    for c, nq in hits["n"].items():
        out[c] = dict(r1=hits["r1"][c] / nq, r10=hits["r10"][c] / nq, map=hits["ap"][c] / nq, n_valid=nq)
    return out, topk


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--students", nargs="+", required=True)
    ap.add_argument("--level", type=int, required=True, help="GT level of the concepts (leaf in the main tables)")
    ap.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2])
    ap.add_argument("--out", default="report")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    ds = os.path.basename(args.run.rstrip("/"))
    corpus = json.load(open(os.path.join(args.run, "corpus.json")))
    lvl = args.level

    cache = {}  # model -> (per-concept retrieval, topk)
    rows = []
    for s_name in args.students:
        t_name = models.teacher_of(s_name, args.run)
        surv = json.load(open(os.path.join(args.run, f"survival_{s_name}.json")))
        for seed in args.seeds:
            z = np.load(os.path.join(args.run, t_name, f"induced_seed{seed}.npz")); subset = z["subset"]
            paths = [tuple(corpus["items"][i]["path"][: lvl + 1]) for i in subset]
            keys = {}
            concept = np.array([keys.setdefault(p, len(keys)) for p in paths])
            names = {v: k for k, v in keys.items()}
            node_sets = defaultdict(set)
            for i, c in enumerate(concept):
                node_sets[names[int(c)]].add(i)

            def get(model):
                k = (model, seed)
                if k not in cache:
                    E = l2n(np.load(os.path.join(args.run, model, "items.npy")).astype(np.float32)[subset])
                    cache[k] = per_concept_retrieval(E, concept)
                return cache[k]
            tret, ttop = get(t_name)
            sret, stop = get(s_name)
            T = l2n(np.load(os.path.join(args.run, t_name, "items.npy")).astype(np.float32)[subset])
            geo = metrics.node_geometry(T, node_sets)

            # neighbourhood overlap per concept
            ov = defaultdict(list)
            for i in range(len(concept)):
                if ttop[i, 0] < 0 or stop[i, 0] < 0:
                    continue
                a, b = set(ttop[i].tolist()), set(stop[i].tolist())
                ov[int(concept[i])].append(len(a & b) / len(a | b))

            sd = surv["seeds"][str(seed)]
            tn = sd["teacher"]["levels"].get(str(lvl), {}).get("nodes", {})
            sn = sd["student"]["levels"].get(str(lvl), {}).get("nodes", {})
            for c, name in names.items():
                key = " > ".join(name)
                tr, sr = tn.get(key), sn.get(key)
                rr, ss = tret.get(c), sret.get(c)
                g = geo.get(name, {})
                rows.append(dict(
                    dataset=ds, reference_checkpoint=t_name, student_checkpoint=s_name, level=lvl,
                    concept_id=key, concept_name=name[-1], n_items=len(node_sets[name]), seed=seed,
                    reference_max_jaccard=tr["jaccard"] if tr else "", student_max_jaccard=sr["jaccard"] if sr else "",
                    reference_resolved=int(tr["survived"]) if tr else "", student_resolved=int(sr["survived"]) if sr else "",
                    reference_r1=rr["r1"] if rr else "", student_r1=ss["r1"] if ss else "",
                    reference_r10=rr["r10"] if rr else "", student_r10=ss["r10"] if ss else "",
                    reference_map=rr["map"] if rr else "", student_map=ss["map"] if ss else "",
                    reference_tightness=g.get("tightness", ""), reference_separation=g.get("separation", ""),
                    n_valid_queries=rr["n_valid"] if rr else 0,
                    nn10_overlap=float(np.mean(ov[c])) if ov[c] else ""))
            print(f"{ds} {s_name} seed{seed}: {len(names)} concepts, teacher R@10={np.mean([v['r10'] for v in tret.values()]):.3f} "
                  f"student R@10={np.mean([v['r10'] for v in sret.values()]):.3f}")
    out = os.path.join(args.out, f"export_{ds}.csv")
    with open(out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys())); w.writeheader(); w.writerows(rows)
    print(f"wrote {out} ({len(rows)} rows)")


if __name__ == "__main__":
    main()
