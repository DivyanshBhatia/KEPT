#!/usr/bin/env python3
"""Actual neighbours for named concepts: for each requested concept, a few query items and their top-k neighbours in
the teacher and in the student space, with item ids, image paths and leaf labels. Use for the qualitative figure
(image ids only; no images are copied).

    python scripts/21_neighbors.py --run runs/inat2021_birds --student mobileclip2_s0 --level 6 \
        --concepts Corvus Passer Struthio --k 5 --queries 3
    python scripts/21_neighbors.py --run runs/stanford_cars --student mobileclip2_s0 --level 3 --from_consequence report/consequence_stanford_cars.csv --top 6
Writes report/neighbors_<dataset>_<student>.csv
"""
import argparse, csv, json, os, sys
from collections import defaultdict
import numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from audit import models


def l2n(x):
    return x / np.maximum(np.linalg.norm(x, axis=1, keepdims=True), 1e-8)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True); ap.add_argument("--student", required=True)
    ap.add_argument("--level", type=int, required=True)
    ap.add_argument("--concepts", nargs="*", default=[], help="concept names (last path element) to inspect")
    ap.add_argument("--from_consequence", default=None, help="consequence_<ds>.csv: take the --top largest LOST concepts for this student")
    ap.add_argument("--top", type=int, default=6)
    ap.add_argument("--sort", choices=["n_items", "t_r1", "gap"], default="t_r1",
                    help="which LOST concepts to take from the consequence file: largest, highest teacher R@1 (clean for the teacher), or largest teacher-student R@1 gap")
    ap.add_argument("--k", type=int, default=5); ap.add_argument("--queries", type=int, default=3)
    ap.add_argument("--config", default=None, help="dataset yaml; if given, image file paths are added via the loader (corpus.json holds ids only)")
    ap.add_argument("--seed", type=int, default=0); ap.add_argument("--out", default="report")
    args = ap.parse_args()
    ds = os.path.basename(args.run.rstrip("/"))
    corpus = json.load(open(os.path.join(args.run, "corpus.json")))
    img = {}
    if args.config:
        import yaml
        from audit import datasets
        cfg = yaml.safe_load(open(args.config))
        c = datasets.LOADERS[cfg["dataset"]["loader"]](**cfg["dataset"]["args"])
        img = {it["id"]: it["image"] for it in c.items}
    for it in corpus["items"]:
        it["image"] = img.get(it["id"], "")
    t_name = models.teacher_of(args.student, args.run)
    z = np.load(os.path.join(args.run, t_name, "induced_seed0.npz")); subset = z["subset"]
    items = [corpus["items"][i] for i in subset]
    leaf = [tuple(it["path"][: args.level + 1]) for it in items]
    names = args.concepts
    if args.from_consequence:
        rows = [r for r in csv.DictReader(open(args.from_consequence)) if r["student"] == args.student and r["lost"] == "1"]
        key = {"n_items": lambda r: -int(r["n_items"]), "t_r1": lambda r: -float(r["t_r1"]), "gap": lambda r: float(r["d_r1"])}[args.sort]
        rows.sort(key=key); names += [r["concept_name"] for r in rows[: args.top]]
        for r in rows[: args.top]:
            print(f"picked {r['concept_name']}: n={r['n_items']} teacher R@1={float(r['t_r1']):.2f} student R@1={float(r['s_r1']):.2f} student Jaccard={float(r['student_jacc']):.2f}")
    by_name = defaultdict(list)
    for i, p in enumerate(leaf): by_name[p[-1]].append(i)
    E = {m: l2n(np.load(os.path.join(args.run, m, "items.npy")).astype(np.float32)[subset]) for m in (t_name, args.student)}
    rng = np.random.default_rng(args.seed)
    out = []
    for name in names:
        idx = by_name.get(name, [])
        if not idx: print(f"no concept named {name}"); continue
        qs = rng.choice(idx, min(args.queries, len(idx)), replace=False)
        print(f"\n== {name} ({len(idx)} items)")
        for q in qs:
            line = f"  query {items[q]['id']}  {os.path.basename(items[q]['image'])}"
            for m in (t_name, args.student):
                s = E[m] @ E[m][q]; s[q] = -np.inf
                nn = np.argsort(-s)[: args.k]
                same = sum(leaf[j][-1] == name for j in nn)
                line += f"\n     {m[:22]:22s} {same}/{args.k} same-concept: " + ", ".join(f"{leaf[j][-1]}#{items[j]['id']}" for j in nn)
                for rank, j in enumerate(nn):
                    out.append(dict(dataset=ds, concept=name, model=m, query_id=items[q]["id"], query_image=items[q]["image"],
                                    rank=rank + 1, neighbor_id=items[j]["id"], neighbor_image=items[j]["image"],
                                    neighbor_concept=leaf[j][-1], same_concept=int(leaf[j][-1] == name), cosine=float(s[j])))
            print(line)
    p = os.path.join(args.out, f"neighbors_{ds}_{args.student}.csv")
    os.makedirs(args.out, exist_ok=True)
    with open(p, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(out[0].keys())); w.writeheader(); w.writerows(out)
    print("wrote", p)


if __name__ == "__main__":
    main()
