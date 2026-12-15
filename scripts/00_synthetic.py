#!/usr/bin/env python3
"""Synthetic smoke test: build a fake corpus with a 3-level hierarchy and a long tail,
a 'teacher' embedding that resolves every node, and a 'student' embedding that
collapses tail nodes into their parents. Lets the whole pipeline (03 → 06) run on a
laptop with no models or datasets, and checks the metrics behave as expected.

    python scripts/00_synthetic.py --out runs
then
    python scripts/03_cluster.py  --run runs/synthetic --models teacher student --seeds 0 1
    python scripts/04_survival.py --run runs/synthetic --students student
    python scripts/05_predict.py  --run runs/synthetic --students student
    python scripts/06_report.py   --runs runs --out report
"""
import argparse, json, os, sys
import numpy as np



def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="runs")
    ap.add_argument("--dim", type=int, default=64)
    ap.add_argument("--n_super", type=int, default=6)
    ap.add_argument("--classes_per_super", type=int, default=12)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    rng = np.random.default_rng(args.seed)

    # hierarchy: root → super (6) → class (72); class sizes follow a Zipf-like long tail
    items, centers_super, centers_class, cls_of = [], {}, {}, []
    for s in range(args.n_super):
        cs = rng.normal(size=args.dim); cs /= np.linalg.norm(cs)
        centers_super[s] = cs
        sizes = np.maximum(5, (400 / (np.arange(args.classes_per_super) + 1) ** 1.2)).astype(int)
        for c, n in enumerate(sizes):
            cc = cs + 0.7 * rng.normal(size=args.dim) / np.sqrt(args.dim); cc /= np.linalg.norm(cc)
            centers_class[(s, c)] = cc
            for _ in range(n):
                items.append({"id": len(items), "path": ["root", f"super{s}", f"cls{c}"]})
                cls_of.append((s, c))
    n = len(items)
    print(f"synthetic corpus: {n} items, {args.n_super} super classes, {args.n_super*args.classes_per_super} classes")

    def embed(collapse_tail: bool):
        E = np.zeros((n, args.dim), np.float32)
        for i, (s, c) in enumerate(cls_of):
            base = centers_class[(s, c)]
            if collapse_tail and c >= 4:            # student loses the rare classes
                base = 0.85 * centers_super[s] + 0.15 * centers_class[(s, c)]
            E[i] = base + 0.45 * rng.normal(size=args.dim) / np.sqrt(args.dim)
        return E / np.linalg.norm(E, axis=1, keepdims=True)

    root = os.path.join(args.out, "synthetic")
    for name, collapse in (("teacher", False), ("student", True)):
        os.makedirs(os.path.join(root, name), exist_ok=True)
        np.save(os.path.join(root, name, "items.npy"), embed(collapse))
        json.dump({"model": {"name": name, "role": name, "teacher": "teacher" if collapse else None}},
                  open(os.path.join(root, name, "meta.json"), "w"))
    json.dump({"name": "synthetic", "level_names": ["root", "super", "class"],
               "items": items, "queries": []}, open(os.path.join(root, "corpus.json"), "w"))
    print(f"wrote {root}")


if __name__ == "__main__":
    main()
