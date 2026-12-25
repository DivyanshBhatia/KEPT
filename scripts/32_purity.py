#!/usr/bin/env python3
"""Class-wise neighbourhood-purity baseline.

For every model directory with items.npy, compute per-item k-NN label purity at the leaf (fraction of the k
cosine nearest neighbours, self excluded, sharing the item's leaf label) on the same item subset the audit used
(the reference's induced_seed0.npz subset), and average it per concept (>= min_size items). This is the simple
class-conditioned diagnostic a reviewer would propose instead of community matching; comparing its flags with
KEPT's answers whether community detection adds anything.

Output: report/purity_<run>.csv with one row per (model, concept): concept_id (as in export/consequence CSVs),
n_items, purity_k.  Also prints a timing line per model (graph build + purity), useful for the runtime sentence.

    python scripts/32_purity.py --runs runs --dirs stanford_cars fgvc_aircraft inat2021_birds imagenetv2 sop --k 8 \
        --models openclip_vitl14_dfn2b mobileclip2_s0 mobileclip2_s2 mobileclip2_b mobileclip2_l14 scratch_vitb16_dfn2b
Use --k per corpus as in Table 2 (8 or 15); pass one corpus per call if k differs.
"""
import argparse, csv, json, os, sys, time
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))


def knn_idx(emb, k):
    try:
        import faiss
        index = faiss.IndexFlatIP(emb.shape[1]); index.add(emb.astype(np.float32))
        _, idx = index.search(emb.astype(np.float32), k + 1)
    except ImportError:
        from sklearn.neighbors import NearestNeighbors
        _, idx = NearestNeighbors(n_neighbors=k + 1, metric="cosine").fit(emb).kneighbors(emb)
    out = np.empty((emb.shape[0], k), dtype=np.int64)
    for i in range(emb.shape[0]):
        row = [j for j in idx[i] if j != i and j >= 0][:k]
        while len(row) < k:
            row.append(row[-1] if row else i)
        out[i] = row
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", default="runs")
    ap.add_argument("--dirs", nargs="+", required=True)
    ap.add_argument("--models", nargs="+", required=True)
    ap.add_argument("--k", type=int, default=8)
    ap.add_argument("--reference", default="openclip_vitl14_dfn2b", help="model whose induced_seed0.npz defines the item subset")
    ap.add_argument("--min_size", type=int, default=5)
    ap.add_argument("--out", default="report")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    for ds in args.dirs:
        run = os.path.join(args.runs, ds)
        corpus = json.load(open(os.path.join(run, "corpus.json")))
        subset = np.load(os.path.join(run, args.reference, "induced_seed0.npz"))["subset"]
        paths = [tuple(corpus["items"][i]["path"]) for i in subset]
        keys = {}
        leaf = np.array([keys.setdefault(p, len(keys)) for p in paths])
        names = [k for k, _ in sorted(keys.items(), key=lambda kv: kv[1])]
        size = np.bincount(leaf)
        rows = []
        for m in args.models:
            p = os.path.join(run, m, "items.npy")
            if not os.path.exists(p):
                print(f"{ds}: {m} has no items.npy, skipped"); continue
            t0 = time.time()
            emb = np.load(p, mmap_mode="r")[subset].astype(np.float32)
            emb /= np.linalg.norm(emb, axis=1, keepdims=True) + 1e-12
            nn = knn_idx(emb, args.k)
            pur = (leaf[nn] == leaf[:, None]).mean(axis=1)
            per = np.bincount(leaf, weights=pur) / np.maximum(size, 1)
            for c in range(len(names)):
                if size[c] >= args.min_size:
                    rows.append(dict(dataset=ds, model=m, concept_id=" > ".join(names[c]), n_items=int(size[c]), purity_k=float(per[c])))
            print(f"{ds:16s} {m:28s} n={len(subset)} k={args.k}  mean purity {pur.mean():.3f}  ({time.time()-t0:.1f}s)", flush=True)
        out = os.path.join(args.out, f"purity_{ds}.csv")
        with open(out, "w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=["dataset", "model", "concept_id", "n_items", "purity_k"]); w.writeheader(); w.writerows(rows)
        print("wrote", out)


if __name__ == "__main__":
    main()
