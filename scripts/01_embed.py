#!/usr/bin/env python3
"""Embed one dataset with the teacher and every requested student.

Writes  runs/<dataset>/<model>/items.npy, queries.npy (if any), meta.json
Teacher outputs are computed once and reused by every later step.

    python scripts/01_embed.py --config configs/sop.yaml --models openclip_vitb32_laion400m tinyclip_vit63m32
"""
import argparse, json, json, os, sys, time
import numpy as np, yaml

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from audit import datasets, models


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--models", nargs="*", default=[], help="registry names (not needed with --corpus_only)")
    ap.add_argument("--out", default="runs")
    ap.add_argument("--batch", type=int, default=128)
    ap.add_argument("--device", default=None)
    ap.add_argument("--texts_only", action="store_true",
                    help="only (re)write item_texts.npy / queries.npy for models whose items.npy already exists")
    ap.add_argument("--corpus_only", action="store_true",
                    help="only (re)write corpus.json from the dataset labels (no model is loaded); checks item count against existing items.npy")
    args = ap.parse_args()

    cfg = yaml.safe_load(open(args.config))
    corpus = datasets.LOADERS[cfg["dataset"]["loader"]](**cfg["dataset"]["args"])
    print(f"[{corpus.name}] {len(corpus.items)} items, {len(corpus.queries or [])} queries")

    # corpus index shared by all models — written FIRST so a model failure never loses it
    os.makedirs(os.path.join(args.out, corpus.name), exist_ok=True)
    # corpus index shared by all models
    idx_path = os.path.join(args.out, corpus.name, "corpus.json")
    if args.corpus_only and os.path.exists(idx_path):
        old_ids = [it["id"] for it in json.load(open(idx_path))["items"]]
        new_ids = [it["id"] for it in corpus.items]
        if old_ids != new_ids:
            k = next((i for i, (a, b) in enumerate(zip(old_ids, new_ids)) if a != b), min(len(old_ids), len(new_ids)))
            raise SystemExit(f"corpus_only: the rebuilt item order differs from the existing corpus.json at position {k} "
                             f"({len(old_ids)} vs {len(new_ids)} items); embeddings would no longer line up. Not overwriting.")
        os.remove(idx_path)
    if not os.path.exists(idx_path):
        json.dump({"name": corpus.name, "level_names": corpus.level_names,
                   "items": [{"id": it["id"], "path": list(it["path"])} for it in corpus.items],
                   "queries": [{"id": q["id"], "relevant": sorted(q["relevant"])} for q in (corpus.queries or [])]},
                  open(idx_path, "w"))

    if args.corpus_only:
        import glob
        ids = [it["id"] for it in corpus.items]
        for f in sorted(glob.glob(os.path.join(args.out, corpus.name, "*", "items.npy"))):
            n = np.load(f, mmap_mode="r").shape[0]
            mf = os.path.join(os.path.dirname(f), "item_ids.json")
            if os.path.exists(mf):
                same = json.load(open(mf)) == ids
                status = "OK (ids and order verified)" if same else "MISMATCH: item ids/order differ from those embedded"
            else:
                status = "count OK, no item_ids.json to verify order" if n == len(ids) else "MISMATCH: dataset layout differs from the one that was embedded"
            print(f"  {os.path.basename(os.path.dirname(f)):32s} items.npy rows={n}  corpus items={len(ids)}  {status}")
        print(f"wrote {idx_path}")
        return

    for name in args.models:
        spec = models.REGISTRY[name]
        out = os.path.join(args.out, corpus.name, name)
        if args.texts_only:
            if not os.path.exists(os.path.join(out, "items.npy")):
                print(f"  {name}: no items.npy, skip"); continue
            if not all(it["text"] for it in corpus.items):
                print(f"  {name}: corpus has no item texts, skip"); continue
            t0 = time.time()
            enc = models.load_encoder(spec, device=args.device, batch_size=args.batch)
            np.save(os.path.join(out, "item_texts.npy"), enc.encode_texts([it["text"] for it in corpus.items]))
            if corpus.queries:
                np.save(os.path.join(out, "queries.npy"), enc.encode_texts([q["text"] for q in corpus.queries]))
            print(f"  {name}: item_texts.npy written in {time.time()-t0:.0f}s"); continue
        if os.path.exists(os.path.join(out, "items.npy")):
            print(f"  {name}: exists, skip"); continue
        os.makedirs(out, exist_ok=True)
        t0 = time.time()
        enc = models.load_encoder(spec, device=args.device, batch_size=args.batch)
        E = enc.encode_images([it["image"] for it in corpus.items])
        np.save(os.path.join(out, "items.npy"), E)
        json.dump([it["id"] for it in corpus.items], open(os.path.join(out, "item_ids.json"), "w"))
        if corpus.queries and enc.encode_texts is not None:
            Q = enc.encode_texts([q["text"] for q in corpus.queries])
            np.save(os.path.join(out, "queries.npy"), Q)
        if all(it["text"] for it in corpus.items) and enc.encode_texts is not None:
            T = enc.encode_texts([it["text"] for it in corpus.items])
            np.save(os.path.join(out, "item_texts.npy"), T)
        json.dump({"model": spec.__dict__, "n_items": len(corpus.items),
                   "dim": int(E.shape[1]), "seconds": time.time() - t0},
                  open(os.path.join(out, "meta.json"), "w"), indent=2)
        print(f"  {name}: {E.shape} in {time.time()-t0:.0f}s")



if __name__ == "__main__":
    main()
