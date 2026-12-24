#!/usr/bin/env python3
"""Create runs/<dst> that shares embeddings with runs/<src> (symlinked items.npy, copied corpus/meta),
so a different clustering setting (k, coarse mode) can be run and audited side by side.

    python scripts/make_variant.py --src runs/sop --dst runs/sop_k6 --models openclip_vitb32_laion400m tinyclip_vit63m32
"""
import argparse, json, os, shutil


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True)
    ap.add_argument("--dst", required=True)
    ap.add_argument("--models", nargs="+", required=True)
    args = ap.parse_args()
    os.makedirs(args.dst, exist_ok=True)
    shutil.copy(os.path.join(args.src, "corpus.json"), args.dst)
    for m in args.models:
        os.makedirs(os.path.join(args.dst, m), exist_ok=True)
        for fn in ("items.npy", "queries.npy", "item_texts.npy"):
            s = os.path.abspath(os.path.join(args.src, m, fn))
            t = os.path.join(args.dst, m, fn)
            if os.path.exists(s) and not os.path.exists(t):
                os.symlink(s, t)
        meta = os.path.join(args.src, m, "meta.json")
        if os.path.exists(meta):
            # keep the model/embedding description, drop the source run's clustering settings: a variant is
            # clustered with its own k / matching rule and must not look like a stale copy of the source run
            d = json.load(open(meta))
            for key in ("k", "coarse", "algo", "match", "resolutions_used", "own_resolutions", "max_items"):
                d.pop(key, None)
            json.dump(d, open(os.path.join(args.dst, m, "meta.json"), "w"), indent=1)
    print(f"{args.dst}: {os.listdir(args.dst)}")


if __name__ == "__main__":
    main()
