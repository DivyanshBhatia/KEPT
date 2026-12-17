#!/usr/bin/env python3
"""Figures: student survival rate (over teacher-resolved nodes) as a function of
(a) log node size and (b) teacher-space separation, binned into deciles, one line per student.

    python scripts/10_plots.py --run runs/inat2021_leiden --students mobileclip_s1 mobileclip_b openclip_vitl14_datacomp_pca512 --level 6
Writes report/fig_<dataset>_L<level>_{size,separation}.pdf and .png
"""
import argparse, json, os, sys
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from audit import metrics, models


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--students", nargs="+", required=True)
    ap.add_argument("--level", type=int, default=-1)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="report")
    ap.add_argument("--bins", type=int, default=8)
    args = ap.parse_args()
    import matplotlib; matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    corpus = json.load(open(os.path.join(args.run, "corpus.json")))
    ds = corpus["name"]
    lvl = args.level if args.level >= 0 else len(corpus["level_names"]) - 1
    t_name = models.teacher_of(args.students[0], args.run)
    z = np.load(os.path.join(args.run, t_name, f"induced_seed{args.seed}.npz"))
    subset = z["subset"]
    T = np.load(os.path.join(args.run, t_name, "items.npy"))[subset]
    node_sets = {}
    for pos, i in enumerate(subset):
        node_sets.setdefault(tuple(corpus["items"][i]["path"][: lvl + 1]), set()).add(pos)
    geo = metrics.node_geometry(T, node_sets)

    os.makedirs(args.out, exist_ok=True)
    for feat, label, fname in (("size", "node size (items, log scale)", "size"),
                               ("separation", "teacher-space separation", "separation")):
        plt.figure(figsize=(4.2, 3.2))
        for s in args.students:
            surv = json.load(open(os.path.join(args.run, f"survival_{s}.json")))["seeds"][str(args.seed)]
            tn = surv["teacher"]["levels"][str(lvl)]["nodes"]; sn = surv["student"]["levels"][str(lvl)]["nodes"]
            xs, ys = [], []
            for key, r in tn.items():
                if not r["survived"]:
                    continue
                node = tuple(key.split(" > "))
                x = np.log(r["size"]) if feat == "size" else geo.get(node, {}).get("separation")
                if x is None or np.isnan(x):
                    continue
                xs.append(x); ys.append(int(sn[key]["survived"]))
            xs, ys = np.array(xs), np.array(ys)
            edges = np.quantile(xs, np.linspace(0, 1, args.bins + 1))
            cx, cy = [], []
            for a, b in zip(edges[:-1], edges[1:]):
                mask = (xs >= a) & (xs <= b)
                if mask.sum() >= 10:
                    cx.append(xs[mask].mean()); cy.append(ys[mask].mean())
            plt.plot(np.exp(cx) if feat == "size" else cx, cy, marker="o", label=s.replace("openclip_vitl14_datacomp_", ""))
        if feat == "size":
            plt.xscale("log")
        plt.xlabel(label); plt.ylabel("kept | teacher resolved"); plt.ylim(0, 1)
        plt.title(f"{ds}, level {lvl}"); plt.legend(fontsize=7); plt.tight_layout()
        for ext in ("pdf", "png"):
            plt.savefig(os.path.join(args.out, f"fig_{ds}_L{lvl}_{fname}.{ext}"), dpi=150)
        plt.close()
        print(f"wrote fig_{ds}_L{lvl}_{fname}.pdf/.png")


if __name__ == "__main__":
    main()
