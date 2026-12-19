#!/usr/bin/env python3
"""Figure: student survival (over teacher-resolved nodes) vs (a) node size and (b) teacher-space
separation, binned into quantiles, one line per student, PCA control and the seed-to-seed ceiling
as references. Two panels side by side, paper-ready.

    python scripts/10_plots.py --run runs/inat2021_leiden --students mobileclip2_s0 mobileclip2_s2 mobileclip2_b openclip_vitl14_dfn2b_pca512 --level 6
Writes report/fig_<dataset>_L<level>.pdf/.png
"""
import argparse, json, os, re, sys
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from audit import metrics, models


def short(name):
    n = name
    n = re.sub(r"^openclip_.*_pca(\d+)$", r"PCA-\1 (control)", n)
    n = n.replace("mobileclip2_", "MobileCLIP2-").replace("mobileclip_", "MobileCLIP-")
    n = n.replace("tinyclip_vit63m32", "TinyCLIP-61M/32").replace("tinyclip_vit39m16", "TinyCLIP-39M/16")
    return n.upper() if len(n) <= 3 else n.replace("-s0", "-S0").replace("-s1", "-S1").replace("-s2", "-S2").replace("-b", "-B")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--students", nargs="+", required=True)
    ap.add_argument("--level", type=int, default=-1)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="report")
    ap.add_argument("--bins", type=int, default=8)
    ap.add_argument("--title", default=None)
    args = ap.parse_args()
    import matplotlib; matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.ticker import ScalarFormatter, LogLocator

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

    ceil = None
    cp = os.path.join(args.run, f"ceiling_{t_name}.json")
    if os.path.exists(cp):
        c = json.load(open(cp)).get("levels", {}).get(str(lvl), {})
        ceil = c.get("all")

    os.makedirs(args.out, exist_ok=True)
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.9), sharey=True)
    panels = (("size", "node size (items)", axes[0]), ("separation", "teacher-space separation", axes[1]))
    colors = {"control": "#444444"}
    for feat, label, ax in panels:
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
            edges = np.unique(np.quantile(xs, np.linspace(0, 1, args.bins + 1)))
            cx, cy = [], []
            if len(edges) < 2:                      # constant feature (e.g. 10 items per class): one point
                if len(xs):
                    cx, cy = [float(xs.mean())], [float(ys.mean())]
            else:
                for a, b in zip(edges[:-1], edges[1:]):
                    mask = (xs >= a) & (xs <= b)
                    if mask.sum() >= 10:
                        cx.append(xs[mask].mean()); cy.append(ys[mask].mean())
            if not cx:
                continue
            is_ctrl = "_pca" in s
            ax.plot(np.exp(cx) if feat == "size" else cx, cy, marker="o", ms=3.5,
                    color="#444444" if is_ctrl else None, ls="--" if is_ctrl else "-", label=short(s))
        if ceil:
            ax.axhline(ceil, color="#999999", lw=0.8, ls=":", label="ceiling (teacher vs itself, all nodes)")
        if feat == "size":
            ax.set_xscale("log")
            ax.xaxis.set_major_locator(LogLocator(base=10, subs=(1, 2, 3, 5)))
            ax.xaxis.set_major_formatter(ScalarFormatter()); ax.xaxis.set_minor_formatter(plt.NullFormatter())
        ax.set_xlabel(label); ax.set_ylim(0, 1); ax.grid(alpha=0.25)
    axes[0].set_ylabel("kept | teacher resolved")
    fig.suptitle(args.title or f"{ds}, level {lvl} ({corpus['level_names'][lvl]})", fontsize=10)
    handles, labels = axes[1].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=min(len(labels), 5), fontsize=7, frameon=False,
               bbox_to_anchor=(0.5, -0.04))
    fig.tight_layout(rect=(0, 0.06, 1, 0.96))
    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(args.out, f"fig_{ds}_L{lvl}.{ext}"), dpi=200, bbox_inches="tight")
    print(f"wrote {args.out}/fig_{ds}_L{lvl}.pdf/.png")


if __name__ == "__main__":
    main()
