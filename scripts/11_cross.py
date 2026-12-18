#!/usr/bin/env python3
"""Cross-dataset view: does a dataset's mean teacher-space separation predict how much the
students keep? One point per (dataset, student): x = mean separation of teacher-resolved nodes
at the chosen level, y = teacher-relative kept (all buckets, normalised by ceiling if available).

    python scripts/11_cross.py --runs runs/sop:2 runs/inat2021_leiden:6 runs/stanford_cars:3 runs/fgvc_aircraft:3 \
        runs/places365:1 runs/imagenetv2:4 --students mobileclip2_s0 mobileclip2_s2 mobileclip2_b openclip_vitl14_dfn2b_pca512
Each --runs entry is <run_dir>:<GT level>. Writes report/fig_cross.pdf/.png and report/cross_summary.csv
"""
import argparse, csv, json, os, sys
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from audit import metrics, models


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", nargs="+", required=True, help="run_dir:level pairs")
    ap.add_argument("--students", nargs="+", required=True)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="report")
    args = ap.parse_args()
    import matplotlib; matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    rows = []
    for spec in args.runs:
        run, lvl = spec.rsplit(":", 1); lvl = int(lvl)
        corpus = json.load(open(os.path.join(run, "corpus.json")))
        ds = corpus["name"]
        t_name = models.teacher_of(args.students[0], run)
        z = np.load(os.path.join(run, t_name, f"induced_seed{args.seed}.npz"))
        subset = z["subset"]
        T = np.load(os.path.join(run, t_name, "items.npy"))[subset]
        node_sets = {}
        for pos, i in enumerate(subset):
            node_sets.setdefault(tuple(corpus["items"][i]["path"][: lvl + 1]), set()).add(pos)
        geo = metrics.node_geometry(T, node_sets)
        cp = os.path.join(run, f"ceiling_{t_name}.json")
        ceil = json.load(open(cp)).get("levels", {}).get(str(lvl), {}).get("all") if os.path.exists(cp) else None
        for s in args.students:
            fn = os.path.join(run, f"survival_{s}.json")
            if not os.path.exists(fn):
                continue
            d = json.load(open(fn))
            seps, kept, n = [], 0, 0
            for sd in d["seeds"].values():
                tn = sd["teacher"]["levels"].get(str(lvl), {}).get("nodes", {})
                sn = sd["student"]["levels"].get(str(lvl), {}).get("nodes", {})
                for key, r in tn.items():
                    if not r["survived"]:
                        continue
                    node = tuple(key.split(" > "))
                    if node in geo:
                        seps.append(geo[node]["separation"])
                    n += 1; kept += int(sn[key]["survived"])
            if n == 0:
                continue
            rate = kept / n
            rows.append({"dataset": ds, "level": lvl, "level_name": corpus["level_names"][lvl], "student": s,
                         "n_resolved": n, "teacher_resolution": round(len([1 for sd in d["seeds"].values() for k, r in sd["teacher"]["levels"].get(str(lvl), {}).get("nodes", {}).items() if r["survived"]]) / max(1, sum(len(sd["teacher"]["levels"].get(str(lvl), {}).get("nodes", {})) for sd in d["seeds"].values())), 3),
                         "mean_separation": float(np.mean(seps)), "kept_all": rate,
                         "kept_norm": rate / ceil if ceil else None, "ceiling": ceil})
    os.makedirs(args.out, exist_ok=True)
    with open(os.path.join(args.out, "cross_summary.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys())); w.writeheader(); w.writerows(rows)

    fig, axes = plt.subplots(1, 2, figsize=(7.4, 3.2), sharey=True)
    panels = (("teacher_resolution", "fraction of taxonomy the teacher resolves", axes[0]),
              ("mean_separation", "mean teacher-space separation (corpus-relative)", axes[1]))
    for xkey, xlabel, ax in panels:
        for s in args.students:
            pts = [(r[xkey], r["kept_norm"] if r["kept_norm"] is not None else r["kept_all"], r["dataset"]) for r in rows if r["student"] == s]
            if not pts:
                continue
            pts.sort()
            is_ctrl = "_pca" in s
            ax.plot([p[0] for p in pts], [p[1] for p in pts], marker="o", ms=4, ls="--" if is_ctrl else "-",
                    color="#444444" if is_ctrl else None,
                    label=s.replace("openclip_vitl14_dfn2b_", "").replace("mobileclip2_", "MobileCLIP2-").replace("pca512", "PCA-512 (control)"))
            if s == args.students[0]:
                for x, y, name in pts:
                    ax.annotate(name.replace("_leiden", "").replace("inat2021", "iNat").replace("stanford_", "").replace("fgvc_", ""),
                                (x, y), fontsize=6, xytext=(3, -8), textcoords="offset points")
        ax.set_xlabel(xlabel); ax.set_ylim(0, 1.08); ax.grid(alpha=0.25)
    axes[0].set_ylabel("kept | teacher resolved (÷ ceiling)")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=len(labels), fontsize=7, frameon=False, bbox_to_anchor=(0.5, -0.03))
    fig.tight_layout(rect=(0, 0.06, 1, 1))
    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(args.out, f"fig_cross.{ext}"), dpi=200, bbox_inches="tight")
    print(f"wrote {args.out}/fig_cross.pdf and cross_summary.csv")
    for r in sorted(rows, key=lambda r: (r["student"], r["mean_separation"])):
        print(f"{r['student']:34s} {r['dataset']:16s} L{r['level']} n={r['n_resolved']:5d} teacher_res={r['teacher_resolution']:.3f} sep={r['mean_separation']:.3f} kept={r['kept_all']:.3f}" + (f" norm={r['kept_norm']:.3f}" if r['kept_norm'] else ""))


if __name__ == "__main__":
    main()
