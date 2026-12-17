#!/usr/bin/env python3
"""Collect every survival_*.json / retrieval.json / predict_*.json under runs/ into
one CSV + one markdown table for the paper.

    python scripts/06_report.py --runs runs --out report
"""
import argparse, glob, json, os
import numpy as np
import pandas as pd


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", default="runs")
    ap.add_argument("--out", default="report")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)

    rows = []
    for fn in glob.glob(os.path.join(args.runs, "*", "survival_*.json")):
        ds = os.path.basename(os.path.dirname(fn))
        d = json.load(open(fn))
        seeds = list(d["seeds"].keys())
        deepest = max(int(k) for k in d["seeds"][seeds[0]]["teacher"]["levels"])
        row = {"dataset": ds, "teacher": d["teacher"], "student": d["student"], "gt_level": deepest}
        for b in ("head", "torso", "tail"):
            for who in ("teacher", "student"):
                v = [d["seeds"][s][who]["levels"][str(deepest)]["by_bucket"].get(b, {}).get("survival_rate", np.nan) for s in seeds]
                row[f"{who}_{b}"] = np.nanmean(v)
            v = [d["seeds"][s]["teacher_relative"][str(deepest)].get(b, {}).get("rate", np.nan) for s in seeds]
            row[f"kept_{b}"] = np.nanmean(v)
            row[f"kept_{b}_std"] = np.nanstd(v)
        # ceiling normalisation, if 07_controls.py --ceiling was run for this teacher
        cp = os.path.join(args.runs, ds, f"ceiling_{d['teacher']}.json")
        if os.path.exists(cp):
            ceil = json.load(open(cp))
            for b in ("head", "torso", "tail"):
                if ceil.get(b):
                    row[f"kept_{b}_norm"] = row[f"kept_{b}"] / ceil[b]
        row["taxF_teacher"] = np.mean([d["seeds"][s]["teacher"]["taxonomic"]["f"] for s in seeds])
        row["taxF_student"] = np.mean([d["seeds"][s]["student"]["taxonomic"]["f"] for s in seeds])
        last = max(int(k) for k in d["seeds"][seeds[0]]["agreement"])
        row["nmi_student_vs_teacher_fine"] = np.mean([d["seeds"][s]["agreement"][str(last)]["nmi"] for s in seeds])
        # retrieval + prediction, if present
        rp = os.path.join(args.runs, ds, d["student"], "retrieval.json")
        if os.path.exists(rp):
            r = json.load(open(rp)); row["R@10"] = r["overall"]["10"]
            for b in ("head", "torso", "tail"):
                row[f"R@10_{b}"] = r["by_bucket"].get(b, {}).get("recall@10")
        pps = glob.glob(os.path.join(args.runs, ds, f"predict_{d['student']}_L*.json"))
        if pps:
            p = max((json.load(open(x)) for x in pps), key=lambda q: q["n"])
            row["pred_level"] = p["level"]; row["pred_n"] = p["n"]
            row["pred_auc"] = np.mean(p["auc_all"]); row["pred_auc_size"] = np.mean(p["auc_size"])
            row["pred_auc_geom"] = np.mean(p.get("auc_geometry", [np.nan]))
        rows.append(row)

    if not rows:
        print(f"no survival_*.json found under {args.runs}; run 04_survival.py first"); return
    df = pd.DataFrame(rows).sort_values(["dataset", "student"])
    df.to_csv(os.path.join(args.out, "audit_summary.csv"), index=False)
    cols = ["dataset", "student", "kept_head", "kept_torso", "kept_tail",
            "kept_head_norm", "kept_torso_norm", "kept_tail_norm",
            "taxF_teacher", "taxF_student", "nmi_student_vs_teacher_fine"]
    cols = [c for c in cols if c in df.columns] + [c for c in ("R@10", "pred_auc") if c in df.columns]
    md = df[cols].to_markdown(index=False, floatfmt=".3f")
    open(os.path.join(args.out, "audit_summary.md"), "w").write(md + "\n")
    print(md)


if __name__ == "__main__":
    main()
