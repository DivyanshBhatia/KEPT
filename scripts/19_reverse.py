#!/usr/bin/env python3
"""Directional audit from existing survival files (no GPU): teacher coverage res(T), student coverage res(S),
kept(S|T) (the paper's number), reverse retention kept(T|S), overlap, and the ceiling, per level, seed-averaged.
Student-only concepts (resolved by S, not by T) are reported, not treated as deletions.

    python scripts/19_reverse.py --run runs/stanford_cars --students mobileclip2_s0 mobileclip2_b mobileclip2_l14 --levels 3
Writes report/reverse_<dataset>.csv
"""
import argparse, csv, json, os, sys
import numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from audit import models


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--students", nargs="+", required=True)
    ap.add_argument("--levels", nargs="+", type=int, required=True)
    ap.add_argument("--suffix", default="")
    ap.add_argument("--out", default="report")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    ds = os.path.basename(args.run.rstrip("/"))
    rows = []
    print(f"{'student':28s} L  nodes  res(T)  res(S)  kept(S|T)  kept(T|S)  both/all  S-only  ceiling")
    for s_name in args.students:
        p = os.path.join(args.run, f"survival_{s_name}{args.suffix}.json")
        if not os.path.exists(p):
            print(f"{s_name}: no {p}"); continue
        d = json.load(open(p)); t_name = d["teacher"]
        cp = os.path.join(args.run, f"ceiling_{t_name}{args.suffix}.json")
        ceil = json.load(open(cp)).get("levels", {}) if os.path.exists(cp) else {}
        for lvl in args.levels:
            acc = []
            for seed, sd in d["seeds"].items():
                tn = sd["teacher"]["levels"].get(str(lvl), {}).get("nodes", {})
                sn = sd["student"]["levels"].get(str(lvl), {}).get("nodes", {})
                if not tn: continue
                T = {k for k, v in tn.items() if v["survived"]}; S = {k for k, v in sn.items() if v["survived"]}
                n = len(tn); both = len(T & S)
                acc.append((n, len(T) / n, len(S) / n, both / max(len(T), 1), both / max(len(S), 1), both / n, len(S - T) / n))
            if not acc: continue
            a = np.mean(np.array(acc), axis=0)
            c = ceil.get(str(lvl), {}).get("all")
            rows.append(dict(dataset=ds, teacher=t_name, student=s_name, level=lvl, n_nodes=int(a[0]), res_T=a[1], res_S=a[2],
                             kept_S_given_T=a[3], kept_T_given_S=a[4], both_over_all=a[5], student_only=a[6], ceiling=c,
                             kept_norm=a[3] / c if c else ""))
            print(f"{s_name:28s} {lvl}  {int(a[0]):5d}  {a[1]:.3f}   {a[2]:.3f}   {a[3]:.3f}      {a[4]:.3f}      {a[5]:.3f}     {a[6]:.3f}   {c if c is None else round(c,3)}")
    out = os.path.join(args.out, f"reverse_{ds}{args.suffix}.csv")
    with open(out, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys())); w.writeheader(); w.writerows(rows)
    print("wrote", out)


if __name__ == "__main__":
    main()
