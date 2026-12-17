#!/usr/bin/env python3
"""Which concepts did the students lose? Lists ground-truth nodes the teacher resolved, with
each student's survival, node size and teacher-space separation. Sorted so the nodes lost by
every student come first. Useful on datasets with named nodes (iNaturalist).

    python scripts/09_examples.py --run runs/inat2021_leiden --students mobileclip_s1 mobileclip_b --level 6 --top 25
Writes runs/<dataset>/examples_L<level>.csv
"""
import argparse, csv, json, os, sys
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from audit import metrics, models


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--students", nargs="+", required=True)
    ap.add_argument("--level", type=int, default=-1)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--top", type=int, default=25)
    args = ap.parse_args()

    corpus = json.load(open(os.path.join(args.run, "corpus.json")))
    lvl = args.level if args.level >= 0 else len(corpus["level_names"]) - 1
    t_name = models.teacher_of(args.students[0], args.run)
    z = np.load(os.path.join(args.run, t_name, f"induced_seed{args.seed}.npz"))
    subset = z["subset"]
    T = np.load(os.path.join(args.run, t_name, "items.npy"))[subset]
    node_sets = {}
    for pos, i in enumerate(subset):
        node_sets.setdefault(tuple(corpus["items"][i]["path"][: lvl + 1]), set()).add(pos)
    geo = metrics.node_geometry(T, node_sets)

    surv = {s: json.load(open(os.path.join(args.run, f"survival_{s}.json")))["seeds"][str(args.seed)] for s in args.students}
    tn = surv[args.students[0]]["teacher"]["levels"][str(lvl)]["nodes"]
    rows = []
    for key, r in tn.items():
        if not r["survived"]:
            continue
        node = tuple(key.split(" > "))
        row = {"node": key, "name": node[-1], "size": r["size"],
               "teacher_jaccard": round(r["jaccard"], 3),
               "separation": round(geo.get(node, {}).get("separation", float("nan")), 3),
               "tightness": round(geo.get(node, {}).get("tightness", float("nan")), 3)}
        lost = 0
        for s in args.students:
            sn = surv[s]["student"]["levels"][str(lvl)]["nodes"][key]
            row[f"{s}_kept"] = int(sn["survived"]); row[f"{s}_jaccard"] = round(sn["jaccard"], 3)
            lost += int(not sn["survived"])
        row["n_students_lost"] = lost
        rows.append(row)
    rows.sort(key=lambda r: (-r["n_students_lost"], r["separation"]))
    out = os.path.join(args.run, f"examples_L{lvl}.csv")
    with open(out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys())); w.writeheader(); w.writerows(rows)
    print(f"wrote {out} ({len(rows)} teacher-resolved nodes)\n")
    print(f"Lost by all {len(args.students)} students (lowest separation first):")
    for r in [x for x in rows if x["n_students_lost"] == len(args.students)][: args.top]:
        print(f"  {r['name']:30s} size={r['size']:4d} sep={r['separation']:.3f}")
    print(f"\nKept by all students (highest separation first):")
    kept = sorted([x for x in rows if x["n_students_lost"] == 0], key=lambda r: -r["separation"])
    for r in kept[: args.top]:
        print(f"  {r['name']:30s} size={r['size']:4d} sep={r['separation']:.3f}")
    lost_sep = np.nanmean([r["separation"] for r in rows if r["n_students_lost"] == len(args.students)])
    kept_sep = np.nanmean([r["separation"] for r in kept])
    print(f"\nmean teacher separation: lost-by-all {lost_sep:.3f} vs kept-by-all {kept_sep:.3f}")


if __name__ == "__main__":
    main()
