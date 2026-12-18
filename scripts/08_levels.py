#!/usr/bin/env python3
"""Per-level view of the audit: for every ground-truth level, teacher-relative survival by bucket,
ceiling-normalised when ceiling_<teacher>.json has that level. This is where multi-level taxonomies
(iNaturalist) show the frequency gradient that the deepest level cannot.

    python scripts/08_levels.py --run runs/inat2021 --students mobileclip_s1 mobileclip_b openclip_vitl14_datacomp_pca512
"""
import argparse, json, os, sys
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from audit import models


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--students", nargs="+", required=True)
    ap.add_argument("--min_nodes", type=int, default=20, help="hide a bucket with fewer teacher-resolved nodes (per seed)")
    ap.add_argument("--bootstrap", type=int, default=0, help="bootstrap resamples over nodes for 95%% CIs (e.g. 1000)")
    ap.add_argument("--suffix", default="", help="read survival_<student><suffix>.json and ceiling_<teacher><suffix>.json (e.g. _union)")
    args = ap.parse_args()
    rng = np.random.default_rng(0)
    corpus = json.load(open(os.path.join(args.run, "corpus.json")))
    names = corpus["level_names"]
    for s_name in args.students:
        d = json.load(open(os.path.join(args.run, f"survival_{s_name}{args.suffix}.json")))
        t_name = d["teacher"]
        cp = os.path.join(args.run, f"ceiling_{t_name}{args.suffix}.json")
        ceil = json.load(open(cp)).get("levels", {}) if os.path.exists(cp) else {}
        seeds = list(d["seeds"])
        print(f"\n== {t_name} -> {s_name}  (tau={d.get('tau','?')}, match={d.get('match','best')}; teacher-relative kept; [norm] = / ceiling) ==")
        print(f"{'level':>5s} {'name':12s} {'nodes':>6s} {'teacher':>8s} | {'head':>13s} {'torso':>13s} {'tail':>13s} | {'all':>6s}")
        for lvl in sorted({int(k) for s in seeds for k in d["seeds"][s]["teacher_relative"]}):
            L = str(lvl)
            t_rate = np.mean([d["seeds"][s]["teacher"]["levels"][L]["by_bucket"].get("all", {}).get("survival_rate",
                      np.mean([v["survival_rate"] for v in d["seeds"][s]["teacher"]["levels"][L]["by_bucket"].values()])) for s in seeds])
            n_nodes = d["seeds"][seeds[0]]["teacher"]["levels"][L]["n_nodes"]
            cells, tot = [], [0, 0]
            for b in ("head", "torso", "tail"):
                r = [d["seeds"][s]["teacher_relative"][L].get(b, {}) for s in seeds]
                r = [x for x in r if x]
                if not r:
                    cells.append(f"{'-':>13s}"); continue
                if np.mean([x["teacher_resolved"] for x in r]) < args.min_nodes:
                    cells.append(f"{'(n<%d)' % args.min_nodes:>13s}"); continue
                rate = np.mean([x["rate"] for x in r])
                tot[0] += sum(x["teacher_resolved"] for x in r); tot[1] += sum(x["student_kept"] for x in r)
                c = ceil.get(L, {}).get(b)
                cell = f"{rate:5.3f} [{rate / c:5.3f}]" if c else f"{rate:5.3f} [  -  ]"
                if args.bootstrap:
                    # node-level outcomes pooled over seeds: 1 if student kept a teacher-resolved node
                    outcomes = []
                    for s in seeds:
                        tn = d["seeds"][s]["teacher"]["levels"][L]["nodes"]
                        sn = d["seeds"][s]["student"]["levels"][L]["nodes"]
                        sizes = {n: v["size"] for n, v in tn.items() if v["survived"]}
                        if len(sizes) < 3:
                            continue
                        from audit.metrics import bucketize
                        bk = bucketize({tuple(n.split(" > ")): sz for n, sz in sizes.items()})
                        outcomes += [int(sn[n]["survived"]) for n in sizes if bk[tuple(n.split(" > "))] == b]
                    if outcomes:
                        o = np.array(outcomes)
                        bs = [o[rng.integers(0, len(o), len(o))].mean() for _ in range(args.bootstrap)]
                        lo, hi = np.percentile(bs, [2.5, 97.5])
                        cell += f" ({lo:.2f}-{hi:.2f})"
                cells.append(cell)
            allr = tot[1] / tot[0] if tot[0] else float("nan")
            print(f"{lvl:5d} {names[lvl][:12]:12s} {n_nodes:6d} {t_rate:8.3f} | " + " ".join(cells) + f" | {allr:6.3f}")


if __name__ == "__main__":
    main()
