#!/usr/bin/env python3
"""How are non-retained concepts lost: fragmented, absorbed, or eroded?

For every reference-resolved concept c (items A on the audited subset) and the student partition at the same
taxonomy level, let B* be the student community holding the largest share of A. Then
    containment  r = |A ∩ B*| / |A|      (how much of the concept sits in one community)
    precision    p = |A ∩ B*| / |B*|     (how much of that community is the concept)
and the best-match Jaccard q_S (Eq. 1) is at most min(r, p).  Non-retained concepts (q_S < tau) are classed as
    fragmented : r < .5                     the majority of the concept is spread over several communities
    absorbed   : r >= .5 and p < .5          most of the concept sits in one community that is mostly other items
    eroded     : r >= .5 and p >= .5         one community holds most of it and is mostly it, but q_S < tau
The class is decided per seed and reported as a seed-mean share.  'frag80' is the number of student communities
needed to cover 80% of the concept's items (1 = intact).  Retained concepts are summarised alongside for contrast.

Outputs:  <out>  per run/student/level summary;  <out stem>_concepts.csv  per-concept leaf rows (seed means).

    python scripts/33_failure_modes.py --runs runs --dirs stanford_cars fgvc_aircraft inat2021_birds imagenetv2 sop grocery cifar100 --out report/failure_modes.csv
    python scripts/33_failure_modes.py --runs runs --dirs stanford_cars fgvc_aircraft inat2021_birds imagenetv2 sop --tau 0.5 --out report/failure_modes_tau05.csv   # common threshold
"""
import argparse, csv, glob, json, os, sys
from collections import defaultdict
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.dirname(__file__))
from importlib import import_module
C = import_module("31_collisions")        # reuse loaders and the Jaccard table


def overlap_stats(lab, part, nodes):
    """For each node id in `nodes`: (r, p, frag80, q) from the student partition."""
    csize = np.bincount(part)
    out = {}
    for n in nodes:
        idx = np.nonzero(lab == n)[0]
        if len(idx) == 0:
            continue
        cl, cnt = np.unique(part[idx], return_counts=True)
        order = np.argsort(-cnt, kind="stable")
        cl, cnt = cl[order], cnt[order]
        a = len(idx)
        r = cnt[0] / a
        p = cnt[0] / csize[cl[0]]
        q = max(k / (a + csize[c] - k) for c, k in zip(cl, cnt))
        cum = np.cumsum(cnt) / a
        frag80 = int(np.searchsorted(cum, 0.8) + 1)
        out[int(n)] = (float(r), float(p), frag80, float(q))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", default="runs")
    ap.add_argument("--dirs", nargs="+", default=None)
    ap.add_argument("--students", nargs="+", default=None)
    ap.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2])
    ap.add_argument("--min_size", type=int, default=5)
    ap.add_argument("--tau", type=float, default=None, help="override the stored tau for every run (common-threshold sensitivity)")
    ap.add_argument("--out", default="report/failure_modes.csv")
    args = ap.parse_args()
    dirs = args.dirs or sorted(os.path.basename(d) for d in glob.glob(os.path.join(args.runs, "*")) if os.path.exists(os.path.join(d, "corpus.json")))
    rows, crows = [], []
    for ds in dirs:
        run = os.path.join(args.runs, ds)
        corpus = json.load(open(os.path.join(run, "corpus.json")))
        files = sorted(glob.glob(os.path.join(run, "survival_*.json")))
        files = [f for f in files if "_tau" not in f and not f.endswith("_union.json")]
        part_cache = {}
        for f in files:
            j = json.load(open(f))
            t, s = j["teacher"], j["student"]
            if args.students and s not in args.students:
                continue
            if j.get("match", "best") != "best":
                continue
            tau = j.get("tau")
            if tau is None:
                sib = [json.load(open(g)).get("tau") for g in files if g != f]
                sib = [x for x in sib if x is not None]
                if not sib:
                    print(f"skip {f}: no tau"); continue
                tau = sib[0]
            tau = float(tau) if args.tau is None else args.tau
            ok = True
            for seed in args.seeds:
                for m in (t, s):
                    if (m, seed) not in part_cache:
                        try:
                            part_cache[(m, seed)] = C.load_induced(os.path.join(run, m), seed)
                        except FileNotFoundError:
                            ok = False
            if not ok:
                print(f"skip {f}: missing partitions"); continue
            labs = C.gt_labels(corpus, part_cache[(t, args.seeds[0])][1])
            n_levels = len(labs)
            per_level = defaultdict(lambda: defaultdict(list))     # gl -> node -> list of per-seed tuples
            for seed in args.seeds:
                partsT, subset = part_cache[(t, seed)]
                partsS, _ = part_cache[(s, seed)]
                for gl in range(1, n_levels):
                    lab, names = labs[gl]
                    def pick(parts):
                        return gl - 1 if len(parts) == n_levels - 1 else min(range(len(parts)), key=lambda i: abs(int(parts[i].max()) + 1 - int(lab.max()) - 1))
                    tabT, nsize = C.jaccard_table(lab, partsT[pick(partsT)], args.min_size)
                    RT = {n for n, lst in tabT.items() if max(jj for _, jj in lst) >= tau}
                    st = overlap_stats(lab, partsS[pick(partsS)], RT)
                    for n, (r, p, fr, q) in st.items():
                        per_level[gl][n].append((r, p, fr, q, int(q < tau)))
            for gl, d in per_level.items():
                lab, names = labs[gl]
                agg = defaultdict(list)
                for n, lst in d.items():
                    a = np.array(lst)
                    r, p, fr, q, lost = a[:, 0], a[:, 1], a[:, 2], a[:, 3], a[:, 4].astype(bool)
                    cls = np.where(r < .5, "fragmented", np.where(p < .5, "absorbed", "eroded"))
                    for lo, c in zip(lost, cls):
                        agg[("lost" if lo else "ret", c)].append(1)
                    agg[("lost" if lost.mean() > .5 else "ret", "r")].append(r.mean())
                    agg[("lost" if lost.mean() > .5 else "ret", "p")].append(p.mean())
                    agg[("lost" if lost.mean() > .5 else "ret", "frag80")].append(fr.mean())
                    if gl == n_levels - 1:
                        crows.append(dict(run=ds, student=s, concept_id=" > ".join(map(str, names[n])), n_items=int((lab == n).sum()),
                                          lost_share=float(lost.mean()), r=float(r.mean()), p=float(p.mean()), frag80=float(fr.mean()), q_S=float(q.mean()),
                                          mode=str(cls[np.argmax(lost)] if lost.any() else "retained")))
                n_lost = sum(len(agg[("lost", c)]) for c in ("fragmented", "absorbed", "eroded"))
                n_ret = sum(len(agg[("ret", c)]) for c in ("fragmented", "absorbed", "eroded"))
                row = dict(run=ds, level=gl, reference=t, student=s, tau=tau, n_ref_resolved=len(d),
                           n_lost_seedsum=n_lost, n_ret_seedsum=n_ret)
                for c in ("fragmented", "absorbed", "eroded"):
                    row[f"lost_{c}"] = len(agg[("lost", c)]) / max(n_lost, 1)
                    row[f"ret_{c}"] = len(agg[("ret", c)]) / max(n_ret, 1)
                for k in ("r", "p", "frag80"):
                    row[f"lost_{k}"] = float(np.mean(agg[("lost", k)])) if agg[("lost", k)] else np.nan
                    row[f"ret_{k}"] = float(np.mean(agg[("ret", k)])) if agg[("ret", k)] else np.nan
                rows.append(row)
            leaf = rows[-1]
            print(f"{ds:16s} {s:28s} L{leaf['level']}: non-retained {leaf['n_lost_seedsum']/len(args.seeds):.0f}/seed  "
                  f"fragmented {leaf['lost_fragmented']:.2f} absorbed {leaf['lost_absorbed']:.2f} eroded {leaf['lost_eroded']:.2f}  "
                  f"mean r {leaf['lost_r']:.2f} p {leaf['lost_p']:.2f} frag80 {leaf['lost_frag80']:.1f}  | retained r {leaf['ret_r']:.2f} p {leaf['ret_p']:.2f}", flush=True)
        C.write(rows, args.out)
        C.write(crows, os.path.splitext(args.out)[0] + "_concepts.csv")
    C.write(rows, args.out); C.write(crows, os.path.splitext(args.out)[0] + "_concepts.csv")
    print(f"wrote {args.out}: {len(rows)} rows; {len(crows)} per-concept leaf rows")


if __name__ == "__main__":
    main()
