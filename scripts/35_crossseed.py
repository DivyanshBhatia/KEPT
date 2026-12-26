#!/usr/bin/env python3
"""Cross-seed NCR check: does pairing matched seeds in the NCR numerator matter?

Paper (Eq. 4):  NCR_matched = mean_i CRR(S_i | T_i) / b_T,   b_T = mean_{i!=j} CRR(T_j | T_i).
Alternative:    NCR_cross   = mean_{i!=j} CRR(S_j | T_i) / b_T,  which gives NCR(T|T) = 1 exactly.

For every run, every best-match survival file (student S against its reference T) and every taxonomy
level, this script recomputes both from the archived partitions (induced_seed{0,1,2}.npz) and corpus.json:
  R_{T,i} = concepts resolved by the reference partition of seed i (best-match Jaccard >= tau)
  R_{S,j} = concepts resolved by the student partition of seed j
  CRR(S_j|T_i) = |R_{T,i} ∩ R_{S,j}| / |R_{T,i}|
and also the self-audit CRR(T_j|T_i) (= b_T when averaged over i != j, = 1 on the diagonal).
Nothing in runs/ is modified.

    python scripts/35_crossseed.py --runs runs --dirs stanford_cars fgvc_aircraft inat2021_birds imagenetv2 sop grocery cifar100 places365 --out report/crossseed.csv
"""
import argparse, glob, json, os, sys
import numpy as np

sys.path.insert(0, os.path.dirname(__file__))
from importlib import import_module
C = import_module("31_collisions")        # load_induced, gt_labels, jaccard_table, write


def resolved_sets(lab, parts, n_levels, min_size, tau):
    """level -> set of resolved node ids, for one model's partitions (one seed)."""
    out = {}
    for gl in range(1, n_levels):
        l, _ = lab[gl]
        if len(parts) == n_levels - 1:
            part = parts[gl - 1]
        else:   # leaf-only partition set
            if gl != n_levels - 1:
                continue
            part = parts[-1]
        tab, _ = C.jaccard_table(l, part, min_size)
        out[gl] = {n for n, lst in tab.items() if max(jj for _, jj in lst) >= tau}
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", default="runs")
    ap.add_argument("--dirs", nargs="+", default=None)
    ap.add_argument("--students", nargs="+", default=None)
    ap.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2])
    ap.add_argument("--min_size", type=int, default=5)
    ap.add_argument("--out", default="report/crossseed.csv")
    args = ap.parse_args()
    dirs = args.dirs or sorted(os.path.basename(d) for d in glob.glob(os.path.join(args.runs, "*"))
                               if os.path.exists(os.path.join(d, "corpus.json")))
    rows = []
    for ds in dirs:
        run = os.path.join(args.runs, ds)
        corpus = json.load(open(os.path.join(run, "corpus.json")))
        files = [f for f in sorted(glob.glob(os.path.join(run, "survival_*.json"))) if "_tau" not in f and not f.endswith("_union.json")]
        cache = {}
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
            tau = float(tau)
            try:
                for m in (t, s):
                    for seed in args.seeds:
                        if (m, seed) not in cache:
                            cache[(m, seed)] = C.load_induced(os.path.join(run, m), seed)
            except FileNotFoundError:
                print(f"skip {f}: missing partitions"); continue
            subset = cache[(t, args.seeds[0])][1]
            lab = C.gt_labels(corpus, subset)
            n_levels = len(lab)
            RT = {i: resolved_sets(lab, cache[(t, i)][0], n_levels, args.min_size, tau) for i in args.seeds}
            RS = {i: resolved_sets(lab, cache[(s, i)][0], n_levels, args.min_size, tau) for i in args.seeds}
            for gl in range(1, n_levels):
                if gl not in RT[args.seeds[0]] or gl not in RS[args.seeds[0]]:
                    continue
                if any(len(RT[i][gl]) == 0 for i in args.seeds):
                    continue
                crr = lambda A, B: len(A & B) / len(A)
                matched = np.mean([crr(RT[i][gl], RS[i][gl]) for i in args.seeds])
                cross = np.mean([crr(RT[i][gl], RS[j][gl]) for i in args.seeds for j in args.seeds if i != j])
                bT = np.mean([crr(RT[i][gl], RT[j][gl]) for i in args.seeds for j in args.seeds if i != j])
                self_matched = np.mean([crr(RT[i][gl], RT[i][gl]) for i in args.seeds])   # = 1 by construction
                rows.append(dict(run=ds, level=gl, reference=t, student=s, tau=tau,
                                 n_ref_resolved=float(np.mean([len(RT[i][gl]) for i in args.seeds])),
                                 crr_matched=matched, crr_cross=cross, b_T=bT,
                                 ncr_matched=matched / bT if bT > 0 else np.nan, ncr_cross=cross / bT if bT > 0 else np.nan,
                                 ncr_self_matched=self_matched / bT if bT > 0 else np.nan, ncr_self_cross=1.0,
                                 delta_ncr=(cross - matched) / bT if bT > 0 else np.nan))
            r = rows[-1]
            print(f"{ds:16s} {s:28s} L{r['level']}: NCR matched {r['ncr_matched']:.3f}  cross {r['ncr_cross']:.3f}  "
                  f"delta {r['delta_ncr']:+.3f}  (b_T {r['b_T']:.3f}; self-audit matched {r['ncr_self_matched']:.3f})", flush=True)
        C.write(rows, args.out)
    C.write(rows, args.out)
    d = np.array([r["delta_ncr"] for r in rows if np.isfinite(r["delta_ncr"])])
    print(f"wrote {args.out}: {len(rows)} rows; |delta NCR| median {np.median(np.abs(d)):.4f}, max {np.abs(d).max():.4f}, "
          f"mean signed {d.mean():+.4f}")


if __name__ == "__main__":
    main()
