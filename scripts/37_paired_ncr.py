#!/usr/bin/env python
"""37_paired_ncr.py — paired concept-bootstrap intervals for NCR differences between two students audited against the
same reference (e.g. DeiT distilled minus non-distilled twin, or token-mean minus class-token readout).

Mirrors the primary bootstrap of KEPT_validate_upstream_v2.summary: concept identities are resampled jointly across the
three fixed seed partitions (each concept keeps its full seed vector), the same draw is applied to both students, and
macro CRR and the ordered reference repeatability b_T are recomputed per draw; NCR_A - NCR_B is reported with
percentile 2.5/97.5 intervals (1,000 draws, seed 20261224).  Also reports counts of seed-level reference-resolved
concepts resolved by A only / B only / both / neither.  --validated / --b_T are accepted for compatibility but unused.
Usage:
  python scripts/37_paired_ncr.py --run runs_deit/imagenetv2 --level 4 --validated report/deit/deit_validated.csv \
      --pairs deit_base_dist:deit_base deit_small_dist:deit_small deit_tiny_dist:deit_tiny --out report/deit/paired_ncr.csv
"""
import argparse, csv, itertools, json, os
import numpy as np


def matrix(surv, level):
    """concept x seed boolean matrices (reference, student) over every node recorded at the level, seeds sorted."""
    seeds = sorted(surv["seeds"])
    keys = sorted({k for sd in seeds for k in surv["seeds"][sd]["teacher"]["levels"].get(str(level), {}).get("nodes", {})})
    T = np.array([[bool(surv["seeds"][sd]["teacher"]["levels"][str(level)]["nodes"].get(k, {}).get("survived", False)) for sd in seeds] for k in keys])
    S = np.array([[bool(surv["seeds"][sd]["student"]["levels"].get(str(level), {}).get("nodes", {}).get(k, {}).get("survived", False)) for sd in seeds] for k in keys])
    return keys, seeds, T, S


def ncr_from(T, S, ix=None):
    """macro CRR / ordered repeatability, as in KEPT_validate_upstream_v2.summary; ix = bootstrap row index."""
    if ix is not None: T = T[ix]; S = S[ix]
    t = T.sum(axis=0)
    if np.any(t == 0): return None, None, None
    m = T.shape[1]; pairs = list(itertools.combinations(range(m), 2))
    o = np.array([(T[:, i] & T[:, j]).sum() for i, j in pairs])
    i = np.array([a for a, b in pairs]); j = np.array([b for a, b in pairs])
    bT = float(np.mean(np.r_[o / t[i], o / t[j]]))
    crr = float(np.mean((T & S).sum(axis=0) / t))
    return crr, bT, (crr / bT if bT > 0 else None)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", required=True); ap.add_argument("--level", type=int, required=True)
    ap.add_argument("--pairs", nargs="+", required=True, help="A:B student name pairs; reports NCR_A - NCR_B")
    ap.add_argument("--validated", default=None, help="validator CSV with baseline_ordered per dataset/level")
    ap.add_argument("--b_T", type=float, default=None); ap.add_argument("--draws", type=int, default=1000)
    ap.add_argument("--seed", type=int, default=20261224); ap.add_argument("--out", required=True)
    a = ap.parse_args()
    ds = os.path.basename(a.run.rstrip("/"))
    rows = []
    for pair in a.pairs:
        A, B = pair.split(":")
        kA, sA, T, SA = matrix(json.load(open(os.path.join(a.run, f"survival_{A}.json"))), a.level)
        kB, sB, TB, SB = matrix(json.load(open(os.path.join(a.run, f"survival_{B}.json"))), a.level)
        assert kA == kB and sA == sB and np.array_equal(T, TB), f"reference records differ between {A} and {B}"
        crr_a, bT, ncr_a = ncr_from(T, SA); crr_b, _, ncr_b = ncr_from(T, SB)
        both = int((T & SA & SB).sum()); a_only = int((T & SA & ~SB).sum()); b_only = int((T & ~SA & SB).sum()); neither = int((T & ~SA & ~SB).sum())
        # paired bootstrap exactly as the primary one: concept identities resampled jointly across seeds (each concept
        # keeps its full seed vector), the same draw applied to both students, repeatability recomputed per draw
        rng = np.random.default_rng(a.seed); d = []; n = len(T)
        for _ in range(a.draws):
            ix = rng.integers(0, n, n)
            _, _, na = ncr_from(T, SA, ix); _, _, nb = ncr_from(T, SB, ix)
            if na is not None and nb is not None: d.append(na - nb)
        lo, hi = np.percentile(d, [2.5, 97.5])
        rows.append(dict(dataset=ds, level=a.level, A=A, B=B, n_concepts=n, n_seeds=T.shape[1], b_T=round(bT, 4),
                         reference_resolved_per_seed=";".join(map(str, T.sum(axis=0))),
                         ncr_A=round(ncr_a, 4), ncr_B=round(ncr_b, 4), diff=round(ncr_a - ncr_b, 4),
                         diff_lo=round(lo, 4), diff_hi=round(hi, 4), valid_draws=len(d),
                         both=both, A_only=a_only, B_only=b_only, neither=neither))
        r = rows[-1]
        print(f"{ds} L{a.level}  {A} - {B}: NCR {ncr_a:.3f} - {ncr_b:.3f} = {ncr_a-ncr_b:+.3f} [{lo:+.3f}, {hi:+.3f}]  "
              f"(b_T {bT:.3f}; seed-summed reference-resolved concepts: both {both}, {A} only {a_only}, {B} only {b_only}, neither {neither})")
    new = not os.path.exists(a.out)
    with open(a.out, "a", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        if new: w.writeheader()
        w.writerows(rows)
    print("appended", a.out)


if __name__ == "__main__":
    main()
