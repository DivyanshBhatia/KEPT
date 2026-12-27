#!/usr/bin/env python
"""37_paired_ncr.py — paired concept-bootstrap intervals for NCR differences between two students audited against the
same reference (e.g. DeiT distilled minus non-distilled twin, or token-mean minus class-token readout).

For each seed the reference-resolved concepts form the common population; CRR_X = share of those concepts the student
X resolves.  A bootstrap draw resamples the reference-resolved concepts (same draw for both students, per seed),
recomputes CRR for both, averages over seeds and divides by the ordered ceiling b_T, giving NCR_A - NCR_B.
1,000 draws, seed 20261224, percentile 2.5/97.5.  b_T is taken from a validator CSV (column baseline_ordered) when
given, else from --b_T.  Also reports McNemar-style counts: concepts resolved by A only / B only / both / neither.
Usage:
  python scripts/37_paired_ncr.py --run runs_deit/imagenetv2 --level 4 --validated report/deit/deit_validated.csv \
      --pairs deit_base_dist:deit_base deit_small_dist:deit_small deit_tiny_dist:deit_tiny --out report/deit/paired_ncr.csv
"""
import argparse, csv, json, os
import numpy as np


def flags(surv, level):
    """per seed: (set of reference-resolved keys, set of student-resolved keys)"""
    out = {}
    for sd, d in surv["seeds"].items():
        t = {k for k, v in d["teacher"]["levels"].get(str(level), {}).get("nodes", {}).items() if v["survived"]}
        s = {k for k, v in d["student"]["levels"].get(str(level), {}).get("nodes", {}).items() if v["survived"]}
        out[sd] = (t, s)
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", required=True); ap.add_argument("--level", type=int, required=True)
    ap.add_argument("--pairs", nargs="+", required=True, help="A:B student name pairs; reports NCR_A - NCR_B")
    ap.add_argument("--validated", default=None, help="validator CSV with baseline_ordered per dataset/level")
    ap.add_argument("--b_T", type=float, default=None); ap.add_argument("--draws", type=int, default=1000)
    ap.add_argument("--seed", type=int, default=20261224); ap.add_argument("--out", required=True)
    a = ap.parse_args()
    ds = os.path.basename(a.run.rstrip("/"))
    bT = a.b_T
    if a.validated:
        for r in csv.DictReader(open(a.validated)):
            if r["dataset"] == ds and int(r["level"]) == a.level:
                bT = float(r["baseline_ordered"]); break
    assert bT is not None, "give --validated or --b_T"
    rows = []
    for pair in a.pairs:
        A, B = pair.split(":")
        fa = flags(json.load(open(os.path.join(a.run, f"survival_{A}.json"))), a.level)
        fb = flags(json.load(open(os.path.join(a.run, f"survival_{B}.json"))), a.level)
        seeds = sorted(set(fa) & set(fb))
        per_seed = []
        for sd in seeds:
            ta, sa = fa[sd]; tb, sb = fb[sd]
            assert ta == tb, f"reference-resolved sets differ between {A} and {B} at seed {sd}"
            keys = sorted(ta)
            xa = np.array([k in sa for k in keys]); xb = np.array([k in sb for k in keys])
            per_seed.append((xa, xb))
        n = [len(x[0]) for x in per_seed]
        crr_a = np.mean([x[0].mean() for x in per_seed]); crr_b = np.mean([x[1].mean() for x in per_seed])
        both = sum(int((x[0] & x[1]).sum()) for x in per_seed); a_only = sum(int((x[0] & ~x[1]).sum()) for x in per_seed)
        b_only = sum(int((~x[0] & x[1]).sum()) for x in per_seed); neither = sum(int((~x[0] & ~x[1]).sum()) for x in per_seed)
        rng = np.random.default_rng(a.seed); d = []
        for _ in range(a.draws):
            da = []; db = []
            for xa, xb in per_seed:
                idx = rng.integers(0, len(xa), len(xa)); da.append(xa[idx].mean()); db.append(xb[idx].mean())
            d.append((np.mean(da) - np.mean(db)) / bT)
        lo, hi = np.percentile(d, [2.5, 97.5])
        rows.append(dict(dataset=ds, level=a.level, A=A, B=B, b_T=round(bT, 4), n_ref_resolved_per_seed=";".join(map(str, n)),
                         ncr_A=round(crr_a / bT, 4), ncr_B=round(crr_b / bT, 4), diff=round((crr_a - crr_b) / bT, 4),
                         diff_lo=round(lo, 4), diff_hi=round(hi, 4), draws=a.draws,
                         both=both, A_only=a_only, B_only=b_only, neither=neither))
        r = rows[-1]
        print(f"{ds} L{a.level}  {A} - {B}: NCR {r['ncr_A']:.3f} - {r['ncr_B']:.3f} = {r['diff']:+.3f} [{lo:+.3f}, {hi:+.3f}]  "
              f"(seed-summed concepts: both {both}, {A} only {a_only}, {B} only {b_only}, neither {neither})")
    new = not os.path.exists(a.out)
    with open(a.out, "a", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        if new: w.writeheader()
        w.writerows(rows)
    print("appended", a.out)


if __name__ == "__main__":
    main()
