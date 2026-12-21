#!/usr/bin/env python3
"""Concept-level agreement between two teachers on what a student loses.

Reads survival_<student>.json from two run dirs (e.g. runs/inat2021_birds and runs/inat2021_birds_t39b), takes
seed-majority resolved sets for teacher and student in each, and reports per student at the given level:
  res_A, res_B, overlap of the two teachers' resolved sets (Jaccard),
  among concepts BOTH teachers resolve: lost under A, lost under B, both, Jaccard(lost_A, lost_B),
  P(lost_B | lost_A) and the agreement expected by chance at the same lost rates.

    python scripts/23_teacher_agreement.py --run_a runs/inat2021_birds --run_b runs/inat2021_birds_t39b \
        --students mobileclip2_s0 mobileclip2_s2 mobileclip2_b mobileclip2_l14 --level 7
"""
import argparse, csv, json, os


def majority_sets(path, level):
    d = json.load(open(path)); votes_t, votes_s, n = {}, {}, 0
    for sd in d["seeds"].values():
        n += 1
        for k, v in sd["teacher"]["levels"].get(str(level), {}).get("nodes", {}).items(): votes_t[k] = votes_t.get(k, 0) + int(v["survived"])
        for k, v in sd["student"]["levels"].get(str(level), {}).get("nodes", {}).items(): votes_s[k] = votes_s.get(k, 0) + int(v["survived"])
    T = {k for k, c in votes_t.items() if c * 2 > n}; S = {k for k, c in votes_s.items() if c * 2 > n}
    return T, S, set(votes_t)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run_a", required=True); ap.add_argument("--run_b", required=True)
    ap.add_argument("--students", nargs="+", required=True); ap.add_argument("--level", type=int, required=True)
    ap.add_argument("--out", default="report")
    args = ap.parse_args()
    rows = []
    print(f"{'student':20s} {'res_A':>6s} {'res_B':>6s} {'J(TA,TB)':>8s} {'both':>5s} {'lostA':>6s} {'lostB':>6s} {'bothL':>6s} {'J(lost)':>8s} {'P(lB|lA)':>8s} {'chance':>7s}")
    for s in args.students:
        pa = os.path.join(args.run_a, f"survival_{s}.json"); pb = os.path.join(args.run_b, f"survival_{s}.json")
        if not (os.path.exists(pa) and os.path.exists(pb)):
            print(f"{s}: missing survival file"); continue
        TA, SA, allA = majority_sets(pa, args.level); TB, SB, allB = majority_sets(pb, args.level)
        both = TA & TB
        lostA = {c for c in both if c not in SA}; lostB = {c for c in both if c not in SB}
        jt = len(TA & TB) / max(len(TA | TB), 1)
        jl = len(lostA & lostB) / max(len(lostA | lostB), 1)
        p = len(lostA & lostB) / max(len(lostA), 1)
        chance = len(lostB) / max(len(both), 1)
        rows.append(dict(student=s, level=args.level, n_nodes=len(allA), res_A=len(TA) / len(allA), res_B=len(TB) / len(allB),
                         jaccard_teachers=jt, both_resolved=len(both), lost_A=len(lostA), lost_B=len(lostB), lost_both=len(lostA & lostB),
                         jaccard_lost=jl, p_lostB_given_lostA=p, chance=chance))
        print(f"{s:20s} {len(TA)/len(allA):6.3f} {len(TB)/len(allB):6.3f} {jt:8.2f} {len(both):5d} {len(lostA):6d} {len(lostB):6d} {len(lostA & lostB):6d} {jl:8.2f} {p:8.2f} {chance:7.2f}")
    ds = os.path.basename(args.run_a.rstrip("/"))
    os.makedirs(args.out, exist_ok=True); p = os.path.join(args.out, f"teacher_agreement_{ds}.csv")
    with open(p, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys())); w.writeheader(); w.writerows(rows)
    print("wrote", p)


if __name__ == "__main__":
    main()
