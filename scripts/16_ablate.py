#!/usr/bin/env python3
"""Robustness sweep for one run: survival threshold τ × matching rule, and optionally the clustering
algorithm (Leiden vs k-means) and the kNN graph size k. Prints ONE table of teacher-relative kept (÷ ceiling)
per student per setting, and writes report/ablation_<dataset>.csv.

    python scripts/16_ablate.py --run runs/imagenetv2 --config configs/imagenetv2.yaml \\
        --teacher openclip_vitl14_dfn2b --students mobileclip2_s0 mobileclip2_s2 mobileclip2_b \\
        --taus 0.3 0.5 0.7 --matches best union --ks 8 15 --kmeans --level 4 --min_nodes 10

τ/match sweeps reuse the existing cluster files (CPU, seconds). --ks and --kmeans re-cluster the teacher and the
listed students into variant run dirs (runs/<ds>_k<k>, runs/<ds>_kmeans) via make_variant, then audit there.
"""
import argparse, csv, json, os, subprocess, sys

HERE = os.path.dirname(os.path.abspath(__file__))


def sh(cmd, quiet=True):
    r = subprocess.run([sys.executable] + cmd, capture_output=quiet, text=True)
    if r.returncode != 0:
        print("!! failed:", " ".join(os.path.basename(c) for c in cmd), "\n", (r.stderr or "")[-3000:])
        raise SystemExit(f"16_ablate: {os.path.basename(cmd[0])} failed; fix the error above and re-run (no CSV written)")
    return r


def kept_at(run, student, suffix, level, seeds=(0, 1, 2)):
    """teacher-relative kept at a level, averaged over seeds, from survival_<student><suffix>.json; and the ceiling."""
    p = os.path.join(run, f"survival_{student}{suffix}.json")
    if not os.path.exists(p):
        return None, None
    d = json.load(open(p))
    vals = []
    for s in d["seeds"]:
        rel = d["seeds"][s]["teacher_relative"].get(str(level), {})
        tot = sum(v["teacher_resolved"] for v in rel.values()); kept = sum(v["student_kept"] for v in rel.values())
        if tot:
            vals.append(kept / tot)
    cp = os.path.join(run, f"ceiling_{d['teacher']}{suffix}.json")
    ceil = None
    if os.path.exists(cp):
        c = json.load(open(cp)).get("levels", {}).get(str(level), {})
        ceil = c.get("all")
    return (sum(vals) / len(vals) if vals else None), ceil


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--config", required=True)
    ap.add_argument("--teacher", required=True)
    ap.add_argument("--students", nargs="+", required=True)
    ap.add_argument("--taus", nargs="+", type=float, default=[0.3, 0.5, 0.7])
    ap.add_argument("--matches", nargs="+", default=["best", "union"])
    ap.add_argument("--ks", nargs="*", type=int, default=[], help="extra kNN sizes to re-cluster with (variant run dirs)")
    ap.add_argument("--kmeans", action="store_true", help="also re-cluster with k-means (variant run dir)")
    ap.add_argument("--base_k", type=int, default=8, help="k used for the existing run (for labelling)")
    ap.add_argument("--level", type=int, required=True)
    ap.add_argument("--min_nodes", type=int, default=10)
    ap.add_argument("--base_tau", type=float, default=None, help="τ of the existing run (defaults to taus[1] or taus[0])")
    ap.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2])
    ap.add_argument("--out", default="report")
    args = ap.parse_args()
    seeds = [str(x) for x in args.seeds]

    S = lambda n: os.path.join(HERE, n)
    ds = os.path.basename(args.run.rstrip("/"))
    base_tau = args.base_tau if args.base_tau is not None else (args.taus[1] if len(args.taus) > 1 else args.taus[0])
    rows = []

    # --- τ × match on the existing clustering ---------------------------------------------------
    for tau in args.taus:
        for match in args.matches:
            sfx = f"_tau{tau:g}_{match}"
            sh([S("07_controls.py"), "--run", args.run, "--teacher", args.teacher, "--ceiling", "--tau", str(tau),
                "--match", match, "--min_nodes", str(args.min_nodes), "--suffix", sfx, "--seeds"] + seeds)
            sh([S("04_survival.py"), "--run", args.run, "--students"] + args.students +
               ["--tau", str(tau), "--match", match, "--suffix", sfx, "--seeds"] + seeds)
            for st in args.students:
                kept, ceil = kept_at(args.run, st, sfx, args.level)
                rows.append({"dataset": ds, "setting": f"tau={tau:g}, match={match}, k={args.base_k}, leiden",
                             "student": st, "kept": kept, "ceiling": ceil,
                             "kept_norm": (kept / ceil) if (kept is not None and ceil) else None})

    # --- k and k-means variants: re-cluster into variant dirs -------------------------------------
    variants = [(f"{args.run}_k{k}", ["--k", str(k)]) for k in args.ks]
    if args.kmeans:
        variants.append((f"{args.run}_kmeans", ["--k", str(args.base_k), "--algo", "kmeans"]))
    for vrun, extra in variants:
        label = "k-means" if "kmeans" in vrun else f"k={extra[1]}"
        sh([S("make_variant.py"), "--src", args.run, "--dst", vrun, "--models", args.teacher] + args.students)
        sh([S("03_cluster.py"), "--run", vrun, "--models", args.teacher] + args.students + ["--match_gt", "--coarse", "leiden", "--seeds"] + seeds + extra, quiet=False)
        sfx = f"_tau{base_tau:g}_best"
        sh([S("07_controls.py"), "--run", vrun, "--teacher", args.teacher, "--ceiling", "--tau", str(base_tau),
            "--min_nodes", str(args.min_nodes), "--suffix", sfx, "--seeds"] + seeds)
        sh([S("04_survival.py"), "--run", vrun, "--students"] + args.students + ["--tau", str(base_tau), "--suffix", sfx, "--seeds"] + seeds)
        for st in args.students:
            kept, ceil = kept_at(vrun, st, sfx, args.level)
            rows.append({"dataset": ds, "setting": f"tau={base_tau:g}, match=best, {label}" + ("" if "kmeans" in vrun else ", leiden"),
                         "student": st, "kept": kept, "ceiling": ceil,
                         "kept_norm": (kept / ceil) if (kept is not None and ceil) else None})

    # --- table ----------------------------------------------------------------------------------
    settings = []
    for r in rows:
        if r["setting"] not in settings:
            settings.append(r["setting"])
    short = lambda s: s.replace("mobileclip2_", "MC2-").replace("mobileclip_", "MC-").replace("tinyclip_vit", "TC-").replace("scratch_", "scr-")
    print(f"\nteacher-relative kept ÷ ceiling at level {args.level}, {ds}   (raw kept in parentheses)")
    print(f"{'setting':44s}" + "".join(f"{short(s):>16s}" for s in args.students) + "   ceiling")
    for st_ in settings:
        line = f"{st_:44s}"
        ceil = None
        for s in args.students:
            r = next((x for x in rows if x["setting"] == st_ and x["student"] == s), None)
            if r and r["kept"] is not None:
                ceil = r["ceiling"]
                line += f"{(r['kept_norm'] if r['kept_norm'] else float('nan')):7.3f} ({r['kept']:.2f})"
            else:
                line += f"{'-':>16s}"
        print(line + f"   {ceil if ceil is None else round(ceil, 3)}")
    os.makedirs(args.out, exist_ok=True)
    with open(os.path.join(args.out, f"ablation_{ds}.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys())); w.writeheader(); w.writerows(rows)
    print(f"wrote {args.out}/ablation_{ds}.csv")


if __name__ == "__main__":
    main()
