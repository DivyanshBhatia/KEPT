#!/usr/bin/env python3
"""Run the full KEPT pipeline for one teacher family on one dataset, in order:
embed → PCA control → cluster (match_gt, leiden) → ceiling → survival → levels (+CI) → predict → retrieval.
Steps that already exist on disk are skipped by the underlying scripts (embeddings, cluster files).

    python scripts/run_family.py --config configs/stanford_cars.yaml --run runs/stanford_cars \\
        --teacher openclip_vitl14_dfn2b --students mobileclip2_s3 mobileclip2_s4 mobileclip2_l14 \\
        --k 8 --tau 0.5 --min_nodes 10 --level 3 [--no_pca] [--extra_rows mobileclip2_s0 mobileclip2_s2 mobileclip2_b]

--extra_rows: already-audited students to include in the 08_levels table for side-by-side reading.
--no_pca: skip the PCA pseudo-student (use when teacher and students share the same width, e.g. LAION B/32).
"""
import argparse, os, subprocess, sys

HERE = os.path.dirname(os.path.abspath(__file__))


def run(cmd):
    print("\n$ " + " ".join(cmd), flush=True)
    r = subprocess.run([sys.executable] + cmd)
    if r.returncode != 0:
        print(f"!! step failed (exit {r.returncode}); continuing with the next step", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--run", required=True)
    ap.add_argument("--teacher", required=True)
    ap.add_argument("--students", nargs="+", required=True)
    ap.add_argument("--k", type=int, required=True)
    ap.add_argument("--tau", type=float, required=True)
    ap.add_argument("--min_nodes", type=int, default=10)
    ap.add_argument("--level", type=int, default=-1, help="leaf level for predict/retrieval (-1 = deepest)")
    ap.add_argument("--pca_dim", type=int, default=512)
    ap.add_argument("--no_pca", action="store_true")
    ap.add_argument("--extra_rows", nargs="*", default=[])
    ap.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2])
    ap.add_argument("--skip_predict", action="store_true")
    args = ap.parse_args()

    S = lambda name: os.path.join(HERE, name)
    seeds = [str(s) for s in args.seeds]
    T, st = args.teacher, args.students
    pca = [] if args.no_pca else [f"{T}_pca{args.pca_dim}"]
    lvl = [] if args.level < 0 else ["--level", str(args.level)]

    run([S("01_embed.py"), "--config", args.config, "--models", T] + st)
    if not args.no_pca:
        run([S("07_controls.py"), "--run", args.run, "--teacher", T, "--pca", str(args.pca_dim)])
    run([S("03_cluster.py"), "--run", args.run, "--models", T] + st + pca +
        ["--k", str(args.k), "--match_gt", "--coarse", "leiden", "--seeds"] + seeds)
    run([S("07_controls.py"), "--run", args.run, "--teacher", T, "--ceiling", "--tau", str(args.tau),
         "--min_nodes", str(args.min_nodes), "--seeds"] + seeds)
    run([S("04_survival.py"), "--run", args.run, "--students"] + st + pca + ["--tau", str(args.tau), "--seeds"] + seeds)
    run([S("08_levels.py"), "--run", args.run, "--students"] + args.extra_rows + st + pca +
        ["--bootstrap", "1000", "--min_nodes", str(args.min_nodes)])
    if not args.skip_predict:
        run([S("05_predict.py"), "--run", args.run, "--students"] + st + lvl)
    run([S("02_retrieval.py"), "--run", args.run, "--models", T] + st + pca + ["--mode", "image"] + lvl)


if __name__ == "__main__":
    main()
