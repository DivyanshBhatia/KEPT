#!/usr/bin/env python
"""Regenerate every clustering-noise ceiling under the ORDERED-pair definition (07_controls.py after the fix).

Walks run directories, reads each survival_*.json to find the (teacher, tau, match, suffix) combinations that were
audited, and re-runs `07_controls.py --ceiling` once per combination, overwriting ceiling_<teacher><suffix>.json.
Nothing else is touched: no embeddings, partitions or survival files are recomputed.

    python scripts/26_receiling.py --runs runs --min_nodes 10
"""
import argparse, glob, json, os, subprocess, sys

HERE = os.path.dirname(os.path.abspath(__file__))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", default="runs")
    ap.add_argument("--min_nodes", type=int, default=10)
    ap.add_argument("--dry", action="store_true")
    args = ap.parse_args()
    combos = {}
    for sp in sorted(glob.glob(os.path.join(args.runs, "*", "survival_*.json"))):
        run = os.path.dirname(sp)
        d = json.load(open(sp))
        stem = os.path.basename(sp)[len("survival_"):-len(".json")]
        student = d["student"]
        suffix = stem[len(student):] if stem.startswith(student) else ""
        key = (run, d["teacher"], float(d.get("tau", 0.5)), d.get("match", "best"), suffix, tuple(d["seeds"]))
        combos.setdefault(key, []).append(student)
    print(f"{len(combos)} (run, teacher, tau, match, suffix) combinations")
    for (run, teacher, tau, match, suffix, seeds), students in combos.items():
        cmd = [sys.executable, os.path.join(HERE, "07_controls.py"), "--run", run, "--teacher", teacher, "--ceiling",
               "--tau", str(tau), "--match", match, "--min_nodes", str(args.min_nodes), "--seeds", *seeds]
        if suffix:
            cmd += ["--suffix", suffix]
        print(f"\n## {run}  teacher={teacher}  tau={tau}  match={match}  suffix='{suffix}'  (students: {', '.join(students)})")
        if args.dry:
            continue
        r = subprocess.run(cmd, capture_output=True, text=True)
        print(r.stdout.strip()[-600:])
        if r.returncode != 0:
            print("!! failed:", r.stderr.strip()[-600:])


if __name__ == "__main__":
    main()
