#!/usr/bin/env python
"""Write the validator manifest (source, reference, student, tau, match) from the survival files actually on disk.

Every runs/<dir>/survival_*.json becomes one row, with teacher / tau / match read from the file itself, so the
manifest can never fall out of step with what was audited.  Optionally merges an existing manifest (rows are
kept for files that still exist; new files are appended; rows whose file is gone are reported and dropped).

    python scripts/27_manifest.py --runs runs --out KEPT_receiling_manifest.csv [--merge old_manifest.csv]
"""
import argparse, csv, glob, json, os


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", default="runs")
    ap.add_argument("--out", default="KEPT_receiling_manifest.csv")
    ap.add_argument("--merge", default=None, help="existing manifest; its rows are checked against disk and kept")
    args = ap.parse_args()
    rows = {}
    for sp in sorted(glob.glob(os.path.join(args.runs, "*", "survival_*.json"))):
        d = json.load(open(sp))
        stem = os.path.basename(sp)[len("survival_"):-len(".json")]
        rows[sp] = {"source": sp, "reference": d["teacher"], "student": d["student"],
                    "tau": f"{float(d.get('tau', 0.5)):g}", "match": d.get("match", "best")}
    new, gone, changed = set(rows), [], []
    if args.merge and os.path.exists(args.merge):
        for r in csv.DictReader(open(args.merge)):
            src = r["source"]
            if src not in rows:
                gone.append(src)
                continue
            new.discard(src)
            mine = rows[src]
            if (r["reference"], r["student"], f"{float(r['tau']):g}", r["match"]) != (mine["reference"], mine["student"], mine["tau"], mine["match"]):
                changed.append((src, dict(r), mine))
    with open(args.out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["source", "reference", "student", "tau", "match"])
        w.writeheader()
        for src in sorted(rows):
            w.writerow(rows[src])
    print(f"wrote {args.out}: {len(rows)} rows from {len({os.path.dirname(s) for s in rows})} run directories")
    if args.merge:
        print(f"  {len(rows) - len(new)} rows carried over from {args.merge}, {len(new)} new, {len(gone)} in old manifest but not on disk")
        for s in sorted(new):
            print("  + " + s)
        for s in gone:
            print("  - " + s)
        for src, old, mine in changed:
            print(f"  ! {src}: manifest said {old['reference']},{old['tau']},{old['match']} but file says {mine['reference']},{mine['tau']},{mine['match']}")


if __name__ == "__main__":
    main()
