#!/usr/bin/env python
"""Check that every audited student was clustered at exactly the reference's stored resolutions.

For each runs/<dir>/survival_*.json, loads the reference's and the student's induced_seed<s>.npz for every seed
and compares the stored `resolutions` arrays (and subsets).  Runs whose meta says match='each' are skipped: there
the student is bisected on its own graph by design.  Also reports reference models whose meta.json
`resolutions_used` disagrees with the array stored in their own npz (a sign that a later 03_cluster run rewrote
the meta without recomputing the partitions).

    python scripts/28_check_resolutions.py --runs runs            # report only
    python scripts/28_check_resolutions.py --runs runs --fix-cmds # also print the 03_cluster/04_survival lines that repair each mismatch
"""
import argparse, glob, json, os
import numpy as np


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", default="runs")
    ap.add_argument("--fix-cmds", action="store_true")
    args = ap.parse_args()
    n_ok = n_bad = n_skip = 0
    fixes = []
    variants, run_taus = {}, {}      # (run, student) -> [(suffix, tau, match)], run -> taus seen
    for sp in glob.glob(os.path.join(args.runs, "*", "survival_*.json")):
        d = json.load(open(sp)); run = os.path.dirname(sp)
        stem = os.path.basename(sp)[len("survival_"):-len(".json")]
        suffix = stem[len(d["student"]):] if stem.startswith(d["student"]) else ""
        variants.setdefault((run, d["student"]), []).append((suffix, d.get("tau"), d.get("match", "best")))
        if d.get("tau") is not None:
            run_taus.setdefault(run, []).append(float(d["tau"]))
    done = set()
    precision_only = []
    for sp in sorted(glob.glob(os.path.join(args.runs, "*", "survival_*.json"))):
        run = os.path.dirname(sp)
        d = json.load(open(sp))
        T, S, seeds = d["teacher"], d["student"], d["seeds"]
        meta_s = os.path.join(run, S, "meta.json")
        ms = json.load(open(meta_s)) if os.path.exists(meta_s) else {}
        res_json = os.path.join(run, "resolutions.json")
        rj = json.load(open(res_json)) if os.path.exists(res_json) else {}
        if ms.get("match") == "each" or run.endswith("_matched") or ms.get("algo") in ("kmeans", "agglo") or rj.get("algo") in ("kmeans", "agglo") or run.endswith("_kmeans") or run.endswith("_agglo"):
            n_skip += 1
            continue
        if (run, T, S) in done:          # one student dir is shared by its tau/match sweep files; check it once
            continue
        done.add((run, T, S))
        bad = []
        for s in seeds:
            tp, spz = os.path.join(run, T, f"induced_seed{s}.npz"), os.path.join(run, S, f"induced_seed{s}.npz")
            if not (os.path.exists(tp) and os.path.exists(spz)):
                bad.append(f"seed{s}: missing npz ({'T' if not os.path.exists(tp) else 'S'})")
                continue
            t, u = np.load(tp), np.load(spz)
            rt, ru = np.asarray(t["resolutions"], float), np.asarray(u["resolutions"], float)
            if rt.shape != ru.shape or not np.allclose(rt, ru, rtol=1e-6, atol=0, equal_nan=True):
                bad.append(f"seed{s}: T res {np.round(rt, 4).tolist()} vs S res {np.round(ru, 4).tolist()}")
            elif not np.array_equal(rt, ru, equal_nan=True):
                precision_only.append(f"{sp} seed{s}: same resolutions at different float precision (max rel diff {np.nanmax(np.abs(rt - ru) / rt):.1e})")
            if not np.array_equal(t["subset"], u["subset"]):
                bad.append(f"seed{s}: subsets differ")
        if bad:
            n_bad += 1
            print(f"MISMATCH {sp}  teacher={T}")
            for b in bad:
                print("    " + b)
            k = ms.get("k", rj.get("k", "?"))
            fixes.append((run, T, S, k, seeds))
        else:
            n_ok += 1
    # reference meta vs reference npz
    for mp in sorted(glob.glob(os.path.join(args.runs, "*", "*", "meta.json"))):
        m = json.load(open(mp))
        npz = os.path.join(os.path.dirname(mp), "induced_seed0.npz")
        if "resolutions_used" in m and os.path.exists(npz):
            r = np.asarray(np.load(npz)["resolutions"], float)
            if r.shape != (len(m["resolutions_used"]),) or not np.allclose(r, m["resolutions_used"], rtol=1e-9, atol=0, equal_nan=True):
                print(f"META/NPZ DISAGREE {os.path.dirname(mp)}: meta {np.round(m['resolutions_used'], 4).tolist()} vs npz {np.round(r, 4).tolist()}")
    for line in precision_only:
        print("PRECISION-ONLY " + line)
    print(f"\n{n_ok} student files share the reference's stored resolutions, {n_bad} do not, {n_skip} skipped (match=each or k-means)")
    if args.fix_cmds and fixes:
        print("\n# repair: recluster the student only (the reference's partitions are reused and its stored resolutions enforced):")
        for run, T, S, k, seeds in fixes:
            sd = " ".join(str(s) for s in seeds)
            vs = sorted(set(variants.get((run, S), [])))
            print(f"rm -f {run}/{S}/induced_seed*.npz " + " ".join(f"{run}/survival_{S}{suf}.json" for suf, _, _ in vs))
            print(f"KEPT_TEACHER={T} python scripts/03_cluster.py --run {run} --models {T} {S} --seeds {sd} --match_gt --coarse leiden --k {k}")
            for suf, tau, match in vs:          # re-score every tau/match variant that existed for this student
                if tau is None:                 # older survival files did not record tau: use the run's usual one
                    ts = run_taus.get(run, []); tau = max(set(ts), key=ts.count) if ts else "?"
                sfx = f" --suffix {suf}" if suf else ""
                print(f"KEPT_TEACHER={T} python scripts/04_survival.py --run {run} --students {S} --seeds {sd} --tau {tau} --match {match}{sfx}")


if __name__ == "__main__":
    main()
