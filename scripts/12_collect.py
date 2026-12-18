#!/usr/bin/env python3
"""Collect every result from a runs/ tree into one compact bundle you can share or attach.

Reads (never the .npy/.npz):  survival_*.json, ceiling_*.json, predict_*.json, examples_*.csv,
resolutions.json, <model>/retrieval_*.json, <model>/meta.json, and report/*.
Writes:
  <out>/results.json   — one compact record per (dataset, student): kept by bucket/level, normalised,
                         CIs, NMI, taxonomic F, predictor AUCs, retrieval per bucket, teacher resolution
  <out>/results.md     — the same as readable tables, one per dataset
  <out>/kept_results.zip — the raw small files + results.json/.md + report/ (figures, summaries)

    python scripts/12_collect.py --runs /content/drive/MyDrive/kept_runs/runs --report report --out results
"""
import argparse, csv, glob, json, os, zipfile
from collections import defaultdict
import numpy as np


def bootstrap_ci(outcomes, n=1000, seed=0):
    o = np.asarray(outcomes)
    if len(o) == 0:
        return None
    rng = np.random.default_rng(seed)
    bs = [o[rng.integers(0, len(o), len(o))].mean() for _ in range(n)]
    return [round(float(np.percentile(bs, 2.5)), 3), round(float(np.percentile(bs, 97.5)), 3)]


def bucketize(sizes, q=(0.2, 0.6)):
    vals = np.array(sorted(sizes.values()))
    lo, hi = np.quantile(vals, q[0]), np.quantile(vals, q[1])
    return {k: ("tail" if s <= lo else "torso" if s <= hi else "head") for k, s in sizes.items()}


def summarize_survival(path, ceiling):
    d = json.load(open(path))
    seeds = list(d["seeds"])
    corpus_levels = sorted({int(k) for s in seeds for k in d["seeds"][s]["teacher"]["levels"]})
    rec = {"teacher": d["teacher"], "student": d["student"], "tau": d.get("tau"), "match": d.get("match", "best"),
           "n_seeds": len(seeds), "levels": {}}
    for lvl in corpus_levels:
        L = str(lvl)
        t_nodes_all = sum(len(d["seeds"][s]["teacher"]["levels"][L]["nodes"]) for s in seeds)
        t_res_all = sum(sum(1 for r in d["seeds"][s]["teacher"]["levels"][L]["nodes"].values() if r["survived"]) for s in seeds)
        per_bucket = defaultdict(list)
        allo = []
        for s in seeds:
            tn = d["seeds"][s]["teacher"]["levels"][L]["nodes"]; sn = d["seeds"][s]["student"]["levels"][L]["nodes"]
            sizes = {k: v["size"] for k, v in tn.items() if v["survived"]}
            if len(sizes) < 3:
                continue
            bk = bucketize(sizes)
            for k in sizes:
                o = int(sn[k]["survived"]); per_bucket[bk[k]].append(o); allo.append(o)
        lv = {"n_nodes": t_nodes_all // len(seeds), "teacher_resolution": round(t_res_all / max(t_nodes_all, 1), 3),
              "kept_all": round(float(np.mean(allo)), 3) if allo else None,
              "kept_all_ci": bootstrap_ci(allo), "n_resolved_per_seed": len(allo) // len(seeds)}
        for b in ("head", "torso", "tail"):
            o = per_bucket.get(b, [])
            c = (ceiling or {}).get("levels", {}).get(L, {}).get(b)
            lv[f"kept_{b}"] = round(float(np.mean(o)), 3) if len(o) >= 20 * len(seeds) else None
            lv[f"kept_{b}_ci"] = bootstrap_ci(o) if len(o) >= 20 * len(seeds) else None
            lv[f"kept_{b}_norm"] = round(lv[f"kept_{b}"] / c, 3) if (lv[f"kept_{b}"] is not None and c) else None
            lv[f"ceiling_{b}"] = round(c, 3) if c else None
        lv["nmi_vs_gt_student"] = round(float(np.mean([d["seeds"][s]["student"]["nmi_vs_gt"].get(L, {}).get("nmi", np.nan) for s in seeds])), 3)
        rec["levels"][lvl] = lv
    rec["taxonomic_f_teacher"] = round(float(np.mean([d["seeds"][s]["teacher"]["taxonomic"]["f"] for s in seeds])), 3)
    rec["taxonomic_f_student"] = round(float(np.mean([d["seeds"][s]["student"]["taxonomic"]["f"] for s in seeds])), 3)
    agr = d["seeds"][seeds[0]]["agreement"]
    rec["nmi_vs_teacher_by_level"] = {k: round(float(np.mean([d["seeds"][s]["agreement"][k]["nmi"] for s in seeds])), 3) for k in agr}
    return rec


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", required=True)
    ap.add_argument("--report", default=None, help="report/ folder with figures and summaries (optional)")
    ap.add_argument("--out", default="results")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)

    results, small_files = {}, []
    for ds_dir in sorted(glob.glob(os.path.join(args.runs, "*"))):
        if not os.path.isdir(ds_dir) or not os.path.exists(os.path.join(ds_dir, "corpus.json")):
            continue
        ds = os.path.basename(ds_dir)
        corpus = json.load(open(os.path.join(ds_dir, "corpus.json")))
        entry = {"level_names": corpus["level_names"], "n_items": len(corpus["items"]), "students": {}, "ceilings": {}, "retrieval": {}}
        for cp in glob.glob(os.path.join(ds_dir, "ceiling_*.json")):
            entry["ceilings"][os.path.basename(cp)[8:-5]] = json.load(open(cp)); small_files.append(cp)
        for sp in sorted(glob.glob(os.path.join(ds_dir, "survival_*.json"))):
            small_files.append(sp)
            name = os.path.basename(sp)[9:-5]
            d = json.load(open(sp))
            suffix = "" if d.get("match", "best") == "best" else "_" + d["match"]
            ceil = entry["ceilings"].get(d["teacher"] + suffix) or entry["ceilings"].get(d["teacher"])
            entry["students"][name] = summarize_survival(sp, ceil)
        for pp in glob.glob(os.path.join(ds_dir, "predict_*.json")):
            small_files.append(pp)
            p = json.load(open(pp)); nm = os.path.basename(pp)[8:-5]
            stu = nm.rsplit("_L", 1)[0] if "_L" in nm else nm
            if stu in entry["students"]:
                entry["students"][stu].setdefault("predict", {})[str(p.get("level", "?"))] = {
                    "n": p.get("n"), "auc_all": round(float(np.mean(p["auc_all"])), 3),
                    "auc_size": round(float(np.mean(p["auc_size"])), 3),
                    "auc_geometry": round(float(np.mean(p["auc_geometry"])), 3) if "auc_geometry" in p else None,
                    "coef": dict(zip(p["features"], [round(c, 2) for c in p["coef"]]))}
        for rp in glob.glob(os.path.join(ds_dir, "*", "retrieval_*.json")):
            small_files.append(rp)
            model = os.path.basename(os.path.dirname(rp)); r = json.load(open(rp))
            entry["retrieval"].setdefault(model, {})[os.path.basename(rp)[10:-5]] = {"overall": r["overall"], "by_bucket": r["by_bucket"]}
        for ep in glob.glob(os.path.join(ds_dir, "examples_*.csv")):
            small_files.append(ep)
            with open(ep) as f:
                rows = list(csv.DictReader(f))
            n_st = max(int(x["n_students_lost"]) for x in rows) if rows else 0
            entry.setdefault("examples", {})[os.path.basename(ep)[9:-4]] = {
                "n": len(rows),
                "lost_by_all": [(r["name"], int(r["size"]), float(r["separation"])) for r in rows if int(r["n_students_lost"]) == n_st][:25],
                "kept_by_all": [(r["name"], int(r["size"]), float(r["separation"]))
                                for r in sorted(rows, key=lambda x: -float(x["separation"])) if int(r["n_students_lost"]) == 0][:25]}
        for mp in glob.glob(os.path.join(ds_dir, "*", "meta.json")):
            small_files.append(mp)
        rp = os.path.join(ds_dir, "resolutions.json")
        if os.path.exists(rp):
            small_files.append(rp)
        results[ds] = entry

    json.dump(results, open(os.path.join(args.out, "results.json"), "w"), indent=1)

    # markdown tables
    lines = []
    for ds, e in results.items():
        lines.append(f"\n## {ds}  ({e['n_items']} items; levels: {', '.join(e['level_names'])})\n")
        for stu, rec in e["students"].items():
            lines.append(f"\n**{rec['teacher']} → {stu}**  (tau={rec['tau']}, match={rec['match']}; taxF teacher {rec['taxonomic_f_teacher']} / student {rec['taxonomic_f_student']})\n")
            lines.append("| level | nodes | teacher res. | kept all (CI) | head [norm] | torso [norm] | tail [norm] |")
            lines.append("|---|---|---|---|---|---|---|")
            for lvl, lv in rec["levels"].items():
                def cell(b):
                    v = lv.get(f"kept_{b}")
                    if v is None: return "-"
                    n = lv.get(f"kept_{b}_norm"); ci = lv.get(f"kept_{b}_ci")
                    return f"{v:.3f}" + (f" [{n:.2f}]" if n else "") + (f" ({ci[0]:.2f}-{ci[1]:.2f})" if ci else "")
                ka = f"{lv['kept_all']:.3f}" + (f" ({lv['kept_all_ci'][0]:.2f}-{lv['kept_all_ci'][1]:.2f})" if lv.get("kept_all_ci") else "") if lv.get("kept_all") is not None else "-"
                lines.append(f"| {lvl} {e['level_names'][int(lvl)] if int(lvl) < len(e['level_names']) else ''} | {lv['n_nodes']} | {lv['teacher_resolution']:.3f} | {ka} | {cell('head')} | {cell('torso')} | {cell('tail')} |")
            if rec.get("predict"):
                for L, p in rec["predict"].items():
                    lines.append(f"\npredictor L{L}: n={p['n']}, AUC all {p['auc_all']}, size {p['auc_size']}, geometry {p['auc_geometry']}; coef {p['coef']}")
        if e["retrieval"]:
            lines.append("\n| model | mode/level | R@10 | head | torso | tail |\n|---|---|---|---|---|---|")
            for model, modes in e["retrieval"].items():
                for mode, r in modes.items():
                    bb = r["by_bucket"]; k = max(int(x) for x in r["overall"])
                    f = lambda v: f"{v:.3f}" if v is not None else "-"
                    lines.append(f"| {model} | {mode} | {r['overall'][str(k)]:.3f} | {f(bb.get(f'R@{k}_head'))} | {f(bb.get(f'R@{k}_torso'))} | {f(bb.get(f'R@{k}_tail'))} |")
    open(os.path.join(args.out, "results.md"), "w").write("# KEPT results\n" + "\n".join(lines) + "\n")

    with zipfile.ZipFile(os.path.join(args.out, "kept_results.zip"), "w", zipfile.ZIP_DEFLATED) as z:
        z.write(os.path.join(args.out, "results.json"), "results.json")
        z.write(os.path.join(args.out, "results.md"), "results.md")
        for fp in small_files:
            z.write(fp, os.path.relpath(fp, os.path.dirname(args.runs.rstrip("/"))))
        if args.report and os.path.isdir(args.report):
            for fp in glob.glob(os.path.join(args.report, "*")):
                z.write(fp, os.path.join("report", os.path.basename(fp)))
    size = os.path.getsize(os.path.join(args.out, "kept_results.zip")) / 1e6
    print(f"{len(results)} datasets, {sum(len(e['students']) for e in results.values())} student records")
    print(f"wrote {args.out}/results.json, results.md, kept_results.zip ({size:.1f} MB)")


if __name__ == "__main__":
    main()
