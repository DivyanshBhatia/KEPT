#!/usr/bin/env python
"""36_splithalf.py — split-half audit / validation (reviewer risk: "no independently sampled audit and
validation corpora").

Per leaf concept, the images are split 50/50 with a fixed seed into an AUDIT half (A) and a VALIDATION half (B).
  prepare  : writes a new run directory runs_split/<ds> holding corpus.json and <model>/items.npy for half A only,
             plus split.json (A/B indices into the frozen run).  The ordinary pipeline (03_cluster, 07_controls
             --ceiling, 04_survival, 08_levels) is then run on that directory by splithalf.sh; the frozen runs/ tree
             is only read.
  evaluate : retention labels (seed majority) come from the half-A audit; per-concept Recall@1 / Recall@10 / AP@R
             are computed on half B ONLY (leave-one-out among B items), and a centroid classifier is fitted on the
             A items and scored on the B items.  The Table-3 regression of the paper (student-minus-reference
             Recall@1 on lost + reference Recall@1 + log support; 1,000 concept bootstraps, seed 20261224) is
             rerun on these held-out numbers, and the probe difference-in-differences is reported.
Outputs (report/split/):  consequence_split_<ds>.csv (per concept), probe_split_<ds>.csv, effects_split.csv (one
row per student; appended), and a printed summary.
"""
import argparse, csv, json, os, sys, importlib.util
from collections import defaultdict
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, ".."))
from audit import models  # noqa: E402

_spec = importlib.util.spec_from_file_location("export17", os.path.join(HERE, "17_export.py"))
export17 = importlib.util.module_from_spec(_spec); _spec.loader.exec_module(export17)
per_concept_retrieval = export17.per_concept_retrieval


def l2n(x):
    return x / np.maximum(np.linalg.norm(x, axis=1, keepdims=True), 1e-8)


def leaf_concepts(corpus, level):
    paths = [tuple(it["path"][: level + 1]) for it in corpus["items"]]
    keys = {}
    concept = np.array([keys.setdefault(p, len(keys)) for p in paths])
    names = {v: " > ".join(k) for k, v in keys.items()}
    return concept, names


# ----------------------------------------------------------------------------------------------------- prepare
def prepare(args):
    corpus = json.load(open(os.path.join(args.run, "corpus.json")))
    concept, names = leaf_concepts(corpus, args.level)
    rng = np.random.default_rng(args.seed)
    A = np.zeros(len(concept), bool)
    for c in np.unique(concept):
        idx = np.where(concept == c)[0]
        if len(idx) < 2 * args.min_half:        # too small to halve: keep whole concept in A (not evaluated on B)
            A[idx] = True; continue
        rng.shuffle(idx); A[idx[: (len(idx) + 1) // 2]] = True
    Ai = np.where(A)[0]; Bi = np.where(~A)[0]
    out = os.path.join(args.out, os.path.basename(args.run.rstrip("/")))
    os.makedirs(out, exist_ok=True)
    json.dump({"name": corpus["name"], "level_names": corpus["level_names"],
               "items": [corpus["items"][i] for i in Ai], "queries": []}, open(os.path.join(out, "corpus.json"), "w"))
    json.dump({"source_run": os.path.abspath(args.run), "level": args.level, "seed": args.seed,
               "A": Ai.tolist(), "B": Bi.tolist()}, open(os.path.join(out, "split.json"), "w"))
    for m in args.models:
        E = np.load(os.path.join(args.run, m, "items.npy"))
        assert E.shape[0] == len(concept), f"{m}: {E.shape[0]} embeddings vs {len(concept)} items"
        os.makedirs(os.path.join(out, m), exist_ok=True)
        np.save(os.path.join(out, m, "items.npy"), E[Ai])
        json.dump([corpus["items"][i]["id"] for i in Ai], open(os.path.join(out, m, "item_ids.json"), "w"))
    nB = np.bincount(concept[Bi], minlength=len(names))
    print(f"[{corpus['name']}] level {args.level}: {len(concept)} items -> A {len(Ai)} / B {len(Bi)}; "
          f"{(nB >= 2).sum()} of {len(names)} leaf concepts have >=2 B items; min B size {nB[nB > 0].min()}, max {nB.max()}")
    print("wrote", out)


# ----------------------------------------------------------------------------------------------------- evaluate
def majority_labels(surv, level):
    votes_t, votes_s, nseed = defaultdict(int), defaultdict(int), 0
    for sd in surv["seeds"].values():
        nseed += 1
        for key, v in sd["teacher"]["levels"].get(str(level), {}).get("nodes", {}).items(): votes_t[key] += int(v["survived"])
        for key, v in sd["student"]["levels"].get(str(level), {}).get("nodes", {}).items(): votes_s[key] += int(v["survived"])
    tres = {k for k, v in votes_t.items() if 2 * v > nseed}
    sres = {k for k, v in votes_s.items() if 2 * v > nseed}
    return tres, sres


def centroid_acc(EA, cA, EB, cB):
    """Nearest-centroid classifier: centroids from A items, accuracy per concept on B items."""
    ids = np.unique(cA)
    C = l2n(np.stack([EA[cA == c].mean(0) for c in ids]))
    pred = ids[np.argmax(EB @ C.T, axis=1)]
    acc = {}
    for c in np.unique(cB):
        m = cB == c
        acc[int(c)] = float((pred[m] == c).mean())
    return acc


def regress(g_lost, g_t, g_y, g_n, seed=20261224, draws=1000, min_lost=18):
    n = len(g_y); cols = [np.ones(n), g_lost.astype(float)]
    if np.ptp(g_t) > 0: cols.append(g_t)            # covariates with no spread are dropped (as in the paper's script)
    log = np.log(g_n.astype(float))
    if np.ptp(log) > 0: cols.append(log)
    X = np.column_stack(cols); rank = X.shape[1]
    if np.linalg.matrix_rank(X) < rank: return np.nan, np.nan, np.nan, 0
    coef = np.linalg.lstsq(X, g_y, rcond=None)[0][1] * 100
    if g_lost.sum() < min_lost or (~g_lost).sum() == 0: return coef, np.nan, np.nan, 0
    rng = np.random.default_rng(seed); d = []
    for _ in range(draws):
        idx = rng.integers(0, n, n); xx = X[idx]; yy = g_y[idx]
        if np.linalg.matrix_rank(xx) == rank: d.append(np.linalg.lstsq(xx, yy, rcond=None)[0][1] * 100)
    lo, hi = np.percentile(d, [2.5, 97.5]) if d else (np.nan, np.nan)
    return coef, lo, hi, len(d)


def evaluate(args):
    split_run = os.path.join(args.out_runs, os.path.basename(args.run.rstrip("/")))
    sp = json.load(open(os.path.join(split_run, "split.json")))
    assert sp["level"] == args.level, "split was prepared at another level"
    corpus = json.load(open(os.path.join(args.run, "corpus.json")))
    concept, names = leaf_concepts(corpus, args.level)
    Ai = np.array(sp["A"]); Bi = np.array(sp["B"])
    cA, cB = concept[Ai], concept[Bi]
    ds = os.path.basename(args.run.rstrip("/"))
    os.makedirs(args.report, exist_ok=True)
    cache = {}

    def feats(m):
        if m not in cache:
            E = l2n(np.load(os.path.join(args.run, m, "items.npy")).astype(np.float32))
            retr, _ = per_concept_retrieval(E[Bi], cB)              # leave-one-out among B items only
            cache[m] = (E, retr, centroid_acc(E[Ai], cA, E[Bi], cB))
        return cache[m]

    rows, prows, effects = [], [], []
    for s in args.students:
        t = models.teacher_of(s, split_run)
        surv = json.load(open(os.path.join(split_run, f"survival_{s}.json")))
        tres, sres = majority_labels(surv, args.level)
        Et, rt, pt = feats(t); Es, rs, ps = feats(s)
        for c in sorted(rt):
            key = names[c]
            if key not in tres: continue                              # reference-resolved on A only
            if rt[c]["n_valid"] < 2: continue
            lost = int(key not in sres)
            rows.append(dict(dataset=ds, student=s, concept_id=key, n_items_B=int((cB == c).sum()),
                             n_items_A=int((cA == c).sum()), teacher_resolved=1, student_resolved=1 - lost, lost=lost,
                             t_r1=rt[c]["r1"], s_r1=rs[c]["r1"], d_r1=rs[c]["r1"] - rt[c]["r1"],
                             t_r10=rt[c]["r10"], s_r10=rs[c]["r10"], d_r10=rs[c]["r10"] - rt[c]["r10"],
                             t_map=rt[c]["map"], s_map=rs[c]["map"], d_map=rs[c]["map"] - rt[c]["map"],
                             t_probe=pt.get(c, np.nan), s_probe=ps.get(c, np.nan)))
        g = [r for r in rows if r["student"] == s]
        if not g: print(f"{ds} {s}: no reference-resolved concepts"); continue
        lost = np.array([r["lost"] for r in g], bool)
        y = np.array([r["d_r1"] for r in g]); tr = np.array([r["t_r1"] for r in g]); nB = np.array([r["n_items_B"] for r in g])
        coef, lo, hi, nd = regress(lost, tr, y, nB)
        ym = np.array([r["d_map"] for r in g]); tm = np.array([r["t_map"] for r in g])
        coefm, lom, him, _ = regress(lost, tm, ym, nB)
        dp = np.array([r["t_probe"] - r["s_probe"] for r in g])
        did = dp[lost].mean() - dp[~lost].mean() if lost.any() and (~lost).any() else np.nan
        # bootstrap for the probe diff-in-diff
        rng = np.random.default_rng(20261224); bd = []
        if lost.sum() >= 5 and (~lost).sum() >= 5:
            L = dp[lost]; K = dp[~lost]
            for _ in range(1000): bd.append(rng.choice(L, len(L)).mean() - rng.choice(K, len(K)).mean())
        dlo, dhi = (np.percentile(bd, [2.5, 97.5]) if bd else (np.nan, np.nan))
        effects.append(dict(dataset=ds, student=s, n=len(g), lost=int(lost.sum()), kept=int((~lost).sum()),
                            r1_coef_pp=coef, r1_lo_pp=lo, r1_hi_pp=hi, draws=nd, map_coef_pp=coefm, map_lo_pp=lom, map_hi_pp=him,
                            probe_did_pp=100 * did, probe_did_lo_pp=100 * dlo, probe_did_hi_pp=100 * dhi,
                            lost_s_r10_ge90=100 * float((np.array([r["s_r10"] for r in g])[lost] >= .9).mean()) if lost.any() else np.nan))
        e = effects[-1]
        print(f"== {ds} {t} -> {s}: n={e['n']} lost={e['lost']} kept={e['kept']} | held-out R@1 deficit on lost "
              f"{e['r1_coef_pp']:+.1f} pp [{e['r1_lo_pp']:+.1f},{e['r1_hi_pp']:+.1f}] | mAP@R {e['map_coef_pp']:+.1f} "
              f"[{e['map_lo_pp']:+.1f},{e['map_hi_pp']:+.1f}] | probe diff-in-diff {e['probe_did_pp']:+.1f} "
              f"[{e['probe_did_lo_pp']:+.1f},{e['probe_did_hi_pp']:+.1f}] | lost with student R@10>=.9: {e['lost_s_r10_ge90']:.0f}%")
    with open(os.path.join(args.report, f"consequence_split_{ds}.csv"), "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys())); w.writeheader(); w.writerows(rows)
    ef = os.path.join(args.report, "effects_split.csv")
    new = not os.path.exists(ef)
    with open(ef, "a", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(effects[0].keys()))
        if new: w.writeheader()
        w.writerows(effects)
    print("wrote", os.path.join(args.report, f"consequence_split_{ds}.csv"), "and appended", ef)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("prepare"); p.add_argument("--run", required=True); p.add_argument("--models", nargs="+", required=True)
    p.add_argument("--level", type=int, required=True); p.add_argument("--seed", type=int, default=0)
    p.add_argument("--min_half", type=int, default=5, help="concepts with fewer than 2*min_half images stay whole in A")
    p.add_argument("--out", default="runs_split")
    e = sub.add_parser("evaluate"); e.add_argument("--run", required=True); e.add_argument("--students", nargs="+", required=True)
    e.add_argument("--level", type=int, required=True); e.add_argument("--out_runs", default="runs_split")
    e.add_argument("--report", default="report/split")
    args = ap.parse_args()
    prepare(args) if args.cmd == "prepare" else evaluate(args)


if __name__ == "__main__":
    main()
