#!/usr/bin/env python3
"""Does the loss predictor transfer?  Fit the margin predictor on one (dataset, student) and score
others — across students, across recipes, across corpora.

Features per teacher-resolved node, computed in the SOURCE/TARGET teacher's own space:
    log size, teacher tightness, teacher separation   — standardised WITHIN each corpus
(separation is corpus-relative, so z-scoring per corpus is what makes cross-corpus transfer legitimate).

    python scripts/15_transfer.py --pairs runs/sop:2:mobileclip2_b runs/inat2021_birds:7:mobileclip2_b \
        runs/imagenetv2:4:mobileclip2_b runs/imagenetv2:4:mobileclip_b runs/stanford_cars:3:tinyclip_vit63m32
Each --pairs entry is <run_dir>:<level>:<student>.  Prints a source×target AUC matrix (diagonal = 5-fold
in-corpus CV, as 05_predict) and writes report/transfer_auc.csv.
"""
import argparse, csv, json, os, sys
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import cross_val_score
from sklearn.metrics import roc_auc_score

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from audit import metrics, models


def load_pair(run, lvl, s_name, seed=0, geometry_only=False):
    corpus = json.load(open(os.path.join(run, "corpus.json")))
    t_name = models.teacher_of(s_name, run)
    surv = json.load(open(os.path.join(run, f"survival_{s_name}.json")))["seeds"][str(seed)]
    z = np.load(os.path.join(run, t_name, f"induced_seed{seed}.npz")); subset = z["subset"]
    T = np.load(os.path.join(run, t_name, "items.npy"))[subset]
    node_sets = {}
    for i, idx in enumerate(subset):
        node_sets.setdefault(tuple(corpus["items"][idx]["path"][: lvl + 1]), set()).add(i)
    geo = metrics.node_geometry(T, node_sets)
    tn = surv["teacher"]["levels"][str(lvl)]["nodes"]; sn = surv["student"]["levels"][str(lvl)]["nodes"]
    X, y = [], []
    for key, r in tn.items():
        if not r["survived"]:
            continue
        node = tuple(key.split(" > "))
        if node not in geo:
            continue
        X.append([np.log(r["size"]), geo[node]["tightness"], geo[node]["separation"]])
        y.append(1 - int(sn[key]["survived"]))            # 1 = lost
    X, y = np.array(X), np.array(y)
    if geometry_only:
        X = X[:, 1:]
    # standardise within corpus
    mu, sd = X.mean(0), X.std(0) + 1e-8
    return (X - mu) / sd, y


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pairs", nargs="+", required=True, help="run_dir:level:student")
    ap.add_argument("--geometry_only", action="store_true", help="drop log-size (size is constant on some corpora)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="report")
    ap.add_argument("--group", choices=["pair", "corpus", "family"], default="pair", help="what the pooled leave-one-out holds out")
    ap.add_argument("--features_csv", default=None, help="also write per-concept standardised features and labels for every pair")
    args = ap.parse_args()

    data, names = [], []
    for spec in args.pairs:
        run, lvl, s = spec.split(":"); lvl = int(lvl)
        X, y = load_pair(run, lvl, s, args.seed, args.geometry_only)
        if len(y) < 30 or len(set(y.tolist())) < 2:
            print(f"skip {spec}: n={len(y)}"); continue
        data.append((X, y)); names.append(f"{os.path.basename(run.rstrip('/'))}:{s}")
        print(f"{names[-1]:40s} n={len(y):5d} lost={int(y.sum()):5d}")

    k = len(data)
    M = np.full((k, k), np.nan)
    for i, (Xs, ys) in enumerate(data):
        clf = LogisticRegression(max_iter=1000).fit(Xs, ys)
        for j, (Xt, yt) in enumerate(data):
            if i == j:
                M[i, j] = cross_val_score(LogisticRegression(max_iter=1000), Xs, ys, cv=5, scoring="roc_auc").mean()
            else:
                M[i, j] = roc_auc_score(yt, clf.decision_function(Xt))
    # leave-one-out pooled: fit on all other pairs, test on the held-out pair.
    # --group corpus : hold out EVERY pair from the held-out pair's corpus (grouped leave-one-corpus-out)
    # --group family : hold out every pair whose student is from the same family (mobileclip2 / mobileclip / tinyclip / clipkd)
    def family(n):
        s = n.split(":")[1]
        return "mobileclip2" if s.startswith("mobileclip2") else "mobileclip" if s.startswith("mobileclip") else "tinyclip" if s.startswith("tinyclip") else "clipkd" if s.startswith("clipkd") else s
    grp = {"pair": lambda n: n, "corpus": lambda n: n.split(":")[0], "family": family}[args.group]
    groups = [grp(n) for n in names]
    pooled = [float("nan")] * k; n_train = [0] * k
    if k < 2:
        print("need at least two usable pairs for transfer; only the in-corpus CV is reported")
    for j in range(k if k >= 2 else 0):
        keep = [i for i in range(k) if groups[i] != groups[j]]
        if not keep: continue
        Xp = np.vstack([data[i][0] for i in keep]); yp = np.concatenate([data[i][1] for i in keep])
        clf = LogisticRegression(max_iter=1000).fit(Xp, yp)
        pooled[j] = roc_auc_score(data[j][1], clf.decision_function(data[j][0])); n_train[j] = len(keep)
    print(f"\nheld-out unit for the pooled column: {args.group}")
    if args.features_csv:
        with open(args.features_csv, "w", newline="") as f:
            wr = csv.writer(f); wr.writerow(["pair", "corpus", "student", "family"] + (["log_size"] if not args.geometry_only else []) + ["tightness_z", "separation_z", "lost"])
            for n, (X, y) in zip(names, data):
                for xr, yr in zip(X, y):
                    wr.writerow([n, n.split(":")[0], n.split(":")[1], family(n)] + [f"{v:.4f}" for v in xr] + [int(yr)])
        print("wrote", args.features_csv)

    short = [n.replace("inat2021_", "iNat-").replace("stanford_", "").replace("fgvc_", "").replace("mobileclip2_", "MC2-").replace("mobileclip_", "MC-").replace("tinyclip_vit", "TC-").replace("openclip_", "") for n in names]
    w = max(len(s) for s in short)
    print("\nAUC: rows = fitted on, columns = scored on  (diagonal = in-corpus 5-fold CV)")
    print(" " * (w + 2) + " ".join(f"{s[:9]:>9s}" for s in short) + f"   pooled-LO-{args.group}")
    for i in range(k):
        print(f"{short[i]:{w}s}  " + " ".join(f"{M[i, j]:9.3f}" for j in range(k)) + f"   {pooled[i]:9.3f}")
    off = M[~np.eye(k, dtype=bool)]
    print(f"\nmean off-diagonal AUC = {np.nanmean(off) if off.size else float('nan'):.3f}   mean pooled leave-one-out AUC = {np.nanmean(pooled):.3f}   "
          f"mean in-corpus CV AUC = {np.nanmean(np.diag(M)):.3f}")
    os.makedirs(args.out, exist_ok=True)
    with open(os.path.join(args.out, "transfer_auc.csv"), "w", newline="") as f:
        wr = csv.writer(f); wr.writerow(["fit_on \\ score_on"] + names + [f"pooled_loo_{args.group}"])
        for i in range(k):
            wr.writerow([names[i]] + [f"{M[i, j]:.4f}" for j in range(k)] + [f"{pooled[i]:.4f}"])
    print(f"wrote {args.out}/transfer_auc.csv")


if __name__ == "__main__":
    main()
