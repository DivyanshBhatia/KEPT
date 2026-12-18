#!/usr/bin/env python3
"""Can we predict, before looking at the student, which concepts it will lose?

Fits a logistic regression: student_survived ~ log(node size) + teacher tightness + teacher separation,
over nodes the teacher resolved. Reports cross-validated AUC and coefficients.
This is the "error-to-margin"-style diagnostic result.

    python scripts/05_predict.py --run runs/sop --students tinyclip_vit63m32 --level 2
"""
import argparse, json, os, sys
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import cross_val_score
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from audit import metrics, models


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--students", nargs="+", required=True)
    ap.add_argument("--level", type=int, default=-1)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--extra_feature", default=None,
                    help="CSV with columns node,value — e.g. pretraining-frequency estimates; node key uses ' > ' "
                         "between path components exactly as in survival_*.json")
    args = ap.parse_args()
    extra = {}
    if args.extra_feature:
        import csv
        with open(args.extra_feature) as f:
            for row in csv.DictReader(f):
                try:
                    extra[row["node"]] = float(row["value"])
                except ValueError:
                    pass
        print(f"loaded {len(extra)} external feature values from {args.extra_feature}")

    corpus = json.load(open(os.path.join(args.run, "corpus.json")))
    lvl = args.level if args.level >= 0 else len(corpus["level_names"]) - 1

    for s_name in args.students:
        t_name = models.teacher_of(s_name, args.run)
        surv = json.load(open(os.path.join(args.run, f"survival_{s_name}.json")))["seeds"][str(args.seed)]
        z = np.load(os.path.join(args.run, t_name, f"induced_seed{args.seed}.npz"))
        subset = z["subset"]
        T = np.load(os.path.join(args.run, t_name, "items.npy"))[subset]
        paths = [tuple(corpus["items"][i]["path"][: lvl + 1]) for i in subset]
        node_sets = {}
        for i, p in enumerate(paths):
            node_sets.setdefault(p, set()).add(i)
        geo = metrics.node_geometry(T, node_sets)

        tn = surv["teacher"]["levels"][str(lvl)]["nodes"]
        sn = surv["student"]["levels"][str(lvl)]["nodes"]
        X, y, names = [], [], []
        for key, r in tn.items():
            if not r["survived"]:
                continue
            node = tuple(key.split(" > "))
            if node not in geo:
                continue
            feats = [np.log(r["size"]), geo[node]["tightness"], geo[node]["separation"]]
            if extra:
                if key not in extra:
                    continue
                feats.append(np.log1p(extra[key]))
            X.append(feats)
            y.append(int(sn[key]["survived"]))
            names.append(key)
        X, y = np.array(X), np.array(y)
        if len(y) < 30:
            print(f"{s_name}: only {len(y)} teacher-resolved nodes at level {lvl}; too few for a predictor (need >= 30)"); continue
        if len(set(y)) < 2:
            print(f"{s_name}: all nodes {'survived' if y.all() else 'lost'}; nothing to predict"); continue
        feat_names = ["log_size", "teacher_tightness", "teacher_separation"] + (["log_extra"] if extra else [])
        def cv_auc(cols):
            m = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000))
            return cross_val_score(m, X[:, cols], y, cv=5, scoring="roc_auc")
        auc = cv_auc(list(range(X.shape[1])))
        auc_f = cv_auc([0])
        auc_g = cv_auc([1, 2])
        clf = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000)).fit(X, y)
        coef = clf[-1].coef_[0]
        print(f"{t_name} → {s_name} (level {lvl}, n={len(y)}, lost={int((1-y).sum())})")
        print(f"  AUC all features      = {auc.mean():.3f} ± {auc.std():.3f}")
        print(f"  AUC log-size only     = {auc_f.mean():.3f} ± {auc_f.std():.3f}")
        print(f"  AUC geometry only     = {auc_g.mean():.3f} ± {auc_g.std():.3f}")
        if extra:
            auc_e = cv_auc([X.shape[1] - 1])
            print(f"  AUC extra only        = {auc_e.mean():.3f} ± {auc_e.std():.3f}")
        print("  coef: " + " ".join(f"{n}={c:+.2f}" for n, c in zip(feat_names, coef)))
        out = {"level": lvl, "n": int(len(y)), "auc_all": auc.tolist(), "auc_size": auc_f.tolist(),
               "auc_geometry": auc_g.tolist(), "coef": coef.tolist(), "features": feat_names}
        json.dump(out, open(os.path.join(args.run, f"predict_{s_name}_L{lvl}.json"), "w"), indent=2)


if __name__ == "__main__":
    main()
