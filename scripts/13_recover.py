#!/usr/bin/env python3
"""Linear-recovery control: is lost concept structure FORGOTTEN or merely REARRANGED?

Fits a ridge map W from the student's embedding space to the teacher's, 2-fold cross-fitted
(every item is mapped by a W that never saw it), and writes the mapped embeddings as a
pseudo-student  runs/<dataset>/<student>_lin/  so the ordinary audit can score it:

    python scripts/13_recover.py --run runs/stanford_cars --students mobileclip_b
    python scripts/03_cluster.py  --run runs/stanford_cars --models mobileclip_b_lin --k 8 --match_gt --coarse leiden
    python scripts/04_survival.py --run runs/stanford_cars --students mobileclip_b_lin --tau 0.5
    python scripts/08_levels.py   --run runs/stanford_cars --students mobileclip_b mobileclip_b_lin <teacher>_pca512 ...

Reading the result:  if kept(<student>_lin) ≈ kept(PCA control)  → the information is still in the
student and a cheap post-hoc alignment recovers it;  if kept(<student>_lin) ≈ kept(student)  → the
structure was not encoded at all.  An orthogonal (Procrustes) map cannot change cosine neighbourhoods,
so only a general linear map is informative; ridge strength is chosen on held-out MSE.
"""
import argparse, json, os, sys
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from audit import models


def l2n(x):
    return x / np.maximum(np.linalg.norm(x, axis=1, keepdims=True), 1e-8)


def ridge_fit(X, Y, lam):
    # closed form with bias; X: n×d, Y: n×D
    Xb = np.hstack([X, np.ones((X.shape[0], 1), X.dtype)])
    A = Xb.T @ Xb
    A[np.diag_indices_from(A)] += lam
    A[-1, -1] -= lam                      # don't shrink the bias
    return np.linalg.solve(A, Xb.T @ Y)


def ridge_apply(X, W):
    return np.hstack([X, np.ones((X.shape[0], 1), X.dtype)]) @ W


def r2(Y, P):
    ss = ((Y - Y.mean(0)) ** 2).sum()
    return 1.0 - ((Y - P) ** 2).sum() / max(ss, 1e-12)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--students", nargs="+", required=True)
    ap.add_argument("--lams", nargs="+", type=float, default=[0.1, 1, 10, 100, 1000])
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--suffix", default="_lin")
    args = ap.parse_args()

    for s_name in args.students:
        t_name = models.teacher_of(s_name, args.run)
        S = l2n(np.load(os.path.join(args.run, s_name, "items.npy")).astype(np.float64))
        T = l2n(np.load(os.path.join(args.run, t_name, "items.npy")).astype(np.float64))
        assert S.shape[0] == T.shape[0], "student/teacher item counts differ"
        n = S.shape[0]
        rng = np.random.default_rng(args.seed)
        perm = rng.permutation(n)
        folds = [perm[: n // 2], perm[n // 2:]]

        # nested: lambda is chosen INSIDE the training half (inner split), never on the half being evaluated
        def pick_lambda(idx):
            h = len(idx) // 2
            best = None
            for lam in args.lams:
                W = ridge_fit(S[idx[:h]], T[idx[:h]], lam)
                score = r2(T[idx[h:]], ridge_apply(S[idx[h:]], W))
                if best is None or score > best[1]:
                    best = (lam, score)
            return best[0]

        # 2-fold cross-fit: each half mapped by a W trained (and lambda-selected) on the other half
        M = np.zeros_like(T)
        r2_train, r2_test, lams_used = [], [], []
        for a, b in ((0, 1), (1, 0)):
            lam = pick_lambda(folds[a]); lams_used.append(lam)
            W = ridge_fit(S[folds[a]], T[folds[a]], lam)
            M[folds[b]] = ridge_apply(S[folds[b]], W)
            r2_train.append(r2(T[folds[a]], ridge_apply(S[folds[a]], W)))
            r2_test.append(r2(T[folds[b]], M[folds[b]]))
        M = l2n(M).astype(np.float32)

        # cosine agreement with the teacher, before and after the map (diagnostic)
        cos_before = float((l2n(S[:, : min(S.shape[1], T.shape[1])]) * l2n(T[:, : min(S.shape[1], T.shape[1])])).sum(1).mean()) if S.shape[1] == T.shape[1] else float("nan")
        cos_after = float((M * T).sum(1).mean())

        out = os.path.join(args.run, s_name + args.suffix)
        os.makedirs(out, exist_ok=True)
        np.save(os.path.join(out, "items.npy"), M)
        for extra in ("queries.npy", "item_texts.npy"):   # text side is unchanged; keep the student's
            p = os.path.join(args.run, s_name, extra)
            if os.path.exists(p) and not os.path.exists(os.path.join(out, extra)):
                os.symlink(os.path.abspath(p), os.path.join(out, extra))
        json.dump({"model": {"name": s_name + args.suffix, "role": "student", "teacher": t_name,
                             "backend": "derived", "notes": f"ridge(student→teacher), lam={lam}, 2-fold cross-fit"},
                   "source": s_name, "lam": lam, "r2_train": r2_train, "r2_test": r2_test,
                   "mean_cos_to_teacher_after": cos_after, "n_items": int(n), "dim": int(M.shape[1])},
                  open(os.path.join(out, "meta.json"), "w"), indent=2)
        print(f"{s_name} → {t_name}: ridge lam={lams_used}  R² train={np.mean(r2_train):.3f} test={np.mean(r2_test):.3f}  "
              f"mean cos(mapped, teacher)={cos_after:.3f}  → wrote {out}/items.npy {M.shape}")
        print(f"   next: 03_cluster / 04_survival / 08_levels on '{s_name + args.suffix}' (same k and tau as the run)")


if __name__ == "__main__":
    main()
