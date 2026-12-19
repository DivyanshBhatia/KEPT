#!/usr/bin/env python3
"""Does lost concept structure cost anything downstream?  Per-concept zero-shot accuracy, lost vs kept.

Uses the text embeddings 01_embed already wrote (item_texts.npy = each item's class name through the
model's OWN text tower), so no GPU and no re-encoding.  For every model: classify each image by the
nearest class-name text embedding (plain names, no prompt template), score accuracy per leaf concept.
Then, for each student, split the teacher-resolved leaf concepts into LOST and KEPT (from
survival_<student>.json) and compare:

    * student zero-shot accuracy on lost vs kept concepts
    * the student's accuracy DROP relative to the teacher on lost vs kept concepts
    * AUC of "student accuracy drop" as a predictor of loss  (does a cheap zero-shot audit find the same concepts?)

    python scripts/14_zeroshot.py --run runs/imagenetv2 --students mobileclip2_s0 mobileclip2_s2 mobileclip2_b
Writes runs/<dataset>/zeroshot_<student>_L<lvl>.json and a per-concept CSV.
"""
import argparse, csv, json, os, sys
from collections import defaultdict
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from audit import models


def l2n(x):
    return x / np.maximum(np.linalg.norm(x, axis=1, keepdims=True), 1e-8)


def per_node_zeroshot(run, model, corpus, lvl, subset):
    """accuracy per leaf node, using the item's own class-name text as the class prototype."""
    ip, tp = os.path.join(run, model, "items.npy"), os.path.join(run, model, "item_texts.npy")
    if not os.path.exists(ip) or not os.path.exists(tp):
        return None
    I = l2n(np.load(ip).astype(np.float32))
    Tx = l2n(np.load(tp).astype(np.float32))
    paths = [tuple(corpus["items"][i]["path"][: lvl + 1]) for i in range(len(corpus["items"]))]
    # one prototype per node (items of a node share the same class name → same text vector)
    first = {}
    for i, p in enumerate(paths):
        first.setdefault(p, i)
    nodes = list(first)
    protos = Tx[[first[p] for p in nodes]]                       # n_nodes × d
    node_id = {p: j for j, p in enumerate(nodes)}
    y = np.array([node_id[p] for p in paths])
    idx = np.asarray(subset)
    sims = I[idx] @ protos.T
    pred = sims.argmax(1)
    correct = defaultdict(list)
    for i, pr in zip(idx, pred):
        correct[paths[i]].append(int(pr == y[i]))
    return {" > ".join(p): float(np.mean(v)) for p, v in correct.items()}


def auc(scores, labels):
    from sklearn.metrics import roc_auc_score
    labels = np.asarray(labels)
    if len(set(labels.tolist())) < 2:
        return float("nan")
    return float(roc_auc_score(labels, scores))


def boot_diff(a, b, n=1000, seed=0):
    rng = np.random.default_rng(seed)
    a, b = np.asarray(a), np.asarray(b)
    d = [a[rng.integers(0, len(a), len(a))].mean() - b[rng.integers(0, len(b), len(b))].mean() for _ in range(n)]
    return float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--students", nargs="+", required=True)
    ap.add_argument("--level", type=int, default=-1)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    corpus = json.load(open(os.path.join(args.run, "corpus.json")))
    lvl = args.level if args.level >= 0 else len(corpus["level_names"]) - 1

    cache = {}
    for s_name in args.students:
        t_name = models.teacher_of(s_name, args.run)
        z = np.load(os.path.join(args.run, t_name, f"induced_seed{args.seed}.npz"))
        subset = z["subset"]
        for m in (t_name, s_name):
            if m not in cache:
                cache[m] = per_node_zeroshot(args.run, m, corpus, lvl, subset)
                if cache[m] is None:
                    print(f"{m}: items.npy or item_texts.npy missing in this run — skipping "
                          f"(run 01_embed --texts_only if the model exists but has no text embeddings)")
        if cache[t_name] is None or cache[s_name] is None:
            continue
        sp = os.path.join(args.run, f"survival_{s_name}.json")
        if not os.path.exists(sp):
            print(f"{s_name}: no survival file in this run — skipping"); continue
        surv = json.load(open(sp))["seeds"][str(args.seed)]
        tn = surv["teacher"]["levels"][str(lvl)]["nodes"]
        sn = surv["student"]["levels"][str(lvl)]["nodes"]
        rows = []
        for key, r in tn.items():
            if not r["survived"] or key not in cache[t_name]:
                continue
            ta, sa = cache[t_name][key], cache[s_name][key]
            rows.append({"node": key, "size": r["size"], "kept": int(sn[key]["survived"]),
                         "teacher_zs": ta, "student_zs": sa, "drop": ta - sa})
        if len(rows) < 20:
            print(f"{s_name}: only {len(rows)} teacher-resolved nodes; skipping"); continue
        kept = [r for r in rows if r["kept"]]; lost = [r for r in rows if not r["kept"]]
        s_k, s_l = [r["student_zs"] for r in kept], [r["student_zs"] for r in lost]
        d_k, d_l = [r["drop"] for r in kept], [r["drop"] for r in lost]
        t_all = float(np.mean([r["teacher_zs"] for r in rows])); s_all = float(np.mean([r["student_zs"] for r in rows]))
        a_drop = auc([r["drop"] for r in rows], [1 - r["kept"] for r in rows])
        a_abs = auc([-r["student_zs"] for r in rows], [1 - r["kept"] for r in rows])
        lo, hi = boot_diff(s_l, s_k) if lost and kept else (float("nan"), float("nan"))
        print(f"\n{t_name} → {s_name}  (level {lvl}, n={len(rows)} teacher-resolved, lost={len(lost)})")
        print(f"  zero-shot acc, all nodes:        teacher {t_all:.3f}   student {s_all:.3f}")
        print(f"  student acc on KEPT concepts:    {np.mean(s_k):.3f}   (teacher there {np.mean([r['teacher_zs'] for r in kept]):.3f})")
        print(f"  student acc on LOST concepts:    {np.mean(s_l):.3f}   (teacher there {np.mean([r['teacher_zs'] for r in lost]):.3f})")
        print(f"  lost − kept (student acc):       {np.mean(s_l) - np.mean(s_k):+.3f}  95% CI ({lo:+.3f}, {hi:+.3f})")
        print(f"  student drop vs teacher:         kept {np.mean(d_k):+.3f}   lost {np.mean(d_l):+.3f}")
        print(f"  AUC(acc drop → lost) = {a_drop:.3f}    AUC(low student acc → lost) = {a_abs:.3f}")
        out = {"level": lvl, "n": len(rows), "n_lost": len(lost), "teacher_zs_all": t_all, "student_zs_all": s_all,
               "student_zs_kept": float(np.mean(s_k)), "student_zs_lost": float(np.mean(s_l)),
               "teacher_zs_kept": float(np.mean([r["teacher_zs"] for r in kept])), "teacher_zs_lost": float(np.mean([r["teacher_zs"] for r in lost])),
               "lost_minus_kept_ci": [lo, hi], "drop_kept": float(np.mean(d_k)), "drop_lost": float(np.mean(d_l)),
               "auc_drop": a_drop, "auc_abs": a_abs}
        json.dump(out, open(os.path.join(args.run, f"zeroshot_{s_name}_L{lvl}.json"), "w"), indent=2)
        with open(os.path.join(args.run, f"zeroshot_{s_name}_L{lvl}.csv"), "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0].keys())); w.writeheader(); w.writerows(rows)


if __name__ == "__main__":
    main()
