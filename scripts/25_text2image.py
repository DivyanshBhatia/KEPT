#!/usr/bin/env python
"""Text-to-image probe: does concept loss measured in image space show up when the query comes from the text tower?

For each leaf concept with a class name, the query is the model's OWN text embedding of that name
(item_texts.npy, written by 01_embed when the corpus has names; the same vectors 14_zeroshot uses).
The query ranks every image of the audited subset; per concept we record
    r1   = the top-ranked image belongs to the concept
    r10  = at least one of the top-10 images belongs to the concept
    map  = average precision over the concept's R images (mAP@R)
for the reference and the student, and write them into a copy of report/export_<ds>.csv with the
image-to-image columns replaced, so 18_consequence.py and 22_budget.py run on it unchanged:

    python scripts/25_text2image.py --run runs/inat2021_birds --export report/export_inat2021_birds.csv
    python scripts/18_consequence.py --exports report/export_t2i_inat2021_birds.csv

Corpora without class names (SOP) have no item_texts.npy and are skipped with a message.
"""
import argparse, csv, json, os, sys
from collections import defaultdict
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
from audit import models  # noqa: E402


def l2n(x):
    return x / np.maximum(np.linalg.norm(x, axis=1, keepdims=True), 1e-8)


def text_to_image(run, model, subset, paths, kmax=10):
    """per-concept text->image r1 / r10 / mAP@R, one query per concept (its class-name embedding)."""
    ip, tp = os.path.join(run, model, "items.npy"), os.path.join(run, model, "item_texts.npy")
    if not os.path.exists(tp):
        return None
    I = l2n(np.load(ip).astype(np.float32)[subset])
    Tx = l2n(np.load(tp).astype(np.float32))
    first, members = {}, defaultdict(list)
    for j, (i, p) in enumerate(zip(subset, paths)):
        first.setdefault(p, int(i)); members[p].append(j)
    out = {}
    for p, idx in members.items():
        q = Tx[first[p]]
        sims = I @ q
        order = np.argsort(-sims)
        rel = np.zeros(len(I), bool); rel[idx] = True
        relo = rel[order]
        R = len(idx)
        prec = np.cumsum(relo[:R]) / np.arange(1, R + 1)
        out[" > ".join(p)] = dict(r1=float(relo[0]), r10=float(relo[:kmax].any()),
                                  map=float((prec * relo[:R]).sum() / R), n_valid=1)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--export", required=True, help="report/export_<ds>.csv from 17_export.py")
    ap.add_argument("--out", default=None, help="default: report/export_t2i_<ds>.csv")
    args = ap.parse_args()
    ds = os.path.basename(args.run.rstrip("/"))
    corpus = json.load(open(os.path.join(args.run, "corpus.json")))
    rows = list(csv.DictReader(open(args.export)))
    if not rows:
        sys.exit("empty export")
    lvl = int(rows[0]["level"])
    cache = {}
    n_done = 0
    for r in rows:
        t_name, s_name, seed = r["reference_checkpoint"], r["student_checkpoint"], int(r["seed"])
        if (t_name, seed) not in cache:
            z = np.load(os.path.join(args.run, t_name, f"induced_seed{seed}.npz")); subset = z["subset"]
            paths = [tuple(corpus["items"][i]["path"][: lvl + 1]) for i in subset]
            cache[(t_name, seed)] = text_to_image(args.run, t_name, subset, paths)
            cache[("_sp", seed)] = (subset, paths)
        if (s_name, seed) not in cache:
            subset, paths = cache[("_sp", seed)]
            cache[(s_name, seed)] = text_to_image(args.run, s_name, subset, paths)
        tt, st = cache[(t_name, seed)], cache[(s_name, seed)]
        if tt is None or st is None:
            sys.exit(f"{ds}: no item_texts.npy for {t_name if tt is None else s_name}; this corpus has no class names "
                     f"(or 01_embed ran without them), so there is no text-to-image probe for it")
        a, b = tt.get(r["concept_id"]), st.get(r["concept_id"])
        for col, src in (("reference", a), ("student", b)):
            for m in ("r1", "r10", "map"):
                r[f"{col}_{m}"] = src[m] if src else ""
        r["n_valid_queries"] = 1 if a else 0
        r["query_mode"] = "text_class_name"
        n_done += 1
    out = args.out or os.path.join(os.path.dirname(args.export), f"export_t2i_{ds}.csv")
    with open(out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys())); w.writeheader(); w.writerows(rows)
    # one-line summary per student (seed-averaged)
    by = defaultdict(lambda: defaultdict(list))
    for r in rows:
        if r["reference_r10"] != "" and r["student_r10"] != "":
            by[r["student_checkpoint"]]["t_map"].append(float(r["reference_map"]))
            by[r["student_checkpoint"]]["s_map"].append(float(r["student_map"]))
            by[r["student_checkpoint"]]["t_r10"].append(float(r["reference_r10"]))
            by[r["student_checkpoint"]]["s_r10"].append(float(r["student_r10"]))
    for s, d in by.items():
        print(f"{ds} {s}: text->image mAP@R teacher {np.mean(d['t_map']):.3f} student {np.mean(d['s_map']):.3f} | "
              f"R@10 teacher {np.mean(d['t_r10']):.3f} student {np.mean(d['s_r10']):.3f}")
    print(f"wrote {out} ({n_done} rows)")


if __name__ == "__main__":
    main()
