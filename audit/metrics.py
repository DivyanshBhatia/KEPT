"""Metrics for the concept-level audit.

Four questions, four metrics (see paper protocol):

1. Retrieval sanity   — Recall@K (overall and per ground-truth node)
2. Did rare branches survive?  — per-node recall: a ground-truth node "survives" in an
   induced partition if some cluster matches it with Jaccard >= tau. Reported by
   frequency bucket (head / torso / tail).
3. Are the student's clusters the teacher's?  — NMI / AMI between induced partitions,
   per level, plus NMI against ground-truth labels per level.
4. Is the tree shape right?  — taxonomic precision/recall/F over parent→child pairs
   after mapping induced clusters to ground-truth nodes.

Plus per-node geometry (tightness, separation) used as predictors of survival.
"""
from __future__ import annotations

from collections import defaultdict
from typing import Dict, Iterable, List, Sequence, Set, Tuple

import numpy as np
from sklearn.metrics import adjusted_mutual_info_score, normalized_mutual_info_score


# ---------------------------------------------------------------------------
# 1. Retrieval
# ---------------------------------------------------------------------------
def recall_at_k(q_emb: np.ndarray, d_emb: np.ndarray, relevant: Sequence[Set[int]],
                ks: Sequence[int] = (1, 5, 10), chunk: int = 1024) -> Dict[int, float]:
    kmax = max(ks)
    hits = {k: 0 for k in ks}
    for s in range(0, len(q_emb), chunk):
        sims = q_emb[s:s + chunk] @ d_emb.T
        top = np.argpartition(-sims, kmax - 1, axis=1)[:, :kmax]
        # order the top-kmax
        order = np.argsort(-np.take_along_axis(sims, top, 1), axis=1)
        top = np.take_along_axis(top, order, 1)
        for row, rel in zip(top, relevant[s:s + chunk]):
            for k in ks:
                if any(int(t) in rel for t in row[:k]):
                    hits[k] += 1
    n = len(q_emb)
    return {k: hits[k] / n for k in ks}


def recall_per_node(q_emb, d_emb, relevant: Sequence[Set[int]], q_node: Sequence[Tuple],
                    k: int = 10) -> Dict[Tuple, float]:
    """Recall@k restricted to queries whose relevant items fall under each node."""
    by_node = defaultdict(list)
    for i, n in enumerate(q_node):
        by_node[n].append(i)
    out = {}
    for n, qi in by_node.items():
        r = recall_at_k(q_emb[qi], d_emb, [relevant[i] for i in qi], ks=(k,))
        out[n] = r[k]
    return out


# ---------------------------------------------------------------------------
# 2. Node survival
# ---------------------------------------------------------------------------
def jaccard(a: Set[int], b: Set[int]) -> float:
    return len(a & b) / max(len(a | b), 1)


def best_match(node: Set[int], clusters: Dict[int, Set[int]]) -> Tuple[int, float, float, float]:
    """Return (cluster id, jaccard, purity, coverage) of the best-overlapping cluster."""
    best = (-1, 0.0, 0.0, 0.0)
    for cid, cs in clusters.items():
        inter = len(node & cs)
        if inter == 0:
            continue
        j = inter / len(node | cs)
        if j > best[1]:
            best = (cid, j, inter / len(cs), inter / len(node))
    return best


def node_survival(node_sets: Dict[Tuple, Set[int]], clusters: Dict[int, Set[int]],
                  tau: float = 0.5, min_size: int = 5, match: str = "best") -> Dict[Tuple, dict]:
    """For every ground-truth node (>= min_size items) decide whether it survived.

    match="best"  : Jaccard between the node and its single best-overlapping cluster (default).
    match="union" : Jaccard between the node and the UNION of all clusters whose plurality label
                    is that node. Large nodes that fragment into several pure clusters are then
                    not penalised; use as a robustness check.
    """
    out = {}
    if match == "union":
        item_node = {}
        for node, members in node_sets.items():
            for i in members:
                item_node[i] = node
        owned: Dict[Tuple, Set[int]] = defaultdict(set)
        for cid, cs in clusters.items():
            votes = defaultdict(int)
            for i in cs:
                n = item_node.get(i)
                if n is not None:
                    votes[n] += 1
            if votes:
                owned[max(votes, key=votes.get)] |= cs
    for node, members in node_sets.items():
        if len(members) < min_size:
            continue
        if match == "union":
            u = owned.get(node, set())
            inter = len(members & u)
            j = inter / max(len(members | u), 1)
            out[node] = {"size": len(members), "jaccard": j, "purity": inter / max(len(u), 1),
                         "coverage": inter / len(members), "survived": j >= tau, "cluster": -1}
        else:
            cid, j, pur, cov = best_match(members, clusters)
            out[node] = {"size": len(members), "jaccard": j, "purity": pur,
                         "coverage": cov, "survived": j >= tau, "cluster": cid}
    return out


def bucketize(sizes: Dict[Tuple, int], q: Tuple[float, float] = (0.2, 0.6)) -> Dict[Tuple, str]:
    """Head / torso / tail by node size quantiles (tail = smallest q[0] fraction)."""
    vals = np.array(sorted(sizes.values()))
    lo, hi = np.quantile(vals, q[0]), np.quantile(vals, q[1])
    return {n: ("tail" if s <= lo else "torso" if s <= hi else "head") for n, s in sizes.items()}


def survival_by_bucket(surv: Dict[Tuple, dict], buckets: Dict[Tuple, str]) -> Dict[str, dict]:
    agg = defaultdict(lambda: {"n": 0, "survived": 0, "jaccard": []})
    for node, r in surv.items():
        b = buckets[node]
        agg[b]["n"] += 1
        agg[b]["survived"] += int(r["survived"])
        agg[b]["jaccard"].append(r["jaccard"])
    return {b: {"n": v["n"], "survival_rate": v["survived"] / max(v["n"], 1),
                "mean_jaccard": float(np.mean(v["jaccard"])) if v["jaccard"] else 0.0}
            for b, v in agg.items()}


# ---------------------------------------------------------------------------
# 3. Partition agreement
# ---------------------------------------------------------------------------
def agreement(a: np.ndarray, b: np.ndarray) -> Dict[str, float]:
    return {"nmi": float(normalized_mutual_info_score(a, b)),
            "ami": float(adjusted_mutual_info_score(a, b))}


# ---------------------------------------------------------------------------
# 4. Taxonomic F (parent→child pairs)
# ---------------------------------------------------------------------------
def map_clusters_to_nodes(partitions: List[np.ndarray], gt_levels: List[Dict[Tuple, Set[int]]]):
    """Map every induced cluster (level, id) to the ground-truth node it best matches
    at the GT level with the closest number of nodes."""
    from .hierarchy import cluster_sets

    mapping = {}
    aligned = len(partitions) == len(gt_levels) - 1   # induced level l ↔ GT level l+1 (root excluded)
    for l, part in enumerate(partitions):
        clusters = cluster_sets(part)
        n_cl = len(clusters)
        if aligned:
            gl = l + 1
        else:  # pick the GT level whose granularity is nearest this partition's
            gl = min(range(len(gt_levels)), key=lambda i: abs(len(gt_levels[i]) - n_cl))
        for cid, cs in clusters.items():
            best, bj = None, 0.0
            for node, ns in gt_levels[gl].items():
                j = jaccard(cs, ns)
                if j > bj:
                    best, bj = node, j
            mapping[(l, cid)] = best
    return mapping


def taxonomic_f(induced_tree: Set[Tuple], mapping: Dict, gt_pairs: Set[Tuple]) -> Dict[str, float]:
    pred = set()
    for parent, child in induced_tree:
        p, c = mapping.get(parent), mapping.get(child)
        if p is None or c is None or p == c:
            continue
        pred.add((p, c))
    tp = len(pred & gt_pairs)
    prec = tp / max(len(pred), 1)
    rec = tp / max(len(gt_pairs), 1)
    f = 2 * prec * rec / max(prec + rec, 1e-9)
    return {"precision": prec, "recall": rec, "f": f, "n_pred": len(pred), "n_gt": len(gt_pairs)}


# ---------------------------------------------------------------------------
# Geometry predictors
# ---------------------------------------------------------------------------
def node_geometry(emb: np.ndarray, node_sets: Dict[Tuple, Set[int]], min_size: int = 5,
                  n_bg: int = 2000, seed: int = 0) -> Dict[Tuple, dict]:
    """Tightness = mean cosine to node centroid; separation = tightness minus mean cosine
    of background items to that centroid."""
    rng = np.random.default_rng(seed)
    bg = rng.choice(emb.shape[0], size=min(n_bg, emb.shape[0]), replace=False)
    out = {}
    for node, members in node_sets.items():
        if len(members) < min_size:
            continue
        idx = np.fromiter(members, dtype=np.int64)
        c = emb[idx].mean(0)
        c /= max(np.linalg.norm(c), 1e-8)
        tight = float((emb[idx] @ c).mean())
        sep = tight - float((emb[bg] @ c).mean())
        out[node] = {"tightness": tight, "separation": sep}
    return out
