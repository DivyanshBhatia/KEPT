"""Induce a hierarchy from embeddings: kNN graph → Leiden at several resolutions.

The same procedure is applied to teacher and student embeddings so that any
difference in the induced hierarchies is attributable to the embedding geometry.

Output ``Induced``:
    partitions : list of int arrays, one per resolution (coarse → fine), label per item
    resolutions: the resolution values used
    tree       : set of (coarse_cluster_key, fine_cluster_key) parent→child pairs,
                 computed by majority assignment of each fine cluster to a coarse one
"""
from __future__ import annotations

import dataclasses
from collections import Counter, defaultdict
from typing import List, Sequence, Set, Tuple

import numpy as np


@dataclasses.dataclass
class Induced:
    partitions: List[np.ndarray]
    resolutions: List[float]
    tree: Set[Tuple[Tuple[int, int], Tuple[int, int]]]   # ((level, cluster), (level+1, cluster))


def knn_graph(emb: np.ndarray, k: int = 15, seed: int = 0):
    """Cosine kNN graph as an igraph Graph with similarity weights."""
    import igraph as ig

    n = emb.shape[0]
    try:
        import faiss
        index = faiss.IndexFlatIP(emb.shape[1])
        index.add(emb.astype(np.float32))
        sims, idx = index.search(emb.astype(np.float32), k + 1)
    except ImportError:
        from sklearn.neighbors import NearestNeighbors
        nn = NearestNeighbors(n_neighbors=k + 1, metric="cosine").fit(emb)
        dist, idx = nn.kneighbors(emb)
        sims = 1.0 - dist
    edges, weights = [], []
    for i in range(n):
        for j, s in zip(idx[i], sims[i]):
            if j == i or j < 0:
                continue
            a, b = (i, int(j)) if i < j else (int(j), i)
            edges.append((a, b))
            weights.append(max(float(s), 1e-6))
    # dedupe symmetric edges, keep max weight
    best = {}
    for e, w in zip(edges, weights):
        best[e] = max(w, best.get(e, 0.0))
    g = ig.Graph(n=n, edges=list(best.keys()))
    g.es["weight"] = list(best.values())
    return g


PARTITIONER = "leiden"     # "leiden" (RB-configuration, default) or "louvain" (igraph multilevel, same objective)


def _partition(g, r: float, seed: int) -> np.ndarray:
    if PARTITIONER == "louvain":
        import random
        random.seed(seed)                      # python-igraph draws from Python's random module
        p = g.community_multilevel(weights="weight", resolution=r)
        return np.asarray(p.membership, dtype=np.int64)
    import leidenalg as la
    p = la.find_partition(g, la.RBConfigurationVertexPartition, weights="weight", resolution_parameter=r, seed=seed)
    return np.asarray(p.membership, dtype=np.int64)


def leiden_levels(g, resolutions: Sequence[float], seed: int = 0) -> List[np.ndarray]:
    return [_partition(g, r, seed) for r in resolutions]


def nest(partitions: List[np.ndarray]) -> Set[Tuple[Tuple[int, int], Tuple[int, int]]]:
    """Parent→child pairs between consecutive levels by majority vote."""
    tree = set()
    for l in range(len(partitions) - 1):
        coarse, fine = partitions[l], partitions[l + 1]
        votes = defaultdict(Counter)
        for c, f in zip(coarse, fine):
            votes[int(f)][int(c)] += 1
        for f, cnt in votes.items():
            tree.add(((l, cnt.most_common(1)[0][0]), (l + 1, f)))
    return tree


def induce(emb: np.ndarray, resolutions: Sequence[float] = (0.1, 0.3, 1.0, 3.0),
           k: int = 15, seed: int = 0) -> Induced:
    g = knn_graph(emb, k=k, seed=seed)
    parts = leiden_levels(g, resolutions, seed=seed)
    return Induced(parts, list(resolutions), nest(parts))


def cluster_sets(part: np.ndarray):
    out = defaultdict(set)
    for i, c in enumerate(part):
        out[int(c)].add(i)
    return dict(out)


def auto_resolutions(g, targets: Sequence[int], seed: int = 0, lo: float = 0.01, hi: float = 300.0,
                     iters: int = 12) -> List[float]:
    """Bisection (in log space) for resolutions whose cluster counts approximate ``targets``.
    Run this ONCE on the teacher graph and reuse the resolutions for every student, so the
    procedure stays identical across models."""
    def count(r):
        return int(_partition(g, r, seed).max()) + 1

    out = []
    for t in targets:
        # grow the upper bound until it yields at least the target count (or give up at 1e5)
        while count(hi) < t and hi < 1e5:
            hi *= 4
        a, b = np.log(lo), np.log(hi)
        for _ in range(iters):
            m = 0.5 * (a + b)
            if count(float(np.exp(m))) < t:
                a = m
            else:
                b = m
        out.append(float(np.exp(0.5 * (a + b))))
    return out


def agglomerate_levels(emb: np.ndarray, leaf: np.ndarray, counts: Sequence[int]) -> List[np.ndarray]:
    """Coarser levels by average-linkage agglomeration of leaf-cluster centroids (cosine).
    Returns partitions coarse → fine, ending with ``leaf``. Nesting is exact by construction,
    which a kNN graph at low Leiden resolution cannot guarantee (disconnected components)."""
    from scipy.cluster.hierarchy import fcluster, linkage

    n_leaf = int(leaf.max()) + 1
    cents = np.zeros((n_leaf, emb.shape[1]), np.float32)
    for c in range(n_leaf):
        v = emb[leaf == c].mean(0)
        cents[c] = v / max(np.linalg.norm(v), 1e-8)
    Z = linkage(cents, method="average", metric="cosine")
    parts = []
    for t in counts:
        t = max(1, min(int(t), n_leaf))
        lab = fcluster(Z, t=t, criterion="maxclust") - 1
        parts.append(lab[leaf].astype(np.int64))
    parts.append(leaf.astype(np.int64))
    return parts


def induce_nested(emb: np.ndarray, leaf_resolution: float, coarse_counts: Sequence[int],
                  k: int = 15, seed: int = 0) -> Induced:
    """Leaf partition by Leiden, coarser levels by agglomerating leaf centroids."""
    g = knn_graph(emb, k=k, seed=seed)
    leaf = leiden_levels(g, [leaf_resolution], seed=seed)[0]
    parts = agglomerate_levels(emb, leaf, coarse_counts)
    return Induced(parts, [float("nan")] * len(coarse_counts) + [leaf_resolution], nest(parts))


def induce_agglo(emb: np.ndarray, n_leaf: int, coarse_counts: Sequence[int], k: int = 15, seed: int = 0) -> Induced:
    """Ablation inducer: leaf partition by connectivity-constrained Ward agglomerative clustering on the cosine
    kNN graph, cut at the ground-truth leaf count; coarser levels by agglomerating leaf centroids. Deterministic."""
    from sklearn.neighbors import kneighbors_graph
    from sklearn.cluster import AgglomerativeClustering

    X = emb / np.maximum(np.linalg.norm(emb, axis=1, keepdims=True), 1e-8)
    conn = kneighbors_graph(X, k, metric="cosine", include_self=False)
    leaf = AgglomerativeClustering(n_clusters=int(n_leaf), linkage="ward", connectivity=conn).fit_predict(X).astype(np.int64)
    _, leaf = np.unique(leaf, return_inverse=True)
    parts = agglomerate_levels(emb, leaf, coarse_counts)
    return Induced(parts, [float("nan")] * (len(coarse_counts) + 1), nest(parts))


def induce_kmeans(emb: np.ndarray, n_leaf: int, coarse_counts: Sequence[int], seed: int = 0) -> Induced:
    """Ablation inducer: leaf partition by spherical k-means with K = ground-truth leaf count,
    coarser levels by agglomerating leaf centroids (same as induce_nested). No kNN graph, no Leiden."""
    from sklearn.cluster import MiniBatchKMeans

    X = emb / np.maximum(np.linalg.norm(emb, axis=1, keepdims=True), 1e-8)
    km = MiniBatchKMeans(n_clusters=int(n_leaf), random_state=seed, batch_size=4096, n_init=3, max_iter=200)
    leaf = km.fit_predict(X).astype(np.int64)
    # relabel to 0..K'-1 in case of empty clusters
    _, leaf = np.unique(leaf, return_inverse=True)
    parts = agglomerate_levels(emb, leaf, coarse_counts)
    return Induced(parts, [float("nan")] * (len(coarse_counts) + 1), nest(parts))
