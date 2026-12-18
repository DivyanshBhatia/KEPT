"""Dataset loaders that return items with a concept-hierarchy path.

Each loader returns a ``Corpus``:
    items      : list of dicts {id, image, text (or None), path (tuple of node names, root→leaf)}
    queries    : optional list of dicts {id, text, relevant: set(item ids)}  (for Recall@K)
    level_names: names of hierarchy levels, root→leaf

Datasets covered:
    * Stanford Online Products (SOP)   — super_class → class → image   (tail at class level)
    * iNaturalist 2021 (mini/val)       — kingdom → ... → species       (deep taxonomy, true long tail)
    * Amazon ESCI + SQID                — product_category path; queries with ESCI labels
    * COCO / Flickr30k (karpathy json)  — captions only, no hierarchy; used for Recall@K sanity check

All loaders are thin: they read the dataset's own index files and never download.
Put dataset roots in configs/*.yaml.
"""
from __future__ import annotations

import csv
import dataclasses
import json
import os
from collections import defaultdict
from typing import Dict, List, Optional, Sequence, Set, Tuple


@dataclasses.dataclass
class Corpus:
    name: str
    items: List[dict]
    level_names: List[str]
    queries: Optional[List[dict]] = None

    # --- helpers --------------------------------------------------------
    def node_sets(self, level: int) -> Dict[Tuple[str, ...], Set[int]]:
        """Map node (path prefix up to ``level``) → set of item indices."""
        out: Dict[Tuple[str, ...], Set[int]] = defaultdict(set)
        for i, it in enumerate(self.items):
            out[tuple(it["path"][: level + 1])].add(i)
        return dict(out)

    def labels(self, level: int) -> List[int]:
        """Integer label per item for the node at ``level`` (for NMI)."""
        keys = {}
        out = []
        for it in self.items:
            k = tuple(it["path"][: level + 1])
            out.append(keys.setdefault(k, len(keys)))
        return out

    def parent_child_pairs(self) -> Set[Tuple[Tuple[str, ...], Tuple[str, ...]]]:
        pairs = set()
        for it in self.items:
            p = tuple(it["path"])
            for l in range(1, len(p)):
                pairs.add((p[:l], p[:l + 1]))
        return pairs


# ---------------------------------------------------------------------------
# Stanford Online Products
# ---------------------------------------------------------------------------
def load_sop(root: str, split: str = "test", max_items: Optional[int] = None) -> Corpus:
    """Ebay_info.txt / Ebay_{train,test}.txt: image_id class_id super_class_id path"""
    fn = os.path.join(root, f"Ebay_{split}.txt")
    items = []
    with open(fn) as f:
        next(f)
        for line in f:
            img_id, cls, sup, rel = line.split()
            super_name = rel.split("/")[0].replace("_final", "")   # e.g. bicycle_final → bicycle
            items.append({
                "id": int(img_id),
                "image": os.path.join(root, rel),
                "text": None,
                "path": ("SOP", super_name, f"cls{cls}"),
            })
    if max_items:
        items = items[:max_items]
    return Corpus("sop", items, ["root", "super_class", "class"])


# ---------------------------------------------------------------------------
# iNaturalist 2021 (torchvision-style folder with the official json)
# ---------------------------------------------------------------------------
def load_inat2021(root: str, split: str = "val", max_items: Optional[int] = None,
                  ranks: Sequence[str] = ("kingdom", "phylum", "class", "order", "family", "genus", "name"),
                  filter_substring: Optional[str] = None, require_file: bool = False,
                  name: Optional[str] = None) -> Corpus:
    """filter_substring: keep only images whose file_name contains it (e.g. "_Aves_" for birds in train_mini).
    require_file: skip images not present on disk (use with a partial tar extraction)."""
    with open(os.path.join(root, f"{split}.json")) as f:
        ann = json.load(f)
    cats = {c["id"]: c for c in ann["categories"]}
    img_cat = {a["image_id"]: a["category_id"] for a in ann["annotations"]}
    items = []
    for im in ann["images"]:
        if filter_substring and filter_substring not in im["file_name"]:
            continue
        p = os.path.join(root, im["file_name"])
        if require_file and not os.path.exists(p):
            continue
        c = cats[img_cat[im["id"]]]
        items.append({"id": im["id"], "image": p, "text": c.get("common_name") or c["name"],
                      "path": ("iNat",) + tuple(str(c[r]) for r in ranks)})
    if max_items:
        items = items[:max_items]
    return Corpus(name or f"inat2021_{split}" if split != "val" else "inat2021", items, ["root"] + list(ranks))


def load_inat2018(root: str, split: str = "val", max_items: Optional[int] = None,
                  ranks: Sequence[str] = ("kingdom", "phylum", "class", "order", "family", "genus", "name")) -> Corpus:
    """iNaturalist 2018: root/{train,val}2018.json + root/train_val2018/<supercategory>/<cat id>/*.jpg
    (the 120 GB train_val2018.tar.gz holds both splits; val = 24,426 images, 8,142 species)."""
    with open(os.path.join(root, f"{split}2018.json")) as f:
        ann = json.load(f)
    cats = {c["id"]: c for c in ann["categories"]}
    img_cat = {a["image_id"]: a["category_id"] for a in ann["annotations"]}
    items = []
    for im in ann["images"]:
        c = cats[img_cat[im["id"]]]
        items.append({"id": im["id"], "image": os.path.join(root, im["file_name"]), "text": c["name"],
                      "path": ("iNat18",) + tuple(str(c[r]) for r in ranks)})
    if max_items:
        items = items[:max_items]
    return Corpus(f"inat2018_{split}", items, ["root"] + list(ranks))


# ---------------------------------------------------------------------------
# Amazon ESCI (shopping queries) + SQID image extension
# ---------------------------------------------------------------------------
def load_esci_sqid(esci_root: str, sqid_root: str, locale: str = "us",
                   max_items: Optional[int] = None) -> Corpus:
    """Expects:
         esci_root/shopping_queries_dataset_products.parquet
         esci_root/shopping_queries_dataset_examples.parquet
         sqid_root/images/<product_id>.jpg   (downloaded via the SQID scripts)
       Hierarchy = category path parsed from product_bullet_point / product_description is noisy,
       so we use the SQID-provided `category` column when present, else fall back to brand.
    """
    import pandas as pd

    prod = pd.read_parquet(os.path.join(esci_root, "shopping_queries_dataset_products.parquet"))
    ex = pd.read_parquet(os.path.join(esci_root, "shopping_queries_dataset_examples.parquet"))
    prod = prod[prod.product_locale == locale]
    ex = ex[ex.product_locale == locale]

    sqid_meta = os.path.join(sqid_root, "sqid_metadata.csv")
    cat_col = {}
    if os.path.exists(sqid_meta):
        with open(sqid_meta) as f:
            for row in csv.DictReader(f):
                cat_col[row["product_id"]] = row.get("category", "")

    items, idx = [], {}
    for r in prod.itertuples():
        img = os.path.join(sqid_root, "images", f"{r.product_id}.jpg")
        if not os.path.exists(img):
            continue
        cat = cat_col.get(r.product_id) or (r.product_brand or "unknown")
        path = ("ESCI",) + tuple(c.strip() for c in str(cat).split(">") if c.strip())
        idx[r.product_id] = len(items)
        items.append({"id": r.product_id, "image": img,
                      "text": f"{r.product_title}", "path": path})
        if max_items and len(items) >= max_items:
            break

    rel: Dict[str, Set[int]] = defaultdict(set)
    qtext: Dict[str, str] = {}
    for r in ex.itertuples():
        if r.esci_label in ("E", "S") and r.product_id in idx:
            rel[r.query_id].add(idx[r.product_id])
            qtext[r.query_id] = r.query
    queries = [{"id": q, "text": qtext[q], "relevant": rel[q]} for q in rel]
    depth = max(len(it["path"]) for it in items)
    return Corpus("esci_sqid", items, [f"level{i}" for i in range(depth)], queries)


# ---------------------------------------------------------------------------
# COCO / Flickr30k karpathy splits (retrieval sanity check only)
# ---------------------------------------------------------------------------
def load_karpathy(root: str, json_name: str = "dataset_flickr30k.json", split: str = "test") -> Corpus:
    with open(os.path.join(root, json_name)) as f:
        d = json.load(f)
    items, queries = [], []
    for im in d["images"]:
        if im["split"] != split:
            continue
        i = len(items)
        rel = os.path.join(im.get("filepath", ""), im["filename"])
        items.append({"id": im["imgid"], "image": os.path.join(root, rel),
                      "text": im["sentences"][0]["raw"], "path": ("captions",)})
        for s in im["sentences"]:
            queries.append({"id": s["sentid"], "text": s["raw"], "relevant": {i}})
    return Corpus(json_name.replace("dataset_", "").replace(".json", ""), items, ["root"], queries)


LOADERS = {
    "sop": load_sop,
    "inat2021": load_inat2021,
    "inat2018": load_inat2018,
    "esci_sqid": load_esci_sqid,
    "karpathy": load_karpathy,
}


try:  # five more taxonomy datasets (aircraft, cars, places, cifar100, imagenetv2)
    from .datasets_extra import EXTRA_LOADERS
    LOADERS.update(EXTRA_LOADERS)
except ImportError:
    pass
