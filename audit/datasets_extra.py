"""Five more taxonomy datasets. Each loader returns a Corpus (see datasets.py).

    fgvc_aircraft : manufacturer → family → variant        (official 3-level hierarchy)   10,000 images
    stanford_cars : make → model → model+year              (derived from class names)     8,041 test images
    places365     : [top → mid →] scene category            (official hierarchy CSV, else flat) 36,500 val images
    cifar100      : superclass → class                      (official)                     10,000 test images, 32 px
    imagenetv2    : WordNet ancestors at fixed depths → wnid (nltk WordNet)                10,000 images, 1,000 classes

Download instructions: scripts/get_datasets.sh
"""
from __future__ import annotations

import csv
import json
import os
from collections import defaultdict
from typing import List, Optional, Sequence

from .datasets import Corpus


# ---------------------------------------------------------------------------
# FGVC-Aircraft (fgvc-aircraft-2013b)
# ---------------------------------------------------------------------------
def load_fgvc_aircraft(root: str, split: str = "test", max_items: Optional[int] = None) -> Corpus:
    """root = .../fgvc-aircraft-2013b ; uses data/images_{manufacturer,family,variant}_<split>.txt"""
    d = os.path.join(root, "data")

    def read(level):
        out = {}
        with open(os.path.join(d, f"images_{level}_{split}.txt")) as f:
            for line in f:
                img, name = line.rstrip("\n").split(" ", 1)
                out[img] = name.strip()
        return out

    if split == "all":
        man, fam, var = {}, {}, {}
        for sp in ("trainval", "test"):
            m_, f_, v_ = (dict(l) for l in [[]] * 3)
            for level, store in (("manufacturer", man), ("family", fam), ("variant", var)):
                with open(os.path.join(d, f"images_{level}_{sp}.txt")) as f:
                    for line in f:
                        img, name = line.rstrip("\n").split(" ", 1)
                        store[img] = name.strip()
    else:
        man, fam, var = read("manufacturer"), read("family"), read("variant")
    items = []
    for img in sorted(var):
        items.append({"id": img, "image": os.path.join(d, "images", f"{img}.jpg"), "text": var[img],
                      "path": ("Aircraft", man[img], fam[img], var[img])})
    if max_items:
        items = items[:max_items]
    return Corpus("fgvc_aircraft", items, ["root", "manufacturer", "family", "variant"])


# ---------------------------------------------------------------------------
# Stanford Cars (HF tanganke/stanford_cars exported to folders by get_datasets.sh,
# or any folder layout with a labels.csv: image,label_name)
# ---------------------------------------------------------------------------
def load_stanford_cars(root: str, max_items: Optional[int] = None) -> Corpus:
    """root/labels.csv with columns image,label (e.g. 'Audi A5 Coupe 2012'); images under root/."""
    items = []
    with open(os.path.join(root, "labels.csv")) as f:
        for row in csv.DictReader(f):
            name = row["label"].strip()
            toks = name.split()
            year = toks[-1] if toks[-1].isdigit() else ""
            body = toks[:-1] if year else toks
            # make = first token, except two-word makes
            two_word = {"Aston": 2, "Land": 2, "Mercedes-Benz": 1, "AM": 2, "Rolls-Royce": 1}
            k = two_word.get(body[0], 1)
            make = " ".join(body[:k]); model = " ".join(body[k:]) or make
            items.append({"id": row["image"], "image": os.path.join(root, row["image"]), "text": name,
                          "path": ("Cars", make, f"{make} {model}", name)})
    if max_items:
        items = items[:max_items]
    return Corpus("stanford_cars", items, ["root", "make", "model", "model_year"])


# ---------------------------------------------------------------------------
# Places365 (val_256 + places365_val.txt + categories_places365.txt [+ hierarchy csv])
# ---------------------------------------------------------------------------
def load_places365(root: str, hierarchy_csv: Optional[str] = None, max_items: Optional[int] = None) -> Corpus:
    """root/val_256/Places365_val_*.jpg, root/places365_val.txt (file idx), root/categories_places365.txt (name idx).
    hierarchy_csv (optional): the official scene hierarchy from places2.csail.mit.edu — a CSV whose first column
    is the category (e.g. '/a/airfield') and remaining columns are level-1 / level-2 indicator flags. If absent,
    the corpus is flat (root → category) and only leaf-level survival is meaningful."""
    cats = {}
    with open(os.path.join(root, "categories_places365.txt")) as f:
        for line in f:
            name, idx = line.split()
            cats[int(idx)] = name
    parents = {}
    if hierarchy_csv and os.path.exists(hierarchy_csv):
        with open(hierarchy_csv) as f:
            rows = list(csv.reader(f))
        header, body = rows[0], rows[1:]
        # columns after the category are indicator flags for coarse groups; pick the first set flag per block
        l1_cols = [i for i, h in enumerate(header) if h.lower().startswith(("indoor", "outdoor"))]
        for r in body:
            cat = r[0].strip()
            l1 = next((header[i] for i in l1_cols if r[i].strip() in ("1", "1.0")), "unknown")
            rest = [header[i] for i in range(1, len(r)) if i not in l1_cols and r[i].strip() in ("1", "1.0")]
            parents[cat] = (l1, rest[0] if rest else l1)
    items = []
    with open(os.path.join(root, "places365_val.txt")) as f:
        for line in f:
            fn, idx = line.split()
            cat = cats[int(idx)]
            leaf = cat.split("/")[-1]
            if parents:
                l1, l2 = parents.get(cat, ("unknown", "unknown"))
                path = ("Places", l1, l2, leaf)
            else:
                path = ("Places", leaf)
            items.append({"id": fn, "image": os.path.join(root, "val_256", fn), "text": leaf.replace("_", " "),
                          "path": path})
    if max_items:
        items = items[:max_items]
    names = ["root", "indoor_outdoor", "scene_group", "category"] if parents else ["root", "category"]
    return Corpus("places365", items, names)


# ---------------------------------------------------------------------------
# CIFAR-100 (exported by get_datasets.sh to root/<split>/<idx>.png + labels.csv)
# ---------------------------------------------------------------------------
def load_cifar100(root: str, split: str = "test", max_items: Optional[int] = None) -> Corpus:
    items = []
    with open(os.path.join(root, split, "labels.csv")) as f:
        for row in csv.DictReader(f):
            items.append({"id": row["image"], "image": os.path.join(root, split, row["image"]),
                          "text": row["fine"], "path": ("CIFAR100", row["coarse"], row["fine"])})
    if max_items:
        items = items[:max_items]
    return Corpus("cifar100", items, ["root", "superclass", "class"])


# ---------------------------------------------------------------------------
# ImageNetV2 (matched-frequency) with WordNet ancestors as coarse levels
# ---------------------------------------------------------------------------
def wordnet_path(wnid: str, depths: Sequence[int] = (3, 5, 8)) -> List[str]:
    """Ancestor synset names at fixed depths below 'entity' along the longest hypernym path, then the leaf."""
    from nltk.corpus import wordnet as wn

    syn = wn.synset_from_pos_and_offset("n", int(wnid[1:]))
    chain = max(syn.hypernym_paths(), key=len)       # root → leaf
    out = []
    for d in depths:
        out.append(chain[min(d, len(chain) - 1)].name())
    out.append(syn.name())
    return out


def load_imagenetv2(root: str, class_index_json: str, depths: Sequence[int] = (3, 5, 8),
                    max_items: Optional[int] = None) -> Corpus:
    """root/imagenetv2-matched-frequency-format-val/<0..999>/*.jpeg ; class_index_json = Keras
    imagenet_class_index.json mapping index → [wnid, name]."""
    idx = json.load(open(class_index_json))
    sub = os.path.join(root, "imagenetv2-matched-frequency-format-val")
    base = sub if os.path.isdir(sub) else root
    items = []
    for ci in sorted(os.listdir(base), key=lambda s: int(s) if s.isdigit() else 10**9):
        d = os.path.join(base, ci)
        if not os.path.isdir(d) or not ci.isdigit():
            continue
        wnid, name = idx[str(int(ci))]
        path = ("ImageNet",) + tuple(wordnet_path(wnid, depths))
        for fn in sorted(os.listdir(d)):
            items.append({"id": f"{ci}/{fn}", "image": os.path.join(d, fn), "text": name.replace("_", " "),
                          "path": path})
    if max_items:
        items = items[:max_items]
    return Corpus("imagenetv2", items, ["root"] + [f"wn_depth{d}" for d in depths] + ["class"])


# ---------------------------------------------------------------------------
# Grocery Store dataset (Klasson et al., WACV'19): natural product images with a
# 3-level hierarchy encoded in the folder path, e.g. Fruit/Apple/Golden-Delicious.
# 5,125 images, 81 fine classes, 43 coarse, 3 top groups.  git clone of the repo.
# ---------------------------------------------------------------------------
def load_grocery(root: str, splits: Sequence[str] = ("train", "val", "test"), max_items: Optional[int] = None) -> Corpus:
    d = os.path.join(root, "dataset")
    items = []
    for sp in splits:
        with open(os.path.join(d, f"{sp}.txt")) as f:
            for line in f:
                rel = line.split(",")[0].strip()
                if not rel:
                    continue
                parts = rel.split("/")              # split/top/coarse/fine/file.jpg
                comps = parts[1:-1]
                if len(comps) < 2:
                    continue
                while len(comps) < 3:               # pad rare shallow paths so every leaf has depth 3
                    comps = comps + [comps[-1]]
                items.append({"id": rel, "image": os.path.join(d, rel), "text": comps[-1].replace("-", " "),
                              "path": ("Grocery",) + tuple(comps[:3])})
    if max_items:
        items = items[:max_items]
    return Corpus("grocery", items, ["root", "group", "coarse", "fine"])


EXTRA_LOADERS = {
    "fgvc_aircraft": load_fgvc_aircraft,
    "stanford_cars": load_stanford_cars,
    "places365": load_places365,
    "cifar100": load_cifar100,
    "imagenetv2": load_imagenetv2,
    "grocery": load_grocery,
}
