#!/usr/bin/env bash
# Download and lay out the five extra taxonomy datasets under /data (Colab: run with `!bash scripts/get_datasets.sh <name>`).
# Usage: bash scripts/get_datasets.sh {sop|cars|aircraft|inat_birds|inat_val|imagenetv2|cifar100|places|grocery|clipkd|all}
set -e
D=${DATA_ROOT:-/data}; mkdir -p "$D"

aircraft() {
  cd "$D"
  [ -d fgvc-aircraft-2013b ] || { wget -c https://www.robots.ox.ac.uk/~vgg/data/fgvc-aircraft/archives/fgvc-aircraft-2013b.tar.gz && tar xzf fgvc-aircraft-2013b.tar.gz; }
  ls fgvc-aircraft-2013b/data | head -3
}

cars() {   # HF tanganke/stanford_cars → folder + labels.csv (test split, 8,041 images)
  python3 - <<'PY'
import os, csv
from datasets import load_dataset
root = os.path.join(os.environ.get("DATA_ROOT", "/data"), "stanford_cars"); os.makedirs(root, exist_ok=True)
ds = load_dataset("tanganke/stanford_cars", split="test")
names = ds.features["label"].names
with open(os.path.join(root, "labels.csv"), "w", newline="") as f:
    w = csv.writer(f); w.writerow(["image", "label"])
    for i, ex in enumerate(ds):
        fn = f"{i:05d}.jpg"; ex["image"].convert("RGB").save(os.path.join(root, fn), quality=92)
        w.writerow([fn, names[ex["label"]]])
print("cars:", len(ds), "images →", root)
PY
}

places() {
  cd "$D"; mkdir -p places365 && cd places365
  [ -d val_256 ] || { wget -c http://data.csail.mit.edu/places/places365/val_256.tar && tar xf val_256.tar; }
  [ -f places365_val.txt ] || { wget -c http://data.csail.mit.edu/places/places365/filelist_places365-standard.tar && tar xf filelist_places365-standard.tar; }
  echo "optional: put the official scene hierarchy CSV at $D/places365/scene_hierarchy_places365.csv (from places2.csail.mit.edu/download.html)"
  ls | head
}

cifar100() {   # torchvision → PNGs + labels.csv (coarse, fine)
  python3 - <<'PY'
import os, csv, torchvision
root = os.path.join(os.environ.get("DATA_ROOT", "/data"), "cifar100")
for split, train in (("test", False),):
    ds = torchvision.datasets.CIFAR100(root=root, train=train, download=True)
    coarse = _coarse_names = ["aquatic_mammals","fish","flowers","food_containers","fruit_and_vegetables","household_electrical_devices",
        "household_furniture","insects","large_carnivores","large_man-made_outdoor_things","large_natural_outdoor_scenes",
        "large_omnivores_and_herbivores","medium_mammals","non-insect_invertebrates","people","reptiles","small_mammals","trees","vehicles_1","vehicles_2"]
    import pickle
    meta = pickle.load(open(os.path.join(root, "cifar-100-python", split), "rb"), encoding="latin1")
    coarse_labels = meta["coarse_labels"]
    out = os.path.join(root, split); os.makedirs(out, exist_ok=True)
    with open(os.path.join(out, "labels.csv"), "w", newline="") as f:
        w = csv.writer(f); w.writerow(["image", "coarse", "fine"])
        for i, (img, y) in enumerate(ds):
            fn = f"{i:05d}.png"; img.save(os.path.join(out, fn))
            w.writerow([fn, coarse[coarse_labels[i]], ds.classes[y]])
    print("cifar100:", len(ds), "→", out)
PY
}

imagenetv2() {
  cd "$D"; mkdir -p imagenetv2 && cd imagenetv2
  A=imagenetv2-matched-frequency.tar.gz
  # NOTE: despite the name this HF file is an uncompressed tar (~1.26 GB); `tar xf` sniffs the format.
  # A crashed earlier attempt can leave a short/HTML file that `wget -c` then treats as complete.
  [ -f "$A" ] && [ "$(stat -c %s "$A")" -lt 1000000000 ] && { echo "removing truncated $A"; rm -f "$A"; }
  [ -d imagenetv2-matched-frequency-format-val ] || { wget -q "https://huggingface.co/datasets/vaishaal/ImageNetV2/resolve/main/$A" && tar xf "$A"; } || echo "ImageNetV2 archive failed; see README (huggingface_hub fallback)"
  [ -f imagenet_class_index.json ] || wget -q https://storage.googleapis.com/download.tensorflow.org/data/imagenet_class_index.json
  python3 -c "import nltk; nltk.download('wordnet', quiet=True); nltk.download('omw-1.4', quiet=True)"
  ls | head
}

sop() {   # Stanford Online Products (official zip, 2.9 GB; http mirror of the ftp)
  cd "$D"
  [ -d Stanford_Online_Products ] || { wget -c -q --show-progress http://ftp.cs.stanford.edu/cs/cvgl/Stanford_Online_Products.zip && unzip -q Stanford_Online_Products.zip && rm -f Stanford_Online_Products.zip; }
  ls Stanford_Online_Products | head -3
}

inat_val() {   # iNat 2021 validation set (100,000 images, 8.4 GB) + val.json
  cd "$D"; mkdir -p inat2021 && cd inat2021
  [ -f val.json ] || { wget -q -O - https://ml-inat-competition-datasets.s3.amazonaws.com/2021/val.json.tar.gz | tar xz; }
  [ -d val ] || { wget -O - https://ml-inat-competition-datasets.s3.amazonaws.com/2021/val.tar.gz | tar xz; }
  ls val | wc -l
}

inat_birds() {   # iNat 2021 train_mini, birds only, streamed so only Aves folders touch disk (~3.5 GB)
  cd "$D"; mkdir -p inat2021 && cd inat2021
  [ -f train_mini.json ] || { wget -q -O - https://ml-inat-competition-datasets.s3.amazonaws.com/2021/train_mini.json.tar.gz | tar xz; }
  [ -d train_mini ] || { wget -O - https://ml-inat-competition-datasets.s3.amazonaws.com/2021/train_mini.tar.gz | tar xz --wildcards 'train_mini/*_Aves_*'; }
  ls train_mini | wc -l
}

inat2018() {   # WARNING: 120 GB archive holding train+val; only run on a machine with the disk for it
  cd "$D"; mkdir -p inat2018 && cd inat2018
  [ -f val2018.json ] || { wget -q -O - https://ml-inat-competition-datasets.s3.amazonaws.com/2018/val2018.json.tar.gz | tar xz; }
  [ -d train_val2018 ] || { wget -O - https://ml-inat-competition-datasets.s3.amazonaws.com/2018/train_val2018.tar.gz | tar xz; }
}

clipkd() {   # CLIP-KD (CVPR'24) checkpoints: LAION-400M ViT-L/14 teacher; students + no-KD baselines on CC3M+12M
  mkdir -p checkpoints/clipkd && cd checkpoints/clipkd
  B=https://github.com/winycg/CLIP-KD/releases/download/CLIP-KDv0.1
  for f in ViT-L-14_laion400m_kd_ViT-B-16_cc3m_12m_ep32.pt ViT_B_16_cc3m_12m_ep32.pt \
           ViT-L-14_laion400m_kd_ViT-T-16_cc3m_12m_ep32.pt ViT_T_16_cc3m_12m_ep32.pt; do
    [ -f "$f" ] || wget -q "$B/$f" || echo "could not fetch $f — check file names at github.com/winycg/CLIP-KD/releases"
  done
  ls -la
}

grocery() {   # Grocery Store dataset (WACV'19): 5k product images, 3-level hierarchy in the folder path
  cd "$D"
  [ -d GroceryStoreDataset ] || git clone -q --depth 1 https://github.com/marcusklasson/GroceryStoreDataset.git
  ls GroceryStoreDataset/dataset | head
}

case "${1:-all}" in
  sop) sop;; inat_val) inat_val;; inat_birds) inat_birds;; inat2018) inat2018;;
  aircraft) aircraft;; cars) cars;; places) places;; cifar100) cifar100;; imagenetv2) imagenetv2;;
  clipkd) clipkd;; grocery) grocery;;
  all) sop; cars; aircraft; inat_birds; imagenetv2; cifar100; places; grocery; clipkd;;
  *) echo "unknown: $1";;
esac
