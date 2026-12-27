#!/bin/bash
# dino_extra.sh — the two items the review notes as missing for the DINOv2 replication:
#   (a) NCR with pointwise 95% bootstrap intervals, from the same upstream validator used for the primary table;
#   (b) per-concept image-to-image Recall@1 / Recall@10 / mAP@R exports (17_export), from which model-level mAP@R
#       ratios are read.  Reads runs_dino/ (already computed by dino.sh); writes report/dino/ only.  CPU, ~10-20 min.
set -euo pipefail
cd "${KEPT_ROOT:-/content/KEPT}"
D="${KEPT_RUNS:-/content/drive/MyDrive/kept_runs}"
REF=dinov2_vitg14; ST="dinov2_vitl14 dinov2_vitb14 dinov2_vits14"; PCA=${REF}_pca512
export KEPT_TEACHER=$REF
stamp() { date +%H:%M; }
mkdir -p report/dino
echo "### (a) validator with bootstrap intervals $(stamp)"
python scripts/KEPT_validate_upstream_v2.py --runs runs_dino --check-partitions --bootstrap 1000 --out report/dino/dino_validated.csv 2>&1 | tail -5
echo "### (b) per-concept ranking exports $(stamp)"
for spec in "stanford_cars 3" "fgvc_aircraft 3" "imagenetv2 4" "sop 2"; do
  set -- $spec; DS=$1; LVL=$2
  echo "--- $DS level $LVL $(stamp)"
  python scripts/17_export.py --run runs_dino/$DS --students $ST $PCA --level $LVL --seeds 0 1 2 --out report/dino 2>&1 | tail -2
done
python - <<'EOF'
# model-level mAP@R (mean over concepts, seed-0 rows) and ratio to the teacher, from the exports just written
import csv, glob, collections
for f in sorted(glob.glob("report/dino/export_*.csv")):
    rows = [r for r in csv.DictReader(open(f)) if r["seed"] == "0"]
    by = collections.defaultdict(list); ref = {}
    for r in rows:
        if r["student_map"] == "" or r["reference_map"] == "": continue
        by[r["student_checkpoint"]].append(float(r["student_map"])); ref[r["concept_id"]] = float(r["reference_map"])
    tm = sum(ref.values()) / len(ref)
    print(f, "teacher mAP@R %.3f" % tm, {s: "%.3f (%.3f)" % (sum(v)/len(v), sum(v)/len(v)/tm) for s, v in sorted(by.items())})
EOF
rsync -ah report/dino/ $D/report/dino/ >/dev/null 2>&1 || true
unset KEPT_TEACHER
echo "### DONE $(stamp) — share report/dino/dino_validated.csv and report/dino/export_*.csv (plus this log)"
