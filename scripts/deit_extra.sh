#!/bin/bash
# deit_extra.sh — DeiT counterpart of dino_extra.sh:
#   (a) NCR with pointwise 95% bootstrap intervals, from the same upstream validator used for the primary table;
#   (b) per-concept image-to-image Recall@1 / Recall@10 / mAP@R exports (17_export), from which model-level mAP@R
#       ratios are read.  Reads runs_deit/ (already computed by deit.sh); writes report/deit/ only.  CPU, ~10-20 min.
set -euo pipefail
cd "${KEPT_ROOT:-/content/KEPT}"
D="${KEPT_RUNS:-/content/drive/MyDrive/kept_runs}"
REF=regnety160_deit; ST="deit_base_dist deit_small_dist deit_tiny_dist deit_base deit_small deit_tiny"; PCA=${REF}_pca512
export KEPT_TEACHER=$REF
stamp() { date +%H:%M; }
mkdir -p report/deit
echo "### (a) validator with bootstrap intervals $(stamp)"
python scripts/KEPT_validate_upstream_v2.py --runs runs_deit --check-partitions --bootstrap 1000 --out report/deit/deit_validated.csv 2>&1 | tail -5
echo "### (b) per-concept ranking exports $(stamp)"
for spec in "stanford_cars 3" "fgvc_aircraft 3" "imagenetv2 4" "sop 2"; do
  set -- $spec; DS=$1; LVL=$2
  echo "--- $DS level $LVL $(stamp)"
  python scripts/17_export.py --run runs_deit/$DS --students $ST $PCA --level $LVL --seeds 0 1 2 --out report/deit 2>&1 | tail -2
done
python - <<'EOF'
# model-level mAP@R (mean over concepts, seed-0 rows) and ratio to the teacher, from the exports just written
import csv, glob, collections
for f in sorted(glob.glob("report/deit/export_*.csv")):
    rows = [r for r in csv.DictReader(open(f)) if r["seed"] == "0"]
    by = collections.defaultdict(list); ref = {}
    for r in rows:
        if r["student_map"] == "" or r["reference_map"] == "": continue
        by[r["student_checkpoint"]].append(float(r["student_map"])); ref[r["concept_id"]] = float(r["reference_map"])
    tm = sum(ref.values()) / len(ref)
    print(f, "teacher mAP@R %.3f" % tm, {s: "%.3f (%.3f)" % (sum(v)/len(v), sum(v)/len(v)/tm) for s, v in sorted(by.items())})
EOF
rsync -ah report/deit/ $D/report/deit/ >/dev/null 2>&1 || true
unset KEPT_TEACHER
echo "### DONE $(stamp) — share report/deit/deit_validated.csv and report/deit/export_*.csv (plus this log)"
