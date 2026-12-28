#!/usr/bin/env bash
# Recompute the DeiT paired NCR bootstrap with the primary (joint-across-seeds) procedure. CPU only, ~1 min.
# Reads the archived survival_*.json records under runs_deit; writes report/deit/paired_ncr.csv (old file kept as paired_ncr_v1.csv).
# Usage (Colab, from /content/KEPT):  bash scripts/paired_rerun.sh
set -e
D=${KEPT_DRIVE:-/content/drive/MyDrive/kept_runs}
OUT=${KEPT_RUNS:-runs_deit}
[ -d $OUT/imagenetv2 ] || rsync -ah $D/runs_deit/ $OUT/
mkdir -p report/deit
[ -f report/deit/paired_ncr.csv ] && mv report/deit/paired_ncr.csv report/deit/paired_ncr_v1.csv
for spec in "imagenetv2 4" "sop 2"; do
  set -- $spec; DS=$1; LVL=$2; RUN=$OUT/$DS
  python scripts/37_paired_ncr.py --run $RUN --level $LVL --out report/deit/paired_ncr.csv \
    --pairs deit_base_dist:deit_base deit_small_dist:deit_small deit_tiny_dist:deit_tiny | grep -v appended
  if [ -f $RUN/survival_deit_base_dist_cls.json ]; then
    python scripts/37_paired_ncr.py --run $RUN --level $LVL --out report/deit/paired_ncr.csv \
      --pairs deit_base_dist_cls:deit_base deit_small_dist_cls:deit_small deit_tiny_dist_cls:deit_tiny \
              deit_base_dist:deit_base_dist_cls deit_small_dist:deit_small_dist_cls deit_tiny_dist:deit_tiny_dist_cls | grep -v appended
  fi
done
rsync -ah report/deit/paired_ncr.csv $D/report/deit/ 2>/dev/null || true
echo "### DONE: share report/deit/paired_ncr.csv (and this output)"
