#!/bin/bash
# deit_cls.sh — two optional DeiT follow-ups (review v8-14, items 3.1 and 3.3):
#   (A) class-token-only readout of the three DISTILLED DeiT checkpoints, so that distilled and non-distilled students
#       share the same readout (final class token).  New model dirs deit_{tiny,small,base}_dist_cls inside the existing
#       runs_deit tree (nothing already there is overwritten); IN-V2 and SOP only (Cars/Aircraft are unauditable
#       against this teacher).  Phase 1 needs the GPU (~5 min IN-V2, ~45 min SOP); phase 2 is CPU (~1 h, SOP survival).
#   (B) paired concept-bootstrap intervals for NCR differences: distilled minus non-distilled twin (token mean), class-token
#       distilled minus non-distilled twin, and token-mean minus class-token readout.  Seconds; needs only survival JSONs.
# Usage:  bash scripts/deit_cls.sh [phase]    phase 1 = embed (GPU), 2 = audit + validator/export (CPU), 3 = paired bootstrap only
# Phase 2 can be rerun on its own: it deletes the CLS students' partitions/survival files first and re-clusters them
# against the teacher's stored resolutions.
set -euo pipefail
cd "${KEPT_ROOT:-/content/KEPT}"
D="${KEPT_RUNS:-/content/drive/MyDrive/kept_runs}"
OUT=runs_deit
REF=regnety160_deit
CLS="deit_base_dist_cls deit_small_dist_cls deit_tiny_dist_cls"
export KEPT_TEACHER=$REF
START=${1:-1}
stamp() { date +%H:%M; }
mkdir -p report/deit
trap 'echo "### FAILED at $(stamp) — rerun: bash scripts/deit_cls.sh <phase>"' ERR

if [ "$START" -le 1 ]; then
  echo "### PHASE 1 embed (class token only) $(stamp)"
  for DS in imagenetv2 sop; do
    echo "--- $DS $(stamp)"
    python scripts/01_embed.py --config configs/$DS.yaml --models $CLS --out $OUT --batch 128 2>&1 | grep -v Warning | tail -3
    rsync -ah $OUT/ $D/runs_deit/ >/dev/null 2>&1 || true
  done
fi

if [ "$START" -le 2 ]; then
  echo "### PHASE 2 audit $(stamp)"
  for spec in "imagenetv2 8 0.3 4" "sop 8 0.5 2"; do
    set -- $spec; DS=$1; K=$2; TAU=$3; LVL=$4; RUN=$OUT/$DS
    echo "--- $DS k=$K tau=$TAU $(stamp)"
    # the teacher MUST be the first model so that its stored resolutions are reused (with students only, 03_cluster
    # treats the first student as the reference and bisects its own resolutions -- the validator flags that run)
    for M in $CLS; do rm -f $RUN/$M/induced_seed*.npz $RUN/survival_$M.json; done
    python scripts/03_cluster.py --run $RUN --models $REF $CLS --seeds 0 1 2 --match_gt --coarse leiden --k $K 2>&1 | tail -4
    python scripts/04_survival.py --run $RUN --students $CLS --tau $TAU --seeds 0 1 2 2>&1 | tail -2
    python scripts/08_levels.py --run $RUN --students $CLS --bootstrap 1000 --min_nodes 10 2>&1 | tail -8 | tee report/deit/levels_${DS}_cls.txt
    mkdir -p report/deit_cls
    python scripts/19_reverse.py --run $RUN --students $CLS --levels $LVL --out report/deit_cls 2>&1 | tail -1    # separate dir: keeps report/deit/reverse_*.csv intact
    cp -f report/deit_cls/reverse_${DS}.csv report/deit/reverse_${DS}_cls.csv
    python scripts/02_retrieval.py --run $RUN --models $REF $CLS --mode image --level $LVL 2>&1 | tail -4 | tee report/deit/retrieval_${DS}_cls.txt
    python scripts/30_check_k.py --runs $OUT --dirs $DS --models $CLS --ks $K --out report/deit/k_check_${DS}_cls.csv 2>&1 | tail -2
    python scripts/17_export.py --run $RUN --students $CLS --level $LVL --seeds 0 1 2 --out report/deit_cls 2>&1 | tail -1
  done
  python scripts/KEPT_validate_upstream_v2.py --runs $OUT --check-partitions --bootstrap 1000 --out report/deit/deit_validated_all.csv 2>&1 | tail -2
  rsync -ah $OUT/ $D/runs_deit/ >/dev/null 2>&1 || true; rsync -ah report/deit/ $D/report/deit/ >/dev/null 2>&1 || true
fi

if [ "$START" -le 3 ]; then
  echo "### PHASE 3 paired bootstrap $(stamp)"
  rm -f report/deit/paired_ncr.csv
  V=report/deit/deit_validated.csv
  for spec in "imagenetv2 4" "sop 2"; do
    set -- $spec; DS=$1; LVL=$2; RUN=$OUT/$DS
    python scripts/37_paired_ncr.py --run $RUN --level $LVL --validated $V --out report/deit/paired_ncr.csv \
      --pairs deit_base_dist:deit_base deit_small_dist:deit_small deit_tiny_dist:deit_tiny 2>&1 | grep -v appended
    if [ -f $RUN/survival_deit_base_dist_cls.json ]; then
      python scripts/37_paired_ncr.py --run $RUN --level $LVL --validated $V --out report/deit/paired_ncr.csv \
        --pairs deit_base_dist_cls:deit_base deit_small_dist_cls:deit_small deit_tiny_dist_cls:deit_tiny \
                deit_base_dist:deit_base_dist_cls deit_small_dist:deit_small_dist_cls deit_tiny_dist:deit_tiny_dist_cls 2>&1 | grep -v appended
    fi
  done
  rsync -ah report/deit/ $D/report/deit/ >/dev/null 2>&1 || true
fi
unset KEPT_TEACHER
echo "### DONE $(stamp) — share report/deit/paired_ncr.csv, levels_*_cls.txt, reverse_*_cls.csv, retrieval_*_cls.txt, k_check_*_cls.csv, deit_validated_all.csv and this log"
