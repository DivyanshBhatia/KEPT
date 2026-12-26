#!/bin/bash
# xfam.sh — cross-family reference check: audit the MobileCLIP2 students (and the DFN scratch control) against the
# DataComp ViT-L/14 reference instead of the DFN one, on Cars, Aircraft, IN-V2 and SOP.  CPU only; the DataComp
# reference partitions already exist in runs/<ds> (from the MobileCLIP family); students are re-clustered at the
# DataComp resolutions into a NEW run directory runs/<ds>_xfam.  Nothing in runs/<ds> is modified.
# Usage:  bash scripts/xfam.sh            (about 25-40 min; restartable, skips finished corpora)
set -euo pipefail
cd /content/KEPT
D=/content/drive/MyDrive/kept_runs
REF=openclip_vitl14_datacomp
ST="mobileclip2_s0 mobileclip2_s2 mobileclip2_b mobileclip2_l14 scratch_vitb16_dfn2b"
export KEPT_TEACHER=$REF
stamp() { date +%H:%M; }
mkdir -p report/xfam
trap 'echo "### FAILED at $(stamp)"' ERR

for spec in "stanford_cars 8 0.5 3" "fgvc_aircraft 15 0.3 3" "imagenetv2 8 0.3 4" "sop 8 0.5 2"; do
  set -- $spec; DS=$1; K=$2; TAU=$3; LVL=$4
  SRC=runs/$DS; RUN=runs/${DS}_xfam
  echo "### $DS  k=$K tau=$TAU level=$LVL  $(stamp)"
  if [ -f $RUN/levels_done ]; then echo "  done already, skip"; continue; fi
  mkdir -p $RUN
  cp $SRC/corpus.json $RUN/
  # reference and its PCA control: copy whole dirs (partitions + resolutions included)
  for m in $REF ${REF}_pca512; do
    [ -d $RUN/$m ] || cp -r $SRC/$m $RUN/$m
  done
  # students: embeddings only (their archived partitions were induced at DFN resolutions and must not be reused)
  for m in $ST; do
    mkdir -p $RUN/$m
    for f in items.npy item_ids.json meta.json item_texts.npy queries.npy; do
      [ -f $SRC/$m/$f ] && [ ! -f $RUN/$m/$f ] && ln -s $(realpath $SRC/$m/$f) $RUN/$m/$f || true
    done
  done
  python scripts/03_cluster.py --run $RUN --models $REF $ST --seeds 0 1 2 --match_gt --coarse leiden --k $K 2>&1 | tail -3
  python scripts/07_controls.py --run $RUN --teacher $REF --ceiling --tau $TAU --min_nodes 10 --seeds 0 1 2 2>&1 | tail -1
  python scripts/04_survival.py --run $RUN --students $ST ${REF}_pca512 --tau $TAU --seeds 0 1 2 2>&1 | tail -2
  python scripts/30_check_k.py --runs runs --dirs ${DS}_xfam --models $REF $ST --ks $K --out report/xfam/k_check_${DS}.csv 2>&1 | tail -7
  python scripts/08_levels.py --run $RUN --students $ST ${REF}_pca512 --bootstrap 1000 --min_nodes 10 2>&1 | tail -8 | tee report/xfam/levels_${DS}.txt
  python scripts/19_reverse.py --run $RUN --students $ST --levels $LVL --out report/xfam 2>&1 | tail -2
  python scripts/23_teacher_agreement.py --run_a $SRC --run_b $RUN --students mobileclip2_s0 mobileclip2_s2 mobileclip2_b mobileclip2_l14 --level $LVL --out report/xfam 2>&1 | tail -6
  touch $RUN/levels_done
  rsync -ah report/xfam/ $D/report/xfam/ >/dev/null 2>&1 || true
done
unset KEPT_TEACHER
echo "### DONE $(stamp) — share report/xfam/ (levels_*.txt, reverse_*.csv, teacher_agreement_*.csv) and the cluster/survival log lines"
