#!/bin/bash
# inv2_k15.sh — graph-size sensitivity in the small-support regime: rebuild the ImageNet-V2 DFN-family audit with
# k=15 (10 images per class, so k exceeds the class size) into a NEW run directory runs/imagenetv2_k15 and compare
# with the primary k=8 audit.  CPU only, ~15-25 min.  Nothing in runs/imagenetv2 is modified.
# Usage:  bash scripts/inv2_k15.sh
set -euo pipefail
cd /content/KEPT
D=/content/drive/MyDrive/kept_runs
DFN=openclip_vitl14_dfn2b
SRC=runs/imagenetv2; RUN=runs/imagenetv2_k15
ST="mobileclip2_s0 mobileclip2_s2 mobileclip2_b mobileclip2_l14 scratch_vitb16_dfn2b"
export KEPT_TEACHER=$DFN
stamp() { date +%H:%M; }
mkdir -p report/k15 $RUN
trap 'echo "### FAILED at $(stamp)"' ERR

echo "### setup $(stamp)"
cp $SRC/corpus.json $RUN/
for m in $DFN ${DFN}_pca512 $ST; do
  mkdir -p $RUN/$m
  for f in items.npy item_ids.json meta.json item_texts.npy queries.npy; do
    [ -f $SRC/$m/$f ] && [ ! -f $RUN/$m/$f ] && ln -s $(realpath $SRC/$m/$f) $RUN/$m/$f || true
  done
done
# the reference is re-bisected at k=15 (fresh partitions); students and the PCA control reuse its resolutions
echo "### cluster k=15 $(stamp)"
python scripts/03_cluster.py --run $RUN --models $DFN $ST ${DFN}_pca512 --seeds 0 1 2 --match_gt --coarse leiden --k 15 --force_reference \
    2>&1 | tee report/k15/cluster.log | grep -i "matched resolutions\|leaf resolution\|clusters per level\|warning\|error\|recomputing" || true
python -c "import numpy as np; z=np.load('$RUN/$DFN/induced_seed0.npz'); print('k15 reference resolutions', [round(float(r),3) for r in z['resolutions']], 'clusters', (z['partitions'].max(axis=1)+1).tolist())"
python -c "import numpy as np; z=np.load('$SRC/$DFN/induced_seed0.npz'); print('k8  reference resolutions', [round(float(r),3) for r in z['resolutions']], 'clusters', (z['partitions'].max(axis=1)+1).tolist())"
python scripts/30_check_k.py --runs runs --dirs imagenetv2_k15 --models $DFN $ST --ks 8 15 --out report/k15/k_check.csv 2>&1 | tail -7
echo "### scores $(stamp)"
python scripts/07_controls.py --run $RUN --teacher $DFN --ceiling --tau 0.3 --min_nodes 10 --seeds 0 1 2 2>&1 | tail -1
python scripts/04_survival.py --run $RUN --students $ST ${DFN}_pca512 --tau 0.3 --seeds 0 1 2 2>&1 | tail -2
python scripts/08_levels.py --run $RUN --students $ST ${DFN}_pca512 --bootstrap 1000 --min_nodes 10 2>&1 | tail -8 | tee report/k15/levels_imagenetv2_k15.txt
python scripts/08_levels.py --run $SRC --students $ST ${DFN}_pca512 --bootstrap 0 --min_nodes 10 2>&1 | tail -8 | tee report/k15/levels_imagenetv2_k8.txt
python scripts/19_reverse.py --run $RUN --students $ST --levels 4 --out report/k15 2>&1 | tail -2
python scripts/31_collisions.py --runs runs --dirs imagenetv2_k15 --out report/k15/collisions_k15.csv 2>&1 | tail -3
python scripts/33_failure_modes.py --runs runs --dirs imagenetv2_k15 --out report/k15/failure_modes_k15.csv 2>&1 | tail -3
unset KEPT_TEACHER
rsync -ah report/k15/ $D/report/k15/ >/dev/null 2>&1 || true
echo "### DONE $(stamp) — share report/k15/ (levels_*.txt, reverse_*.csv, k_check.csv, collisions_k15.csv, failure_modes_k15.csv) and the resolution lines"
