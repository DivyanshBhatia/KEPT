#!/bin/bash
# splithalf.sh — split-half audit / validation for the primary MobileCLIP2 family (DFN ViT-L/14 reference).
# Each leaf concept is split 50/50 (seed 0): the audit (clustering, resolution search, retention) runs on half A in a
# NEW tree runs_split/<ds>; Recall@1/Recall@10/AP@R and the centroid probe are then evaluated on half B only, which
# the audit never saw.  The frozen runs/ tree is read, never written.  CPU only.
# Corpora: those whose leaves keep >= 12 images per half (SOP and IN-V2 cannot be halved).
# Graph size follows the paper's rule applied to the halves (k=15 only when every leaf has >= 100 images -> k=8 here).
# Usage:  bash scripts/splithalf.sh            (all corpora)      bash scripts/splithalf.sh stanford_cars   (one)
set -euo pipefail
cd "${KEPT_ROOT:-/content/KEPT}"
D="${KEPT_RUNS:-/content/drive/MyDrive/kept_runs}"            # Drive mirror; harmless if absent
REF=openclip_vitl14_dfn2b
ST="mobileclip2_s0 mobileclip2_s2 mobileclip2_b mobileclip2_l14"
stamp() { date +%H:%M; }
mkdir -p report/split runs_split
trap 'echo "### FAILED at $(stamp) — rerun: bash scripts/splithalf.sh <corpus>"' ERR
ONLY=${1:-}
#            corpus          k   tau  leaf-level
for spec in "stanford_cars   8   0.5  3" "fgvc_aircraft 8 0.3 3" "cifar100 8 0.5 2" "inat2021_birds 8 0.3 7" "places365 8 0.5 1"; do
  set -- $spec; DS=$1; K=$2; TAU=$3; LVL=$4
  [ -n "$ONLY" ] && [ "$ONLY" != "$DS" ] && continue
  [ -d runs/$DS/$REF ] || { echo "--- $DS: runs/$DS/$REF missing, skipped"; continue; }
  echo "--- $DS k=$K tau=$TAU level=$LVL $(stamp)"
  python scripts/36_splithalf.py prepare --run runs/$DS --models $REF $ST --level $LVL --seed 0 --out runs_split 2>&1 | tail -2
  RUN=runs_split/$DS
  python scripts/03_cluster.py --run $RUN --models $REF $ST --seeds 0 1 2 --match_gt --coarse leiden --k $K 2>&1 | tail -3
  python scripts/07_controls.py --run $RUN --teacher $REF --ceiling --tau $TAU --min_nodes 10 --seeds 0 1 2 2>&1 | tail -1
  python scripts/04_survival.py --run $RUN --students $ST --tau $TAU --seeds 0 1 2 2>&1 | tail -2
  python scripts/08_levels.py --run $RUN --students $ST --bootstrap 1000 --min_nodes 10 2>&1 | tee report/split/levels_${DS}.txt | tail -8
  python scripts/36_splithalf.py evaluate --run runs/$DS --students $ST --level $LVL --out_runs runs_split --report report/split 2>&1 | tee -a report/split/evaluate_stdout.txt | grep "=="
  python scripts/30_check_k.py --runs runs_split --dirs $DS --models $REF $ST --ks $K --out report/split/k_check_${DS}.csv 2>&1 | tail -2
  rsync -ah runs_split/ $D/runs_split/ >/dev/null 2>&1 || true; rsync -ah report/split/ $D/report/split/ >/dev/null 2>&1 || true
done
echo "### DONE $(stamp) — share report/split/ (effects_split.csv, consequence_split_*.csv, levels_*.txt, k_check_*.csv, evaluate_stdout.txt)"
