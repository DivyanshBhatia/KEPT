#!/bin/bash
# deit.sh — a third training paradigm: SUPERVISED distillation with a convolutional teacher.  DeiT-Ti/S/B "distilled"
# were trained with hard-label distillation from RegNetY-16GF (the teacher here); the non-distilled DeiT-Ti/S/B are the
# same architectures without a teacher (scratch comparisons, like scratch ViT-B/16 for MobileCLIP).  Audited on Cars,
# Aircraft, IN-V2 and SOP with each corpus's k and tau.  Image-only (no text steps).  Writes to a SEPARATE tree
# runs_deit/<ds>; the frozen archive in runs/ is untouched.  Phase 1 (embedding) is light: the largest model is 84M
# params, so a T4 finishes the four corpora in roughly 20-30 min; phase 2 is CPU.
# Usage:  bash scripts/deit.sh [phase]      phase 1 = embed, phase 2 = cluster/ceiling/retention/levels/reverse/retrieval/collisions/failure modes
set -euo pipefail
cd /content/KEPT
D=/content/drive/MyDrive/kept_runs
OUT=runs_deit
REF=regnety160_deit
ST="deit_base_dist deit_small_dist deit_tiny_dist deit_base deit_small deit_tiny"
export KEPT_TEACHER=$REF
START=${1:-1}
stamp() { date +%H:%M; }
mkdir -p report/deit $OUT
trap 'echo "### FAILED at $(stamp) — rerun: bash scripts/deit.sh <phase>"' ERR

python - <<'EOF'
import timm, torch
print("timm", timm.__version__, "cuda", torch.cuda.is_available(), torch.cuda.get_device_name(0) if torch.cuda.is_available() else "")
print([m for m in timm.list_models(pretrained=True) if m in ("regnety_160.deit_in1k",) or ("deit_" in m and "224.fb_in1k" in m)])
EOF

if [ "$START" -le 1 ]; then
  echo "### PHASE 1 embed $(stamp)"
  for DS in stanford_cars fgvc_aircraft imagenetv2 sop; do
    echo "--- $DS $(stamp)"
    python scripts/01_embed.py --config configs/$DS.yaml --models $REF $ST --out $OUT --batch 128 2>&1 | grep -v Warning | tail -5
    rsync -ah $OUT/ $D/runs_deit/ >/dev/null 2>&1 || true
  done
fi

if [ "$START" -le 2 ]; then
  echo "### PHASE 2 audit $(stamp)"
  for spec in "stanford_cars 8 0.5 3" "fgvc_aircraft 15 0.3 3" "imagenetv2 8 0.3 4" "sop 8 0.5 2"; do
    set -- $spec; DS=$1; K=$2; TAU=$3; LVL=$4; RUN=$OUT/$DS
    echo "--- $DS k=$K tau=$TAU $(stamp)"
    python scripts/07_controls.py --run $RUN --teacher $REF --pca 512 2>&1 | tail -1 || true
    PCA=""; [ -d $RUN/${REF}_pca512 ] && PCA="${REF}_pca512"
    python scripts/03_cluster.py --run $RUN --models $REF $ST $PCA --seeds 0 1 2 --match_gt --coarse leiden --k $K 2>&1 | tail -3
    python scripts/07_controls.py --run $RUN --teacher $REF --ceiling --tau $TAU --min_nodes 10 --seeds 0 1 2 2>&1 | tail -1
    python scripts/04_survival.py --run $RUN --students $ST $PCA --tau $TAU --seeds 0 1 2 2>&1 | tail -2
    python scripts/08_levels.py --run $RUN --students $ST $PCA --bootstrap 1000 --min_nodes 10 2>&1 | tail -8 | tee report/deit/levels_${DS}.txt
    python scripts/19_reverse.py --run $RUN --students $ST --levels $LVL --out report/deit 2>&1 | tail -2
    python scripts/02_retrieval.py --run $RUN --models $REF $ST $PCA --mode image --level $LVL 2>&1 | tail -6 | tee report/deit/retrieval_${DS}.txt
    python scripts/30_check_k.py --runs $OUT --dirs $DS --models $REF $ST --ks $K --out report/deit/k_check_${DS}.csv 2>&1 | tail -5
    rsync -ah $OUT/ $D/runs_deit/ >/dev/null 2>&1 || true; rsync -ah report/deit/ $D/report/deit/ >/dev/null 2>&1 || true
  done
  python scripts/31_collisions.py --runs $OUT --dirs stanford_cars fgvc_aircraft imagenetv2 sop --out report/deit/collisions.csv 2>&1 | tail -3
  python scripts/33_failure_modes.py --runs $OUT --dirs stanford_cars fgvc_aircraft imagenetv2 sop --out report/deit/failure_modes.csv 2>&1 | tail -3
  rsync -ah report/deit/ $D/report/deit/ >/dev/null 2>&1 || true
fi
unset KEPT_TEACHER
echo "### DONE $(stamp) — share report/deit/ (levels_*.txt, retrieval_*.txt, reverse_*.csv, k_check_*.csv, collisions.csv, failure_modes.csv) and the phase logs"
