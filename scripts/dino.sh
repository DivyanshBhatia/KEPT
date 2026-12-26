#!/bin/bash
# dino.sh — a non-CLIP, self-supervised distillation family: DINOv2 ViT-g/14 (teacher) with its distilled
# ViT-L/14, ViT-B/14 and ViT-S/14 students, audited on Cars, Aircraft, IN-V2 and SOP with each corpus's k and tau.
# Needs a GPU for embedding (phase 1); everything else is CPU.  Writes to a SEPARATE tree runs_dino/<ds>, so the
# frozen archive in runs/ is untouched.  Image-only models: no text queries, zero-shot or t2i steps.
# Usage:  bash scripts/dino.sh [phase]     phase 1 = embed (GPU, 45-90 min on a T4 for the four corpora with g/14;
#                                           set REF=dinov2_vitl14 below to skip g/14 and finish in ~15 min)
#                                           phase 2 = cluster, ceiling, retention, levels, reverse, image retrieval, collisions, failure modes (CPU)
set -euo pipefail
cd /content/KEPT
D=/content/drive/MyDrive/kept_runs
OUT=runs_dino
REF=${REF:-dinov2_vitg14}
if [ "$REF" = "dinov2_vitg14" ]; then ST="dinov2_vitl14 dinov2_vitb14 dinov2_vits14"; else ST="dinov2_vitb14 dinov2_vits14"; fi
export KEPT_TEACHER=$REF
START=${1:-1}
stamp() { date +%H:%M; }
mkdir -p report/dino $OUT
trap 'echo "### FAILED at $(stamp) — rerun: bash scripts/dino.sh <phase>"' ERR

python - <<'EOF'
import timm, torch
print("timm", timm.__version__, "cuda", torch.cuda.is_available(), torch.cuda.get_device_name(0) if torch.cuda.is_available() else "")
print([m for m in timm.list_models("*dinov2*") if "patch14" in m and "reg" not in m])
EOF

if [ "$START" -le 1 ]; then
  echo "### PHASE 1 embed $(stamp)"
  for DS in stanford_cars fgvc_aircraft imagenetv2 sop; do
    echo "--- $DS $(stamp)"
    python scripts/01_embed.py --config configs/$DS.yaml --models $REF $ST --out $OUT --batch 64 2>&1 | grep -v Warning | tail -5
    rsync -ah $OUT/ $D/runs_dino/ >/dev/null 2>&1 || true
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
    python scripts/08_levels.py --run $RUN --students $ST $PCA --bootstrap 1000 --min_nodes 10 2>&1 | tail -8 | tee report/dino/levels_${DS}.txt
    python scripts/19_reverse.py --run $RUN --students $ST --levels $LVL --out report/dino 2>&1 | tail -2
    python scripts/02_retrieval.py --run $RUN --models $REF $ST $PCA --mode image --level $LVL 2>&1 | tail -6 | tee report/dino/retrieval_${DS}.txt
    python scripts/30_check_k.py --runs $OUT --dirs $DS --models $REF $ST --ks $K --out report/dino/k_check_${DS}.csv 2>&1 | tail -5
    rsync -ah $OUT/ $D/runs_dino/ >/dev/null 2>&1 || true; rsync -ah report/dino/ $D/report/dino/ >/dev/null 2>&1 || true
  done
  python scripts/31_collisions.py --runs $OUT --dirs stanford_cars fgvc_aircraft imagenetv2 sop --out report/dino/collisions.csv 2>&1 | tail -3
  python scripts/33_failure_modes.py --runs $OUT --dirs stanford_cars fgvc_aircraft imagenetv2 sop --out report/dino/failure_modes.csv 2>&1 | tail -3
  rsync -ah report/dino/ $D/report/dino/ >/dev/null 2>&1 || true
fi
unset KEPT_TEACHER
echo "### DONE $(stamp) — share report/dino/ (levels_*.txt, retrieval_*.txt, reverse_*.csv, k_check_*.csv, collisions.csv, failure_modes.csv) and the phase logs"
