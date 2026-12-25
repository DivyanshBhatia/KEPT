#!/bin/bash
# birds_k8.sh — rebuild the Birds DFN-family audit at k=8 (the paper's k rule), re-export everything that
# depends on it, and re-validate the whole archive (v6).  Usage:  bash scripts/birds_k8.sh [start_phase]
#   phase 0  archive the current (k=15) DFN-family partitions and scores           (1 min)
#   phase 1  re-bisect the DFN reference at k=8 and re-cluster its 11 students      (40-70 min)
#   phase 2  ceiling, retention, tau/match sweep, reverse retention, bucket levels  (15 min)
#   phase 3  retrieval consequences, probe, budgets, predictor, zero-shot, t2i, transfer (30-40 min)
#   phase 4  resolution check, re-ceiling, manifest, validator v6, tables, Fig. 1 data, zip (40 min)
# If the VM dies, rerun with the phase it died in:  bash scripts/birds_k8.sh 2
set -euo pipefail
cd /content/KEPT
D=/content/drive/MyDrive/kept_runs
DFN=openclip_vitl14_dfn2b
RUN=runs/inat2021_birds
S4="mobileclip2_s0 mobileclip2_s2 mobileclip2_b scratch_vitb16_dfn2b"
S5="mobileclip2_s0 mobileclip2_s2 mobileclip2_b mobileclip2_l14 scratch_vitb16_dfn2b"
S7="mobileclip2_s0 mobileclip2_s2 mobileclip2_b mobileclip2_l14 mobileclip2_s3 mobileclip2_s4 scratch_vitb16_dfn2b"
ALL="$S7 ${DFN}_pca512 mobileclip2_b_lin mobileclip2_s0_lin mobileclip2_l14_lin"
MC2="mobileclip2_s0 mobileclip2_s2 mobileclip2_b mobileclip2_l14"
export KEPT_TEACHER=$DFN
START=${1:-0}
PHASE=$START
mkdir -p report runs_excluded report/common
stamp() { date +%H:%M; }
sync() { rsync -ah --partial runs/ $D/runs/ >/dev/null 2>&1 || true; rsync -ah report/ $D/report/ >/dev/null 2>&1 || true
         rsync -ah runs_excluded/ $D/runs_excluded/ >/dev/null 2>&1 || true; echo "synced $(stamp)"; }
trap 'echo "### FAILED in phase $PHASE at $(stamp) — rerun: bash scripts/birds_k8.sh $PHASE"' ERR

# ---------------------------------------------------------------- phase 0: archive
if [ "$START" -le 0 ]; then
  PHASE=0; echo "### PHASE 0 archive $(stamp)"
  A=runs_excluded/inat2021_birds_dfn_k15_archive
  if [ -d $A ]; then
    echo "archive exists, not overwritten: $A"
  else
    mkdir -p $A
    for m in $DFN $ALL; do mkdir -p $A/$m; cp $RUN/$m/induced_seed*.npz $RUN/$m/meta.json $A/$m/; done
    cp $RUN/survival_*.json $RUN/corpus.json $A/
    cp $RUN/ceiling_*.json $RUN/resolutions.json $A/ 2>/dev/null || true
    echo "archived $(ls $A/*/induced_seed*.npz | wc -l) partition files and $(ls $A/survival_*.json | wc -l) survival files"
  fi
  sync
fi

# ---------------------------------------------------------------- phase 1: re-cluster at k=8
if [ "$START" -le 1 ]; then
  PHASE=1; echo "### PHASE 1 re-cluster at k=8 $(stamp)"
  rm -f $RUN/$DFN/induced_seed*.npz
  for m in $ALL; do rm -f $RUN/$m/induced_seed*.npz; done
  python scripts/03_cluster.py --run $RUN --models $DFN $ALL --seeds 0 1 2 --match_gt --coarse leiden --k 8 --force_reference \
      2>&1 | tee report/birds_k8_cluster.log | grep -i "matched resolutions\|leaf resolution\|clusters per level\|warning\|error\|recomputing"
  python -c "import numpy as np; z=np.load('$RUN/$DFN/induced_seed0.npz'); print('reference resolutions', [round(float(r),2) for r in z['resolutions']], 'clusters', (z['partitions'].max(axis=1)+1).tolist())"
  python scripts/30_check_k.py --runs runs --dirs inat2021_birds --models $DFN $ALL --ks 8 15 --out report/k_check_birds_k8.csv | tail -14
  sync
fi

# ---------------------------------------------------------------- phase 2: scores
if [ "$START" -le 2 ]; then
  PHASE=2; echo "### PHASE 2 ceiling, retention, sweep, reverse, levels $(stamp)"
  python scripts/07_controls.py --run $RUN --teacher $DFN --ceiling --tau 0.3 --min_nodes 10 --seeds 0 1 2 2>&1 | tail -2
  python scripts/04_survival.py --run $RUN --students $ALL --seeds 0 1 2 --tau 0.3 2>&1 | grep -A3 "=="
  python scripts/16_ablate.py --run $RUN --config configs/inat2021_birds.yaml --teacher $DFN --students $S4 \
      --taus 0.3 0.5 0.7 --matches best union --base_k 8 --base_tau 0.3 --level 7 --min_nodes 10 --out report > report/ablation_birds_k8.txt 2>&1
  tail -12 report/ablation_birds_k8.txt
  python scripts/19_reverse.py --run $RUN --students $S7 --levels 7 --out report 2>&1 | tail -3
  python scripts/08_levels.py --run $RUN --students $S7 --bootstrap 1000 --min_nodes 10 > report/levels_inat2021_birds.txt 2>&1
  tail -2 report/levels_inat2021_birds.txt
  sync
fi

# ---------------------------------------------------------------- phase 3: downstream
if [ "$START" -le 3 ]; then
  PHASE=3; echo "### PHASE 3 downstream $(stamp)"
  python scripts/17_export.py --run $RUN --students $S5 --level 7 --out report 2>&1 | tail -1
  python scripts/18_consequence.py --exports report/export_inat2021_birds.csv --out report 2>&1 | tail -2
  python scripts/20_probe.py --run $RUN --students $MC2 --level 7 --out report 2>&1 | tail -2
  python scripts/22_budget.py --consequence report/consequence_inat2021_birds.csv --probe report/probe_inat2021_birds.csv \
      --boot 2000 --out report > report/budget_inat2021_birds.txt 2>&1; tail -3 report/budget_inat2021_birds.txt
  python scripts/22_budget.py --consequence report/consequence_inat2021_birds.csv --probe report/probe_inat2021_birds.csv \
      --common_probe --boot 2000 --out report/common > report/common_inat2021_birds.txt 2>&1; tail -3 report/common_inat2021_birds.txt
  python scripts/05_predict.py --run $RUN --students $MC2 --level 7 > report/predict_birds.txt 2>&1; tail -8 report/predict_birds.txt
  python scripts/14_zeroshot.py --run $RUN --students $MC2 --level 7 > report/zeroshot_birds.txt 2>&1; tail -8 report/zeroshot_birds.txt
  python scripts/25_text2image.py --run $RUN --export report/export_inat2021_birds.csv 2>&1 | tail -1
  python scripts/18_consequence.py --exports report/export_t2i_inat2021_birds.csv --out report 2>&1 | tail -1
  LEI=runs/inat2021_leiden; [ -d $LEI ] || LEI=runs_excluded/inat2021_leiden
  PAIRS="runs/sop:2:mobileclip2_b runs/sop:2:mobileclip_b runs/sop:2:tinyclip_vit63m32 runs/inat2021_birds:7:mobileclip2_b runs/inat2021_birds:7:mobileclip_b $LEI:6:mobileclip2_b runs/imagenetv2:4:mobileclip2_b runs/imagenetv2:4:mobileclip_b runs/imagenetv2:4:tinyclip_vit63m32 runs/stanford_cars:3:mobileclip2_s0 runs/stanford_cars:3:mobileclip_b runs/stanford_cars:3:tinyclip_vit63m32 runs/fgvc_aircraft:3:mobileclip2_b runs/cifar100:2:mobileclip2_s0"
  if [ -f $LEI/survival_mobileclip2_b.json ]; then
    KEPT_TEACHER= python scripts/15_transfer.py --pairs $PAIRS --group pair   --out report/transfer_pair --features_csv report/transfer_features.csv 2>&1 | tail -3
    KEPT_TEACHER= python scripts/15_transfer.py --pairs $PAIRS --group corpus --out report/transfer_corpus 2>&1 | tail -2
    KEPT_TEACHER= python scripts/15_transfer.py --pairs $PAIRS --group family --out report/transfer_family 2>&1 | tail -2
  else
    echo "transfer skipped: $LEI/survival_mobileclip2_b.json not found"
  fi
  sync
fi

# ---------------------------------------------------------------- phase 4: validation v6
if [ "$START" -le 4 ]; then
  PHASE=4; echo "### PHASE 4 validation v6 $(stamp)"
  unset KEPT_TEACHER
  python scripts/28_check_resolutions.py --runs runs > report/resolution_check_v6.txt; tail -1 report/resolution_check_v6.txt
  python scripts/26_receiling.py --runs runs --min_nodes 10 > report/receiling_v6.log 2>&1
  echo "ceilings: $(grep -c '^## ' report/receiling_v6.log || true)   failed: $(grep -c failed report/receiling_v6.log || true)"
  python scripts/27_manifest.py --runs runs --out report/KEPT_manifest_v6.csv 2>&1 | tail -2
  python scripts/KEPT_validate_upstream_v2.py --runs runs --manifest report/KEPT_manifest_v6.csv --check-partitions --bootstrap 1000 \
      --out report/upstream_final_validation_v6.csv 2>&1 | tail -2
  python scripts/tables_from_recon.py report/upstream_final_validation_v6.csv > report/paper_tables_v6.tex
  echo "FAILED rows: $(grep -c FAILED report/upstream_final_validation_v6.csv || true)"
  python scripts/29_fig1_data.py --runs runs --csv report/upstream_final_validation_v6.csv --out report/fig1_data.csv 2>&1 | tail -6
  python scripts/30_check_k.py --runs runs --only_refs --out report/k_check_refs_v6.csv 2>&1 | tail -2
  md5sum report/upstream_final_validation_v6.csv
  rm -f report_final_v6.zip
  zip -r -q report_final_v6.zip report -x "*.npz" "*.png" "*.pdf" "report/export_*" "report/sheets/*"
  cp report_final_v6.zip $D/ && ls -la $D/report_final_v6.zip
  sync
  echo "### DONE $(stamp)"
fi
