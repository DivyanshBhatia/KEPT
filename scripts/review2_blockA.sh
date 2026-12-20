#!/bin/bash
# Block A: CPU-only runs for the second review (no images needed). Run from /content/KEPT:
#   bash scripts/review2_blockA.sh 2>&1 | tee report/blockA.log
# Continues past failures; every step prints a header so the log is easy to grep.
cd "$(dirname "$0")/.." || exit 1
mkdir -p report report/datacomp report/clipkd report/transfer_pair report/transfer_corpus report/transfer_family
DFN=openclip_vitl14_dfn2b
MC2="mobileclip2_s0 mobileclip2_s2 mobileclip2_b"
declare -A LEAF=([stanford_cars]=3 [sop]=2 [fgvc_aircraft]=3 [inat2021_birds]=7 [imagenetv2]=4 [cifar100]=2 [grocery]=3 [places365]=1)
step() { echo; echo "################ $(date +%H:%M:%S)  $*"; }

bash scripts/rebuild_corpus.sh
step "A1 per-concept export + retrieval consequences"
for ds in stanford_cars fgvc_aircraft inat2021_birds sop imagenetv2 cifar100 grocery; do
  [ -d runs/$ds ] || { echo "skip $ds (no run dir)"; continue; }
  step "A1 $ds export"
  python scripts/17_export.py --run runs/$ds --students $MC2 mobileclip2_l14 scratch_vitb16_dfn2b --level ${LEAF[$ds]}
  step "A1 $ds consequences"
  python scripts/18_consequence.py --exports report/export_$ds.csv | tee report/consequence_$ds.txt
done

step "A2 reverse retention / coverage"
for ds in "${!LEAF[@]}"; do
  [ -d runs/$ds ] || continue
  python scripts/19_reverse.py --run runs/$ds --students $MC2 mobileclip2_s3 mobileclip2_s4 mobileclip2_l14 scratch_vitb16_dfn2b --levels ${LEAF[$ds]}
  python scripts/19_reverse.py --run runs/$ds --students mobileclip_s1 mobileclip_s2 mobileclip_b mobileclip_b_lt scratch_vitb16_datacomp --levels ${LEAF[$ds]} --out report/datacomp
  python scripts/19_reverse.py --run runs/$ds --students clipkd_vitb16 scratch_vitb16_cc12m clipkd_vitt16 scratch_vitt16_cc12m --levels ${LEAF[$ds]} --out report/clipkd
done

step "A3 supervised recoverability probe"
for ds in stanford_cars fgvc_aircraft inat2021_birds sop imagenetv2; do
  [ -d runs/$ds ] || continue
  python scripts/20_probe.py --run runs/$ds --students $MC2 mobileclip2_l14 --level ${LEAF[$ds]} | tee report/probe_$ds.txt
done

step "A4 grouped transfer"
PAIRS="runs/sop:2:mobileclip2_b runs/sop:2:mobileclip_b runs/sop:2:tinyclip_vit63m32 runs/inat2021_birds:7:mobileclip2_b runs/inat2021_birds:7:mobileclip_b runs/inat2021_leiden:6:mobileclip2_b runs/imagenetv2:4:mobileclip2_b runs/imagenetv2:4:mobileclip_b runs/imagenetv2:4:tinyclip_vit63m32 runs/stanford_cars:3:mobileclip2_s0 runs/stanford_cars:3:mobileclip_b runs/stanford_cars:3:tinyclip_vit63m32 runs/fgvc_aircraft:3:mobileclip2_b runs/cifar100:2:mobileclip2_s0"
python scripts/15_transfer.py --pairs $PAIRS --group pair   --out report/transfer_pair   --features_csv report/transfer_features.csv
python scripts/15_transfer.py --pairs $PAIRS --group corpus --out report/transfer_corpus
python scripts/15_transfer.py --pairs $PAIRS --group family --out report/transfer_family

step "A5 real neighbours for named concepts"
python scripts/21_neighbors.py --run runs/inat2021_birds --student mobileclip2_s0 --level 6 --concepts Corvus Passer Motacilla Struthio Ramphastos --k 5 --queries 3
python scripts/21_neighbors.py --run runs/stanford_cars --student mobileclip2_s0 --level 3 --from_consequence report/consequence_stanford_cars.csv --top 6
python scripts/21_neighbors.py --run runs/imagenetv2 --student mobileclip2_s0 --level 4 --from_consequence report/consequence_imagenetv2.csv --top 6

step "A6 Birds k=15 (fresh) and SOP tau/match sweep"
rm -rf runs/inat2021_birds_k15
python scripts/16_ablate.py --run runs/inat2021_birds --config configs/inat2021_birds.yaml --teacher $DFN --students $MC2 scratch_vitb16_dfn2b --taus 0.3 --matches best --ks 15 --base_k 8 --base_tau 0.3 --level 7 --min_nodes 10
python scripts/16_ablate.py --run runs/sop --config configs/sop.yaml --teacher $DFN --students $MC2 scratch_vitb16_dfn2b --taus 0.3 0.5 0.7 --matches best union --base_k 8 --base_tau 0.5 --level 2 --min_nodes 20

step "A7 linear recovery with nested lambda (re-audit of <student>_lin)"
declare -A K=([stanford_cars]=8 [sop]=8 [fgvc_aircraft]=15 [imagenetv2]=8 [inat2021_birds]=8)
declare -A TAU=([stanford_cars]=0.5 [sop]=0.5 [fgvc_aircraft]=0.3 [imagenetv2]=0.3 [inat2021_birds]=0.3)
for pair in stanford_cars:mobileclip2_b stanford_cars:mobileclip_b sop:mobileclip2_b sop:mobileclip_b fgvc_aircraft:mobileclip2_b imagenetv2:mobileclip2_b inat2021_birds:mobileclip2_b inat2021_birds:mobileclip2_s0; do
  ds=${pair%%:*}; s=${pair##*:}
  T=$DFN; [[ $s == mobileclip_* ]] && T=openclip_vitl14_datacomp
  [ -d runs/$ds ] || continue
  step "A7 $ds $s"
  rm -rf runs/$ds/${s}_lin
  python scripts/13_recover.py --run runs/$ds --students $s
  python scripts/03_cluster.py  --run runs/$ds --models $T ${s}_lin --seeds 0 1 2 --match_gt --coarse leiden --k ${K[$ds]}   # teacher first: resolutions searched on the teacher graph, teacher files are skipped
  python scripts/04_survival.py --run runs/$ds --students ${s}_lin --seeds 0 1 2 --tau ${TAU[$ds]}
  python scripts/08_levels.py   --run runs/$ds --students $s ${s}_lin --min_nodes 10
done

step "Block A done. Paste back: report/blockA.log, report/consequence_*.txt, report/reverse_*.csv (and datacomp/, clipkd/), report/probe_*.txt, report/transfer_*/transfer_auc.csv, report/ablation_*.csv, report/neighbors_*.csv"
