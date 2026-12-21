#!/bin/bash
# Block B: GPU runs (embedding) for the second review. Needs the images of each corpus under /data (get_datasets.sh).
#   bash scripts/review2_blockB.sh 2>&1 | tee report/blockB.log
cd "$(dirname "$0")/.." || exit 1
mkdir -p report report/s39b
DFN=openclip_vitl14_dfn2b
MC2="mobileclip2_s0 mobileclip2_s2 mobileclip2_b"
step() { echo; echo "################ $(date +%H:%M:%S)  $*"; }

step "B0 check the second DFN teacher tag exists in this open_clip"
python - <<'PY'
import open_clip
tags=[t for t in open_clip.list_pretrained() if t[0]=="ViT-L-14-quickgelu"]
print(tags)
assert any(t[1]=="dfn2b_s39b" for t in tags), "dfn2b_s39b not found: pip install -U open_clip_torch, or edit audit/models.py to the tag shown above"
PY

step "B1 second DFN teacher (MobileCLIP2 ensemble member), audited in its own run dir runs/<ds>_t39b"
T2=openclip_vitl14_dfn2b_s39b
export KEPT_TEACHER=$T2        # routes 04_survival / 08_levels / 19_reverse to the second teacher
for spec in stanford_cars:8:0.5:3 sop:8:0.5:2 fgvc_aircraft:15:0.3:3 inat2021_birds:8:0.3:7; do
  IFS=: read ds k tau lvl <<< "$spec"
  step "B1 $ds"
  python scripts/01_embed.py   --config configs/$ds.yaml --models $T2                       # into runs/$ds/$T2 (GPU)
  python scripts/07_controls.py --run runs/$ds --teacher $T2 --pca 512                      # runs/$ds/${T2}_pca512
  rm -rf runs/${ds}_t39b
  python scripts/make_variant.py --src runs/$ds --dst runs/${ds}_t39b --models $T2 ${T2}_pca512 $MC2 mobileclip2_l14
  python scripts/03_cluster.py  --run runs/${ds}_t39b --models $T2 ${T2}_pca512 $MC2 mobileclip2_l14 --k $k --match_gt --coarse leiden --seeds 0 1 2
  python scripts/07_controls.py --run runs/${ds}_t39b --teacher $T2 --ceiling --tau $tau --min_nodes 10 --seeds 0 1 2
  python scripts/04_survival.py --run runs/${ds}_t39b --students $MC2 mobileclip2_l14 ${T2}_pca512 --seeds 0 1 2 --tau $tau
  python scripts/08_levels.py   --run runs/${ds}_t39b --students $MC2 mobileclip2_l14 ${T2}_pca512 --min_nodes 10
  python scripts/19_reverse.py  --run runs/${ds}_t39b --students $MC2 mobileclip2_l14 --levels $lvl --out report/s39b
done
unset KEPT_TEACHER

step "B2 fills: Recall@1 (SOP, CIFAR), Grocery S3/S4/B-LT"
python scripts/02_retrieval.py --run runs/sop      --models $DFN $MC2 --mode image --level 2
python scripts/02_retrieval.py --run runs/cifar100 --models $DFN $MC2 --mode image --level 2
python scripts/run_family.py --config configs/grocery.yaml --run runs/grocery --teacher $DFN --students mobileclip2_s3 mobileclip2_s4 --k 8 --tau 0.3 --level 3 --min_nodes 10 --seeds 0 1 2
python scripts/run_family.py --config configs/grocery.yaml --run runs/grocery --teacher openclip_vitl14_datacomp --students mobileclip_b_lt --k 8 --tau 0.3 --level 3 --min_nodes 10 --seeds 0 1 2

step "B3 L/14 zero-shot cost and linear recovery on the three hard corpora"
declare -A K=([sop]=8 [fgvc_aircraft]=15 [inat2021_birds]=8)
declare -A TAU=([sop]=0.5 [fgvc_aircraft]=0.3 [inat2021_birds]=0.3)
declare -A LVL=([sop]=2 [fgvc_aircraft]=3 [inat2021_birds]=7)
for ds in sop fgvc_aircraft inat2021_birds; do
  step "B3 $ds"
  python scripts/14_zeroshot.py --run runs/$ds --students mobileclip2_l14 --level ${LVL[$ds]}
  rm -rf runs/$ds/mobileclip2_l14_lin
  python scripts/13_recover.py  --run runs/$ds --students mobileclip2_l14
  python scripts/03_cluster.py  --run runs/$ds --models $DFN mobileclip2_l14_lin --seeds 0 1 2 --match_gt --coarse leiden --k ${K[$ds]}
  python scripts/04_survival.py --run runs/$ds --students mobileclip2_l14_lin --seeds 0 1 2 --tau ${TAU[$ds]}
  python scripts/08_levels.py   --run runs/$ds --students mobileclip2_l14 mobileclip2_l14_lin --min_nodes 10
done

step "Block B done. Paste back report/blockB.log and report/s39b/*.csv; then rsync runs/ back to Drive."
