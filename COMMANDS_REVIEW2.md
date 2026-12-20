# Runs for the second review — Colab cells in order

Setup (every session). `runs/` must be a local copy, not a Drive mount (symlinks + kNN I/O):
```python
from google.colab import drive; drive.mount('/content/drive')
!unzip -q -o /content/drive/MyDrive/kept.zip -d /content && cd /content/KEPT   # this kit (v3)
%cd /content/KEPT
!pip -q install open_clip_torch igraph leidenalg scikit-learn scipy pyyaml
!mkdir -p runs report
!rsync -ah --info=progress2 /content/drive/MyDrive/kept_runs/ runs/      # all run dirs back (or only the ones below)
!rm -rf runs/inat2021_birds_k15                                           # stale variant; the kit now also detects stale clusterings
```
Save back at the end of every block: `!rsync -ah runs/ /content/drive/MyDrive/kept_runs/ && cp report/*.csv /content/drive/MyDrive/kept_runs/report/`.

Variables used below:
```python
DFN="openclip_vitl14_dfn2b"; MC2="mobileclip2_s0 mobileclip2_s2 mobileclip2_b"
LEAF={"stanford_cars":3,"sop":2,"fgvc_aircraft":3,"inat2021_birds":7,"imagenetv2":4,"cifar100":2,"grocery":3,"places365":1}
```

## Block A — CPU only, needs no images (P0 retrieval consequences, P1 reverse/probe/transfer)
Runs on a CPU runtime. Birds and SOP take a few minutes each per script.

```python
# A1. per-concept export + analysis (P0). Order: Cars, Aircraft, Birds, SOP, then the rest.
for ds in ["stanford_cars","fgvc_aircraft","inat2021_birds","sop","imagenetv2","cifar100","grocery"]:
    !python scripts/17_export.py --run runs/{ds} --students {MC2} mobileclip2_l14 scratch_vitb16_dfn2b --level {LEAF[ds]}
    !python scripts/18_consequence.py --exports report/export_{ds}.csv | tee report/consequence_{ds}.txt
```
```python
# A2. reverse retention / coverage (P1), every family that has survival files
for ds in LEAF:
    !python scripts/19_reverse.py --run runs/{ds} --students {MC2} mobileclip2_s3 mobileclip2_s4 mobileclip2_l14 scratch_vitb16_dfn2b --levels {LEAF[ds]}
    !python scripts/19_reverse.py --run runs/{ds} --students mobileclip_s1 mobileclip_s2 mobileclip_b mobileclip_b_lt scratch_vitb16_datacomp --levels {LEAF[ds]} --out report/datacomp
    !python scripts/19_reverse.py --run runs/{ds} --students clipkd_vitb16 scratch_vitb16_cc12m clipkd_vitt16 scratch_vitt16_cc12m --levels {LEAF[ds]} --out report/clipkd
```
```python
# A3. supervised recoverability probe (P1)
for ds in ["stanford_cars","fgvc_aircraft","inat2021_birds","sop","imagenetv2"]:
    !python scripts/20_probe.py --run runs/{ds} --students {MC2} mobileclip2_l14 --level {LEAF[ds]} | tee report/probe_{ds}.txt
```
```python
# A4. grouped transfer (P1): same 14 pairs as before, held out by corpus and by family, plus the feature/label export
PAIRS="runs/sop:2:mobileclip2_b runs/sop:2:mobileclip_b runs/sop:2:tinyclip_vit63m32 runs/inat2021_birds:7:mobileclip2_b runs/inat2021_birds:7:mobileclip_b runs/inat2021_leiden:6:mobileclip2_b runs/imagenetv2:4:mobileclip2_b runs/imagenetv2:4:mobileclip_b runs/imagenetv2:4:tinyclip_vit63m32 runs/stanford_cars:3:mobileclip2_s0 runs/stanford_cars:3:mobileclip_b runs/stanford_cars:3:tinyclip_vit63m32 runs/fgvc_aircraft:3:mobileclip2_b runs/cifar100:2:mobileclip2_s0"
!python scripts/15_transfer.py --pairs {PAIRS} --group pair   --out report/transfer_pair   --features_csv report/transfer_features.csv
!python scripts/15_transfer.py --pairs {PAIRS} --group corpus --out report/transfer_corpus
!python scripts/15_transfer.py --pairs {PAIRS} --group family --out report/transfer_family
```
```python
# A5. actual neighbours for the qualitative figure (ids; add --config configs/<ds>.yaml for image paths if the dataset is present)
!python scripts/21_neighbors.py --run runs/inat2021_birds --student mobileclip2_s0 --level 6 --concepts Corvus Passer Motacilla Struthio Ramphastos --k 5 --queries 3
!python scripts/21_neighbors.py --run runs/stanford_cars --student mobileclip2_s0 --level 3 --from_consequence report/consequence_stanford_cars.csv --top 6
!python scripts/21_neighbors.py --run runs/imagenetv2 --student mobileclip2_s0 --level 4 --from_consequence report/consequence_imagenetv2.csv --top 6
```
```python
# A6. Birds k=15 (the kit now reclusters when the stored k differs) and the SOP tau/match sweep (reuses SOP clusters, CPU)
!python scripts/16_ablate.py --run runs/inat2021_birds --config configs/inat2021_birds.yaml --teacher {DFN} --students {MC2} scratch_vitb16_dfn2b --taus 0.3 --matches best --ks 15 --base_k 8 --base_tau 0.3 --level 7 --min_nodes 10
!python scripts/16_ablate.py --run runs/sop --config configs/sop.yaml --teacher {DFN} --students {MC2} scratch_vitb16_dfn2b --taus 0.3 0.5 0.7 --matches best union --base_k 8 --base_tau 0.5 --level 2 --min_nodes 20
```
```python
# A7. linear recovery with nested lambda selection (re-run so the paper's Table 9 uses the corrected protocol)
for ds,s in [("stanford_cars","mobileclip2_b"),("stanford_cars","mobileclip_b"),("sop","mobileclip2_b"),("sop","mobileclip_b"),("fgvc_aircraft","mobileclip2_b"),("imagenetv2","mobileclip2_b"),("inat2021_birds","mobileclip2_b"),("inat2021_birds","mobileclip2_s0")]:
    !python scripts/13_recover.py --run runs/{ds} --students {s}
    # then, exactly as before: 03_cluster / 04_survival / 08_levels on <student>_lin with the run's k and tau
```

## Block B — GPU (embedding), images needed
```python
# B1. second DFN teacher (MobileCLIP2 ensemble member). Verify the tag first:
import open_clip; print([t for t in open_clip.list_pretrained() if "dfn2b" in t[1]])
# then, per corpus, audit S0/S2/B (+ L/14) against it; KEPT_TEACHER routes 04/05/08 to the new teacher
import os; os.environ["KEPT_TEACHER"]="openclip_vitl14_dfn2b_s39b"
for ds,k,tau,lvl in [("stanford_cars",8,0.5,3),("sop",8,0.5,2),("fgvc_aircraft",15,0.3,3),("inat2021_birds",8,0.3,7)]:
    !python scripts/run_family.py --config configs/{ds}.yaml --teacher openclip_vitl14_dfn2b_s39b --students {MC2} mobileclip2_l14 --k {k} --tau {tau} --level {lvl} --min_nodes 10 --seeds 0 1 2
    !python scripts/19_reverse.py --run runs/{ds} --students {MC2} mobileclip2_l14 --levels {lvl} --out report/s39b
del os.environ["KEPT_TEACHER"]
```
```python
# B2. fills: Recall@1 (SOP, CIFAR), Grocery S3/S4/B-LT, L/14 zero-shot + recovery
!python scripts/02_retrieval.py --run runs/sop      --models {DFN} {MC2} --mode image --level 2
!python scripts/02_retrieval.py --run runs/cifar100 --models {DFN} {MC2} --mode image --level 2
!python scripts/run_family.py --config configs/grocery.yaml --teacher {DFN} --students mobileclip2_s3 mobileclip2_s4 --k 8 --tau 0.3 --level 3 --min_nodes 10 --seeds 0 1 2
!python scripts/run_family.py --config configs/grocery.yaml --teacher openclip_vitl14_datacomp --students mobileclip_b_lt --k 8 --tau 0.3 --level 3 --min_nodes 10 --seeds 0 1 2
for ds,lvl in [("sop",2),("fgvc_aircraft",3),("inat2021_birds",7)]:
    !python scripts/14_zeroshot.py --run runs/{ds} --students mobileclip2_l14 --level {lvl}
    !python scripts/13_recover.py  --run runs/{ds} --students mobileclip2_l14
```

Paste back: `report/consequence_*.txt`, `report/reverse_*.csv`, `report/probe_*.txt`, the three `transfer_auc.csv`, `report/ablation_*.csv`, `report/neighbors_*.csv`, and the logs of B1/B2.
