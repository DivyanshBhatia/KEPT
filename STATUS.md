# KEPT — what exists, what it supports, what is pending (20 Dec 2026)

## 1. Runs on Drive (`MyDrive/kept_runs/<dataset>/`)
Each run dir holds `corpus.json`, and per model `items.npy` (+ `item_texts.npy`, `meta.json`), `induced_seed{0,1,2}.npz`
(Leiden partitions), `retrieval_image_L<leaf>.json`; per student `survival_<student>.json` (per-concept Jaccard and
resolved flags for teacher and student, all levels, three seeds); per teacher `ceiling_<teacher>.json`; per run
`resolutions.json` (k, coarse mode, matched resolutions) and `examples_L<level>.csv` where 09_examples was run.

| corpus | items / leaf nodes | k / τ / leaf | DFN family (S0 S2 B S3 S4 L14 scratch PCA) | DataComp (S1 S2 B B-LT scratch PCA) | LAION-B/32 (TinyCLIP 63M 40M) | LAION-L/14 (CLIP-KD B16 T16 + no-KD) | extras |
|---|---|---|---|---|---|---|---|
| SOP | 60,502 / 5,658 | 8 / 0.5 / 2 | all | all | 63M only | all | union-match, B_lin (both fam.), examples |
| Cars | 8,041 / 196 | 8 / 0.5 / 3 | all | all | both | all | B_lin (both fam.), k-means, τ sweep |
| Aircraft | 10,000 / 100 | 15 / 0.3 / 3 | all | all | both | all | B_lin |
| Birds (iNat Aves) | 74,300 / 1,486 | 8 / 0.3 / 7 | all | all | both | all | B_lin, S0_lin, union, τ sweep, k-means, examples L6 |
| iNat val (inat2021_leiden) | 100,000 / 10,000 | 8 / 0.3 / 6 | S0 S2 B scratch PCA (union too) | S1 B PCA | 63M, 39M/16 | – | zero-shot |
| ImageNet-V2 | 10,000 / 1,000 | 8 / 0.3 / 4 | all | all | both | all | B_lin, τ sweep, k15, k-means, examples L4 |
| CIFAR-100 | 10,000 / 100 | 15 / 0.5 / 2 | all | all | both | all | – |
| Places365 | 36,500 / 365 | 15 / 0.5 / 1 | all | all | both | all | flagged |
| Grocery | 5,421 / 81 | 8 / 0.3 / 3 | S0 S2 B L14 scratch PCA (no S3/S4) | S1 S2 B scratch PCA (no B-LT) | both | all | examples L3 |

Also: `sop_k6`, `sop_k12` (DataComp S1/B, early k sweep); `imagenetv2_k15`, `imagenetv2_kmeans`, `stanford_cars_k15`,
`stanford_cars_kmeans`, `inat2021_birds_kmeans` (ablation variants); `inat2021_birds_k15` is STALE (clusters copied
from k=8) and must be rebuilt (the kit now detects this).

## 2. Analyses already computed (and where the numbers live)
- Per-level, per-bucket kept with bootstrap CIs: 08_levels logs → `paper/data/levels.csv`, `levels_md.csv`.
- Ceilings: 07_controls logs → `paper/data/ceiling.csv`.
- Recall@1/5/10 overall and per bucket (image→image, leave-one-out, concept-weighted): → `paper/data/retrieval.csv`
  (Recall@1 for DFN S0/S2/B is missing on SOP and CIFAR only).
- Loss predictor (5-fold CV, standardised in-fold, label = survived): → `paper/data/predict.csv`, `predict_md.csv`.
- Predictor transfer, 14 pairs, pooled leave-one-PAIR-out (features standardised within corpus): `transfer_auc.csv`.
- Zero-shot cost (plain class names, seed-0 subset): Birds (6 students), iNat val (3), Cars (8), Aircraft (S0; CI crosses 0).
- Linear recovery (ridge, λ chosen on fold 0→1, NOT nested): Cars/SOP (both families), Aircraft, IN-V2, Birds (B, S0).
- Ablations (τ × match, k15, k-means): IN-V2 (complete), Cars (complete), Birds (k15 stale), SOP (not run).
- Cross-corpus ρ: `paper/gen/rho.csv` (per family and student; uniform-τ subsets checked in the paper).
- Named lost/kept concepts: Birds L6, ImageNet-V2 L4, Grocery L3 (`examples_L*.csv` + logs).
- NMI student-vs-teacher leaf clusterings: `audit_summary.csv` (DFN S0/S2/B, 7 corpora).

## 3. What the second review asks for and what covers it
| Request | Covered by | Status |
|---|---|---|
| Per-concept R@1/R@10/mAP@R + Jaccard + geometry export, all concepts, per seed | `17_export.py` (new) | run Block A1 |
| Kept-vs-lost recall change with CIs, controls for teacher recall and size | `18_consequence.py` (new) §1 | run A1 |
| High-recall-but-lost concepts, actual neighbours | `18_consequence.py` §2 + `21_neighbors.py` (new) | run A1, A5 |
| KEPT vs per-concept recall / worst-decile / neighbourhood overlap agreement | `18_consequence.py` §3 | run A1 |
| Predictive value after controlling for reference recall and size | `18_consequence.py` §4 | run A1 |
| Exact definitions (graph, resolution search, ceiling, buckets, union, predictor, retrieval protocol) | code + README §"Definitions" | written |
| Nested λ selection for ridge | `13_recover.py` patched | re-run A7 |
| Second MobileCLIP2 teacher (DFN-39B) + agreement | `models.py` entry + `KEPT_TEACHER` env | run B1 (GPU) |
| Reverse retention kept(T|S), coverage res(S), student-only concepts | `19_reverse.py` (new) | run A2 |
| Grouped leave-one-corpus-out / leave-one-family-out + per-concept features/labels | `15_transfer.py --group/--features_csv` | run A4 |
| Birds k=15 in a fresh dir; SOP sensitivity | `03_cluster` stale guard; `16_ablate` | run A6 |
| R@1 SOP/CIFAR; Grocery S3/S4/B-LT | `02_retrieval`, `run_family` | run B2 |
| Supervised (label-based) recoverability probe | `20_probe.py` (new) | run A3 |
| Qualitative examples with real ids/neighbours, no generated images | `21_neighbors.py` (new) | run A5 |
| Text-to-image retrieval | not available: no corpus here has query text with a hierarchy | state in Limitations |

## 4. Paper corrections already identified from the code (to apply with the new numbers)
- Transfer features ARE standardised within each corpus (15_transfer); paper v2 says "raw" — fix.
- The predictor's coefficient signs refer to the survived label (positive separation ⇒ kept); state it that way.
- Retrieval recall is concept-weighted (mean of per-concept means) with ≤20k sampled queries; say so.
- Ridge λ selection was not nested in the reported runs; Table 9 to be replaced by the A7 re-run.
