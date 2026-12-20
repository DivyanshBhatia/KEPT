# KEPT — Knowledge Evaluation of Preserved Taxonomy

**A concept-level audit of what distilled vision-language retrievers keep and what they forget.**

Aggregate retrieval metrics (Recall@K, nDCG) tell you whether a compressed model finds the
right items *on average*. They cannot tell you *which concepts* it lost. KEPT builds a concept
hierarchy over a corpus, induces the same hierarchy from the teacher's and the student's
embeddings with an identical procedure, and reports — node by node, head to tail — which
concepts the student kept.

```
teacher embeddings ──► kNN graph ──► Leiden leaves ──► agglomerated tree ──┐
                                                                           ├──► per-node survival
student embeddings ──► kNN graph ──► Leiden leaves ──► agglomerated tree ──┘     by frequency bucket
                                                                                  + NMI, taxonomic F,
ground-truth taxonomy (SOP classes, iNat species, ESCI categories) ────────────►   survival predictor
```

Status: **toolkit + evaluation protocol**, developed for the paper
*"What Distillation Forgets: A Concept-Level Audit of Compressed Vision-Language Retrievers"*
(in preparation, ICMR 2027). It becomes a benchmark once the model pairs, datasets and
metrics below are frozen and the reference numbers are published.

---

## What the experiments do, in plain words

Take a large vision-language model (the **teacher**) and a small model trained to imitate it
(the **student**). Embed the same set of product or species photos with both. Then:

1. **Find the clusters each model "sees."** Build a nearest-neighbour graph over the
   embeddings and run community detection. The teacher's space has a tight cluster for
   "brass banker's lamps" because it saw enough of them; the question is whether the
   student's space still does, or whether those points have smeared into "desk lamps."
2. **Compare the clusters to a known taxonomy.** Every photo has a ground-truth path
   (e.g. `lighting → desk lamps → banker's lamps`). A taxonomy node **survives** in a model
   if some induced cluster overlaps it well (Jaccard ≥ τ).
3. **Split the nodes into head / torso / tail by size** and report survival per bucket.
   The paper's prediction: head survival is nearly identical for teacher and student; tail
   survival drops sharply for the student — while Recall@K barely moves.
4. **Check the tree shape, not just the leaves** (taxonomic precision/recall/F over
   parent→child pairs) and **check agreement** between student and teacher partitions (NMI/AMI).
5. **Predict the loss.** Fit *survived ~ log(node size) + teacher tightness + teacher separation*
   over the nodes the teacher resolved. A high AUC means you can say, before training the
   student, which concepts it will forget.

The headline number is **`kept_tail`**: among nodes the *teacher* resolved, the fraction the
student also resolved, for the smallest 20 % of nodes. Compare with `kept_head`.

---

## Repository layout

```
kept/
├── audit/
│   ├── models.py      # registry of teacher→student pairs; open_clip + HF backends
│   ├── datasets.py    # SOP, iNaturalist 2021, ESCI+SQID, Flickr/COCO loaders (items carry a taxonomy path)
│   ├── hierarchy.py   # kNN → Leiden leaves → agglomerated coarse levels; GT-matched resolution search
│   └── metrics.py     # per-node survival, buckets, NMI/AMI, taxonomic F, teacher geometry
├── scripts/
│   ├── 00_synthetic.py   # fake corpus with a long tail — smoke test
│   ├── 01_embed.py       # GPU: embed items (and queries) with each model
│   ├── 02_retrieval.py   # Recall@K overall and per node (datasets with queries)
│   ├── 03_cluster.py     # induce hierarchies, several seeds
│   ├── 04_survival.py    # the audit: survival by bucket, NMI, taxonomic F, teacher-relative survival
│   ├── 05_predict.py     # logistic predictor of survival from size + teacher geometry
│   ├── 06_report.py      # collect everything into report/audit_summary.{csv,md}
│   └── 07_controls.py    # clustering-noise ceiling (teacher vs itself across seeds) and PCA dimensionality baseline
├── configs/              # dataset roots and splits
├── requirements.txt
├── CITATION.cff
└── LICENSE (MIT)
```

Only `01_embed.py` needs a GPU and model weights; everything else is numpy / scikit-learn /
leidenalg and runs on a laptop.

---

## Quick start

### 1. Install

```bash
git clone https://github.com/<your-handle>/kept && cd kept
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

### 2. Smoke test (no data, no GPU, ~1 minute)

```bash
python scripts/00_synthetic.py --out runs
python scripts/03_cluster.py  --run runs/synthetic --models teacher student --seeds 0 1 --match_gt
python scripts/04_survival.py --run runs/synthetic --students student --seeds 0 1
python scripts/05_predict.py  --run runs/synthetic --students student
python scripts/06_report.py   --runs runs --out report
rm -rf runs/synthetic
```

Expected output of `04_survival.py` — the synthetic student is built to keep head nodes and
lose the rest, and the audit should say so:

```
bucket    teacher  student   kept|teacher
head        1.000    1.000          1.000
torso       1.000    0.000          0.000
tail        1.000    0.000          0.000
taxonomic F  teacher=0.960  student=0.556
```

### 3. Data

Set roots in `configs/*.yaml`.

| Dataset | Hierarchy | Queries | Notes |
|---|---|---|---|
| Stanford Online Products | super class (12) → class (11,316) | no | `Ebay_test.txt` + images; tail = classes with few images |
| iNaturalist 2021 | kingdom → … → species | no | `val.json` (100k) or `train_mini.json`; true long tail |
| Amazon ESCI + SQID | product category path | **yes** (ESCI labels) | enables `02_retrieval.py` |
| Flickr30k / COCO (karpathy) | none | yes | Recall@K sanity check only |
| iNat 2021 train_mini, birds | kingdom → … → species (Aves only) | no | ~74k images, 50/species; `get_datasets.sh inat_birds` streams only Aves folders (~3.5 GB) |
| iNat 2018 val | kingdom → … → species | no | 24k images, 8,142 species — but the only archive is 120 GB (train+val); `get_datasets.sh inat2018` |
| FGVC-Aircraft | manufacturer → family → variant (official) | no | 10k images; `bash scripts/get_datasets.sh aircraft` |
| Stanford Cars | make → model → model-year (from names) | no | 8k test images; `get_datasets.sh cars` (HF export) |
| Places365 val | indoor/outdoor → group → category (official CSV, else flat) | no | 36.5k scene images; `get_datasets.sh places` |
| CIFAR-100 test | superclass → class (official) | no | 10k 32-px images; `get_datasets.sh cifar100` |
| ImageNetV2 | WordNet ancestors (depth 3/5/8) → class | no | 10k images, 1,000 classes; `get_datasets.sh imagenetv2` (needs nltk wordnet) |

### 4. Models

`audit/models.py` registers teacher→student pairs. Hub tags are the published ones; verify
before a full run.

| Student | Teacher | Backend |
|---|---|---|
| TinyCLIP ViT-61M/32, ViT-39M/16 | OpenCLIP ViT-B/32 LAION-400M | HF `transformers` |
| MobileCLIP S1 / S2 / B | OpenCLIP ViT-L/14 DataComp | `open_clip` ≥ 2.26 |
| MobileCLIP2 S0 / S2 / B | DFN ViT-L/14 (DataComp ViT-L/14 used as proxy) | `open_clip` ≥ 3.0 |
| CLIP-KD ViT-B/16 | OpenCLIP ViT-L/14 LAION-400M | `open_clip`, local checkpoint |
| DIME-FM Distill-ViT-B/32 | CLIP ViT-L/14 | `open_clip`, local checkpoint |

Put downloaded checkpoints in `checkpoints/` and point the registry's `pretrained` at them.

### 5. Run the audit (SOP, TinyCLIP pair)

```bash
python scripts/01_embed.py    --config configs/sop.yaml --models openclip_vitb32_laion400m tinyclip_vit63m32
python scripts/03_cluster.py  --run runs/sop --models openclip_vitb32_laion400m tinyclip_vit63m32 \
                              --seeds 0 1 2 --match_gt --k 8
python scripts/04_survival.py --run runs/sop --students tinyclip_vit63m32 --seeds 0 1 2 --tau 0.5
python scripts/05_predict.py  --run runs/sop --students tinyclip_vit63m32
python scripts/06_report.py
```

Choose `--k` by items per leaf node: SOP classes have ~5 images, so `--k 8`; iNaturalist species have
dozens, so the default 15 is fine. Use `--max_items` only on corpora with many items per node (iNat
`train_mini`, full ESCI) — subsampling SOP pushes most classes under `min_size`.

List the teacher first in `03_cluster.py`: with `--match_gt` the leaf resolution is chosen on
the first model so that cluster counts match the ground-truth node counts, then reused for
every student. One call per teacher.

For datasets with queries, add `python scripts/02_retrieval.py --run runs/esci_sqid --models ...`
before `06_report.py` to get the Recall@K columns.

---

## Metrics

| Column in `audit_summary.md` | Meaning |
|---|---|
| `kept_head / kept_torso / kept_tail` | teacher-relative survival: of nodes the teacher resolved, fraction the student resolved, per size bucket |
| `teacher_* / student_*` | absolute survival rate per bucket |
| `taxF_teacher / taxF_student` | taxonomic F over parent→child pairs of the induced tree vs ground truth |
| `nmi_student_vs_teacher_fine` | NMI between student and teacher leaf partitions |
| `R@10`, `R@10_{head,torso,tail}` | retrieval recall overall and per node bucket (datasets with queries) |
| `pred_auc`, `pred_auc_size` | AUC for predicting student survival from (size, geometry) and from size alone |

Run `07_controls.py` for the two bounding controls: the teacher-vs-itself ceiling across seeds, and a PCA projection of the teacher audited as a pseudo-student.

Controls built in: identical k, resolution, agglomeration and seeds for teacher and student;
teacher-relative survival excludes nodes the teacher never resolved; multiple seeds with
std; `--tau` sweep; ground truth is used only in evaluation, never in clustering.

---

## Citation

```bibtex
@software{kept2026,
  title  = {KEPT: Knowledge Evaluation of Preserved Taxonomy},
  author = {Bhatia, Divyansh and Mehala, N.},
  year   = {2026},
  url    = {https://github.com/<your-handle>/kept}
}
```

## Related work this builds on

Hooker et al., *What Do Compressed Deep Neural Networks Forget?* (compression hits the long tail — for classifiers) ·
Udandarao et al., *No "Zero-Shot" Without Exponential Data* (concept frequency predicts VLM performance) ·
Stanton et al., *Does Knowledge Distillation Really Work?* (student–teacher fidelity) ·
Alper & Averbuch-Elor, *Emergent Visual-Semantic Hierarchies in Image-Text Representations* (VLM spaces carry hierarchy) ·
TinyCLIP, CLIP-KD, MobileCLIP, DIME-FM (the audited students).

### Follow-up controls (scripts 13–15)

| script | question | needs |
|---|---|---|
| `13_recover.py` | Is lost structure *forgotten* or *rearranged*? Ridge map student→teacher (2-fold cross-fit) written as pseudo-student `<student>_lin`; audit it like any student. kept(_lin) ≈ PCA ⇒ recoverable post hoc; ≈ student ⇒ not encoded. | items.npy of student + teacher |
| `14_zeroshot.py` | Does loss cost anything downstream? Per-concept zero-shot accuracy from the model's own text tower (`item_texts.npy`), lost vs kept concepts, plus AUC of "accuracy drop predicts loss". | item_texts.npy (datasets with class names) |
| `15_transfer.py` | Does the margin predictor transfer? Fit on one (dataset, student), score others; features z-scored within corpus. Prints a source×target AUC matrix and pooled leave-one-out AUC. | survival_*.json across runs |

### Extended model matrix (Dec 2026)

| registry name | what | teacher | needs |
|---|---|---|---|
| `mobileclip2_s3`, `mobileclip2_s4`, `mobileclip2_l14` | MobileCLIP2 upper ladder; L-14 is the teacher's own architecture trained with the recipe | `openclip_vitl14_dfn2b` | `pip install -U open_clip_torch` (≥ 3.2) |
| `mobileclip_b_lt` | MobileCLIP-B trained 36B samples | `openclip_vitl14_datacomp` | — |
| `clipkd_vitb16`, `clipkd_vitt16` | CLIP-KD students (CC3M+12M) | `openclip_vitl14_laion400m` | `bash scripts/get_datasets.sh clipkd` |
| `scratch_vitb16_cc12m`, `scratch_vitt16_cc12m` | CLIP-KD's no-KD baselines: same data + architecture as the students | `openclip_vitl14_laion400m` | same |
| dataset `grocery` | 5k product images, group → coarse → fine | — | `bash scripts/get_datasets.sh grocery` |

`scripts/run_family.py` runs the whole per-dataset pipeline for one family in one command (see its docstring).

### Robustness sweeps (`scripts/16_ablate.py`)

One command per dataset: τ ∈ {0.3, 0.5, 0.7} × matching rule {best, union} on the existing clustering (seconds),
plus optional re-clustering at other `k` and with a **k-means inducer** (`03_cluster.py --algo kmeans`, K = taxonomy leaf
count, no kNN graph, no Leiden) to show the audit is not an artefact of the clustering algorithm. Prints one table of
teacher-relative kept ÷ ceiling per student per setting and writes `report/ablation_<dataset>.csv`.
`04_survival.py` and `07_controls.py` accept `--suffix` so sweep outputs never overwrite the main files.

## Definitions (exact, for reproducibility)
- **Graph.** Cosine k-NN on ℓ2-normalised embeddings; each item linked to its k nearest neighbours; edges symmetrised by
  union (duplicate pairs keep the larger weight); weight = cosine similarity (floored at 1e-6).
- **Clustering.** Leiden, RB-configuration objective (modularity with resolution parameter), igraph/leidenalg, weighted.
  `--match_gt`: resolutions found by bisection in log space on [0.01, 300] on the teacher's graph (seed 0) so that the
  cluster count matches each GT level's node count; the same resolutions are reused for every student and seed.
- **Resolved / survival.** Concept c (≥ `--min_size`=5 items) is resolved by a model at level d if the best-overlapping
  cluster of that model's level-d partition has Jaccard ≥ τ with c (`match=best`); `match=union` uses the union of all
  clusters whose plurality label is c. kept(S|T) = Σ r_T r_S / Σ r_T per seed, then averaged over seeds.
- **Buckets.** Item-count quantiles within a level: tail ≤ q0.2, torso ≤ q0.6, head above (ties fall to the lower bucket).
- **Ceiling.** For ordered seed pairs i≠j: |resolved_i ∩ resolved_j| / |resolved_i|, averaged. kept/ceiling can exceed 1.
- **Bootstrap.** Resampling unit = concept (1,000 draws); seeds are averaged, not resampled.
- **Predictor.** Logistic regression, StandardScaler fitted inside each of 5 stratified folds, label = student survived
  (so a positive separation coefficient means "kept"); features: log size, tightness (mean cosine to the ℓ2-normalised
  centroid), separation (tightness − mean cosine of 2,000 random corpus items to that centroid). Transfer (15_transfer):
  label = lost, features standardised within each corpus, pooled model fit on all other pairs / corpora / families.
- **Retrieval (02_retrieval --mode image).** Every item whose leaf has ≥2 items is a query (≤20,000 sampled, seed 0);
  gallery = all items minus the query; relevant = same leaf. Recall@K per concept = fraction of its queries with a relevant
  item in the top K; overall = mean over concepts (concept-weighted). 17_export adds mAP@R (R = #relevant) per concept.
- **Zero-shot (14_zeroshot).** Each item scored against the plain class names of its level (no prompt template) with the
  model's own text tower; per-concept accuracy on the seed-0 audited subset.
- **Linear recovery (13_recover).** Ridge S→T with bias, 2-fold cross-fit; λ ∈ {0.1,1,10,100,1000} chosen by held-out R²
  on an inner split of the training half (nested); mapped vectors ℓ2-normalised and audited like any model.

## Second-review scripts
`17_export.py` per-concept export · `18_consequence.py` retrieval consequences · `19_reverse.py` reverse retention and
coverage · `20_probe.py` supervised recoverability · `21_neighbors.py` real neighbours for named concepts ·
`15_transfer.py --group corpus|family --features_csv` · `KEPT_TEACHER=<name>` audits against another teacher.
See COMMANDS_REVIEW2.md for the run order and STATUS.md for what already exists.
