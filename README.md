# KEPT: Auditing Concept Retention Beyond Recall in Image Retrieval — source archive

Anonymised source for the ICMR 2027 submission: the main manuscript (`main.tex`, eight content pages plus references), the supplementary material (`supplement.tex`), every figure, every table fragment, the validated audit exports the numbers come from, and the scripts that turn those exports into the figures, tables and statistics. No author, affiliation or repository information is included.

## Build

```
pdflatex -interaction=nonstopmode main.tex        # run 2–3 times; main.bbl is supplied, BibTeX is optional
pdflatex -interaction=nonstopmode supplement.tex  # run twice
```

Requires `acmart.cls` (supplied, `sigconf,review,anonymous`). Expected output: `main.pdf` with eight content pages and references on page 9; `supplement.pdf` with 19 pages.

## Contents

| Path | What it is |
|---|---|
| `main.tex`, `main.bbl`, `refs.bib` | Manuscript and bibliography |
| `supplement.tex` | Supplementary material, sections S1–S15 |
| `figs/` | Figures 1–6 (`fig_real_neighbors.png`, `method_overview.pdf`, `ranking_scatter_detail.pdf`, `concept_retention.pdf`, `inspection_hits.pdf`, `rank_retention.pdf`) and the supplement figures (`matched_budget.pdf`, `inspection_recall.pdf`) |
| `tables/` | Table bodies included by `main.tex` and `supplement.tex` |
| `data/` | Audit exports and analysis outputs (see the map below) |
| `toolkit_scripts/` | The audit-toolkit scripts referenced in the supplement that produced the new exports (`03_cluster.py` with `--algo`, `hierarchy.py`, `31_collisions.py`, `32_purity.py`, `33_failure_modes.py`, `34_timing.py`). They run against the original run directories (embeddings and partitions), which are not part of this archive; they are included so the exact procedures can be read and reused. |
| `*.py` at the root | Scripts that regenerate figures, tables and statistics from `data/` (below) |

## Data map: which file supports which result

All retention numbers in the paper trace to one validated export, `data/upstream_final_validation_v7.csv` (997 taxonomy-level records, 365 source files, 26 run directories, 0 validation failures; MD5 `cb1a4fa37eec8575a366c85692669fa4`). Its companion checks are `data/KEPT_manifest_v7.csv`, `data/resolution_check_v7.txt`, `data/upstream_final_validation_v7.warnings.txt` and the graph-$k$ checks `data/k_check_*.csv`.

| Result | Files |
|---|---|
| Headline comparisons, Figure 3, Table 3, Figure 6 | `upstream_final_validation_v7.csv`, `fig1_data.csv`, `near_reference_low_ncr_intervals.csv`, `metric_comparison*.csv` |
| Concept plot (Figure 4) | `concept_plot.csv` |
| Image-to-image and text-to-image regressions (Table 4, S2, S4) | `consequences/consequence_*.csv`, `retrieval_effects.csv` |
| Held-out probes (S4, S10), damaged-concept recovery (Figure 5, S11) | `probes/probe_*.csv`, `budget_common_paired.csv`, `hits_budget_delta{5,10,15}.csv` |
| Reference-side predictor, zero-shot gaps, disagreement populations (S7, S10) | `predict_birds.txt`, `zeroshot_birds.txt`, `disagreement.csv`, `birds_independent_regression.csv` |
| Second reference and ridge alignment (S5, S6) | `t39b_leaf.csv`, `teacher_agreement_*.csv`, `ridge_leaf.csv`, `matched_count_leaf.csv` |
| Rank and threshold sensitivity (S8, S9) | `levels_inat2021_birds.txt`, `reverse_inat2021_birds.csv`, `ablation_*.csv` |
| Matching collisions and one-to-one re-scoring (S12) | `collisions.csv` |
| Neighbourhood-purity baseline (S13) | `purity/purity_*.csv`, `purity_symmetric.csv` |
| Alternative partitioners (S14) | `algo_check.csv` (1,073 validated records incl. Louvain, Ward and k-means variants) |
| Failure modes at the primary and common thresholds (S15) | `failure_modes.csv`, `failure_modes_tau03.csv`, `failure_modes_tau05.csv` |
| Runtime (S7) | `timing.jsonl`, `timing_stdout.txt` |
| Cross-corpus transfer AUCs | `transfer_*_auc.csv` |

Per-concept exports (`consequences/`, `probes/`, `purity/`) are keyed by corpus, student and concept identifier (taxonomy path joined by ` > `), so any per-concept statement in the paper can be checked row by row.

## Regenerating figures, tables and statistics

Run from the archive root; each script reads only from `data/` and writes into `figs/`, `tables/` or the root.

| Script | Produces |
|---|---|
| `python regenerate_regressions.py` | `data/retrieval_effects.csv` — all image/text regression coefficients and 1,000-draw concept-bootstrap intervals (seed 20261224) |
| `python make_figures_tables.py` | Figures 3 and 4, the numeric table fragments in `tables/` |
| `python make_method_budget.py` | Figure 2 and the supplement's matched-budget figure |
| `python hits_budget.py data/consequences 0.10` | `hits_budget_delta10.csv` (use 0.05 / 0.15 for the other thresholds); then `python fig_hits.py` for Figure 5 and `figs/inspection_recall.pdf` |
| `python fig_ranks.py` | Figure 6 |
| `python purity_vs_kept.py` | The S13 purity comparison (printed summary) |
| `python make_supplement.py` | `supplement_generated_S1-S9.tex`, a regenerated copy of S1–S9 for checking; S10–S15 are maintained directly in `supplement.tex` |

Dependencies: Python 3, NumPy, pandas, SciPy, scikit-learn, Matplotlib. `hits_budget.py` with 2,000 bootstrap draws takes a few minutes.

The toolkit scripts in `toolkit_scripts/` additionally need `python-igraph`, `leidenalg`, `faiss` and the original run directories; software versions used for the reported runs are listed in Supplement S7.

## Provenance note

Figures 1 and 2 are illustrations (retrieved image panels and the method diagram) and are not regenerated. The archived exports were produced by the audit toolkit on precomputed embeddings; this archive verifies and reproduces everything downstream of those exports. The anonymised toolkit repository is referenced in the supplement's reproducibility paragraph.
