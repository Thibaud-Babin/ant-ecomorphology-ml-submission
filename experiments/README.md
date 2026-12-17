# Experiments

Standalone scripts, one per result of the report. They reuse `src/prepare.py` for the data, targets,
feature sets and shared folds. Run them from this folder (e.g. `python e06_model_selection.py logreg`);
results go to `outputs/` (CSV, figures) and `outputs/logs/` (printed tables). All outputs are committed,
so results can be checked without the (unpublished) data.

**Common protocol.** Whole genera held out, 5 folds × 3 seeds. Macro AUC computed inside each test fold,
then averaged. Tree axes: 25 PCoA axes fitted on the training species of each fold, test species
projected with Gower's add-a-point formula (`phylo_axes.pcoa_fit_project`).

**Shared helpers and `src/`.** `phylo_axes.pcoa_fit_project` is a standalone version of `src/prepare.TrainOnlyPCoA`, kept so that experiment scripts can work directly on distance matrices; both give identical coordinates. Likewise, `common.fold_auc` computes the same fold-averaged AUC as `src/evaluate._foldwise`.

## Scripts behind the report

| Script | Question | Main result |
|---|---|---|
| `common.py` | Shared helpers: out-of-fold predictions, fold-averaged AUC, nearest-relatives baseline | |
| `phylo_axes.py` | Train-only PCoA of the tree and its all-species counterpart | |
| `e05_morph_beyond_relatives.py` | Does morphology add to the labels of the closest relatives? Permutation nulls within clades and within genera | Nesting +0.10; diet, foraging ≈ +0.01 |
| `e06_model_selection.py` | Nested model selection (logreg L2/L1, SVM, kNN, MLP, random forest, XGBoost), F1 thresholds tuned on inner folds; `random` option for random folds | Tied on average (corrected p ≥ 0.10), XGBoost lower on nesting (p = 0.02); logreg L2 0.652 |
| `e06b_corrected_ttests.py` | Nadeau–Bengio corrected t-tests on the e06 per-fold results | Logreg beats tree only and nearest relatives; models tie |
| `e07_learning_curve.py` | AUC vs number of training genera | Still rising except habitat |
| `e08_nesting_permutations.py` | Nesting: morphology shuffled within 10/20/40 clades | p = 0.005 (20 clades, 200 permutations) |
| `e10_selection_stability.py` | Backward elimination repeated on 20 random subsets of genera | Eye kept for diet/foraging without the tree; body size for nesting with it |
| `e14_reconcile.py` | Alternative choices: GM vs Weber ratios (A), tree-axis variants (B), habitat groups (C), 110 species with 20 measurements (D) | GM ≈ ratios; block scaling ≈ train-only (0.653 vs 0.652); 20 measurements help diet only |
| `e15_open_closed.py` | Habitat grouped into closed (rainforest, tropical dry, temperate forest) vs open (grassland, scrubland, desert) | 232 single-group species: morphology 0.639, relatives 0.525 |
| `e16_nested_elimination.py` | Backward elimination nested in the outer CV, without and with tree axes | Selected subsets never beat the 9 traits (−0.005 to −0.055): all traits kept |
| `e17_openclosed_permutations.py` | e08's permutation test on the open/closed target | Gain +0.11; p = 0.07 with 20 clades |
| `e18_report_figures.py` | Report figures: AUC vs distance to the closest training species; trait-stability heatmap | Nesting: tree 0.69 → 0.47 with distance, morphology 0.60–0.69 |
| `e19_inflation_and_holm.py` | Random-fold inflation with the Table 1 setup; Holm correction of the five permutation tests | Tree +0.13, relatives +0.13, morphology +0.06; nesting p = 0.025 after correction, open/closed 0.28 |
| `e20_size_corrections.py` | Weber ratios vs geometric-mean ratios vs raw logs vs allometric residuals | 0.619 / 0.612 / 0.608 / 0.614 |
| `e21_learning_curve_figure.py` | Appendix figure: test AUC vs number of training species (from `e07`) | Still rising for diet, foraging, nesting; habitat flat at chance |
| `sosiak_replication.py` | Sosiak & Barden (2021) random forest on their data, with stricter validation | 80–86% (their protocol) → 38–62% with genera held out |

`e06_model_selection.py <model> [features] [scheme]`: models `logreg`, `l1logreg`, `svm_rbf`, `knn`,
`rf`, `mlp`, `xgb`; features `mt25` (default), `m`, `t25`; scheme `genus` (default) or `random`
(written to `outputs/exp6_random/`). `e06b_corrected_ttests.py` compares every CSV in `outputs/exp6/`.

`e16` checkpoints after every task and `e17` after every 100 permutations, so an interrupted run can be
restarted.

## Exploratory analyses (`exploratory/`)

Earlier or superseded analyses that guided our choices but are not in the report. Run them from
`experiments/` (e.g. `python exploratory/e13_morphospace_clustering.py`).

| Script | What it tested | What we concluded |
|---|---|---|
| `e01_main_comparison.py` (+ `e01_summarize.py`) | First comparison of baselines, size corrections, imputation, classifier chains, number of tree axes | Preprocessing choices barely matter; set up the protocol used afterwards |
| `e03_trait_dropone.py` | Drop-one trait importance and per-label AUC | Same leading traits as the elimination; army ants easiest label |
| `e09_backward_elimination.py` | Single, non-nested backward elimination | Its scores are optimistic; replaced by e10 (stability) and e16 (nested) |
| `e11_coefficients.py` | Standardised logreg coefficients with genus-bootstrap confidence intervals | Leaf-litter nesters small with long scapes; used to interpret traits |
| `e12_distance_to_relatives.py` | First AUC-vs-distance curve | The scored labels changed between bins; replaced by e18 |
| `e13_morphospace_clustering.py` | Unsupervised clusters of morphology vs genus and ecology | Clusters follow ancestry far more than ecology |

`outputs/lean/` holds the checkpoints of `e01_main_comparison.py`.
