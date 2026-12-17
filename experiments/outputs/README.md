# experiments/outputs/ — saved results

Every number and figure of the report is computed from these files, so they can be checked
without the (unpublished) dataset: run `python check_report_numbers.py` from the repository
root. `docs/claims.md` maps each report number to its script and file here.

| Path | Written by | Content |
|---|---|---|
| `exp6/<model>_<features>.csv` | `e06_model_selection.py` | Per-fold AUC and F1, genus-held-out CV (`m` = morphology, `t25` = 25 tree axes, `mt25` = both) |
| `exp6_random/` | `e06_model_selection.py ... random` | Same with random folds (inflation) |
| `exp5.csv`, `exp5_perm.csv` | `e05_morph_beyond_relatives.py` | Morphology added to the nearest relatives; permutation nulls (clades, genera) |
| `exp7_curve.csv` | `e07_learning_curve.py` | Learning curves |
| `exp8_perm.csv` | `e08_nesting_permutations.py` | Nesting permutation test, 10/20/40 clades |
| `exp10_stability.csv` | `e10_selection_stability.py` | Elimination rank of each trait over 20 genus subsets |
| `exp14_*.csv` | `e14_reconcile.py` | Size corrections (A), tree-axis variants (B), habitat groups (C), 110 species (D) |
| `exp15_open_closed.csv`, `exp17_*.csv` | `e15_open_closed.py`, `e17_openclosed_permutations.py` | Closed vs open habitat and its permutation test |
| `e16_nested_elimination*.csv` | `e16_nested_elimination.py` | Nested backward elimination vs all 9 traits |
| `exp18_distance*.csv` | `e18_report_figures.py` | AUC by distance to the closest training species |
| `exp19_inflation.csv`, `exp19_holm.csv` | `e19_inflation_and_holm.py` | Random-fold inflation; Holm-corrected p-values |
| `sosiak_replication.csv` | `sosiak_replication.py` | Re-analysis of Sosiak & Barden (2021) |
| `exp3_*`, `exp9_*`, `exp11_*`, `exp12_*`, `exp13_*`, `lean/` | `exploratory/` scripts | Earlier analyses, not in the report |
| `logs/` | all scripts | Printed output of each run (e.g. `results_e06b.log`: corrected t-tests and the nearest-relatives baseline) |
