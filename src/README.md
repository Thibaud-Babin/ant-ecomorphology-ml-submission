# src/ — data pipeline and evaluation

Shared code imported by every script in `experiments/`. Run scripts from the repository root
(`python src/prepare.py`); the dataset must be at `data/mor_eco.RData` (see `data/README.md`).

| File | Role |
|---|---|
| `load_data.py` | Reads `mor_eco.RData`, parses the multi-label ecological codes, computes patristic distances from the tree |
| `prepare.py` | All preprocessing choices (`CONFIG`): targets, feature sets, genus/random folds, leak-free pipeline (imputation, size residuals, scaling, train-only PCoA `TrainOnlyPCoA`). `python src/prepare.py` prints a summary and runs the sanity checks |
| `models.py` | Registry of models and hyper-parameter grids, tuned by genus-grouped inner CV |
| `evaluate.py` | Out-of-fold predictions and fold-averaged metrics (AUC, AP, F1), confusion matrices |
| `within_group_study.py` | Models trained inside a genus and the congener test (report, Discussion) |
| `histogram_labels.py` | Appendix figure: number of species per label |
| `correlation_analysis.py` | Appendix figure: correlation matrices of the four size corrections |
| `exploratory/` | Analyses that guided our choices but are not in the report (see its README) |

Docstring convention: functions used by other modules have NumPy-style docstrings
(Parameters / Returns); small helpers used inside one script have a one-line docstring.
