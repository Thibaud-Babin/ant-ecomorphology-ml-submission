# Does body shape predict ant ecology beyond relatedness?

CS-433 Machine Learning (EPFL), ML4Science project with the **Department of Ecology and Evolution,
University of Lausanne** (Tongyi Liu, Agathe Puissant, Sébastien Ollier).

Team: Thibaud Babin, Haris Aouini, Sacha Magnollay. Report: [`report/report.tex`](report/report.tex).

We predict the diet, nesting site, foraging behaviour and habitat of 343 ant species from 9 worker
measurements and a phylogeny, with an evaluation that prevents models from simply recognising
relatives: whole genera are held out in cross-validation, phylogenetic features are fitted on training
species only, and every model is compared with a nearest-relatives baseline and corrected significance
tests. Nesting is the one category that morphology predicts beyond relatedness; diet and foraging mostly
follow ancestry; habitat is unpredictable unless grouped into closed vs open. We also re-analyse
[Sosiak & Barden (2021)](https://doi.org/10.1111/1365-2435.13697) under the same protocol.

---

## Quick check (no dataset needed)

```bash
pip install -r requirements.txt
python check_report_numbers.py
```

This recomputes the 94 numbers quoted in the report (tables, p-values, distance analysis, trait
percentages, size corrections, Sosiak & Barden re-analysis) from the saved outputs in
`experiments/outputs/` and compares each with the value in `report/report.tex`; it ends with
`94/94 report numbers match the outputs`. If `data/mor_eco.RData` is present, it also checks that the
file is the one we used. The full list, with the script and output file behind each number, is in
[`docs/claims.md`](docs/claims.md).

---

## Data availability

The dataset (`mor_eco.RData`) was compiled by the host lab: measurements taken on AntWeb specimen
images, ecological categories from AntWiki and other sources, and a dated phylogeny. **It is
unpublished, so at the lab's request it is not included in this repository.** It is available from the
host lab on request (Department of Ecology and Evolution, University of Lausanne).

To check that you have the exact file we used:

```
mor_eco.RData   50,747 bytes
SHA-256         69eb978d2b1fb9bb27876b1dfcec4021cb2a48fb5d9daf39823d68f5d65ab6e9
```

Place it at `data/mor_eco.RData` (or at the repository root). **All results behind the report are
committed** in `experiments/outputs/` and `report/Images/`, so every number and figure can be checked
without the data. `FESosiakSA1.xlsx` is the published dataset of Sosiak & Barden (2021, Dryad), used only
for the re-analysis.

| Object in `mor_eco.RData` | Size | Content |
|---|---|---|
| `tra_edd` | 343 species × 4 | Ecological categories; each cell can hold several labels (`Om-Ap-Sc`) |
| `mor_ton` | 343 species × 9 | Worker measurements (0 = body part absent, NaN = missing) |
| `mor_tri` | 110 species × 20 | Larger set of measurements on a subset of species |
| `phy` | 343 tips | Dated phylogeny (root ≈ 118 Myr) |

Label codes and counts are listed in the report appendix (Table "Ecological labels").

---

## Setup

Python 3.12 or later (results produced and re-checked with **Python 3.14.3**), CPU only.

**1. Install the exact package versions** (pinned in `requirements.txt`; `pyproject.toml` and
`uv.lock` pin the same versions):

```bash
python -m venv .venv
source .venv/bin/activate            # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

or, with [uv](https://docs.astral.sh/uv/): `uv sync`, then prefix commands with `uv run`.

| Package | Version | Used for |
|---|---|---|
| numpy, pandas, scipy | 2.4.3, 3.0.2, 1.17.1 | data handling |
| scikit-learn | 1.8.0 | models, cross-validation, metrics |
| xgboost | 3.4.1 | XGBoost model |
| pyreadr, rdata | 0.5.9, 1.1.0 | reading `mor_eco.RData` |
| openpyxl | 3.1.5 | reading the Sosiak & Barden spreadsheet |
| matplotlib | 3.10.8 | figures |
| seaborn | 0.13.2 | only `src/exploratory/data_exploration.py` |

**2. Add the dataset** (not distributed, see Data availability): copy `mor_eco.RData` into the
existing `data/` folder (`data/README.md`).

**3. Check the installation:**

```bash
python src/prepare.py                # loads the data, prints a summary and runs the sanity checks
python tests/test_foldwise_auc.py    # self-check of the fold-averaged AUC
python check_report_numbers.py       # report numbers vs saved outputs (+ dataset checksum)
```

With these versions, rerunning the headline model (`cd experiments && python e06_model_selection.py
logreg mt25`, about 3 min) reproduces `experiments/outputs/exp6/logreg_mt25.csv` byte for byte.
Other versions may change results in the third decimal.

---

## Repository structure

```
src/                     data pipeline and evaluation (imported by everything else)
  load_data.py             reads mor_eco.RData, parses labels, computes tree distances
  prepare.py               targets, feature sets, CV folds, leak-free preprocessing (all choices in CONFIG)
  models.py                model registry, hyper-parameter grids, genus-grouped inner CV
  evaluate.py              out-of-fold predictions, fold-averaged AUC / AP, confusion matrices
  within_group_study.py    models trained inside a genus (report, Discussion)
  correlation_analysis.py  feature correlation matrices (report appendix)
  histogram_labels.py      label histograms (report appendix)
  exploratory/             analyses that guided our choices but are not in the report
                           (plot_lda_insights.py reads results/ written by src/evaluate.py: run that first)
experiments/             one script per result of the report (run from this folder)
  common.py, phylo_axes.py shared helpers (train-only PCoA, fold-averaged scores)
  e05 ... e21              see the table below
  exploratory/             earlier or superseded analyses (see experiments/README.md)
  outputs/                 CSV, logs and figures produced by the scripts
report/                  LaTeX source, bibliography and figures of the report
docs/                    claims.md (report number -> script -> output), data-preparation guide,
                         write-ups of two exploratory studies
check_report_numbers.py  recomputes every report number from experiments/outputs/
clean_logs.py            maintenance: strips Python warnings and local paths from the saved logs
tests/                   unit test of the fold-averaged AUC
data/                    put mor_eco.RData here (not distributed; see data/README.md)
```

---

Each folder has a short README. Docstrings: functions used by other modules follow the NumPy
style (Parameters / Returns); small helpers inside one script have a one-line docstring.

---

## Methodology in one table

| Step | Choice | Where |
|---|---|---|
| Labels | multi-label per category; labels with < 10 species removed; extrafloral nectar merged into aphid-tending | `prepare.CONFIG`, `make_targets` |
| Morphology | log measurements; Weber's-length ratios + `log_size`; `eyeless` indicator for absent eyes; total length dropped (106 missing) | `make_features("ratio")` |
| Phylogeny | 25 PCoA axes of the patristic distances, **fitted on the training species of each fold**, test species projected (Gower 1968) | `prepare.TrainOnlyPCoA`, `experiments/phylo_axes.py` |
| Cross-validation | 5 folds × 3 seeds, **whole genera held out**; random folds only to measure inflation | `prepare.get_cv` |
| Tuning | inner 3-fold CV inside each outer training set, of the same kind as the outer CV | `models.py`, `experiments/e06_model_selection.py` |
| Metric | macro AUC **computed inside each test fold, then averaged** (pooling folds pushes a model that only predicts training prevalences down to about 0.35 under genus folds) | `evaluate._foldwise`, `common.fold_auc` |
| Baselines | dummy; 5 nearest relatives in the tree | `common.oof_phylo_nn` |
| Tests | Nadeau–Bengio corrected t-test; within-clade permutation tests, Holm-corrected | `e06b`, `e08`, `e17`, `e19` |

---

## Reproducing the report

Run `experiments/` scripts from the `experiments/` folder and `src/` scripts from the repository root.
Every script is deterministic given the data and the seeds in `src/prepare.py`; all run in minutes,
except the nested elimination `e16` (about 12 min) and the permutation tests `e08`/`e17` (about 30 min).

| Report item | Command | Output |
|---|---|---|
| Table: morphology vs tree vs both, nearest relatives | `python e06_model_selection.py logreg m`, `... logreg t25`, `... logreg mt25`, then `python e06b_corrected_ttests.py` | `outputs/exp6/logreg_*.csv`, `outputs/logs/results_e06b.log` |
| Appendix table: model comparison + corrected t-tests | `python e06_model_selection.py <model>` for `logreg l1logreg svm_rbf knn mlp rf xgb`, then `python e06b_corrected_ttests.py` | `outputs/exp6/*.csv`, `outputs/logs/results_e06b.log` |
| Morphology beyond relatives (gain + permutation, all categories) | `python e05_morph_beyond_relatives.py` | `outputs/exp5.csv`, `outputs/exp5_perm.csv` |
| Nesting permutation test (10/20/40 clades) | `python e08_nesting_permutations.py` | `outputs/exp8_perm.csv` |
| Open vs closed habitat, and its permutation test | `python e15_open_closed.py`, `python e17_openclosed_permutations.py` | `outputs/exp15_open_closed.csv`, `outputs/exp17_*.csv` |
| Random-fold inflation, Holm correction | `python e06_model_selection.py logreg <m\|t25\|mt25> random`, then `python e19_inflation_and_holm.py` | `outputs/exp6_random/`, `outputs/exp19_*.csv` |
| Figure: AUC vs distance to the closest relative; figure: trait stability | `python e18_report_figures.py` (needs `e10` output) | `report/Images/distance.png`, `report/Images/traits.png`, `outputs/exp18_*.csv` |
| Trait stability over 20 genus subsets | `python e10_selection_stability.py` | `outputs/exp10_stability.csv` |
| Nested backward elimination (selected subset vs all traits) | `python e16_nested_elimination.py` | `outputs/e16_nested_elimination*.csv` |
| Size corrections (ratio, GM, raw, residuals) | `python e20_size_corrections.py` | `outputs/logs/size_corrections_src_check.log` |
| Tree-axis variants; 110 species with 20 measurements | `python e14_reconcile.py B D` | `outputs/exp14_*.csv` |
| Learning curves (appendix figure) | `python e07_learning_curve.py`, then `python e21_learning_curve_figure.py` | `outputs/exp7_curve.csv`, `report/Images/learning_curve.png` |
| Sosiak & Barden re-analysis | `python sosiak_replication.py` (uses `../FESosiakSA1.xlsx`) | `outputs/sosiak_replication.csv` |
| Within-genus models and congener test | `python src/within_group_study.py` | `results/groups/`, log in `experiments/outputs/logs/within_group_25axes.log` |
| Appendix: label histograms, correlation matrices | `python src/histogram_labels.py`, `python src/correlation_analysis.py` | `report/Images/` |

---

## Use of AI tools

AI assistants were used to help write code and present results; see the appendix "Use of AI tools" of
the [report](report/report.tex) for details.

## References

- Sosiak, C. E. & Barden, P. (2021). Multidimensional trait morphology predicts ecology across ant
  lineages. *Functional Ecology*, 35, 139–152. https://doi.org/10.1111/1365-2435.13697
- Gower, J. C. (1968). Adding a point to vector diagrams in multivariate analysis. *Biometrika*, 55, 582–585.
- Nadeau, C. & Bengio, Y. (2003). Inference for the generalization error. *Machine Learning*, 52, 239–281.
- Full bibliography: [`report/literature.bib`](report/literature.bib).
