# src/exploratory/ — analyses not in the report

Early or side analyses that guided our choices. They are kept for traceability; none of the
report's numbers come from them. Outputs go to `results/` (ignored by Git). Run from the
repository root, e.g. `python src/exploratory/fold_study.py`.

| File | What it does |
|---|---|
| `data_exploration.py` | First look at the raw tables in `mor_eco.RData`: shapes, types, missing values, distributions (needs `seaborn`) |
| `decay_experiment.py` | First version of the distance-to-nearest-relative analysis (write-up: `docs/phylo_distance_decay.md`); the report uses `experiments/e18_report_figures.py` instead |
| `decay_metrics.py` | Per-label and bootstrap variants of the decay analysis (reads the output of `decay_experiment.py`) |
| `fold_study.py` | Difficulty of each genus-held-out fold (write-up: `docs/within_group_study.md`) |
| `plot_lda_split.py` | 2-D LDA projection of training vs test species for one fold, to see how separable the labels are |
| `plot_lda_insights.py` | LDA coefficients, score distributions and ROC curves; reads `results/` written by `src/evaluate.py`, so run that first |
