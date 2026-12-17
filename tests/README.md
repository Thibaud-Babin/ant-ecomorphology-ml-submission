# tests/

`test_foldwise_auc.py` checks, on synthetic data (no dataset needed), that the AUC is computed
inside each test fold and then averaged, and that pooling folds would bias it. Run
`python tests/test_foldwise_auc.py` from the repository root.

Further checks on the real data run with `python src/prepare.py` (`run_checks`: alignment of the
tables, label filtering, genus folds never split a genus, train-only PCoA matches the reference
implementation), and `python check_report_numbers.py` compares every report number with the saved
outputs.
