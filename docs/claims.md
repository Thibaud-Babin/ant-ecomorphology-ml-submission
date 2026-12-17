# Report numbers and where they come from

Every number quoted in `report/report.tex`, the script that produces it, the output file it is read
from, and the value recomputed from that file. Generated with `python check_report_numbers.py --markdown`;
run `python check_report_numbers.py` to redo the check (no dataset needed, a few seconds).

AUCs are means over 5 genus-held-out folds x 3 seeds unless stated otherwise. Scripts are in
`experiments/`, outputs in `experiments/outputs/`.

| Section | Claim | Report | Recomputed | Check | Script -> output |
|---|---|---|---|---|---|
| Table I | Morphology, diet | 0.655 | 0.655 | PASS | e06 -> exp6/logreg_m.csv |
| Table I | Morphology, foraging | 0.643 | 0.643 | PASS | e06 -> exp6/logreg_m.csv |
| Table I | Morphology, nesting | 0.640 | 0.640 | PASS | e06 -> exp6/logreg_m.csv |
| Table I | Morphology, habitat | 0.513 | 0.513 | PASS | e06 -> exp6/logreg_m.csv |
| Table I | Morphology, mean | 0.613 | 0.613 | PASS | e06 -> exp6/logreg_m.csv |
| Table I | Tree, diet | 0.726 | 0.726 | PASS | e06 -> exp6/logreg_t25.csv |
| Table I | Tree, foraging | 0.715 | 0.715 | PASS | e06 -> exp6/logreg_t25.csv |
| Table I | Tree, nesting | 0.530 | 0.530 | PASS | e06 -> exp6/logreg_t25.csv |
| Table I | Tree, habitat | 0.523 | 0.523 | PASS | e06 -> exp6/logreg_t25.csv |
| Table I | Tree, mean | 0.624 | 0.624 | PASS | e06 -> exp6/logreg_t25.csv |
| Table I | Morphology + tree, diet | 0.748 | 0.748 | PASS | e06 -> exp6/logreg_mt25.csv |
| Table I | Morphology + tree, foraging | 0.742 | 0.742 | PASS | e06 -> exp6/logreg_mt25.csv |
| Table I | Morphology + tree, nesting | 0.597 | 0.597 | PASS | e06 -> exp6/logreg_mt25.csv |
| Table I | Morphology + tree, habitat | 0.522 | 0.522 | PASS | e06 -> exp6/logreg_mt25.csv |
| Table I | Morphology + tree, mean (headline) | 0.652 | 0.652 | PASS | e06 -> exp6/logreg_mt25.csv |
| Table I | 5 nearest relatives, diet | 0.715 | 0.715 | PASS | e06b -> logs/results_e06b.log |
| Table I | 5 nearest relatives, foraging | 0.701 | 0.701 | PASS | e06b -> logs/results_e06b.log |
| Table I | 5 nearest relatives, nesting | 0.533 | 0.533 | PASS | e06b -> logs/results_e06b.log |
| Table I | 5 nearest relatives, habitat | 0.541 | 0.541 | PASS | e06b -> logs/results_e06b.log |
| Table I | 5 nearest relatives, mean | 0.623 | 0.623 | PASS | e06b -> logs/results_e06b.log |
| Results | Morphology added to relatives, nesting gain | 0.10 | 0.10 | PASS | e05 -> exp5.csv |
| Results | Morphology added to relatives, diet gain | 0.01 | 0.01 | PASS | e05 -> exp5.csv |
| Results | Morphology added to relatives, foraging gain | 0.01 | 0.01 | PASS | e05 -> exp5.csv |
| Results | Nesting gain, p (20 clades, 200 permutations) | 0.005 | 0.005 | PASS | e08 -> exp8_perm.csv |
| Results | Nesting gain, p (10 clades) | 0.016 | 0.016 | PASS | e08 -> exp8_perm.csv |
| Results | Nesting gain, p (40 clades) | 0.016 | 0.016 | PASS | e08 -> exp8_perm.csv |
| Results | Nesting gain, p after Holm | 0.025 | 0.025 | PASS | e19 -> exp19_holm.csv |
| Results | Nesting gain, p with morphology shuffled within genera | 0.29 | 0.29 | PASS | e05 -> exp5_perm.csv |
| Results | Closed vs open: morphology | 0.639 | 0.639 | PASS | e15 -> exp15_open_closed.csv |
| Results | Closed vs open: nearest relatives | 0.525 | 0.525 | PASS | e15 -> exp15_open_closed.csv |
| Results | Closed vs open: gain over relatedness | 0.11 | 0.11 | PASS | e17 -> exp17_openclosed_summary.csv |
| Results | Closed vs open: p (20 clades) | 0.07 | 0.07 | PASS | e17 -> exp17_openclosed_summary.csv |
| Results | Closed vs open: p after Holm | 0.28 | 0.28 | PASS | e19 -> exp19_holm.csv |
| Results | Macro-F1 diet, morphology + tree | 0.57 | 0.57 | PASS | e06 -> exp6/logreg_mt25.csv |
| Results | Macro-F1 diet, all-labels baseline | 0.46 | 0.46 | PASS | e06 -> exp6/logreg_mt25.csv |
| Results | Macro-F1 foraging, morphology + tree | 0.55 | 0.55 | PASS | e06 -> exp6/logreg_mt25.csv |
| Results | Macro-F1 foraging, all-labels baseline | 0.32 | 0.32 | PASS | e06 -> exp6/logreg_mt25.csv |
| Results | Macro-F1 nesting, morphology + tree | 0.48 | 0.48 | PASS | e06 -> exp6/logreg_mt25.csv |
| Results | Macro-F1 habitat, morphology + tree | 0.36 | 0.36 | PASS | e06 -> exp6/logreg_mt25.csv |
| Results | Random-fold inflation, morphology | 0.06 | 0.06 | PASS | e19 -> exp19_inflation.csv |
| Results | Random-fold inflation, tree | 0.13 | 0.13 | PASS | e19 -> exp19_inflation.csv |
| Results | Random-fold inflation, morphology + tree | 0.11 | 0.11 | PASS | e19 -> exp19_inflation.csv |
| Results | Random-fold inflation, nearest relatives | 0.13 | 0.13 | PASS | e19 -> exp19_inflation.csv |
| Distance | Nesting, tree, below 20 Myr | 0.69 | 0.69 | PASS | e18 -> exp18_distance.csv |
| Distance | Nesting, tree, 70-100 Myr | 0.47 | 0.47 | PASS | e18 -> exp18_distance.csv |
| Distance | Nesting, morphology, lowest bin | 0.60 | 0.60 | PASS | e18 -> exp18_distance.csv |
| Distance | Nesting, morphology, highest bin | 0.69 | 0.69 | PASS | e18 -> exp18_distance.csv |
| Distance | Diet, tree, below 20 Myr | 0.79 | 0.79 | PASS | e18 -> exp18_distance.csv |
| Distance | Diet, morphology, below 20 Myr | 0.67 | 0.67 | PASS | e18 -> exp18_distance.csv |
| Distance | Genus folds, nesting, farthest third: morphology | 0.63 | 0.63 | PASS | e18 -> exp18_distance_genus_only.csv |
| Distance | Genus folds, nesting, farthest third: tree | 0.43 | 0.43 | PASS | e18 -> exp18_distance_genus_only.csv |
| Traits | Eye length in last three, diet, no tree | 1.00 | 1.00 | PASS | e10 -> exp10_stability.csv |
| Traits | Eye length in last three, foraging, no tree | 1.00 | 1.00 | PASS | e10 -> exp10_stability.csv |
| Traits | Mandible length, diet, no tree | 0.75 | 0.75 | PASS | e10 -> exp10_stability.csv |
| Traits | Mandible length, nesting, no tree | 0.75 | 0.75 | PASS | e10 -> exp10_stability.csv |
| Traits | Eye length, diet, with tree | 0.10 | 0.10 | PASS | e10 -> exp10_stability.csv |
| Traits | Body size, nesting, with tree | 0.80 | 0.80 | PASS | e10 -> exp10_stability.csv |
| Traits | Pronotum width, diet, with tree | 0.70 | 0.70 | PASS | e10 -> exp10_stability.csv |
| Traits | Femur length, diet, with tree | 0.55 | 0.55 | PASS | e10 -> exp10_stability.csv |
| Traits | Head width, foraging, with tree | 0.85 | 0.85 | PASS | e10 -> exp10_stability.csv |
| Traits | Femur length, foraging, with tree | 0.80 | 0.80 | PASS | e10 -> exp10_stability.csv |
| Traits | Nested elimination vs all 9 traits, smallest loss | -0.005 | -0.005 | PASS | e16 -> e16_nested_elimination_auc_summary.csv |
| Traits | Nested elimination vs all 9 traits, largest loss | -0.055 | -0.055 | PASS | e16 -> e16_nested_elimination_auc_summary.csv |
| Methods | Size correction: Weber ratios | 0.619 | 0.619 | PASS | e20 -> logs/size_corrections_src_check.log |
| Methods | Size correction: allometric residuals | 0.614 | 0.614 | PASS | e20 -> logs/size_corrections_src_check.log |
| Methods | Size correction: geometric mean | 0.612 | 0.612 | PASS | e20 -> logs/size_corrections_src_check.log |
| Methods | Size correction: raw log measurements | 0.608 | 0.608 | PASS | e20 -> logs/size_corrections_src_check.log |
| Methods | Tree axes fitted on all species, per-axis scaling | 0.608 | 0.608 | PASS | e14 -> exp14_B_tree_axes.csv |
| Methods | Tree axes fitted on training species (used) | 0.652 | 0.652 | PASS | e14 -> exp14_B_tree_axes.csv |
| Limits | 110 species: diet with 9 traits | 0.66 | 0.66 | PASS | e14 -> exp14_D_110_species.csv |
| Limits | 110 species: diet with 20 traits | 0.72 | 0.72 | PASS | e14 -> exp14_D_110_species.csv |
| Appendix | Model table: SVM (RBF), mean | 0.648 | 0.648 | PASS | e06 -> exp6/svm_rbf_mt25.csv |
| Appendix | Model table: logistic regression L1, mean | 0.647 | 0.647 | PASS | e06 -> exp6/l1logreg_mt25.csv |
| Appendix | Model table: XGBoost, mean | 0.641 | 0.641 | PASS | e06 -> exp6/xgb_mt25.csv |
| Appendix | Model table: MLP, mean | 0.640 | 0.640 | PASS | e06 -> exp6/mlp_mt25.csv |
| Appendix | Model table: random forest, mean | 0.632 | 0.632 | PASS | e06 -> exp6/rf_mt25.csv |
| Appendix | Model table: kNN, mean | 0.631 | 0.631 | PASS | e06 -> exp6/knn_mt25.csv |
| Appendix | XGBoost nesting, difference to logistic regression | -0.054 | -0.054 | PASS | e06 -> exp6/ |
| Table II | Sosiak & Barden, Functional role: majority class | 0.28 | 0.28 | PASS | sosiak_replication -> sosiak_replication.csv |
| Table II | Sosiak & Barden, Functional role: OOB, species in | 0.83 | 0.83 | PASS | sosiak_replication -> sosiak_replication.csv |
| Table II | Sosiak & Barden, Functional role: species held out | 0.53 | 0.53 | PASS | sosiak_replication -> sosiak_replication.csv |
| Table II | Sosiak & Barden, Functional role: genera held out | 0.38 | 0.38 | PASS | sosiak_replication -> sosiak_replication.csv |
| Table II | Sosiak & Barden, Nesting niche: majority class | 0.38 | 0.38 | PASS | sosiak_replication -> sosiak_replication.csv |
| Table II | Sosiak & Barden, Nesting niche: OOB, species in | 0.86 | 0.86 | PASS | sosiak_replication -> sosiak_replication.csv |
| Table II | Sosiak & Barden, Nesting niche: species held out | 0.67 | 0.67 | PASS | sosiak_replication -> sosiak_replication.csv |
| Table II | Sosiak & Barden, Nesting niche: genera held out | 0.60 | 0.60 | PASS | sosiak_replication -> sosiak_replication.csv |
| Table II | Sosiak & Barden, Foraging niche: majority class | 0.38 | 0.38 | PASS | sosiak_replication -> sosiak_replication.csv |
| Table II | Sosiak & Barden, Foraging niche: OOB, species in | 0.85 | 0.85 | PASS | sosiak_replication -> sosiak_replication.csv |
| Table II | Sosiak & Barden, Foraging niche: species held out | 0.67 | 0.67 | PASS | sosiak_replication -> sosiak_replication.csv |
| Table II | Sosiak & Barden, Foraging niche: genera held out | 0.62 | 0.62 | PASS | sosiak_replication -> sosiak_replication.csv |
| Table II | Sosiak & Barden, Ecomorph: majority class | 0.25 | 0.25 | PASS | sosiak_replication -> sosiak_replication.csv |
| Table II | Sosiak & Barden, Ecomorph: OOB, species in | 0.80 | 0.80 | PASS | sosiak_replication -> sosiak_replication.csv |
| Table II | Sosiak & Barden, Ecomorph: species held out | 0.59 | 0.59 | PASS | sosiak_replication -> sosiak_replication.csv |
| Table II | Sosiak & Barden, Ecomorph: genera held out | 0.46 | 0.46 | PASS | sosiak_replication -> sosiak_replication.csv |
