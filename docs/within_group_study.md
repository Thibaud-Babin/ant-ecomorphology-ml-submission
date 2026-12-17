# Within-group and per-fold studies

Two self-contained diagnostics that answer questions raised during the meeting with
the project's biological supervisors. Neither changes the main pipeline; both reuse
`prepare.py` (features, folds, pipelines) so their numbers are comparable with
`evaluate.py`.

| script | question |
|---|---|
| `src/exploratory/fold_study.py` | How much does one CV fold tell you, and is one fold enough to train on? |
| `src/within_group_study.py` | Does morphology separate species *within* a group (genus / pseudo-genus)? |

Outputs go to `results/folds/` and `results/groups/` (both gitignored); the figures
copied into `docs/images/` are the ones shown in the pull request.

---

## 1. `src/exploratory/fold_study.py` — per-fold spread and training-set size

The project uses five genus-blocked folds of 69/69/69/68/68 species (diet; other
tasks are 331–343 species, so the last fold is 66–67). Two variants:

- **A — hold out one fold**: train on the other four (~274 species) and score each
  held-out fold separately. This is the existing CV, only reported fold by fold.
- **B — train on one fold**: train on a single fold (~69 species) and predict the
  other four (~274). The pessimistic end of the learning curve.

Model: `logreg`, `tune=False`, `ratio+phylo`; metrics are threshold-free macro AUC
and AP, with the constant-prevalence reference per fold (AP baseline = prevalence).

### Results (macro AUC, genus folds, seed 0)

| task | f0 | f1 | f2 | f3 | f4 | mean | sd | range |
|---|---|---|---|---|---|---|---|---|
| diet | 0.601 | 0.744 | 0.612 | 0.689 | 0.746 | 0.679 | 0.062 | 0.146 |
| nesting | 0.630 | 0.627 | 0.595 | 0.567 | 0.546 | 0.593 | 0.033 | 0.084 |
| foraging | 0.740 | 0.796 | 0.684 | 0.701 | 0.649 | 0.714 | 0.051 | 0.147 |
| habitat | 0.445 | 0.526 | 0.589 | 0.425 | 0.540 | 0.505 | 0.061 | 0.164 |

Variant B (train on 69 species):

| task | mean macro AUC | mean macro AP | AP baseline |
|---|---|---|---|
| diet | 0.627 | 0.422 | 0.316 |
| nesting | 0.504 | 0.338 | 0.318 |
| foraging | 0.621 | 0.320 | 0.208 |
| habitat | 0.502 | 0.267 | 0.240 |

### Findings

1. **A single fold is not interpretable.** Per-fold spread reaches 0.16 macro AUC
   (diet 0.601–0.746, habitat 0.425–0.589). Fold 1 is consistently the easy one.
   This magnitude matches the genus-level bootstrap intervals of the distance-decay
   analysis, so it is a property of the data, not of this script.
2. **69 training species suffice for inherited signals, not for morphological
   ones.** Loss from training on one fold instead of four: diet +0.052 AUC,
   foraging +0.093, nesting +0.089, habitat +0.003. Nesting falls to chance
   (0.504; AP 0.338 vs 0.318 baseline), while diet and foraging stay well above it.
3. **Habitat is at chance in both variants**, confirming that it is not a
   data-quantity problem.

![Per-fold scores](images/per_fold_scores.png)

---

## 2. `src/within_group_study.py` — does morphology separate congeners?

The question was whether a model trained *within one group* reproduces the main
results. Three group definitions, same models and metrics:

| id | group | size | groups | train per fit |
|---|---|---|---|---|
| **R** | real genus | 2–37 species | 51 | `g−1` |
| **P** | pseudo-genus = one genus-blocked fold | 66–69 species | 5 | 67–68 |
| **K** | real genus with `g ≥ 10` | 10–37 species | 6 | ~2/3 of the genus |

Models: `prevalence` (constant, the floor), `congener` (label of the other
congeners), `knn1` / `knn3` (nearest congeners in standardised trait space), and
`logreg` in K only. KNN needs no fitting — one `g × g` distance matrix per group,
each species predicted by leaving itself out — so leave-one-out is exact and free.

Metrics are macro over `(group, label)` cells, never pooled, otherwise *Camponotus*
(37 of the 69 species in fold 0) dominates.

### Two methodological traps found and handled

**(a) `P` must be run twice.** A fold is a union of whole genera, so a
leave-one-out inside a fold keeps the held-out species' congeners in training:
89.9% of fold species have at least one, 3.31 on average. That makes `P` behave
like random CV, i.e. optimistic by construction. Both modes are reported:

- `P_keep_relatives` — congeners kept (comparable to random CV)
- `P_no_relatives` — congeners removed (leak-free, same `n`)

**(b) `R` cannot be scored with AUC at all.** Inside a closed group the label count
is fixed, so "copy the majority of the other `g−1` members" is *by construction*
0% accurate for any balanced composition (g=2 with 1/1, g=4 with 2/2, g=10 with
5/5 …): if you carry the trait, the others must be short of it. The measured
`prevalence` AUC of exactly 0.000 was this artefact, not a result. `R` therefore
uses a composition-corrected **concordance**:

```
observed = share of species whose nearest congener shares their label
expected = [k(k−1) + (n−k)(n−k−1)] / [n(n−1)]     (random pairing, n species, k carriers)
delta    = observed − expected
```

`delta > 0` means morphology places ecologically similar congeners closer together
than a random pairing of the same genus would.

### Results

**R — real genus, nearest congener vs random congener**

| task | cells | observed | expected | delta | share > 0 | sign-test p | median genus size |
|---|---|---|---|---|---|---|---|
| diet | 42 | 0.513 | 0.521 | −0.009 | 0.45 | 0.78 | 9 |
| nesting | 68 | 0.491 | 0.499 | −0.008 | 0.47 | 0.73 | 7 |
| **foraging** | 30 | **0.640** | 0.547 | **+0.092** | **0.73** | **0.008** | 9 |
| habitat | 97 | 0.538 | 0.528 | +0.010 | 0.52 | 0.42 | 9 |

**P — pseudo-genus fold, macro AUC**

| variant | task | prevalence | congener | knn1 | knn3 |
|---|---|---|---|---|---|
| relatives kept | diet | 0.500 | 0.743 | 0.685 | 0.743 |
| relatives kept | nesting | 0.500 | 0.611 | 0.595 | 0.625 |
| relatives kept | foraging | 0.500 | 0.755 | 0.728 | 0.765 |
| relatives kept | habitat | 0.500 | 0.607 | 0.570 | 0.619 |
| relatives removed | diet | 0.500 | — | 0.559 | 0.558 |
| relatives removed | nesting | 0.500 | — | 0.534 | 0.560 |
| relatives removed | foraging | 0.500 | — | 0.541 | 0.546 |
| relatives removed | habitat | 0.500 | — | 0.504 | 0.500 |

**K — genera with `g ≥ 10`, 3-fold inside the genus**

> Update (15 Dec): with 25 train-only tree axes (`CONFIG["n_phylo_axes"] = 25`), the `logreg` column becomes diet 0.602, nesting 0.428, foraging 0.605, habitat 0.544 (11–32 genus–label cells). These swings show the K models are too unstable to interpret; the R concordance result is unchanged (foraging +0.091, p = 0.008). Log: `experiments/outputs/logs/within_group_25axes.log`.

| task | prevalence | congener | knn1 | knn3 | logreg |
|---|---|---|---|---|---|
| diet | 0.500 | 0.500 | 0.534 | 0.523 | 0.533 |
| nesting | 0.500 | 0.500 | 0.530 | 0.499 | 0.498 |
| foraging | 0.500 | 0.500 | 0.533 | 0.546 | **0.575** |
| habitat | 0.500 | 0.500 | 0.492 | 0.505 | 0.545 |

![Within-group comparison](images/within_group_study.png)

### Findings

1. **Within a real genus, morphology does not pair congeners by ecology** — diet
   −0.009, nesting −0.008 and habitat +0.010 are all indistinguishable from a
   random pairing of the same genus. The one exception is **foraging** (+0.092,
   22/30 cells positive, p = 0.008), where the nearest congener shares the
   behaviour more often than chance. With 30 cells and 27 labels overall, treat
   that as a lead, not a result.
2. **The pseudo-genus advantage is congener copying, not sample size.** Removing
   congeners drops macro AUC from 0.61–0.76 to 0.50–0.56, i.e. to chance for
   habitat (0.504/0.500). Same 68 training species; only relatedness changed.
3. **A fitted model does not rescue the small `g` case.** In `K` (6–25 training
   species), `logreg` never clearly beats KNN: it helps habitat (0.545 vs 0.492)
   and foraging (0.575 vs 0.546) but not nesting (0.498 vs 0.530), and all values
   sit close to chance. This is the quantitative form of "we probably do not have
   enough training data per genus".
4. **Read together with the main results**, this clarifies the biological claim:
   morphology carries lineage-level information (it predicts nesting between
   genera) but does not resolve ecological differences among congeners — the
   within-genus signal is essentially relatedness itself.

### Caveats

- `R` has `g = 2–12` usable species per genus → very low power; a null is weak
  evidence, not proof of absence.
- Only 27 labels are testable (diet 6, nesting 5, foraging 6, habitat 10); where
  every congener shares a label there is nothing to predict.
- Congeners in the training set are the *experiment* in `R`, not leakage; only `P`
  needs the leak-free variant.
- `K` uses 3-fold inside each genus, so its training sets are 6–25 species.

---

## Reproduce

```
python src/exploratory/fold_study.py           # ~2 min -> results/folds/
python src/within_group_study.py   # ~2 min -> results/groups/
```

Both scripts resolve `src/` on `sys.path` themselves, so they run from the repo
root with the project virtualenv activated.
