# How the data preparation works

Code: [`src/prepare.py`](../src/prepare.py), built on [`src/load_data.py`](../src/load_data.py).
Data decisions: see the "Methodology in one table" section of the [README](../README.md) and the report.

**Contents**
1. [TL;DR](#1-tldr)
2. [The big picture](#2-the-big-picture)
3. [Worked example: two species through every step](#3-worked-example-two-species-through-every-step)
4. [Targets in detail](#4-targets-in-detail)
5. [Features in detail](#5-features-in-detail)
6. [Pipelines: what happens inside one CV fold](#6-pipelines-what-happens-inside-one-cv-fold)
7. [Folds in detail](#7-folds-in-detail)
8. [Function reference](#8-function-reference)
9. [CONFIG reference](#9-config-reference)
10. [Checks](#10-checks)
11. [Recipes](#11-recipes)
12. [Pitfalls and FAQ](#12-pitfalls-and-faq)

---

## 1. TL;DR

```python
from sklearn.model_selection import cross_validate
from sklearn.ensemble import RandomForestClassifier
from src.prepare import make_dataset, make_pipeline, get_cv

X, Y, groups = make_dataset("diet", "ratio")      # one task + one feature set
pipe = make_pipeline(RandomForestClassifier(500, class_weight="balanced"))
scores = cross_validate(pipe, X, Y, cv=get_cv(X, "genus", seed=0), scoring="f1_macro")
```

- `task`: `diet`, `nesting`, `foraging`, `habitat`
- `features`: `raw`, `ratio`, `tri_raw`, `tri_ratio`, `phylo`, or combinations such as `ratio+phylo`
- `scheme`: `random` or `genus` (whole genera held out); `seed`: 0, 1 or 2

Run `python -m src.prepare` to print a summary (labels kept/merged/dropped, feature sets, folds) and run the sanity checks.

---

## 2. The big picture

### Files

| File | Role |
|---|---|
| `mor_eco.RData` | Raw data from the lab (4 objects: `tra_edd`, `mor_ton`, `mor_tri`, `phy`) |
| `src/load_data.py` | Reads the R file, splits label strings into 0/1 columns, cleans `Ge`/`UU`/`TDF.GR`, computes the 343 × 343 tree distance matrix |
| `src/prepare.py` | Builds targets, features, pipelines and folds; all decisions in `CONFIG` |
| `data/processed/folds.csv` | Fold assignments, written by `python -m src.prepare`, **for inspection only** |

### Flow

```
mor_eco.RData
     │
     ▼
load_data.load_all()          ← read once, cached in memory (_data())
     │   eco_raw, labels, mor_ton, mor_tri, genus, phy_dist
     ▼
prepare.make_dataset(task, features)
     ├── make_targets(task)     → Y   (0/1 labels, species with a known label)
     ├── make_features(name)    → X   (fixed transformations, may contain NaN)
     └── genus                  → groups
     ▼
your script:  cross_validate(make_pipeline(model), X, Y, cv=get_cv(X, scheme, seed))
                                   │
                                   └── inside each fold: impute → scale → model,
                                       fitted on the training species only
```

### Design principles

- **In memory, not files.** Each script calls the functions and gets fresh data (about 8 seconds the first time, mostly the tree distances; then cached for the rest of the session). A change in `CONFIG` can never leave someone with an old copy.
- **Deterministic.** Same code + same raw file + fixed seeds = identical data and folds on every computer.
- **Fixed vs learned steps.** Anything that computes a statistic from the data (median, mean, regression slope) is a *learned* step and lives in the pipeline, so cross-validation refits it on each fold's training species.

| Kind | Steps | Where |
|---|---|---|
| Fixed | parse labels, merges, drop rare labels, log, ratios, absence indicators, eye position | `make_dataset` |
| Learned | imputation, size residuals, scaling, tree axes (PCoA fitted on the training species, `TrainOnlyPCoA`) | `make_pipeline` |

One fixed step technically looks at all species, but never at the labels, so it cannot leak target information: the zero replacement value (half the smallest non-zero value of a trait). The tree axes are learned inside each fold (section 5.4).

---

## 3. Worked example: two species through every step

We follow ***Camponotus brutus*** (a carpenter ant, several labels everywhere) and ***Aenictus currax*** (an eyeless army ant).

### 3.1 Raw data

`tra_edd`:

| Species | habitat | nesting | foraging | diet |
|---|---|---|---|---|
| *Camponotus brutus* | AA-TDF | CAN-TAL | GH-HT-MR | Om-Pr-Ap |
| *Aenictus currax* | RF | GRO-NOM | RD | Pr |

`mor_ton` (mm):

| Species | HW | HL | EL | MLF | SL | WL | PW | ML | TL |
|---|---|---|---|---|---|---|---|---|---|
| *C. brutus* | 1.500 | 2.210 | 0.51 | 0.83 | 2.840 | 3.29 | 1.37 | 3.36 | NaN |
| *A. currax* | 0.685 | 0.865 | **0.00** | 0.29 | 0.735 | 1.42 | 0.45 | 0.74 | 4.38 |

### 3.2 Targets (Y)

| Task | *C. brutus* | *A. currax* | What happened |
|---|---|---|---|
| diet | ApEx, Om, Pr | Pr | `Ap` was merged into `ApEx` |
| nesting | CAN, TAL | GRO | `NOM` dropped (6 species) |
| foraging | GH, HT, MR | **not in task** | `RD` dropped; it was *A. currax*'s only label, so its row would be all zeros |
| habitat | AA, TDF | RF | unchanged |

*A. currax* is still used for diet, nesting and habitat.

### 3.3 Features, `raw` set

Total length is dropped. *A. currax*'s eye length 0 becomes 0.005 (half of 0.01, the smallest real eye in `mor_ton`), and `eyeless` = 1. Then log:

| Species | log_HW | log_HL | log_EL | log_MLF | log_SL | log_WL | log_PW | log_ML | eyeless |
|---|---|---|---|---|---|---|---|---|---|
| *C. brutus* | 0.405 | 0.793 | −0.673 | −0.186 | 1.044 | 1.191 | 0.315 | 1.212 | 0 |
| *A. currax* | −0.378 | −0.145 | **−5.298** | −1.238 | −0.308 | 0.351 | −0.799 | −0.301 | **1** |

Example: log(0.51) = −0.673; log(0.005) = −5.298.

### 3.4 Features, `ratio` set

Each trait minus log(Weber's length), i.e. log(trait / WL); `log_size` = log(WL):

| Species | log_size | HW_rel | HL_rel | EL_rel | MLF_rel | SL_rel | PW_rel | ML_rel | eyeless |
|---|---|---|---|---|---|---|---|---|---|
| *C. brutus* | 1.191 | −0.785 | −0.398 | −1.864 | −1.377 | −0.147 | −0.876 | 0.021 | 0 |
| *A. currax* | 0.351 | −0.729 | −0.496 | −5.649 | −1.589 | −0.659 | −1.149 | −0.652 | 1 |

Example: ML_rel of *C. brutus* = 1.212 − 1.191 = 0.021, i.e. its femur is about as long as its thorax (3.36 vs 3.29 mm). *A. currax*'s femur is about half its thorax length (−0.652 ≈ log(0.52)).

Reading the two tables: in `raw`, *C. brutus* is bigger on every trait (it's simply a larger ant). In `ratio`, the size difference sits in `log_size` alone, and the other columns compare *shape*. Relative to body size, *C. brutus* has longer legs and scapes, while *A. currax* is eyeless.

### 3.5 Features, `phylo` set (first 4 of 25 axes)

| Species | phy_1 | phy_2 | phy_3 | phy_4 |
|---|---|---|---|---|
| *C. brutus* | −96.0 | −55.6 | −5.2 | −6.6 |
| *A. currax* | −19.0 | 55.6 | 34.0 | 137.6 |

All *Camponotus* species have values close to *C. brutus*; all army ants close to *A. currax*. The numbers have no biological meaning on their own; only distances between species matter. (These values come from a PCoA of all species, `phylo_axes()`, used for exploration. In the models, the PCoA is refitted on the training species of each fold, so the coordinates differ slightly from fold to fold.)

### 3.6 Folds

| Species | genus | random_s0 | random_s1 | random_s2 | genus_s0 | genus_s1 | genus_s2 |
|---|---|---|---|---|---|---|---|
| *C. brutus* | Camponotus | 4 | 4 | 1 | 0 | 0 | 0 |
| *A. currax* | Aenictus | 2 | 1 | 2 | 1 | 2 | 1 |

In `genus_s0`, *C. brutus* is in fold 0 together with all 37 *Camponotus*: when fold 0 is the test set, the model has never seen a *Camponotus*.

---

## 4. Targets in detail

### 4.1 Steps (in `load_data.parse_labels` then `prepare.make_targets`)

1. **Split strings** on `-`: `Om-Pr-Ap` → {Om, Pr, Ap}.
2. **Fix and drop codes** (`load_data.py`): `TDF.GR` → {TDF, GR}; `Ge` and `UU` removed. A species whose list becomes empty gets a row of NaN (only *Cyphomyrmex rimosus*, habitat).
3. **One 0/1 column per label** (`MultiLabelBinarizer`).
4. **Merge** labels listed in `CONFIG["merge_labels"]`: the new column is 1 if any of the merged labels is 1. Currently `ApEx` = `Ap` OR `Ex`.
5. **Drop rare labels**: columns with fewer than `CONFIG["min_species_per_label"]` (10) ones.
6. **Drop species without a label** in this task: rows that are NaN or all zeros.

### 4.2 Result per task

Output of `label_report(task)`:

**diet** (343 species, 6 labels)

| label | species | status |
|---|---|---|
| ApEx | 172 | kept (merged label) |
| Ap | 169 | merged into ApEx |
| Om | 160 | kept |
| Pr | 127 | kept |
| Sc | 114 | kept |
| Gr | 48 | kept |
| Fg | 29 | kept |
| Ex | 7 | merged into ApEx |

**nesting** (341 species, 5 labels): TAL 147, GRO 138, CAN 116, UND 91, LIT 51 kept; NOM 6 dropped. Leaving the task: *Neivamyrmex swainsonii*, *N. texanus* (NOM only).

**foraging** (339 species, 6 labels): MR 129, HT 122, SF 110, GH 26, FG 25, AA 12 kept; RD 7 dropped. Leaving the task: *Aenictus currax*, *Formica sanguinea*, *Neivamyrmex leonardi*, *Pogonomyrmex rugosus* (RD only).

**habitat** (342 species, 10 labels): RF 190, GR 105, SH 105, TF 96, UA 74, AA 66, TDF 60, CO 51, RZ 46, DE 29 kept; BF 2, TU 2 dropped. Leaving the task: *Cyphomyrmex rimosus* (`Ge` only).

### 4.3 Why remove species with no label left?

The model reads a row of zeros as a fact: "this ant is none of these". For *A. currax* in foraging, that would mean "not a mass recruiter, not a solitary forager, not an army ant…", which is false: it has a behaviour, just one we don't predict. So it sits out that task only.

---

## 5. Features in detail

### 5.1 Steps (in `_morph_features`)

| Step | What | Why |
|---|---|---|
| 1. Drop traits | `CONFIG["drop_traits"]`: Total length removed from `mor_ton` | 106/343 missing; body size is already Weber's length |
| 2. Absence indicators | For each trait with zeros: 0/1 column (`eyeless` for eye length, `no_postpetiole` for postpetiole length, else `<trait>_absent`) | 0 = body part absent (confirmed by the lab): real information |
| 3. Replace zeros | 0 → `zero_replacement_fraction` (0.5) × smallest non-zero value of that trait | So that log works; the indicator carries the real information |
| 4. Log | natural log of every trait | Proportional differences; standard for body measurements |
| 5a. `raw` sets | columns renamed `log_<trait>` | |
| 5b. `ratio` sets | `<trait>_rel` = log(trait) − log(WL); `log_size` = log(WL) | Removes size; "trait relative to body size" |
| 6. Eye position (`tri_` sets) | `eye_pos_anteroposterior` = log(ELA / LHL); `eye_pos_dorsoventral` = log(EHD / HH) | Sosiak found eye position informative |

Indicators and eye position are never log-transformed or size-corrected.

### 5.2 Columns of each set

| Set | Species | Columns |
|---|---|---|
| `raw` | 343 | `log_Head_W_HW`, `log_Head_L_HL`, `log_Eye_L_EL`, `log_Mand_L_H_MLF`, `log_Scape_L_SL`, `log_Weber_L_WL`, `log_Pronotal_W_PW`, `log_Meta_Femur_L_ML`, `eyeless` |
| `ratio` | 343 | `log_size`, `Head_W_HW_rel`, `Head_L_HL_rel`, `Eye_L_EL_rel`, `Mand_L_H_MLF_rel`, `Scape_L_SL_rel`, `Pronotal_W_PW_rel`, `Meta_Femur_L_ML_rel`, `eyeless` |
| `tri_raw` | 110 | 20 `log_<trait>` columns (incl. Total length), `eye_pos_anteroposterior`, `eye_pos_dorsoventral`, `no_postpetiole` (23 columns) |
| `tri_ratio` | 110 | `log_size`, 19 `<trait>_rel` columns, the 2 eye positions, `no_postpetiole` (23 columns) |
| `phylo` | 343 | `phy_1` … `phy_10` |

`mor_tri` has no eyeless species (only *Stenamma debile* is eyeless in `mor_ton`, and `mor_tri` gives it eye length 0.069), hence no `eyeless` column in the `tri_` sets.

### 5.3 Missing values left in X

| Set | Missing values |
|---|---|
| `raw`, `ratio` | 81: mandible 21, scape 15, pronotum 5, femur 40 |
| `tri_raw`, `tri_ratio` | 18, spread over 10 traits |
| `phylo` | 0 |

They are filled inside the pipeline (section 6).

### 5.4 Tree axes (`phylo_axes`)

Models can't read a tree, so we turn it into numbers:
1. Start from the 343 × 343 matrix of distances along the tree (in millions of years, via the most recent common ancestor).
2. Run a **PCoA** (classical multidimensional scaling): find coordinates whose distances reproduce the tree distances as well as possible.
3. Keep the first `n_phylo_axes` (25) coordinates.

Axis 1 captures the deepest split in the tree, the next axes finer and finer groupings. Close relatives get similar values.

**Inside cross-validation, the PCoA is fitted on the training species only** (`TrainOnlyPCoA` in `make_pipeline`, default `phylo_fit="train"`), and the test species are placed on these axes with Gower's add-a-point formula (Gower 1968). No step therefore sees the test species. `make_features("phylo")` still returns all-species axes for exploration; the pipeline replaces them fold by fold. Fitting once on all species uses no labels, but with per-axis standardisation it gives extreme coordinates to held-out genera (mean AUC 0.608 instead of 0.652, `experiments/outputs/exp14_B_tree_axes.csv`).

### 5.5 Combining sets

`make_features("ratio+phylo")` puts columns side by side, keeping only species present in every part (`join="inner"`). So `"tri_ratio+phylo"` has 110 species.

---

## 6. Pipelines: what happens inside one CV fold

### 6.1 What `make_pipeline` builds

```python
make_pipeline(RandomForestClassifier(10))
# Pipeline(steps=[('impute', SimpleImputer(strategy='median')),
#                 ('scale', StandardScaler()),
#                 ('model', RandomForestClassifier(n_estimators=10))])
```

| Option | Values | Effect |
|---|---|---|
| `impute` | `"median"` (default), `"knn"`, `"iterative"`, `None` | How missing values are filled. `None` only for models that accept NaN (e.g. `HistGradientBoostingClassifier`) |
| `size_residuals` | `False` (default) / `True` | Adds a `SizeResidualizer` step (6.3) |
| `scale` | `True` (default) / `False` | Standardise each column to mean 0, std 1 |

The model is copied (`clone`), so the same model object can be reused for several pipelines.

### 6.2 One fold, step by step

With `get_cv(X, "genus", 0)` on the diet task: 5 folds of (274 train, 69 test) or (275, 68) species.

For fold 0:
1. **Fit on the 274 training species:**
    - the imputer computes each column's median from these 274 only;
    - the scaler computes each column's mean and std from these 274 (after imputation);
    - the model trains on the result.
2. **Apply to the 69 test species:** fill their gaps with the *training* medians, scale with the *training* mean/std, predict, score.

Real example: the median of `Meta_Femur_L_ML_rel` used in fold 0 is −0.255; the median over all species would be −0.271. Using −0.271 would let the test species influence their own imputation. That's leakage: small here, but it adds up and inflates scores.

`cross_validate(pipe, X, Y, cv=...)` does this automatically for every fold. **Never** impute or scale X yourself before calling it.

### 6.3 Size residuals (`SizeResidualizer`)

Alternative to ratios, used with `raw` / `tri_raw`:
1. On the training species, fit a straight line `log(trait) = a + b × log(WL)` for each trait.
2. Replace each trait by its residual: `log(trait) − (a + b × log(WL))`.

A residual > 0 means "bigger than expected for its size". Ratios assume b = 1 (trait proportional to size); residuals estimate b from the data, which is more precise when traits don't scale proportionally (e.g. if heads grow faster than the body). Indicators, tree axes and eye positions are left untouched.

---

## 7. Folds in detail

### 7.1 How they are built (`make_folds`)

- **Random** (`random_s<seed>`): shuffle the 343 species with the seed, then deal them into 5 folds like cards. Sizes 69, 69, 69, 68, 68.
- **Genus** (`genus_s<seed>`): all species of a genus go to the same fold. Algorithm: sort genera from largest to smallest (ties shuffled with the seed), then put each genus into the currently smallest fold. Result: 69, 69, 69, 68, 68, with *Camponotus* (37), *Azteca* (21), *Pheidole*, *Crematogaster* and *Formica* (19 each) in different folds.

`make_folds()` returns one row per species:

| species | genus | random_s0 | random_s1 | random_s2 | genus_s0 | genus_s1 | genus_s2 |
|---|---|---|---|---|---|---|---|

### 7.2 Same splits everywhere

Folds are defined once on all 343 species. `get_cv(X, ...)` looks up the fold of each species in `X` and returns the corresponding `(train_idx, test_idx)` positions. So:
- in the foraging task (339 species), the 4 removed species are just absent from their folds;
- in the `tri_` sets (110 species), each species keeps the same fold as in the full data.

Every model, task and feature set is therefore tested on the same species groupings, so differences between models can't come from luckier splits.

### 7.3 Random vs genus: what each measures

| Scheme | Question answered |
|---|---|
| `random` | Can we predict a new species from a genus we already know? Relatives are in training, so it's easier. |
| `genus` | Can we predict a species from a genus never seen? This is closer to "does morphology itself carry the signal". |

Report both: the gap between them measures how much predictions rely on relatives.

---

## 8. Function reference

| Function | Returns | Notes |
|---|---|---|
| `make_dataset(task, features="ratio")` | `X` (DataFrame), `Y` (0/1 DataFrame), `groups` (genus Series), aligned on the same species | Main entry point. X may contain NaN |
| `make_targets(task)` | 0/1 DataFrame, species × kept labels | Species without a label removed |
| `label_report(task)` | DataFrame: label, n_species, status | For checking and for the report |
| `make_features(name)` | DataFrame, species × features | `name` can combine sets with `+` |
| `phylo_axes(k=None)` | DataFrame, 343 × k | All-species PCoA, for exploration; k defaults to `CONFIG["n_phylo_axes"]`. Models refit it per fold |
| `make_pipeline(model, impute="median", scale=True, size_residuals=False, phylo_fit="train")` | sklearn `Pipeline` (pandas output) | Pass to `cross_validate`, `GridSearchCV`… |
| `get_cv(X, scheme="genus", seed=0)` | list of `(train_idx, test_idx)` | Pass as `cv=` |
| `make_folds()` | DataFrame of fold numbers | Cached |
| `save_folds(path=None)` | path written | Default `data/processed/folds.csv` |
| `run_checks()` | prints "All checks passed." or raises `AssertionError` | |
| `SizeResidualizer(size_col="log_Weber_L_WL")` | sklearn transformer | Used by `make_pipeline(size_residuals=True)` |

Internal helpers (leading `_`): `_data()` (cached `load_all()`), `_merged_labels`, `_log_with_absence`, `_eye_position`, `_morph_features`, `_random_folds`, `_genus_folds`.

---

## 9. CONFIG reference

| Key | Current value | Meaning | Status |
|---|---|---|---|
| `min_species_per_label` | 10 | Labels below this (after merges) are dropped | Our proposal |
| `merge_labels` | `{"diet": {"ApEx": ["Ap", "Ex"]}}` | `{task: {new_label: [old labels]}}` | Host lab |
| `drop_traits` | `{"ton": ["Total_L_TL"], "tri": []}` | Traits removed before anything else | Our proposal |
| `absence_indicator_names` | `Eye_L_EL` → `eyeless`, `Post_P_L_PPL` → `no_postpetiole` | Name of the 0/1 column for zeros | |
| `zero_replacement_fraction` | 0.5 | 0 → this × smallest non-zero value | Our proposal |
| `size_trait` | `Weber_L_WL` | Body-size proxy for ratios | Standard (Sosiak) |
| `n_phylo_axes` | 25 | Number of tree axes | Chosen by comparing 20 and 25 axes (`experiments/e14_reconcile.py`) |
| `n_folds` | 5 | Folds per scheme | |
| `seeds` | (0, 1, 2) | Repetitions of the fold assignment | |

Examples of possible changes:

```python
# RD can be merged with army ants:
"merge_labels": {"diet": {"ApEx": ["Ap", "Ex"]}, "foraging": {"AA_RD": ["AA", "RD"]}},
# Ex should NOT be merged with Ap (it will then be dropped as rare):
"merge_labels": {},
```

Labels in `load_data.py` (`DROP_LABELS`, `FIX_LABELS`) handle the code fixes (`Ge`, `UU`, `TDF.GR`).

After any change: `python -m src.prepare`.

---

## 10. Checks

`run_checks()` (also run by `python -m src.prepare`) asserts:

| Check | Catches |
|---|---|
| `mor_ton` rows in the same order as `tra_edd` | Shifted rows = species with wrong labels |
| `mor_tri` species all known; tree tips = species | Name mismatches |
| Every kept label has ≥ 10 species | Merge/drop logic broken |
| Every species in a task has ≥ 1 label; values are 0/1 | All-zero rows slipping through |
| 127 predators in diet | Label parsing changed unexpectedly |
| No infinite values in any feature set | A log(0) slipped through |
| Unique species in every feature set | Duplicates after a join |
| No NaN after the pipeline's imputation | Imputation not applied |
| 5 folds per scheme; a genus never split across folds | Fold logic broken |

---

## 11. Recipes

**Logistic regression (multi-label needs a wrapper):**

```python
from sklearn.multioutput import MultiOutputClassifier
from sklearn.linear_model import LogisticRegression
model = MultiOutputClassifier(LogisticRegression(max_iter=2000, class_weight="balanced"))
pipe = make_pipeline(model)
```

Random Forest and kNN handle multi-label directly.

**Model that accepts missing values (no imputation):**

```python
from sklearn.multioutput import MultiOutputClassifier
from sklearn.ensemble import HistGradientBoostingClassifier
pipe = make_pipeline(MultiOutputClassifier(HistGradientBoostingClassifier()), impute=None, scale=False)
```

**Morphology vs tree vs both:**

```python
for feats in ["ratio", "phylo", "ratio+phylo"]:
    X, Y, _ = make_dataset("diet", feats)
    for scheme in ["random", "genus"]:
        s = cross_validate(make_pipeline(model), X, Y, cv=get_cv(X, scheme, 0), scoring="f1_macro")
        print(feats, scheme, s["test_score"].mean())
```

**Repeat over seeds (mean ± std):**

```python
import numpy as np
scores = [cross_validate(pipe, X, Y, cv=get_cv(X, "genus", s), scoring="f1_macro")["test_score"].mean()
          for s in (0, 1, 2)]
print(np.mean(scores), np.std(scores))
```

**9 vs 20 traits on the same 110 species:**

```python
X_tri, Y, _ = make_dataset("diet", "tri_ratio")       # 110 species, 23 features
X_ton = make_dataset("diet", "ratio")[0].loc[X_tri.index]   # same 110 species, 9 features
```

**Size residuals instead of ratios:**

```python
X, Y, _ = make_dataset("diet", "raw")
pipe = make_pipeline(model, size_residuals=True)
```

**Hyperparameter tuning (nested CV):** step names are `impute`, `size_residuals`, `scale`, `model`, so grid keys look like `{"model__max_depth": [3, 5, None]}`. Put the `GridSearchCV` inside `cross_validate` with an inner `cv` built from the training species (to be provided by the evaluation framework).

---

## 12. Pitfalls and FAQ

**Don't** impute, scale or select features on the whole X before cross-validation. Use `make_pipeline`.

**Don't** create your own folds with `KFold(shuffle=True)`. Use `get_cv`, so everyone uses the same splits.

**Don't** compare scores computed on different species sets without saying so (e.g. `tri_` sets have 110 species, foraging has 339).

**Why not save X and Y to CSV?** So a change in `CONFIG` can never leave someone with an old copy. If you need files (e.g. for Excel or R), ask: an export is easy to add.

**Why is `eyeless` a separate column?** The replacement value for 0 is arbitrary. The 0/1 column tells the model for sure that the body part is absent.

**Why are the `phy_` values so large?** They are in millions of years. The scaling step in the pipeline puts them on the same scale as the other features.

**Why does *Camponotus* always land in fold 0 of the genus scheme?** It's the largest genus, so the algorithm places it first. Genera of equal size (e.g. the three with 19 species) are shuffled differently for each seed.

**Ratios or residuals?** Both remove size. Ratios are simple and what Sosiak used; residuals are more precise when traits don't grow proportionally with size. We'll compare them.
