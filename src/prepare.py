"""Data preparation: targets (Y), features (X), CV-safe pipelines and shared folds.

Quick use:
    from src.prepare import make_dataset, make_pipeline, get_cv
    X, Y, groups = make_dataset("diet", "ratio")
    pipe = make_pipeline(LogisticRegression(max_iter=1000))
    cv = get_cv(X, scheme="genus", seed=0)    # list of (train_idx, test_idx)

Run `python -m src.prepare` to print a summary and run the sanity checks.

Two kinds of steps:
- FIXED steps (label parsing, log, ratios, absence indicators, tree axes) are done
  here once, on all species. They never look at the labels.
- LEARNED steps (imputation, scaling, size residuals) are sklearn transformers inside
  `make_pipeline`, so cross-validation fits them on training species only.

All choices are in CONFIG below; change them there.
"""
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin, clone
from sklearn.experimental import enable_iterative_imputer  # noqa: F401
from sklearn.impute import IterativeImputer, KNNImputer, SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

try:
    from .load_data import load_all
except ImportError:  # scripts run with src/ on sys.path (experiments, src/*.py)
    from load_data import load_all

ROOT = Path(__file__).resolve().parents[1]

# --------------------------------------------------------------------------------------
# Configuration: every data-preparation decision we decided lives here
# --------------------------------------------------------------------------------------
CONFIG = {
    # Labels with fewer species than this (after merges) are dropped from the task.
    "min_species_per_label": 10,
    # Biologically motivated merges: {task: {new_label: [old labels]}}.
    # Rare extrafloral-nectar diet merged into aphid-tending (both sugar feeding).
    # Remove an entry to drop the rare label instead.
    "merge_labels": {
        "diet": {"ApEx": ["Ap", "Ex"]},  # sugar/liquid feeders (aphid honeydew + nectar)
    },
    # Traits removed before anything else, per morphology table.
    "drop_traits": {
        "ton": ["Total_L_TL"],  # 106 of 343 missing; size is already given by Weber's length
        "tri": [],              # TL only 1 missing in mor_tri, so kept
    },
    # Name of the 0/1 column added when a trait is 0 (= body part absent).
    "absence_indicator_names": {
        "Eye_L_EL": "eyeless",
        "Post_P_L_PPL": "no_postpetiole",
    },
    # A 0 (absent) is replaced by this fraction of the smallest non-zero value of the
    # trait, so that log() works. The indicator column carries the real information.
    "zero_replacement_fraction": 0.5,
    # Body-size proxy used for size correction.
    "size_trait": "Weber_L_WL",
    # Number of phylogenetic axes (PCoA of tree distances) in the "phylo" feature set.
    "n_phylo_axes": 25,
    # Cross-validation.
    "n_folds": 5,
    "seeds": (0, 1, 2),
}

# Task name -> column of tra_edd
TASKS = {
    "diet": "diet",
    "nesting": "nesting_types",
    "foraging": "forag_behavior",
    "habitat": "habitat_types",
}

FEATURE_SETS = ("raw", "ratio", "GM", "tri_raw", "tri_ratio", "tri_GM", "phylo")


# --------------------------------------------------------------------------------------
# Loading (cached: the tree distance matrix takes a few seconds)
# --------------------------------------------------------------------------------------
@lru_cache(maxsize=1)
def _data():
    """Load the dataset once per process (cached)."""
    return load_all()


# --------------------------------------------------------------------------------------
# B. Targets
# --------------------------------------------------------------------------------------
def _merged_labels(task: str) -> pd.DataFrame:
    """Raw 0/1 label matrix for a task, with CONFIG merges applied (NaN rows kept)."""
    M = _data()["labels"][TASKS[task]].copy()
    for new, olds in CONFIG["merge_labels"].get(task, {}).items():
        present = [o for o in olds if o in M.columns]
        if not present:
            continue
        merged = M[present].max(axis=1)  # 1 if any of the merged labels is 1 (NaN stays NaN)
        M = M.drop(columns=present)
        M[new] = merged
    return M[sorted(M.columns)]


def label_report(task: str) -> pd.DataFrame:
    """Summarise what happens to each label of a task.

    Parameters
    ----------
    task : str
        Ecological category (``'diet'``, ``'nesting'``, ``'foraging'`` or ``'habitat'``).

    Returns
    -------
    pandas.DataFrame
        One row per label: number of species carrying it and its status (kept, merged into
        another label, or dropped for having fewer than ``CONFIG['min_species_per_label']``).
    """
    raw = _data()["labels"][TASKS[task]]
    M = _merged_labels(task)
    minimum = CONFIG["min_species_per_label"]
    merges = CONFIG["merge_labels"].get(task, {})
    rows = []
    for lab in raw.columns:
        target = next((new for new, olds in merges.items() if lab in olds), None)
        n = int(raw[lab].sum())
        if target:
            status = f"merged into {target}"
        elif n < minimum:
            status = f"dropped (< {minimum} species)"
        else:
            status = "kept"
        rows.append({"label": lab, "n_species": n, "status": status})
    for new in merges:
        if new in M.columns:
            n = int(M[new].sum())
            status = "kept (merged label)" if n >= minimum else f"dropped (< {minimum} species)"
            rows.append({"label": new, "n_species": n, "status": status})
    return pd.DataFrame(rows).sort_values("n_species", ascending=False, ignore_index=True)


def make_targets(task: str) -> pd.DataFrame:
    """0/1 target matrix (species x kept labels) for a task.

    Species with no known label left (NaN, e.g. habitat 'Ge' only, or whose only labels were
    dropped) are removed from this task only: an all-zero row would wrongly mean "none of
    these labels".

    Parameters
    ----------
    task : str
        Ecological category (``'diet'``, ``'nesting'``, ``'foraging'`` or ``'habitat'``).

    Returns
    -------
    pandas.DataFrame
        Species x kept labels, values 0 or 1.
    """
    M = _merged_labels(task)
    counts = M.sum()
    M = M.loc[:, counts >= CONFIG["min_species_per_label"]]
    M = M.dropna(how="any")
    M = M.loc[M.sum(axis=1) > 0]
    return M.astype(int)


# --------------------------------------------------------------------------------------
# C. Features (fixed steps)
# --------------------------------------------------------------------------------------
def _log_with_absence(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Log-transform traits; zeros (absent body parts) get an indicator + a small value."""
    indicators = {}
    out = df.copy()
    for col in df.columns:
        zero = df[col] == 0
        if zero.any():
            name = CONFIG["absence_indicator_names"].get(col, f"{col}_absent")
            indicators[name] = zero.astype(int)
            smallest = df.loc[df[col] > 0, col].min()
            out.loc[zero, col] = smallest * CONFIG["zero_replacement_fraction"]
    ind = pd.DataFrame(indicators, index=df.index)
    return np.log(out), ind


def _eye_position(tri: pd.DataFrame) -> pd.DataFrame:
    """Sosiak-style eye position ratios (log scale), from mor_tri lateral-view measures."""
    return pd.DataFrame(
        {
            # front-back position: eye-to-clypeus distance / lateral head length
            "eye_pos_anteroposterior": np.log(tri["Mid_Eye_Clyp_ELA"] / tri["Tot_lat_L_LHL"]),
            # top-bottom position: eye-to-dorsal-margin distance / head height
            "eye_pos_dorsoventral": np.log(tri["Mid_Eye_dors_EHD"] / tri["Tot_head_H_HH"]),
        },
        index=tri.index,
    )


def _morph_features(table: str, size_corrected: bool) -> pd.DataFrame:
    """Log-transformed morphological features of one measurement table.

        Parameters
        ----------
        table : {'ton', 'tri'}
            'ton' = 9 measurements for 343 species, 'tri' = 20 measurements for 110 species.
        size_corrected : bool
            If True, every trait becomes log(trait / Weber's length) and log Weber's length
            is kept as a separate ``log_size`` column; otherwise raw log values are returned.

        Absent body parts (value 0, e.g. eyeless species) get an indicator column and a
        finite log value instead of -inf.
    """
    d = _data()
    df = d["mor_ton"] if table == "ton" else d["mor_tri"]
    df = df.drop(columns=CONFIG["drop_traits"][table])
    logs, indicators = _log_with_absence(df)
    size = CONFIG["size_trait"]
    if size_corrected:
        # log(trait / body size); body size kept as its own column
        feats = logs.drop(columns=size).sub(logs[size], axis=0)
        feats.columns = [f"{c}_rel" for c in feats.columns]
        feats.insert(0, "log_size", logs[size])
    else:
        feats = logs.add_prefix("log_")
    parts = [feats, indicators]
    if table == "tri":
        parts.insert(1, _eye_position(df))
    return pd.concat(parts, axis=1)

def _morph_features_GM(table: str) -> pd.DataFrame:
    """Mosimann's log-shape ratios using the geometric mean method."""
    d = _data()
    df = d["mor_ton"] if table == "ton" else d["mor_tri"]
    df = df.drop(columns=CONFIG["drop_traits"][table])

    logs, indicators = _log_with_absence(df)

    # Subtract the mean log-trait value (log geometric mean) per species.
    gm = logs.mean(axis=1)
    feats = logs.sub(gm, axis=0)
    feats.columns = [f"{c}_GM" for c in feats.columns]

    parts = [feats, indicators]

    if table == "tri":
        parts.insert(1, _eye_position(df))

    return pd.concat(parts, axis=1)

@lru_cache(maxsize=1)
def _phylo_eig():
    """Eigen-decomposition of the double-centred squared distance matrix of all species (classical PCoA)."""
    D = _data()["phy_dist"].values
    n = len(D)
    J = np.eye(n) - np.ones((n, n)) / n
    B = -0.5 * J @ (D**2) @ J
    vals, vecs = np.linalg.eigh(B)
    order = np.argsort(vals)[::-1]
    return vals[order], vecs[:, order], _data()["phy_dist"].index


def phylo_axes(k: int | None = None) -> pd.DataFrame:
    """First k axes of a PCoA of the tree distances (classical MDS), on all 343 species.

    Uses no labels, but the test species then help draw the axes. Inside cross-validation,
    ``make_pipeline`` (``phylo_fit="train"``, the default) refits these columns on the training
    species of each fold and projects the test species (``TrainOnlyPCoA``), so the values
    returned here only serve as placeholders there.

    Parameters
    ----------
    k : int, optional
        Number of axes; defaults to ``CONFIG['n_phylo_axes']`` (25).

    Returns
    -------
    pandas.DataFrame
        343 species x k columns named ``phy_1`` ... ``phy_k``.
    """
    k = k or CONFIG["n_phylo_axes"]
    vals, vecs, index = _phylo_eig()
    if k < 1 or k > len(vals):
        raise ValueError(f"k must be between 1 and {len(vals)}, got {k}")
    coords = vecs[:, :k] * np.sqrt(np.clip(vals[:k], 0, None))
    return pd.DataFrame(coords, index=index, columns=[f"phy_{i + 1}" for i in range(k)])


def make_features(name: str) -> pd.DataFrame:
    """Feature set by name; combine sets with '+', e.g. ``'ratio+phylo'`` or ``'ratio+phylo:20'``.

    Available sets::

        raw        log of the 8 mor_ton traits + 'eyeless'                 (343 species)
        ratio      log(trait / Weber's length) + log_size + 'eyeless'      (343 species)
        GM         Mosimann log-shape ratios (subtract log geometric mean) (343 species)
        tri_raw    same as raw for the 20 mor_tri traits + eye position     (110 species)
        tri_ratio  same as ratio for mor_tri + eye position                 (110 species)
        tri_GM     same as GM for mor_tri + eye position                    (110 species)
        phylo      first k axes of the phylogeny (PCoA); optional 'phylo:k' (343 species)

    Parameters
    ----------
    name : str
        One set name, or several joined with '+'.

    Returns
    -------
    pandas.DataFrame
        Species x features. Combined sets keep only the species present in every part.
    """
    parts = []
    for part in name.split("+"):
        if part == "raw":
            parts.append(_morph_features("ton", size_corrected=False))
        elif part == "ratio":
            parts.append(_morph_features("ton", size_corrected=True))
        elif part == "tri_raw":
            parts.append(_morph_features("tri", size_corrected=False))
        elif part == "tri_ratio":
            parts.append(_morph_features("tri", size_corrected=True))
        elif part == "GM":
            parts.append(_morph_features_GM("ton"))
        elif part == "tri_GM":
            parts.append(_morph_features_GM("tri"))
        elif part == "phylo":
            parts.append(phylo_axes())
        elif part.startswith("phylo:"):
            k = int(part.split(":", 1)[1])
            parts.append(phylo_axes(k))
        else:
            raise ValueError(f"Unknown feature set {part!r}; choose from {FEATURE_SETS}")
    return pd.concat(parts, axis=1, join="inner")  # inner: tri sets restrict to 110 species


# --------------------------------------------------------------------------------------
# G. Main interface
# --------------------------------------------------------------------------------------
def make_dataset(task: str, features: str = "ratio"):
    """Features, targets and genus groups for one task, aligned on the same species.

    Parameters
    ----------
    task : str
        Ecological category (``'diet'``, ``'nesting'``, ``'foraging'`` or ``'habitat'``).
    features : str, default "ratio"
        Feature set name, as accepted by ``make_features``.

    Returns
    -------
    X : pandas.DataFrame
        Species x features. May still contain NaN: imputation happens inside the pipeline
        (``make_pipeline``), fitted on the training folds only.
    Y : pandas.DataFrame
        Species x kept labels (0/1), from ``make_targets``.
    groups : pandas.Series
        Genus of each species, used for genus-held-out cross-validation.
    """
    if task not in TASKS:
        raise ValueError(f"Unknown task {task!r}; choose from {list(TASKS)}")
    X = make_features(features)
    Y = make_targets(task)
    species = X.index.intersection(Y.index)
    X, Y = X.loc[species], Y.loc[species]
    groups = _data()["genus"].loc[species]
    return X, Y, groups


# --------------------------------------------------------------------------------------
# D. Learned steps (sklearn transformers, fitted inside CV)
# --------------------------------------------------------------------------------------
class SizeResidualizer(BaseEstimator, TransformerMixin):
    """Replace each trait by its residual from a linear fit on body size.

    Alternative to ratios: "bigger or smaller than expected for its size". The slopes
    are learned on the training species only, excluding rows where a body part is
    structurally absent so zero-replacement values do not skew the regression.
    Use with the `raw` / `tri_raw` sets.

    Parameters
    ----------
    size_col : str, default "log_Weber_L_WL"
        Column used as body size (log Weber's length).
    skip_prefixes : tuple of str
        Columns starting with these prefixes are left unchanged (absence indicators, tree
        axes, eye position).
    """

    def __init__(self, size_col: str = "log_Weber_L_WL", skip_prefixes=("eyeless", "no_", "phy_", "eye_pos")):
        self.size_col = size_col
        self.skip_prefixes = skip_prefixes

    @staticmethod
    def _absence_col(col: str, columns) -> str | None:
        """Name of the absence-indicator column of ``col`` if it exists in ``columns``, else None."""
        trait = col[4:] if col.startswith("log_") else col
        cand = CONFIG["absence_indicator_names"].get(trait, f"{trait}_absent")
        return cand if cand in columns else None

    def fit(self, X, y=None):
        """Fit, for each trait, the regression of log(trait) on log size over the training rows (absent parts excluded)."""
        X = pd.DataFrame(X)
        self.feature_names_in_ = np.asarray(X.columns, dtype=object)
        s = X[self.size_col]
        self.coefs_ = {}
        self.absence_cols_ = {}
        self.present_val_ = {}
        for col in X.columns:
            if col == self.size_col or col.startswith(tuple(self.skip_prefixes)):
                continue
            ind_col = self._absence_col(col, X.columns)
            present = pd.Series(True, index=X.index)
            if ind_col is not None:
                # Present (0) stays the minimum value even after StandardScaler pre_scale.
                present_val = float(X[ind_col].min())
                self.absence_cols_[col] = ind_col
                self.present_val_[col] = present_val
                present = X[ind_col] <= present_val + 1e-9
            valid = present & s.notna() & X[col].notna()
            if valid.sum() >= 2 and s[valid].nunique() >= 2:
                slope, intercept = np.polyfit(s[valid], X.loc[valid, col], 1)
                self.coefs_[col] = (float(slope), float(intercept))
            else:
                self.coefs_[col] = (0.0, float(X.loc[valid, col].mean()) if valid.any() else 0.0)
        return self

    def transform(self, X):
        """Replace each trait by its residual from the fitted allometric line; absent parts are set to 0."""
        X = pd.DataFrame(X).copy()
        s = X[self.size_col]
        for col, (slope, intercept) in self.coefs_.items():
            res = X[col] - (slope * s + intercept)
            if col in self.absence_cols_:
                absent = X[self.absence_cols_[col]] > self.present_val_[col] + 1e-9
                res = res.mask(absent, 0.0)
            X[col] = res
        return X

    def get_feature_names_out(self, input_features=None):
        """Column names are unchanged."""
        return self.feature_names_in_


class PhylogenyAwareScaler(BaseEstimator, TransformerMixin):
    """Standardise morphometric columns individually and `phy_*` columns as a block.

    Column-wise z-scoring inflates tail PCoA eigenvectors to unit variance and distorts
    tree distances. Dividing all `phy_*` columns by a single training-fold scale factor
    (the leading axis std) preserves pairwise phylogenetic distances while matching the
    unit scale of standardised morphology.

    Parameters
    ----------
    phylo_prefix : str, default "phy_"
        Prefix of the tree-axis columns scaled as one block.
    """

    def __init__(self, phylo_prefix: str = "phy_"):
        self.phylo_prefix = phylo_prefix

    def fit(self, X, y=None):
        """Learn the mean of every column, the scale of the non-tree columns, and one common scale for all tree axes."""
        X = pd.DataFrame(X)
        self.feature_names_in_ = np.asarray(X.columns, dtype=object)
        self.phy_cols_ = [c for c in X.columns if str(c).startswith(self.phylo_prefix)]
        self.other_cols_ = [c for c in X.columns if c not in self.phy_cols_]
        self.other_scaler_ = StandardScaler().fit(X[self.other_cols_]) if self.other_cols_ else None
        if self.phy_cols_:
            self.phy_mean_ = X[self.phy_cols_].mean(axis=0)
            max_std = float(X[self.phy_cols_].std(axis=0, ddof=0).max())
            self.phy_scale_ = max_std if np.isfinite(max_std) and max_std > 0 else 1.0
        else:
            self.phy_mean_ = None
            self.phy_scale_ = 1.0
        return self

    def transform(self, X):
        """Standardise non-tree columns per column and tree axes as one block, so minor axes stay small."""
        X = pd.DataFrame(X).copy()
        if self.other_scaler_ is not None:
            X[self.other_cols_] = self.other_scaler_.transform(X[self.other_cols_])
        if self.phy_cols_:
            X[self.phy_cols_] = (X[self.phy_cols_] - self.phy_mean_) / self.phy_scale_
        return X

    def get_feature_names_out(self, input_features=None):
        """Column names are unchanged."""
        return self.feature_names_in_


class TrainOnlyPCoA(BaseEstimator, TransformerMixin):
    """Recompute the `phy_*` columns from a PCoA fitted on the training species only.

    fit: classical MDS of the squared tree distances between the training species
    (the rows of X, identified by its species index), keeping as many axes as there are
    `phy_*` columns. transform: places any species on those axes with Gower's (1968)
    add-a-point formula, x = 0.5 * (b - d2) @ V_k / sqrt(lambda_k), where d2 holds its
    squared distances to the training species and b the diagonal of the training Gram
    matrix. Training species get back exactly their fitted coordinates. Other columns
    pass through unchanged, so no preprocessing step sees the test species.

    Parameters
    ----------
    phylo_prefix : str, default "phy_"
        Prefix of the tree-axis columns to recompute; their number sets the number of axes.
    """

    def __init__(self, phylo_prefix: str = "phy_"):
        self.phylo_prefix = phylo_prefix

    def _d2(self, rows):
        """Squared tree distances between the given species and the training species."""
        D = _data()["phy_dist"]
        missing = pd.Index(rows).difference(D.index)
        if len(missing):
            raise ValueError("TrainOnlyPCoA needs X indexed by species names; unknown: "
                             f"{list(missing[:3])}")
        return D.loc[rows, self.train_species_].to_numpy() ** 2

    def fit(self, X, y=None):
        """Fit a PCoA on the training species (rows of X, identified by their species index).

                Axes with a near-zero or negative eigenvalue, or beyond the n - 1 available,
                are kept as constant 0 columns.
        """
        X = pd.DataFrame(X)
        self.feature_names_in_ = np.asarray(X.columns, dtype=object)
        self.phy_cols_ = [c for c in X.columns if str(c).startswith(self.phylo_prefix)]
        if not self.phy_cols_:
            return self
        self.train_species_ = X.index
        D2 = self._d2(X.index)
        n = len(D2)
        J = np.eye(n) - np.ones((n, n)) / n
        B = -0.5 * J @ D2 @ J
        vals, vecs = np.linalg.eigh(B)
        order = np.argsort(vals)[::-1][: len(self.phy_cols_)]
        vals, vecs = vals[order], vecs[:, order]
        # n training species give at most n - 1 real axes. Axes with a (near-)zero or
        # negative eigenvalue carry no information: keep them as constant 0 columns
        # instead of dividing by ~0 in transform. Missing axes (more requested than
        # available) are added the same way.
        ok = vals > 1e-9 * max(vals.max(), 1e-12)
        k = len(self.phy_cols_)
        self.vals_ = np.ones(k)
        self.coords_ = np.zeros((n, k))
        self.vals_[: len(vals)][ok] = vals[ok]
        self.coords_[:, : len(vals)][:, ok] = vecs[:, ok] * np.sqrt(vals[ok])
        self.b_ = np.diag(B)
        return self

    def transform(self, X):
        """Project any species onto the training axes with Gower's add-a-point formula; other columns pass through."""
        X = pd.DataFrame(X).copy()
        if self.phy_cols_:
            d2 = self._d2(X.index)
            X[self.phy_cols_] = 0.5 * (self.b_[None, :] - d2) @ self.coords_ / self.vals_
        return X

    def get_feature_names_out(self, input_features=None):
        """Column names are unchanged."""
        return self.feature_names_in_


def make_pipeline(model, impute: str = "median", scale: bool = True,
                  size_residuals: bool = False, phylo_block_scale: bool = False,
                  phylo_fit: str = "train"):
    """Preprocessing + model pipeline: (tree axes) -> imputation -> (size residuals) -> (standardisation) -> model.

    Pass the result to cross-validation: every learned step is then fitted on the training
    species of each fold only (no leakage).

    Parameters
    ----------
    model : estimator
        Unfitted scikit-learn classifier placed at the end of the pipeline.
    impute : {"median", "knn", "iterative", None}, default "median"
        Imputation of missing measurements; None for models that accept NaN.
    scale : bool, default True
        Standardise every feature (z-score fitted on the training folds).
    size_residuals : bool, default False
        Replace each log trait by its residual from a regression on log Weber's length
        (allometric correction, fitted on the training folds).
    phylo_block_scale : bool, default False
        Divide all ``phy_*`` PCoA axes by one common scale factor instead of z-scoring them
        column-wise. Experimental variant, off so that the recorded runs stay reproducible.
    phylo_fit : {"train", "all"}, default "train"
        "train" refits the ``phy_*`` PCoA axes on the training species of each fold and
        projects the test species (``TrainOnlyPCoA``); "all" keeps the axes computed once on
        all species (old behaviour). No effect when X has no ``phy_*`` column.

    Returns
    -------
    sklearn.pipeline.Pipeline
        Unfitted pipeline with pandas output.
    """
    if phylo_fit not in ("train", "all"):
        raise ValueError(f"phylo_fit must be 'train' or 'all', got {phylo_fit!r}")
    scaler = PhylogenyAwareScaler if phylo_block_scale else StandardScaler
    steps = []
    if phylo_fit == "train":
        steps.append(("phylo_pcoa", TrainOnlyPCoA()))
    if impute == "median":
        steps.append(("impute", SimpleImputer(strategy="median")))
    elif impute == "knn":
        # kNN uses distances, so put features on the same scale first.
        # Both steps are fitted on the training species only.
        steps.append(("pre_scale", scaler()))
        steps.append(("impute", KNNImputer(n_neighbors=5)))
    elif impute == "iterative":
        steps.append(("impute", IterativeImputer(max_iter=20, random_state=0)))
    elif impute is not None:
        raise ValueError(f"Unknown imputation {impute!r}")
    if size_residuals:
        steps.append(("size_residuals", SizeResidualizer()))
    if scale:
        steps.append(("scale", scaler()))
    steps.append(("model", clone(model)))
    return Pipeline(steps).set_output(transform="pandas")


# --------------------------------------------------------------------------------------
# E. Shared folds
# --------------------------------------------------------------------------------------
def _random_folds(species, k, seed):
    """Assign species to ``k`` folds uniformly at random (balanced fold sizes)."""
    rng = np.random.default_rng(seed)
    perm = rng.permutation(len(species))
    folds = np.empty(len(species), dtype=int)
    folds[perm] = np.arange(len(species)) % k
    return pd.Series(folds, index=species)


def _genus_folds(genus: pd.Series, k, seed):
    """Whole genera go to one fold; folds balanced in number of species."""
    rng = np.random.default_rng(seed)
    sizes = genus.value_counts()
    names = sizes.index.to_numpy().copy()  # copy: shuffling a view would scramble `sizes`
    rng.shuffle(names)
    names = sorted(names, key=lambda g: -sizes[g])  # stable sort keeps the shuffle for ties
    load = np.zeros(k, dtype=int)
    assign = {}
    for g in names:
        f = int(np.argmin(load))
        assign[g] = f
        load[f] += sizes[g]
    return genus.map(assign)


@lru_cache(maxsize=1)
def make_folds() -> pd.DataFrame:
    """Fold number of every species, for each scheme and seed.

    Columns: genus, random_s0, random_s1, ..., genus_s0, genus_s1, ...
    Defined once on all 343 species; tasks and the 110-species subset just take
    the rows they need, so every model is tested on the same splits.
    """
    genus = _data()["genus"]
    species = genus.index
    out = pd.DataFrame({"genus": genus})
    for s in CONFIG["seeds"]:
        out[f"random_s{s}"] = _random_folds(species, CONFIG["n_folds"], s)
    for s in CONFIG["seeds"]:
        out[f"genus_s{s}"] = _genus_folds(genus, CONFIG["n_folds"], s)
    return out


def get_cv(X: pd.DataFrame, scheme: str = "genus", seed: int = 0):
    """Cross-validation splits for the species in X.

    Parameters
    ----------
    X : pandas.DataFrame
        Data indexed by species; only its index is used.
    scheme : {"genus", "random"}, default "genus"
        "genus" keeps every genus within one fold; "random" assigns species at random.
    seed : int, default 0
        Which of the fixed fold assignments (``CONFIG['seeds']``) to use.

    Returns
    -------
    list of (numpy.ndarray, numpy.ndarray)
        (train_idx, test_idx) positions, one pair per fold; can be passed as ``cv=`` to
        scikit-learn.
    """
    folds = make_folds().loc[X.index, f"{scheme}_s{seed}"].to_numpy()
    return [(np.where(folds != f)[0], np.where(folds == f)[0]) for f in np.unique(folds)]


def save_folds(path: Path | None = None) -> Path:
    """Write the fold assignment of every species and scheme to CSV.

    Parameters
    ----------
    path : pathlib.Path, optional
        Output file; defaults to ``data/processed/folds.csv``.

    Returns
    -------
    pathlib.Path
        Path of the written file.
    """
    path = path or ROOT / "data" / "processed" / "folds.csv"
    path.parent.mkdir(parents=True, exist_ok=True)
    make_folds().to_csv(path)
    return path


# --------------------------------------------------------------------------------------
# F. Checks
# --------------------------------------------------------------------------------------
def run_checks() -> None:
    """Sanity checks on data alignment, labels, folds and transformers; raises AssertionError on failure."""
    d = _data()
    eco = d["eco_raw"]
    assert d["mor_ton"].index.equals(eco.index), "mor_ton not aligned with tra_edd"
    assert d["mor_tri"].index.isin(eco.index).all(), "mor_tri has unknown species"
    assert set(d["phy_dist"].index) == set(eco.index), "tree tips do not match species"
    for task in TASKS:
        Y = make_targets(task)
        assert (Y.sum() >= CONFIG["min_species_per_label"]).all(), f"{task}: rare label left"
        assert (Y.sum(axis=1) > 0).all(), f"{task}: species without any label"
        assert set(Y.values.ravel()) <= {0, 1}
    assert make_targets("diet")["Pr"].sum() == 127, "unexpected number of predators"
    for name in FEATURE_SETS:
        X = make_features(name)
        assert np.isfinite(X.fillna(0).values).all(), f"{name}: infinite values"
        assert X.index.is_unique
    for name in ("raw", "ratio", "GM", "tri_raw", "tri_ratio", "tri_GM"):
        X, _, _ = make_dataset("diet", name)
        Xt = make_pipeline(_Identity()).fit(X, None)[:-1].transform(X)
        assert not Xt.isna().any().any(), f"{name}: NaN left after imputation"
    # Verify SizeResidualizer excludes structurally absent rows (both raw and tri_raw, median & knn)
    for name, trait_col, ind_col in (
        ("raw", "log_Eye_L_EL", "eyeless"),
        ("tri_raw", "log_Post_P_L_PPL", "no_postpetiole"),
    ):
        X, _, _ = make_dataset("diet", name)
        absent = X[ind_col] == 1
        for imp in ("median", "knn"):
            pipe = make_pipeline(_Identity(), impute=imp, scale=False, size_residuals=True).fit(X, None)
            Xt = pipe[:-1].transform(X)
            assert np.allclose(Xt.loc[absent, trait_col], 0.0), f"{name}/{imp}: absent residual != 0"
        # Slope on raw (median) must match fit on present rows only
        Xm = SimpleImputer(strategy="median").set_output(transform="pandas").fit_transform(X)
        expected_slope, _ = np.polyfit(Xm.loc[~absent, "log_Weber_L_WL"], Xm.loc[~absent, trait_col], 1)
        sr = SizeResidualizer().fit(Xm)
        assert np.isclose(sr.coefs_[trait_col][0], expected_slope), f"{name}: slope skewed by absent rows"
    # Verify phylo:k parsing and PhylogenyAwareScaler geometry preservation
    Xp20 = make_features("phylo:20")
    assert Xp20.shape == (len(eco), 20), "phylo:20 shape mismatch"
    Xp20_scaled = PhylogenyAwareScaler().fit_transform(Xp20)
    raw_d = np.linalg.norm(Xp20.values[:, None, :] - Xp20.values[None, :, :], axis=-1)
    scl_d = np.linalg.norm(Xp20_scaled.values[:, None, :] - Xp20_scaled.values[None, :, :], axis=-1)
    assert np.allclose(scl_d / scl_d.max(), raw_d / raw_d.max()), "PhylogenyAwareScaler distorted distances"
    X_rat = make_features("ratio").fillna(0)
    assert np.allclose(
        PhylogenyAwareScaler().fit_transform(X_rat).values,
        StandardScaler().fit_transform(X_rat),
    ), "PhylogenyAwareScaler diverged from StandardScaler on morphology-only data"
    # TrainOnlyPCoA: on all species it gives phylo_axes back (up to sign); fitted on a
    # subset it returns the fitted coordinates for the training species
    Xp = make_features("ratio+phylo:10")
    pcs = [c for c in Xp.columns if c.startswith("phy_")]
    Z = TrainOnlyPCoA().fit(Xp).transform(Xp)
    assert np.allclose(np.abs(Z[pcs].values), np.abs(Xp[pcs].values), atol=1e-6), "TrainOnlyPCoA != phylo_axes"
    sub = Xp.iloc[::2]
    T = TrainOnlyPCoA().fit(sub)
    assert np.allclose(T.transform(sub)[pcs].values, T.coords_, atol=1e-6), "TrainOnlyPCoA projection of train"
    assert T.transform(Xp.iloc[1::2])[Xp.columns.drop(pcs)].equals(Xp.iloc[1::2][Xp.columns.drop(pcs)]), \
        "TrainOnlyPCoA changed non-phylo columns"
    folds = make_folds()
    for col in folds.columns.drop("genus"):
        assert folds[col].nunique() == CONFIG["n_folds"]
        if col.startswith("genus"):
            assert (folds.groupby("genus")[col].nunique() == 1).all(), "genus split across folds"
    print("All checks passed.")


class _Identity(BaseEstimator):
    """Pass-through estimator used to build a preprocessing-only pipeline."""
    def fit(self, X, y=None):
        """Nothing to fit."""
        return self


# --------------------------------------------------------------------------------------
if __name__ == "__main__":
    pd.set_option("display.width", 160)
    print("=" * 70, "\nTARGETS\n" + "=" * 70)
    for task in TASKS:
        Y = make_targets(task)
        print(f"\n## {task}: {Y.shape[0]} species, {Y.shape[1]} labels")
        print(label_report(task).to_string(index=False))
    print("\n" + "=" * 70, "\nFEATURE SETS\n" + "=" * 70)
    for name in FEATURE_SETS:
        X = make_features(name)
        n_missing = int(X.isna().sum().sum())
        print(f"{name:10s} {X.shape[0]:>3} species x {X.shape[1]:>2} features, "
              f"{n_missing} missing values (imputed in pipeline)")
        print("           ", ", ".join(X.columns))
    print("\n" + "=" * 70, "\nFOLDS\n" + "=" * 70)
    folds = make_folds()
    for col in ("random_s0", "genus_s0"):
        print(f"{col}: species per fold {folds[col].value_counts().sort_index().tolist()}")
    print(f"saved to {save_folds().relative_to(ROOT)}")
    print()
    run_checks()
