"""Legacy model registry from the start of the project, kept for traceability.

The report's main experiments (model selection, Table 1 and model comparison) are
configured in ``experiments/e06_model_selection.py``; this registry is retained so
older scripts (``src/evaluate.py``, ``src/exploratory/``) and ``e20`` remain
reproducible against the original pipeline.

Each entry of ``MODELS`` gives an estimator, its hyper-parameter grid and its
preprocessing options; ``build(name)`` returns the full scikit-learn pipeline
(preprocessing + one-vs-rest classifier, tuned with a genus-grouped inner CV when a
grid is given). ``ACTIVE`` lists the models evaluated by default.
"""
import os

import numpy as np
from scipy.special import expit
from sklearn.base import BaseEstimator, ClassifierMixin, clone
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GridSearchCV
from sklearn.multiclass import OneVsRestClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC

try:
    from .prepare import _data, _genus_folds, make_pipeline
except ImportError:  # scripts run with src/ on sys.path
    from prepare import _data, _genus_folds, make_pipeline

BASELINE = "dummy"
INNER_FOLDS = 3
INNER_SCORING = "average_precision"   # macro AP: threshold-free, rare labels count


def _worker_count(env_name, default):
    """Read a joblib worker count; reject zero, which joblib does not accept."""
    value = int(os.environ.get(env_name, default))
    if value == 0 or value < -1:
        raise ValueError(f"{env_name} must be a positive integer or -1 (all cores)")
    return value


# Avoid nested all-core pools, which oversubscribe the CPU and multiply memory use.
GRID_N_JOBS = _worker_count("ANT_GRID_N_JOBS", 4)
MODEL_N_JOBS = _worker_count("ANT_MODEL_N_JOBS", 1)

class _ProbSVC(BaseEstimator, ClassifierMixin):
    """RBF-SVM mapping balanced decision margins to [0, 1] via logistic sigmoid.

    Avoids internal Platt-calibration CV failures on rare labels in small subsets
    while aligning P >= 0.5 with the balanced margin and preserving exact ranking.

    Parameters
    ----------
    C : float, default 1.0
        Regularisation strength of the SVM (smaller = stronger regularisation).
    kernel : str, default "rbf"
        Kernel passed to ``sklearn.svm.SVC``.
    gamma : str or float, default "scale"
        Kernel coefficient passed to ``SVC``.
    class_weight : dict or "balanced", default "balanced"
        Class weights; "balanced" reweights rare labels.
    random_state : int, default 0
        Seed passed to ``SVC``.
    """

    def __init__(self, C=1.0, kernel="rbf", gamma="scale", class_weight="balanced", random_state=0):
        self.C = C
        self.kernel = kernel
        self.gamma = gamma
        self.class_weight = class_weight
        self.random_state = random_state

    def fit(self, X, y):
        """Fit the underlying SVC on (X, y)."""
        self.svc_ = SVC(C=self.C, kernel=self.kernel, gamma=self.gamma,
                        class_weight=self.class_weight,
                        random_state=self.random_state).fit(X, y)
        self.classes_ = self.svc_.classes_
        return self

    def predict_proba(self, X):
        """Return [1 - p, p] with p = sigmoid(decision function), a monotone score in [0, 1]."""
        p1 = expit(self.svc_.decision_function(X))
        return np.column_stack([1.0 - p1, p1])

    def predict(self, X):
        """Predicted class of the underlying SVC."""
        return self.svc_.predict(X)


# Legacy registry (dummy, lda, etc.) from the project's initial pipeline.
# It is not imported by the report's e06 experiments; see the module docstring.
MODELS = {
    "dummy": dict(
        active=True,
        estimator=DummyClassifier(strategy="stratified", random_state=0),
        pipe=dict(impute="knn", scale=False),
    ),
    "lda": dict(
        active=True,
        estimator=LinearDiscriminantAnalysis(solver="lsqr", shrinkage="auto"),
        pipe=dict(impute="knn", scale=True),
    ),
    "logreg": dict(
        active=True,
        estimator=LogisticRegression(max_iter=5000),
        pipe=dict(impute="knn", scale=True),
        # keys: <pipeline step>__<OvR wrapper>__<parameter>
        grid={
            "model__estimator__C": list(np.logspace(-3, 2, 6)),
            "model__estimator__class_weight": [None, "balanced"],
        },
    ),
    "rf": dict(
        active=True,                                  # switch on when ready
        estimator=RandomForestClassifier(
            n_estimators=500, class_weight="balanced_subsample",
            n_jobs=MODEL_N_JOBS, random_state=0),
        pipe=dict(impute="knn", scale=False),
        grid={"model__estimator__min_samples_leaf": [1, 2, 5],
              "model__estimator__max_features": ["sqrt", 0.5]},
    ),
    "svm": dict(
        active=True,
        estimator=_ProbSVC(kernel="rbf", class_weight="balanced", random_state=0),
        pipe=dict(impute="knn", scale=True),
    ),
    "knn": dict(
        active=True,
        estimator=KNeighborsClassifier(n_neighbors=5, weights="distance"),
        pipe=dict(impute="knn", scale=True),
    ),
}

ACTIVE = [BASELINE] + [n for n, s in MODELS.items()
                       if n != BASELINE and s.get("active", True)]


class GenusKFold:
    """Inner CV for GridSearchCV: whole genera per fold. Reads genus from X.index.

    Parameters
    ----------
    n_splits : int, default 3
        Number of inner folds.
    seed : int, default 0
        Seed of the genus-to-fold assignment (same algorithm as the outer folds).
    """
    def __init__(self, n_splits=3, seed=0):
        self.n_splits, self.seed = n_splits, seed

    def get_n_splits(self, X=None, y=None, groups=None):
        """Number of folds."""
        return self.n_splits

    def split(self, X, y=None, groups=None):
        """Yield (train, test) positions with whole genera held out, genus read from X.index."""
        genus = _data()["genus"].loc[X.index]
        folds = _genus_folds(genus, self.n_splits, self.seed).to_numpy()
        for f in range(self.n_splits):
            yield np.where(folds != f)[0], np.where(folds == f)[0]


def build(name, tune=True, est_params=None, n_jobs=1, **pipe_overrides):
    """Pipeline for a registered model.

    Parameters
    ----------
    name : str
        Model name in the registry (e.g. ``'logreg'``, ``'rf'``, ``'xgb'``).
    tune : bool, default True
        If True and the model has a ``grid``, wrap the pipeline in ``GridSearchCV`` (inner
        genus-grouped CV, fitted on the outer training species only). False returns the plain
        pipeline (needed for coefficients, sweeps and plots).
    est_params : dict, optional
        Fixed estimator parameters, e.g. ``dict(C=0.1, class_weight="balanced")``.
    n_jobs : int, default 1
        Grid-search workers; 1 keeps inexpensive searches serial.
    **pipe_overrides
        Passed to ``prepare.make_pipeline``.

    Returns
    -------
    sklearn estimator
        Unfitted pipeline, or ``GridSearchCV`` around it.
    """
    spec = MODELS[name]
    est = clone(spec["estimator"])
    if est_params:
        est.set_params(**est_params)
    pipe = make_pipeline(OneVsRestClassifier(est), **{**spec["pipe"], **pipe_overrides})
    if tune and spec.get("grid"):
        return GridSearchCV(pipe, spec["grid"], cv=GenusKFold(INNER_FOLDS),
                            scoring=INNER_SCORING, refit=True, n_jobs=n_jobs)
    return pipe
