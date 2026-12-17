"""Shared experiment helpers: outputs, logging, out-of-fold predictions and scores."""
import sys, warnings
from pathlib import Path
REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.metrics import f1_score, roc_auc_score, average_precision_score
from prepare import CONFIG, TASKS, get_cv, make_dataset, make_pipeline, _data

OUT = Path(__file__).resolve().parent / "outputs"
OUT.mkdir(exist_ok=True)
SEEDS = CONFIG["seeds"]


class _Tee:
    """Write to several text streams (terminal + log file)."""

    def __init__(self, *streams):
        self.streams = streams

    def write(self, data):
        for stream in self.streams:
            stream.write(data)
        return len(data)

    def flush(self):
        for stream in self.streams:
            stream.flush()


def start_log(name: str, mode: str = "w"):
    """Mirror stdout and stderr to ``outputs/logs/<name>``.

    Parameters
    ----------
    name : str
        Log file name inside ``experiments/outputs/logs/``.
    mode : str, default "w"
        File mode; "a" appends (used when a long run is resumed).

    Returns
    -------
    file object
        The open log file.
    """
    log_dir = OUT / "logs"
    log_dir.mkdir(parents=True, exist_ok=True)
    log = open(log_dir / name, mode, encoding="utf-8", errors="replace")
    sys.stdout = _Tee(sys.stdout, log)
    sys.stderr = _Tee(sys.stderr, log)
    return log


def _proba(model, X):
    """Positive-class probabilities as an (n_species, n_labels) array, whatever the classifier's output format."""
    P = model.predict_proba(X)
    if isinstance(P, list):  # RF multi-output / MultiOutputClassifier
        P = np.column_stack([p[:, 1] if p.shape[1] == 2 else np.zeros(len(p)) for p in P])
    return np.asarray(P)


def oof(X, Y, make_model, scheme, seed):
    """Out-of-fold probabilities for one task, scheme and seed.

    Parameters
    ----------
    X : pandas.DataFrame
        Species x features.
    Y : pandas.DataFrame
        Species x labels (0/1).
    make_model : callable
        Returns a fresh unfitted estimator or pipeline at each call.
    scheme : {"genus", "random"}
        Cross-validation scheme.
    seed : int
        Fold assignment to use.

    Returns
    -------
    numpy.ndarray
        Species x labels predicted probabilities.
    """
    P = np.zeros(Y.shape)
    for tr, te in get_cv(X, scheme, seed):
        m = make_model().fit(X.iloc[tr], Y.iloc[tr].to_numpy())
        P[te] = _proba(m, X.iloc[te])
    return P


def oof_phylo_nn(Y, scheme, seed, k=1):
    """Nearest-relatives baseline: mean labels of the k closest training species in the tree.

    Parameters
    ----------
    Y : pandas.DataFrame
        Species x labels (0/1).
    scheme : {"genus", "random"}
        Cross-validation scheme.
    seed : int
        Fold assignment to use.
    k : int, default 1
        Number of relatives (the report uses 5).

    Returns
    -------
    numpy.ndarray
        Species x labels: share of the k relatives carrying each label.
    """
    D = _data()["phy_dist"].loc[Y.index, Y.index].to_numpy()
    X = pd.DataFrame(index=Y.index)
    P = np.zeros(Y.shape)
    y = Y.to_numpy()
    for tr, te in get_cv(X, scheme, seed):
        d = D[np.ix_(te, tr)]
        nn = np.argsort(d, axis=1)[:, :k]
        P[te] = y[tr][nn].mean(axis=1)
    return P


def fold_auc(y, P, folds):
    """Macro AUC computed inside each test fold, then averaged (avoids the pooling bias).

    Parameters
    ----------
    y : numpy.ndarray
        Species x labels (0/1).
    P : numpy.ndarray
        Species x labels predicted scores.
    folds : list of numpy.ndarray
        Test indices of each fold.

    Returns
    -------
    float
        Mean over folds of the mean AUC over labels present with both classes in the fold.
    """
    out = []
    for te in folds:
        yy, pp = y[te], P[te]
        v = [roc_auc_score(yy[:, j], pp[:, j]) for j in range(y.shape[1]) if 0 < yy[:, j].sum() < len(te)]
        if v: out.append(np.mean(v))
    return float(np.mean(out))


def scores(Y, P, thr=0.5, folds=None):
    """Threshold and ranking metrics for one task.

    Parameters
    ----------
    Y : pandas.DataFrame
        Species x labels (0/1).
    P : numpy.ndarray
        Species x labels predicted probabilities.
    thr : float, default 0.5
        Decision threshold for F1.
    folds : list of numpy.ndarray, optional
        Test indices of each fold; if given, ``fold_auc`` is added. It is the AUC reported
        throughout.

    Returns
    -------
    dict
        ``macro_f1``, ``micro_f1``, ``macro_auc``, ``macro_ap``, ``macro_ap_lift`` and, with
        ``folds``, ``fold_auc``.
    """
    y = Y.to_numpy()
    extra = {} if folds is None else {"fold_auc": fold_auc(y, P, folds)}
    ok = [j for j in range(y.shape[1]) if 0 < y[:, j].sum() < len(y)]
    pred = (P >= thr).astype(int)
    return dict(
        macro_f1=f1_score(y, pred, average="macro", zero_division=0),
        micro_f1=f1_score(y, pred, average="micro", zero_division=0),
        macro_auc=np.mean([roc_auc_score(y[:, j], P[:, j]) for j in ok]),
        macro_ap=np.mean([average_precision_score(y[:, j], P[:, j]) for j in ok]),
        # threshold-free "skill": AP relative to prevalence
        macro_ap_lift=np.mean([average_precision_score(y[:, j], P[:, j]) - y[:, j].mean() for j in ok]),
        **extra,
    )


def evaluate(name, features, make_model, tasks=TASKS, schemes=("random", "genus"),
             seeds=SEEDS, subset=None, **extra):
    """Scores of one model and feature set on every task, scheme and seed.

    Parameters
    ----------
    name : str
        Model name written in the output.
    features : str
        Feature set name (see ``prepare.make_features``).
    make_model : callable or None
        Returns a fresh unfitted model; None runs the nearest-relatives baseline.
    tasks : sequence of str
        Ecological categories.
    schemes : sequence of str, default ("random", "genus")
        Cross-validation schemes.
    seeds : sequence of int
        Fold assignments.
    subset : pandas.Index, optional
        Restrict to these species.
    **extra
        Passed to ``oof_phylo_nn`` (e.g. ``k``).

    Returns
    -------
    pandas.DataFrame
        One row per (task, scheme, seed) with the metrics of ``scores``.
    """
    rows = []
    for task in tasks:
        if make_model is None:
            X, Y, _ = make_dataset(task, "phylo")
        else:
            X, Y, _ = make_dataset(task, features)
        if subset is not None:
            keep = X.index.intersection(subset)
            X, Y = X.loc[keep], Y.loc[keep]
            Y = Y.loc[:, Y.sum() > 0]
        for scheme in schemes:
            for seed in seeds:
                P = oof_phylo_nn(Y, scheme, seed, **extra) if make_model is None \
                    else oof(X, Y, make_model, scheme, seed)
                folds = [te for _, te in get_cv(X if make_model is not None else pd.DataFrame(index=Y.index), scheme, seed)]
                rows.append(dict(model=name, features=features, task=task, scheme=scheme,
                                 seed=seed, n=len(Y), **scores(Y, P, folds=folds)))
    return pd.DataFrame(rows)


def summarize(df, metric="macro_auc", by=("model", "features")):
    """Mean of a metric per (model, features, scheme) and task, plus the mean over tasks.

    Parameters
    ----------
    df : pandas.DataFrame
        Output of ``evaluate``.
    metric : str, default "macro_auc"
        Column to average.
    by : tuple of str, default ("model", "features")
        Grouping columns besides scheme.

    Returns
    -------
    pandas.DataFrame
        Rounded table, one column per task and a ``mean`` column.
    """
    t = df.groupby(list(by) + ["scheme", "task"])[metric].mean().unstack("task")
    t["mean"] = t.mean(axis=1)
    return t.round(3)
