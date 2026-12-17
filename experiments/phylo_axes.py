"""Tree axes helpers (PCoA of the phylogenetic distance matrix).
 - pcoa_fit_project: fit PCoA on training species, project test species (Gower 1968 add-a-point). Use this.
 - all_tips_axes: PCoA on all species (old src/prepare.py behaviour, kept for comparison).
 - run: one OOF evaluation for k axes, used by e01_main_comparison.py (exp 4 steps)."""
from common import *
from common import _data, _proba
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.multiclass import OneVsRestClassifier

LR = lambda: make_pipeline(OneVsRestClassifier(LogisticRegression(C=1.0, class_weight="balanced", max_iter=5000)))
D_ALL = _data()["phy_dist"]


def pcoa_fit_project(D2_tr, D2_te_tr, k):
    """PCoA fitted on training species, test species projected onto it.

        Parameters
        ----------
        D2_tr : ndarray (n_train, n_train)
            Squared tree distances between training species.
        D2_te_tr : ndarray (n_test, n_train)
            Squared tree distances from test to training species.
        k : int
            Number of axes.

        Returns
        -------
        Xtr, Xte : ndarray
            Training coordinates (classical MDS) and test coordinates from Gower's (1968)
            add-a-point formula.
    """
    n = len(D2_tr)
    J = np.eye(n) - 1 / n
    B = -0.5 * J @ D2_tr @ J
    w, V = np.linalg.eigh(B)
    idx = np.argsort(w)[::-1][:k]
    w, V = w[idx], V[:, idx]
    Xtr = V * np.sqrt(w)
    b = np.diag(B)
    Xte = 0.5 * (b[None, :] - D2_te_tr) @ Xtr / w      # Gower 1968 add-a-point
    return Xtr, Xte


def all_tips_axes(species, k):
    """PCoA axes fitted on all species at once (only to compare with the train-only version).

    Parameters
    ----------
    species : pandas.Index
        Species to return.
    k : int
        Number of axes.

    Returns
    -------
    pandas.DataFrame
        Species x k axes.
    """
    D2 = D_ALL.to_numpy() ** 2
    n = len(D2); J = np.eye(n) - 1 / n
    w, V = np.linalg.eigh(-0.5 * J @ D2 @ J)
    idx = np.argsort(w)[::-1][:k]
    A = pd.DataFrame(V[:, idx] * np.sqrt(w[idx]), index=D_ALL.index, columns=[f"phy_{i+1}" for i in range(k)])
    return A.loc[species]


def run(task, k, mode, morph, mk, scheme, seed):
    """Out-of-fold scores of a logistic regression on k tree axes, with or without morphology.

    Parameters
    ----------
    task : str
        Ecological category.
    k : int
        Number of PCoA axes.
    mode : {"all", "train"}
        PCoA fitted once on all species, or on the training species of each fold.
    morph : bool
        Add the morphology features.
    mk : callable
        Returns a fresh unfitted model.
    scheme : {"genus", "random"}
        Cross-validation scheme.
    seed : int
        Fold assignment to use.

    Returns
    -------
    dict
        Metrics of ``common.scores``, including ``fold_auc``.
    """
    Xm, Y, _ = make_dataset(task, "ratio")
    sp = Y.index
    D2 = D_ALL.loc[sp, sp].to_numpy() ** 2
    P = np.zeros(Y.shape)
    folds = []
    for tr, te in get_cv(Xm, scheme, seed):
        folds.append(te)
        if mode == "all":
            A = all_tips_axes(sp, k).to_numpy(); Atr, Ate = A[tr], A[te]
        else:
            Atr, Ate = pcoa_fit_project(D2[np.ix_(tr, tr)], D2[np.ix_(te, tr)], k)
        # "all" mode must not be named phy_*: make_pipeline would refit phy_* columns on the
        # training species (TrainOnlyPCoA) and the comparison would be lost
        cols = [f"{'phy' if mode != 'all' else 'allphy'}_{i+1}" for i in range(k)]
        Ftr = pd.DataFrame(Atr, index=sp[tr], columns=cols)
        Fte = pd.DataFrame(Ate, index=sp[te], columns=cols)
        if morph:
            Ftr = pd.concat([Xm.iloc[tr], Ftr], axis=1); Fte = pd.concat([Xm.iloc[te], Fte], axis=1)
        m = mk().fit(Ftr, Y.iloc[tr].to_numpy())
        from common import _proba
        P[te] = _proba(m, Fte)
    return scores(Y, P, folds=folds)
