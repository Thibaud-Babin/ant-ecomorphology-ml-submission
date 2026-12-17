"""Exp 5: does morphology add beyond ancestry?
 Features per fold (no leakage):
   rel_<label> = distance-weighted mean label of the k closest TRAINING relatives.
   For training rows, relatives exclude the species itself and, under genus CV, its own genus
   (so train and test features are built the same way).
 Models (logreg, fold-averaged AUC): rel only / morph only / morph + rel.
 Permutation null: shuffle morphology within tree clusters (~20 clades) or within genus, refit morph+rel.
"""
from common import *
from common import _data, fold_auc
from scipy.cluster.hierarchy import linkage, fcluster
from scipy.spatial.distance import squareform
from sklearn.linear_model import LogisticRegression
from sklearn.multiclass import OneVsRestClassifier

LR = lambda: make_pipeline(OneVsRestClassifier(LogisticRegression(C=1.0, class_weight="balanced", max_iter=5000)))
D_ALL = _data()["phy_dist"]
GENUS = _data()["genus"]
K = 5


def rel_features(D, y, rows, pool, genus, exclude_genus):
    """For each row, weighted mean label of K nearest species in pool (excluding itself / its genus)."""
    out = np.zeros((len(rows), y.shape[1]))
    for i, r in enumerate(rows):
        cand = pool[pool != r]
        if exclude_genus:
            cand = cand[genus[cand] != genus[r]]
        d = D[r, cand]
        nn = np.argsort(d)[:K]
        w = 1 / (d[nn] + 1e-6)
        out[i] = (w[:, None] * y[cand[nn]]).sum(0) / w.sum()
    return out


def run(task, scheme, seed, which, Xm_override=None):
    """Fold-averaged macro AUC of logistic regression for one task, scheme and seed.

        ``which`` selects the features: 'rel' (label frequencies of the closest training
        relatives), 'morph' (morphology) or 'both'. ``Xm_override`` replaces the morphology,
        e.g. by a permuted copy for the null distribution.
    """
    Xm, Y, _ = make_dataset(task, "ratio")
    if Xm_override is not None:
        Xm = Xm_override.loc[Xm.index]
    sp = Y.index
    D = D_ALL.loc[sp, sp].to_numpy()
    g = GENUS.loc[sp].to_numpy()
    y = Y.to_numpy()
    P = np.zeros(Y.shape); folds = []
    for tr, te in get_cv(Xm, scheme, seed):
        folds.append(te)
        ex = scheme == "genus"
        cols = [f"rel_{c}" for c in Y.columns]
        Rtr = pd.DataFrame(rel_features(D, y, tr, tr, g, ex), index=sp[tr], columns=cols)
        Rte = pd.DataFrame(rel_features(D, y, te, tr, g, False), index=sp[te], columns=cols)
        if which == "rel":
            Ftr, Fte = Rtr, Rte
        elif which == "morph":
            Ftr, Fte = Xm.iloc[tr], Xm.iloc[te]
        else:
            Ftr = pd.concat([Xm.iloc[tr], Rtr], axis=1); Fte = pd.concat([Xm.iloc[te], Rte], axis=1)
        m = LR().fit(Ftr, y[tr])
        P[te] = m.predict_proba(Fte)
    return fold_auc(y, P, folds)


def permuted_morph(groups, rng):
    """Copy of the morphology table with rows shuffled within each group (clade or genus)."""
    Xm = make_dataset("diet", "ratio")[0]
    Xp = Xm.copy()
    for _, idx in Xm.groupby(groups.loc[Xm.index]).groups.items():
        idx = list(idx)
        Xp.loc[idx] = Xm.loc[rng.permutation(idx)].to_numpy()
    return Xp


if __name__ == "__main__":
    start_log("results_exp5.log")
    rows = []
    for task in TASKS:
        for scheme in ("random", "genus"):
            for seed in SEEDS:
                for which in ("rel", "morph", "both"):
                    rows.append(dict(task=task, scheme=scheme, seed=seed, which=which,
                                     auc=run(task, scheme, seed, which)))
        print(task, flush=True)
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "exp5.csv", index=False)
    t = df.groupby(["scheme", "which", "task"]).auc.mean().unstack("task"); t["mean"] = t.mean(1)
    print("\n=== fold-averaged macro AUC (logreg) ===\n", t.round(3))
    # paired gain of adding morphology to relatives, per task x seed
    w = df.pivot_table(index=["task", "scheme", "seed"], columns="which", values="auc")
    w["gain"] = w["both"] - w["rel"]
    print("\n=== gain from adding morphology to relatives (both - rel) ===")
    print(w.groupby(["scheme", "task"]).gain.agg(["mean", "min", "max"]).round(3))

    # permutation null (genus CV, seed 0): shuffle morphology within clades / genera
    Z = linkage(squareform(D_ALL.to_numpy(), checks=False), "average")
    clade = pd.Series(fcluster(Z, 20, "maxclust"), index=D_ALL.index)
    rng = np.random.default_rng(0)
    perm = []
    for gname, grp in (("clade20", clade), ("genus", GENUS)):
        for b in range(20):
            Xp = permuted_morph(grp, rng)
            for task in TASKS:
                perm.append(dict(null=gname, b=b, task=task, auc=run(task, "genus", 0, "both", Xp)))
        print("perm", gname, flush=True)
    perm = pd.DataFrame(perm)
    perm.to_csv(OUT / "exp5_perm.csv", index=False)
    obs = df[(df.scheme == "genus") & (df.seed == 0) & (df.which == "both")].set_index("task").auc
    for gname in ("clade20", "genus"):
        p = perm[perm.null == gname]
        print(f"\n=== permutation null: morphology shuffled within {gname} (genus CV, seed 0) ===")
        for task in TASKS:
            v = p[p.task == task].auc
            print(f"{task:9s} observed {obs[task]:.3f} | null mean {v.mean():.3f} sd {v.std():.3f} | "
                  f"p = {(1 + (v >= obs[task]).sum()) / (1 + len(v)):.3f}")
