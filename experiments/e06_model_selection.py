"""Exp 6 (course-aligned, CS-433 lec 4a/5b/6/7): proper model selection on the best feature set
(morphology + 25 tree axes fitted on training species). Genus-held-out outer CV, 3 seeds.
 - nested hyper-parameter selection: inner 3-fold GroupKFold by genus on the training species
 - per-fold AUC saved for Nadeau-Bengio corrected t-tests
 - threshold tuning: per-label threshold maximising F1 on inner out-of-fold predictions
Usage: python e06_model_selection.py <model> [features]   (features: mt25 | m | t25)"""
import sys, time
from common import *
from common import _data, _proba
from phylo_axes import pcoa_fit_project, D_ALL
from sklearn.model_selection import GroupKFold, KFold
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.neighbors import KNeighborsClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.multiclass import OneVsRestClassifier
from xgboost import XGBClassifier

GENUS = _data()["genus"]
OVR = lambda est: OneVsRestClassifier(est)
GRIDS = {  # name -> list of (param label, factory, scale)
    "logreg": [(f"C={c}", (lambda c=c: OVR(LogisticRegression(C=c, class_weight="balanced", max_iter=5000))), True)
               for c in (0.01, 0.03, 0.1, 0.3, 1, 3)],
    "l1logreg": [(f"C={c}", (lambda c=c: OVR(LogisticRegression(C=c, penalty="l1", solver="liblinear",
                                                               class_weight="balanced", max_iter=5000))), True)
                 for c in (0.03, 0.1, 0.3, 1)],
    "svm_rbf": [(f"C={c},g={g}", (lambda c=c, g=g: OVR(SVC(C=c, gamma=g, class_weight="balanced", probability=False))), True)
                for c in (0.3, 1, 3) for g in ("scale", 0.01)],
    "knn": [(f"k={k}", (lambda k=k: KNeighborsClassifier(k, weights="distance")), True) for k in (5, 10, 20, 40)],
    "rf": [(f"leaf={l},mf={m}", (lambda l=l, m=m: RandomForestClassifier(300, min_samples_leaf=l, max_features=m,
            class_weight="balanced_subsample", n_jobs=2, random_state=0)), False)
           for l in (2, 5) for m in ("sqrt", 0.5)],
    "mlp": [(f"h={h},a={a}", (lambda h=h, a=a: MLPClassifier((h,), alpha=a, max_iter=2000, early_stopping=False,
                                                             random_state=0)), True)
            for h in (16, 64) for a in (1e-2, 1.0)],
    "xgb": [(f"d={d},lr={lr},mcw={m}",
             (lambda d=d, lr=lr, m=m: OVR(XGBClassifier(
                 n_estimators=200, max_depth=d, learning_rate=lr, min_child_weight=m,
                 subsample=0.8, colsample_bytree=0.8, tree_method="hist",
                 eval_metric="logloss", n_jobs=2, random_state=0))), False)
            for d in (2, 3) for lr in (0.05, 0.1) for m in (1, 5)],
}


def score_fn(m, X):
    """Ranking score of a fitted model: probabilities, or the decision function for SVC."""
    if hasattr(m, "predict_proba"):
        return _proba(m, X)
    return np.asarray(m.decision_function(X))  # SVC: ranking score, fine for AUC


def features(task, kind, tr, te, Xm, sp, D2):
    """Training and test feature tables for ``kind`` ('m' morphology, 't25' 25 train-only tree axes, or both)."""
    parts_tr, parts_te = [], []
    if "m" in kind:
        parts_tr.append(Xm.iloc[tr]); parts_te.append(Xm.iloc[te])
    if "t25" in kind:
        Atr, Ate = pcoa_fit_project(D2[np.ix_(tr, tr)], D2[np.ix_(te, tr)], 25)
        cols = [f"phy_{i+1}" for i in range(25)]
        parts_tr.append(pd.DataFrame(Atr, index=sp[tr], columns=cols))
        parts_te.append(pd.DataFrame(Ate, index=sp[te], columns=cols))
    return pd.concat(parts_tr, axis=1), pd.concat(parts_te, axis=1)


def auc_cols(y, P):
    """Mean AUC over the labels that have both classes in ``y``."""
    ok = [j for j in range(y.shape[1]) if 0 < y[:, j].sum() < len(y)]
    return np.mean([roc_auc_score(y[:, j], P[:, j]) for j in ok]) if ok else np.nan


def best_thresholds(y, S):
    """Per-label threshold maximising F1 on inner out-of-fold scores."""
    th = np.zeros(y.shape[1])
    for j in range(y.shape[1]):
        cand = np.unique(np.quantile(S[:, j], np.linspace(0.02, 0.98, 49)))
        f = [f1_score(y[:, j], S[:, j] >= c, zero_division=0) for c in cand]
        th[j] = cand[int(np.argmax(f))]
    return th


def run(model, kind, task, seed, scheme="genus"):
    """Nested evaluation of one model on one task and seed.

        Outer 5-fold CV (genus-held-out by default, or random); inside each outer training
        set, a 3-fold CV of the same kind selects the hyper-parameters and the per-label
        F1 thresholds. Returns one row per outer fold with the test AUC and the F1 scores.
    """
    Xm, Y, _ = make_dataset(task, "ratio")
    sp = Y.index; y = Y.to_numpy()
    D2 = D_ALL.loc[sp, sp].to_numpy() ** 2
    g = GENUS.loc[sp].to_numpy()
    grid = GRIDS[model]
    rows, TP, FP, FN, TP5, FP5, FN5 = [], 0, 0, 0, 0, 0, 0
    for fold, (tr, te) in enumerate(get_cv(Xm, scheme, seed)):
        # inner CV on training species, split the same way as the outer CV (by genus, or at random)
        inner = (list(GroupKFold(3).split(tr, groups=g[tr])) if scheme == "genus"
                 else list(KFold(3, shuffle=True, random_state=seed).split(tr)))
        inner_S = {lab: np.zeros((len(tr), y.shape[1])) for lab, _, _ in grid}
        inner_auc = {lab: [] for lab, _, _ in grid}
        for itr, ite in inner:
            a, b = tr[itr], tr[ite]
            Fa, Fb = features(task, kind, a, b, Xm, sp, D2)
            for lab, mk, sc in grid:
                m = make_pipeline(mk(), scale=sc).fit(Fa, y[a])
                S = score_fn(m, Fb); inner_S[lab][ite] = S
                inner_auc[lab].append(auc_cols(y[b], S))
        best = max(grid, key=lambda t: np.nanmean(inner_auc[t[0]]))
        lab, mk, sc = best
        th = best_thresholds(y[tr], inner_S[lab])
        Ftr, Fte = features(task, kind, tr, te, Xm, sp, D2)
        m = make_pipeline(mk(), scale=sc).fit(Ftr, y[tr])
        S = score_fn(m, Fte)
        yt = y[te]
        pred = (S >= th).astype(int)
        pred05 = (S >= (0.5 if hasattr(m, "predict_proba") else 0.0)).astype(int)
        TP += (pred & yt).sum(0); FP += (pred & (1 - yt)).sum(0); FN += ((1 - pred) & yt).sum(0)
        TP5 += (pred05 & yt).sum(0); FP5 += (pred05 & (1 - yt)).sum(0); FN5 += ((1 - pred05) & yt).sum(0)
        rows.append(dict(model=model, features=kind, task=task, seed=seed, fold=fold, chosen=lab,
                         inner_auc=np.nanmean(inner_auc[lab]), auc=auc_cols(yt, S), n_test=len(te)))
    f1 = lambda tp, fp, fn: np.mean(2 * tp / np.maximum(2 * tp + fp + fn, 1))
    prev = y.mean(0)
    for r in rows:
        r.update(f1_tuned=f1(TP, FP, FN), f1_05=f1(TP5, FP5, FN5),
                 f1_floor=np.mean(2 * prev / (1 + prev)))  # F1 of predicting 'yes' for everyone
    return rows


if __name__ == "__main__":
    model = sys.argv[1]; kind = sys.argv[2] if len(sys.argv) > 2 else "mt25"
    scheme = sys.argv[3] if len(sys.argv) > 3 else "genus"
    start_log("results_exp6.log" if scheme == "genus" else "e06_random.log", "a")
    # random-fold runs go to a separate folder so that e06b only compares genus-CV runs
    out = OUT / ("exp6" if scheme == "genus" else "exp6_random"); out.mkdir(exist_ok=True)
    f = out / f"{model}_{kind}.csv"
    t0 = time.time(); rows = []
    for task in TASKS:
        for seed in SEEDS:
            rows += run(model, kind, task, seed, scheme)
        print(model, kind, task, f"{time.time()-t0:.0f}s", flush=True)
    df = pd.DataFrame(rows); df.to_csv(f, index=False)
    print(df.groupby("task")[["auc", "f1_tuned", "f1_05", "f1_floor"]].mean().round(3))
    print("mean AUC", round(df.groupby("task").auc.mean().mean(), 3))
    print(df.groupby("task").chosen.agg(lambda s: s.value_counts().to_dict()))
