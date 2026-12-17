"""Exp 7 (lec 4b bias-variance): learning curve under genus CV.
Subsample a fraction of TRAINING genera, fit logreg, report train and test fold-AUC.
A large train-test gap that shrinks with more data = variance-limited (more species would help);
a small gap with low test AUC = bias / signal-limited."""
from common import *
from common import _data
from phylo_axes import pcoa_fit_project, D_ALL
from e06_model_selection import auc_cols, features
from sklearn.linear_model import LogisticRegression
from sklearn.multiclass import OneVsRestClassifier

start_log("exp7.log")
GENUS = _data()["genus"]
LR = lambda C: make_pipeline(OneVsRestClassifier(LogisticRegression(C=C, class_weight="balanced", max_iter=5000)))
rows = []
for task in TASKS:
    Xm, Y, _ = make_dataset(task, "ratio"); sp = Y.index; y = Y.to_numpy()
    D2 = D_ALL.loc[sp, sp].to_numpy() ** 2; g = GENUS.loc[sp].to_numpy()
    for seed in SEEDS:
        rng = np.random.default_rng(seed)
        for fold, (tr, te) in enumerate(get_cv(Xm, "genus", seed)):
            gens = np.unique(g[tr])
            for frac in (0.25, 0.5, 0.75, 1.0):
                for rep in range(1 if frac == 1.0 else 3):
                    keep = rng.choice(gens, max(2, int(round(frac * len(gens)))), replace=False)
                    sub = tr[np.isin(g[tr], keep)]
                    if (y[sub].sum(0) == 0).any() or (y[sub].sum(0) == len(sub)).any():
                        continue
                    for kind in ("m", "mt25"):
                        for C in (0.01, 1.0):
                            Ftr, Fte = features(task, kind, sub, te, Xm, sp, D2)
                            m = LR(C).fit(Ftr, y[sub])
                            rows.append(dict(task=task, seed=seed, fold=fold, frac=frac, rep=rep, kind=kind, C=C,
                                             n_train=len(sub), train_auc=auc_cols(y[sub], m.predict_proba(Ftr)),
                                             test_auc=auc_cols(y[te], m.predict_proba(Fte))))
    print(task, flush=True)
df = pd.DataFrame(rows); df.to_csv(OUT / "exp7_curve.csv", index=False)
pd.set_option("display.width", 200)
t = df.groupby(["kind", "C", "frac"])[["n_train", "train_auc", "test_auc"]].mean()
t["gap"] = t.train_auc - t.test_auc
print(t.round(3))
print(df.groupby(["kind", "C", "frac", "task"]).test_auc.mean().unstack("task").round(3))
