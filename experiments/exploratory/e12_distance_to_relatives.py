"""Exp 12: how does prediction quality decay with distance to the closest training relative?
Out-of-fold predictions under random AND genus CV (3 seeds) for: 5 nearest relatives (tree only),
logreg morphology only, logreg 25 train-only tree axes, logreg morphology + 25 axes.
Each test prediction is tagged with the tree distance to its closest training species; predictions are
binned by that distance (quartiles over all predictions) and per-label AUC is computed inside each bin."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # parent folder holds the shared modules
from common import *
from phylo_axes import pcoa_fit_project, D_ALL
from e06_model_selection import auc_cols
from sklearn.linear_model import LogisticRegression
from sklearn.multiclass import OneVsRestClassifier
LR = lambda: make_pipeline(OneVsRestClassifier(LogisticRegression(C=1.0, class_weight="balanced", max_iter=3000)))
rows = []
for task in TASKS:
    Xm, Y, _ = make_dataset(task, "ratio"); sp = Y.index; y = Y.to_numpy()
    D = D_ALL.loc[sp, sp].to_numpy(); D2 = D ** 2
    for scheme in ("random", "genus"):
        for seed in SEEDS:
            for tr, te in get_cv(Xm, scheme, seed):
                dmin = D[np.ix_(te, tr)].min(1)
                nn = np.argsort(D[np.ix_(te, tr)], 1)[:, :5]
                P = {"nn5 (tree)": y[tr][nn].mean(1)}
                Atr, Ate = pcoa_fit_project(D2[np.ix_(tr, tr)], D2[np.ix_(te, tr)], 25)
                At, Ae = pd.DataFrame(Atr, index=sp[tr]).add_prefix("p"), pd.DataFrame(Ate, index=sp[te]).add_prefix("p")
                for name, Ftr, Fte in (("logreg morph", Xm.iloc[tr], Xm.iloc[te]),
                                       ("logreg tree", At, Ae),
                                       ("logreg morph+tree", pd.concat([Xm.iloc[tr], At], axis=1), pd.concat([Xm.iloc[te], Ae], axis=1))):
                    P[name] = LR().fit(Ftr, y[tr]).predict_proba(Fte)
                for name, p in P.items():
                    for i, s in enumerate(te):
                        rows.append(dict(task=task, scheme=scheme, seed=seed, model=name, sp=s, d=dmin[i],
                                         **{f"y{j}": y[s, j] for j in range(y.shape[1])},
                                         **{f"p{j}": p[i, j] for j in range(y.shape[1])}))
    print(task, flush=True)
df = pd.DataFrame(rows)
df["bin"] = pd.qcut(df.d, 4, labels=["Q1 closest", "Q2", "Q3", "Q4 farthest"])
out = []
for (task, model, b), g in df.groupby(["task", "model", "bin"], observed=True):
    ny = sum(c.startswith("y") for c in g.columns if g[c].notna().any())
    cols = [j for j in range(10) if f"y{j}" in g and g[f"y{j}"].notna().all()]
    out.append(dict(task=task, model=model, bin=b, n=len(g), d_mean=g.d.mean(),
                    auc=auc_cols(g[[f"y{j}" for j in cols]].to_numpy().astype(int), g[[f"p{j}" for j in cols]].to_numpy())))
res = pd.DataFrame(out); res.to_csv(OUT / "exp12_distance.csv", index=False)
pd.set_option("display.width", 200)
print(df.groupby("bin", observed=True).d.agg(["min", "max", "count"]).round(1))
print(df.groupby(["bin", "scheme"], observed=True).size().unstack().fillna(0).astype(int))
t = res.pivot_table(index=["task", "model"], columns="bin", values="auc", observed=True).round(3)
print(t.to_string())
m = res.groupby(["model", "bin"], observed=True).auc.mean().unstack().round(3); print("\nmean over tasks\n", m.to_string())
