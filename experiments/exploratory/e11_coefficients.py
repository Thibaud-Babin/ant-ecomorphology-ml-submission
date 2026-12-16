"""Exp 11: standardized logistic-regression coefficients (morphology only, and morphology + 25 tree axes),
with 95% bootstrap CIs from resampling GENERA with replacement (200 resamples)."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # parent folder holds the shared modules
from common import *
from common import _data
from sklearn.linear_model import LogisticRegression
from sklearn.multiclass import OneVsRestClassifier
from phylo_axes import D_ALL
GENUS = _data()["genus"]
LR = lambda: make_pipeline(OneVsRestClassifier(LogisticRegression(C=1.0, class_weight="balanced", max_iter=3000)))
def all_axes(sp, k=25):
    D2 = D_ALL.loc[sp, sp].to_numpy() ** 2; n = len(sp); J = np.eye(n) - 1 / n
    w, V = np.linalg.eigh(-0.5 * J @ D2 @ J); i = np.argsort(w)[::-1][:k]
    return pd.DataFrame(V[:, i] * np.sqrt(w[i]), index=sp, columns=[f"phy_{j+1}" for j in range(k)])
rows = []
for task in TASKS:
    Xm, Y, _ = make_dataset(task, "ratio"); g = GENUS.loc[Y.index]
    A = all_axes(Y.index)  # fit on all species: fine here, this is a descriptive fit, not a test score
    gens = g.unique(); rng = np.random.default_rng(0)
    for tree in (False, True):
        X = pd.concat([Xm, A], axis=1) if tree else Xm
        def coefs(idx):
            m = LR().fit(X.iloc[idx], Y.iloc[idx].to_numpy())
            return np.array([e.coef_[0][:Xm.shape[1]] for e in m[-1].estimators_])
        full = coefs(np.arange(len(Y)))
        boot = []
        for b in range(200):
            pick = rng.choice(gens, len(gens), replace=True)
            idx = np.concatenate([np.where(g.to_numpy() == p)[0] for p in pick])
            if (Y.iloc[idx].sum() == 0).any(): continue
            boot.append(coefs(idx))
        boot = np.array(boot)
        lo, hi = np.percentile(boot, 2.5, 0), np.percentile(boot, 97.5, 0)
        for j, lab in enumerate(Y.columns):
            for k, tr in enumerate(Xm.columns):
                rows.append(dict(task=task, tree=tree, label=lab, trait=tr, coef=full[j, k], lo=lo[j, k], hi=hi[j, k],
                                 sig=(lo[j, k] > 0) or (hi[j, k] < 0)))
    print(task, flush=True)
df = pd.DataFrame(rows); df.to_csv(OUT / "exp11_coefs.csv", index=False)
pd.set_option("display.width", 220)
for tree in (False, True):
    s = df[(df.tree == tree) & df.sig].copy(); s["abs"] = s.coef.abs()
    print(f"\n=== coefficients whose 95% CI excludes 0 | {'morph + tree' if tree else 'morph only'} | {len(s)} of {len(df[df.tree==tree])} ===")
    print(s.sort_values(["task", "abs"], ascending=[True, False])[["task", "label", "trait", "coef", "lo", "hi"]]
          .round(2).to_string(index=False))
