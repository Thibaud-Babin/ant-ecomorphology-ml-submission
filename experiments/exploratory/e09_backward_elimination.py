"""Exp 9: backward elimination of morphological traits (logreg, genus CV, 3 seeds, fold-averaged AUC).
At each step remove the trait whose removal hurts least (or helps most). Two settings:
  m     : morphology only
  m+t25 : morphology + 25 train-only tree axes (axes always kept; only traits are removed)
Note: the path is chosen on the same CV it is scored on, so absolute AUCs along the path are optimistic;
the ORDER of elimination is the interesting part."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # parent folder holds the shared modules
from common import *
from common import _data
from phylo_axes import pcoa_fit_project, D_ALL
from e06_model_selection import auc_cols
from sklearn.linear_model import LogisticRegression
from sklearn.multiclass import OneVsRestClassifier
LR = lambda: make_pipeline(OneVsRestClassifier(LogisticRegression(C=1.0, class_weight="balanced", max_iter=5000)))
rows = []
for task in TASKS:
    Xm, Y, _ = make_dataset(task, "ratio"); sp = Y.index; y = Y.to_numpy()
    D2 = D_ALL.loc[sp, sp].to_numpy() ** 2
    splits = [(s, tr, te) for s in SEEDS for tr, te in get_cv(Xm, "genus", s)]
    axes = {}
    for i, (s, tr, te) in enumerate(splits):
        a, b = pcoa_fit_project(D2[np.ix_(tr, tr)], D2[np.ix_(te, tr)], 25)
        cols = [f"phy_{k+1}" for k in range(25)]
        axes[i] = (pd.DataFrame(a, index=sp[tr], columns=cols), pd.DataFrame(b, index=sp[te], columns=cols))
    def score(feats, tree):
        if not feats and not tree: return 0.5
        out = []
        for i, (s, tr, te) in enumerate(splits):
            Ftr, Fte = Xm.iloc[tr][feats], Xm.iloc[te][feats]
            if tree: Ftr = pd.concat([Ftr, axes[i][0]], axis=1); Fte = pd.concat([Fte, axes[i][1]], axis=1)
            out.append(auc_cols(y[te], LR().fit(Ftr, y[tr]).predict_proba(Fte)))
        return float(np.mean(out))
    for tree in (False, True):
        feats = list(Xm.columns); cur = score(feats, tree); step = 0
        rows.append(dict(task=task, tree=tree, step=0, removed="(none)", n_left=len(feats), auc=cur))
        while feats:
            trial = {f: score([g for g in feats if g != f], tree) for f in feats}
            f = max(trial, key=trial.get); feats.remove(f); step += 1
            rows.append(dict(task=task, tree=tree, step=step, removed=f, n_left=len(feats), auc=trial[f],
                             delta=trial[f] - cur)); cur = trial[f]
        print(task, tree, flush=True)
df = pd.DataFrame(rows); df.to_csv(OUT / "exp9_backward.csv", index=False)
pd.set_option("display.width", 200)
for (task, tree), g in df.groupby(["task", "tree"]):
    print(f"\n=== {task} | {'morphology + tree axes' if tree else 'morphology only'} ===")
    print(g[["step", "removed", "n_left", "auc"]].round(3).to_string(index=False))
