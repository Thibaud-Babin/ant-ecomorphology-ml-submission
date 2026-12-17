"""Exp 10: stability of backward elimination. 20 subsamples of 80% of genera; inside each, backward
elimination scored by 5-fold GroupKFold (by genus). Records the elimination rank of each trait
(9 = last survivor = most important). Morphology only and morphology + 25 train-only tree axes."""
import sys
from common import *
from common import _data
from phylo_axes import pcoa_fit_project, D_ALL
from e06_model_selection import auc_cols
from sklearn.model_selection import GroupKFold
from sklearn.linear_model import LogisticRegression
from sklearn.multiclass import OneVsRestClassifier
LR = lambda: make_pipeline(OneVsRestClassifier(LogisticRegression(C=1.0, class_weight="balanced", max_iter=3000)))
start_log("exp10.log")
GENUS = _data()["genus"]; B = 20
CK = OUT / "exp10_stability.csv"
rows = pd.read_csv(CK).to_dict("records") if CK.exists() else []
done = {(r["task"], r["b"]) for r in rows}
for task in ("diet", "nesting", "foraging"):
    Xm0, Y0, _ = make_dataset(task, "ratio")
    rng = np.random.default_rng(0)
    for b in range(B):
        gens = GENUS.loc[Y0.index].unique()
        keep = rng.choice(gens, int(0.8 * len(gens)), replace=False)
        if (task, b) in done: continue
        sp = Y0.index[GENUS.loc[Y0.index].isin(keep)]
        Xm, y = Xm0.loc[sp], Y0.loc[sp].to_numpy()
        ok = y.sum(0) >= 3; y = y[:, ok]
        D2 = D_ALL.loc[sp, sp].to_numpy() ** 2
        splits = list(GroupKFold(5).split(Xm, groups=GENUS.loc[sp].to_numpy()))
        ax = [pcoa_fit_project(D2[np.ix_(tr, tr)], D2[np.ix_(te, tr)], 25) for tr, te in splits]
        def score(feats, tree):
            """Genus-CV AUC of logistic regression on the traits ``feats`` (plus tree axes if ``tree``)."""
            out = []
            for i, (tr, te) in enumerate(splits):
                Ftr, Fte = Xm.iloc[tr][feats].to_numpy(), Xm.iloc[te][feats].to_numpy()
                if tree: Ftr = np.hstack([Ftr, ax[i][0]]); Fte = np.hstack([Fte, ax[i][1]])
                if Ftr.shape[1] == 0: return 0.5
                out.append(auc_cols(y[te], LR().fit(pd.DataFrame(Ftr), y[tr]).predict_proba(pd.DataFrame(Fte))))
            return float(np.nanmean(out))
        for tree in (False, True):
            feats = list(Xm.columns); rank = 1
            while feats:
                trial = {f: score([g for g in feats if g != f], tree) for f in feats}
                f = max(trial, key=trial.get); feats.remove(f)
                rows.append(dict(task=task, tree=tree, b=b, trait=f, rank=rank)); rank += 1
        pd.DataFrame(rows).to_csv(CK, index=False)  # checkpoint
        print(task, b, flush=True)
df = pd.DataFrame(rows)
pd.set_option("display.width", 200)
for tree in (False, True):
    print(f"\n=== mean elimination rank (9 = most important) | {'morph + tree' if tree else 'morph only'} ===")
    t = df[df.tree == tree].groupby(["trait", "task"])["rank"].mean().unstack("task")
    print(t.round(1).sort_values("nesting", ascending=False).to_string())
    print("share of subsamples where trait is in the last 3 survivors:")
    print((df[df.tree == tree].assign(top3=lambda d: d["rank"] >= 7).groupby(["trait", "task"]).top3.mean()
           .unstack("task")).round(2).to_string())
