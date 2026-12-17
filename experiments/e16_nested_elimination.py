"""Exp 16: nested backward elimination of morphological traits, four tasks.

Outer CV: genus held out (5 folds x 3 seeds). Inside each outer training set the
elimination path is chosen with an inner genus-grouped CV and **fold-averaged**
macro AUC (never pooled across inner folds). Two variants:
  morpho     : the 9 ratio traits only
  morpho+tree: the same 9 traits + 25 PCoA axes fitted on the outer training
               species; axes are always kept, only traits are eliminated.

Output (checkpointed after every task):
  outputs/e16_nested_elimination.csv      seed, fold, task, variant, feature, rank, selected
  outputs/e16_nested_elimination_auc.csv  outer-test AUC of the selected set vs all 9 traits
Rank 1 = dropped first (least important), rank 9 = last survivor (most important).
"""
import time

from common import *
from common import _data
from phylo_axes import pcoa_fit_project, D_ALL
from e06_model_selection import auc_cols
from sklearn.linear_model import LogisticRegression
from sklearn.multiclass import OneVsRestClassifier

TASKS_E16 = ("diet", "foraging", "nesting", "habitat")
VARIANTS = ("morpho", "morpho+tree")
TOL = 0.01  # smallest set within TOL of the best inner AUC
LR = lambda: make_pipeline(OneVsRestClassifier(
    LogisticRegression(C=1.0, class_weight="balanced", max_iter=5000)))

CK = OUT / "e16_nested_elimination.csv"
CK_AUC = OUT / "e16_nested_elimination_auc.csv"


def inner_auc(Xtr, y, splits, inner_axes=None):
    """Macro AUC averaged inside each inner test fold (not pooled)."""
    P = np.zeros(y.shape)
    fold = np.full(len(y), -1)
    for k, (tr, te) in enumerate(splits):
        Ftr, Fte = Xtr.iloc[tr], Xtr.iloc[te]
        if inner_axes is not None:
            Ftr = pd.concat([Ftr, inner_axes[k][0]], axis=1)
            Fte = pd.concat([Fte, inner_axes[k][1]], axis=1)
        P[te] = LR().fit(Ftr, y[tr]).predict_proba(Fte)
        fold[te] = k
    vals = [auc_cols(y[fold == k], P[fold == k]) for k in np.unique(fold)]
    return float(np.nanmean(vals))


def elimination_path(Xtr, y, splits, traits, inner_axes=None):
    """Backward elimination on training species. Returns [(kept traits, inner AUC)]."""
    feats = list(traits)
    path = [(feats, inner_auc(Xtr, y, splits, inner_axes))]
    while len(feats) > 1:
        trial = {f: inner_auc(Xtr.drop(columns=[f]), y, splits, inner_axes) for f in feats}
        drop = max(trial, key=trial.get)  # removal that hurts least (or helps most)
        feats = [g for g in feats if g != drop]
        path.append((feats, trial[drop]))
    return path


def run_task(task):
    """Backward elimination nested in the outer genus CV, for one task.

        In each outer fold, traits are removed one by one using an inner genus CV on the
        training species only; the best subset is then scored once on the outer test fold
        and compared with all 9 traits. Done without and with the 25 train-only tree axes.
    """
    Xm, Y, _ = make_dataset(task, "ratio")
    sp = Y.index
    y = Y.to_numpy()
    traits = list(Xm.columns)
    D2 = D_ALL.loc[sp, sp].to_numpy() ** 2
    rows, ext = [], []

    cols = [f"phy_{i+1}" for i in range(25)]
    for seed in SEEDS:
        for fold, (tr, te) in enumerate(get_cv(Xm, "genus", seed)):
            Xtr, Xte = Xm.iloc[tr], Xm.iloc[te]
            a, b = pcoa_fit_project(D2[np.ix_(tr, tr)], D2[np.ix_(te, tr)], 25)
            axes_tr = pd.DataFrame(a, index=sp[tr], columns=cols)
            axes_te = pd.DataFrame(b, index=sp[te], columns=cols)

            # Inner axes are fitted on each inner training set only (no inner-test species).
            splits = list(get_cv(Xtr, "genus", seed))
            inner_axes = []
            for itr, ite in splits:
                ia, ib = pcoa_fit_project(D2[np.ix_(tr[itr], tr[itr])], D2[np.ix_(tr[ite], tr[itr])], 25)
                inner_axes.append((pd.DataFrame(ia, index=sp[tr[itr]], columns=cols),
                                   pd.DataFrame(ib, index=sp[tr[ite]], columns=cols)))

            for variant in VARIANTS:
                with_tree = variant == "morpho+tree"
                path = elimination_path(Xtr, y[tr], splits, traits,
                                        inner_axes if with_tree else None)
                inner = [a for _, a in path]
                k_sel = min(len(f) for (f, _), a in zip(path, inner)
                            if a >= np.nanmax(inner) - TOL)
                selected = set(path[len(path) - k_sel][0])

                order = ([(set(path[i][0]) - set(path[i + 1][0])).pop()
                          for i in range(len(path) - 1)] + path[-1][0])
                for rank, feat in enumerate(order, start=1):
                    rows.append(dict(seed=seed, fold=fold, task=task, variant=variant,
                                     feature=feat, rank=rank, selected=feat in selected))

                # outer-test AUC: chosen set vs all nine traits
                Ftr_pred, Fte_pred = Xtr, Xte
                if with_tree:
                    Ftr_pred = pd.concat([Xtr, axes_tr], axis=1)
                    Fte_pred = pd.concat([Xte, axes_te], axis=1)
                cols_sel = list(selected) + (cols if with_tree else [])
                auc_sel = auc_cols(y[te], LR().fit(Ftr_pred[cols_sel], y[tr])
                                   .predict_proba(Fte_pred[cols_sel]))
                cols_all = traits + (cols if with_tree else [])
                auc_all = auc_cols(y[te], LR().fit(Ftr_pred[cols_all], y[tr])
                                   .predict_proba(Fte_pred[cols_all]))
                ext.append(dict(seed=seed, fold=fold, task=task, variant=variant,
                                n_selected=len(selected), auc_selected=auc_sel, auc_all9=auc_all))
        print(f"  {task} seed {seed} done", flush=True)
    return rows, ext


def save(rows, ext):
    """Append results to the checkpoint CSVs, so an interrupted run can resume."""
    old = pd.read_csv(CK).to_dict("records") if CK.exists() else []
    old_ext = pd.read_csv(CK_AUC).to_dict("records") if CK_AUC.exists() else []
    pd.DataFrame(old + rows).to_csv(CK, index=False)
    pd.DataFrame(old_ext + ext).to_csv(CK_AUC, index=False)


def summarize(df, ext):
    """Mean elimination rank, top-3 share and selection rate per trait, and selected-subset vs all-traits AUC."""
    pd.set_option("display.width", 220)
    df = df.assign(top3=df["rank"] >= df.groupby(["task", "variant"])["rank"].transform("max") - 2)
    (df.groupby(["variant", "feature", "task"])
       .agg(mean_rank=("rank", "mean"), top3=("top3", "mean"), selected=("selected", "mean"))
       .reset_index().to_csv(OUT / "e16_nested_elimination_summary.csv", index=False))
    print("\n=== Mean elimination rank (9 = most important) ===")
    print(df.groupby(["variant", "feature", "task"])["rank"].mean().unstack("task").round(2).to_string())
    print("\n=== Share of folds in the top 3 ===")
    print((df.groupby(["variant", "feature", "task"]).top3.mean()
             .unstack("task")).round(2).to_string())
    print("\n=== Share of folds in the selected set ===")
    print((df.groupby(["variant", "feature", "task"]).selected.mean()
             .unstack("task")).round(2).to_string())
    print("\n=== Outer-test AUC: selected set vs all 9 traits ===")
    t = ext.groupby(["variant", "task"])[["auc_selected", "auc_all9"]].mean()
    t["delta"] = t.auc_selected - t.auc_all9
    t.round(4).to_csv(OUT / "e16_nested_elimination_auc_summary.csv")
    print(t.round(3).to_string())
    return t


if __name__ == "__main__":
    start_log("e16.log", "a")
    existing = pd.read_csv(CK) if CK.exists() else pd.DataFrame()
    done = set(existing.task.unique()) if len(existing) else set()
    for task in TASKS_E16:
        if task in done:
            print(task, "already done, skipping", flush=True)
            continue
        t0 = time.time()
        rows, ext = run_task(task)
        save(rows, ext)
        print(task, f"saved in {time.time()-t0:.0f}s", flush=True)

    df = pd.read_csv(CK)
    ext = pd.read_csv(CK_AUC)
    summarize(df, ext)
