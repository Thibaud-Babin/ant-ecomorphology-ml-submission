"""Corrected resampled t-test (Nadeau & Bengio 2003) on per-fold genus-CV AUCs from exp6.
J = 5 folds x 3 seeds = 15 paired differences; variance inflated by (1/J + n_test/n_train)."""
from common import *
from scipy import stats
from e06_model_selection import auc_cols

R = OUT / "exp6"


def nn5_folds():
    """Per-fold AUC of the 5-nearest-relatives baseline under genus CV, in the same format as e06."""
    rows = []
    for task in TASKS:
        _, Y, _ = make_dataset(task, "ratio")
        y = Y.to_numpy()
        for seed in SEEDS:
            P = oof_phylo_nn(Y, "genus", seed, k=5)
            for fold, (tr, te) in enumerate(get_cv(pd.DataFrame(index=Y.index), "genus", seed)):
                rows.append(dict(model="nn5", features="tree", task=task, seed=seed, fold=fold,
                                 auc=auc_cols(y[te], P[te]), n_test=len(te)))
    return pd.DataFrame(rows)


def corrected_t(d, n_te, n_tr):
    """Nadeau-Bengio corrected paired t-test on per-fold differences ``d``.

        The variance is inflated by n_test / n_train because CV folds share training data.
        Returns the mean difference, the t statistic and the two-sided p-value.
    """
    J = len(d); m = d.mean(); v = d.var(ddof=1)
    t = m / np.sqrt((1 / J + n_te / n_tr) * v)
    return m, t, 2 * stats.t.sf(abs(t), J - 1)


if __name__ == "__main__":
    start_log("results_e06b.log")
    df = pd.concat([pd.read_csv(f) for f in R.glob("*.csv")] + [nn5_folds()])
    df["name"] = df.model + ":" + df.features
    key = ["task", "seed", "fold"]
    W = df.pivot_table(index=key, columns="name", values="auc")
    n_te = df.groupby(key).n_test.first().reindex(W.index)
    n_tot = 340
    print("mean AUC per model (genus CV):")
    t = W.groupby("task").mean().T; t["mean"] = t.mean(1); print(t.sort_values("mean", ascending=False).round(3))
    ref = "logreg:mt25"
    for other in W.columns:
        if other == ref: continue
        print(f"\n{ref} vs {other}")
        for task in list(TASKS) + ["ALL"]:
            sub = W if task == "ALL" else W.xs(task, level="task", drop_level=False)
            if task == "ALL":  # average the 4 tasks per (seed, fold) -> 15 paired values
                d = (sub[ref] - sub[other]).groupby(level=["seed", "fold"]).mean().to_numpy()
                nt = n_te.groupby(level=["seed", "fold"]).mean().mean()
            else:
                d = (sub[ref] - sub[other]).to_numpy(); nt = n_te.xs(task, level="task").mean()
            if np.isnan(d).any(): continue
            m, tt, p = corrected_t(d, nt, n_tot - nt)
            naive_p = stats.ttest_1samp(d, 0).pvalue
            print(f"  {task:9s} diff {m:+.3f}  corrected p = {p:.3f}  (naive p = {naive_p:.3f})")
