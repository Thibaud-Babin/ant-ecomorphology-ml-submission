"""Exp 19: two checks for the report.

1. Random-fold inflation with the same setup as Table 1 (logreg tuned by inner CV, 25 train-only
   tree axes): reads outputs/exp6/ (genus folds) and outputs/exp6_random/ (random folds; run
   `python e06_model_selection.py logreg <m|t25|mt25> random` first) and computes the 5-nearest-
   relatives baseline under both schemes.
2. Holm correction over the family of "does morphology add information beyond relatedness" tests,
   all with morphology shuffled within 20 clades of the tree:
     diet, foraging, habitat  e05 (20 permutations, seed 0)
     nesting                  e08 (200 permutations, seeds 0-2)
     open vs closed habitat   e17 (1000 permutations)
Outputs: outputs/exp19_inflation.csv, outputs/exp19_holm.csv
"""
from common import *
from e06_model_selection import auc_cols

R6, R6r = OUT / "exp6", OUT / "exp6_random"


def nn5(scheme):
    """Fold-averaged AUC per task of the 5-nearest-relatives baseline under the given fold scheme."""
    rows = []
    for task in TASKS:
        _, Y, _ = make_dataset(task, "ratio"); y = Y.to_numpy()
        for seed in SEEDS:
            P = oof_phylo_nn(Y, scheme, seed, k=5)
            for fold, (tr, te) in enumerate(get_cv(pd.DataFrame(index=Y.index), scheme, seed)):
                rows.append(dict(task=task, auc=auc_cols(y[te], P[te])))
    return pd.DataFrame(rows).groupby("task").auc.mean()


def inflation():
    """Random-fold minus genus-fold AUC for morphology, tree, both, and the relatives baseline."""
    rows = []
    for kind, name in (("m", "Morphology"), ("t25", "Tree (25 axes)"), ("mt25", "Morphology + tree")):
        g = pd.read_csv(R6 / f"logreg_{kind}.csv").groupby("task").auc.mean()
        r = pd.read_csv(R6r / f"logreg_{kind}.csv").groupby("task").auc.mean()
        rows.append(dict(features=name, genus=g.mean(), random=r.mean(), **{f"gain_{t}": r[t] - g[t] for t in TASKS}))
    g, r = nn5("genus"), nn5("random")
    rows.append(dict(features="5 nearest relatives", genus=g.mean(), random=r.mean(),
                     **{f"gain_{t}": r[t] - g[t] for t in TASKS}))
    df = pd.DataFrame(rows); df["inflation"] = df.random - df.genus
    return df


def holm():
    """Permutation p-values of the five beyond-relatedness tests and their Holm-adjusted values."""
    p = {}
    obs5 = pd.read_csv(OUT / "exp5.csv").query("scheme == 'genus' and seed == 0 and which == 'both'").set_index("task").auc
    perm5 = pd.read_csv(OUT / "exp5_perm.csv").query("null == 'clade20'")
    for task in ("diet", "foraging", "habitat"):
        v = perm5[perm5.task == task].auc
        p[task] = ((v >= obs5[task]).sum() + 1) / (len(v) + 1)
    e8 = pd.read_csv(OUT / "exp8_perm.csv").query("nc == 20")
    obs8 = e8.groupby("seed").obs.first().mean()
    p["nesting"] = ((e8.auc >= obs8).sum() + 1) / (len(e8) + 1)
    p["open vs closed"] = pd.read_csv(OUT / "exp17_openclosed_summary.csv").query("nc == 20").p.iloc[0]
    df = pd.DataFrame({"p": p}).sort_values("p")
    m = len(df)
    adj = np.maximum.accumulate([min(1, (m - i) * pv) for i, pv in enumerate(df.p)])
    df["p_holm"] = adj
    return df


if __name__ == "__main__":
    start_log("e19.log")
    pd.set_option("display.width", 200)
    h = holm(); h.to_csv(OUT / "exp19_holm.csv")
    print("=== Holm correction (5 tests, morphology shuffled within 20 clades) ===\n", h.round(4))
    inf = inflation(); inf.to_csv(OUT / "exp19_inflation.csv", index=False)
    print("\n=== random-fold inflation, Table 1 setup ===\n", inf.round(3).to_string(index=False))
