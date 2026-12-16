"""Exp 3: which traits matter? Drop-one-trait ablation (logreg, ratio features, genus CV, 3 seeds),
plus per-label AUC of the best morphology model vs the tree, to see which labels morphology predicts."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # parent folder holds the shared modules
from common import *
from sklearn.linear_model import LogisticRegression
from sklearn.multiclass import OneVsRestClassifier

LR = lambda: make_pipeline(OneVsRestClassifier(LogisticRegression(C=1.0, class_weight="balanced", max_iter=5000)))


def auc_genus(X, Y):
    return np.mean([scores(Y, oof(X, Y, LR, "genus", s))["macro_auc"] for s in SEEDS])


if __name__ == "__main__":
    rows = []
    for task in TASKS:
        X, Y, _ = make_dataset(task, "ratio")
        full = auc_genus(X, Y)
        for col in X.columns:
            rows.append(dict(task=task, dropped=col, delta_auc=auc_genus(X.drop(columns=col), Y) - full))
        print(task, round(full, 3), flush=True)
    imp = pd.DataFrame(rows).pivot(index="dropped", columns="task", values="delta_auc")
    imp["mean"] = imp.mean(axis=1)
    pd.set_option("display.width", 200)
    print("\n=== Drop-one-trait: change in macro AUC (negative = trait was useful) ===")
    print(imp.sort_values("mean").round(3))
    imp.to_csv(OUT / "exp3_dropone.csv")

    # per-label AUC: morphology vs tree vs both (genus CV, seed-averaged)
    from sklearn.metrics import roc_auc_score
    lab = []
    for task in TASKS:
        for feats in ["ratio", "phylo", "ratio+phylo"]:
            X, Y, _ = make_dataset(task, feats)
            P = np.mean([oof(X, Y, LR, "genus", s) for s in SEEDS], axis=0)
            for j, c in enumerate(Y.columns):
                lab.append(dict(task=task, label=c, n=int(Y[c].sum()), features=feats,
                                auc=roc_auc_score(Y[c], P[:, j])))
    lab = pd.DataFrame(lab).pivot_table(index=["task", "label", "n"], columns="features", values="auc")
    print("\n=== Per-label AUC, genus CV (logreg) ===")
    print(lab.round(3))
    lab.to_csv(OUT / "exp3_labels.csv")
