import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # parent folder holds the shared modules
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from scipy.spatial import ConvexHull
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis

from prepare import ROOT, get_cv, make_dataset, make_pipeline


def _single_label_classes(Y, mode="single", min_count=10):
    """One class per species: species with exactly one label (or label combinations)."""
    if mode == "single":
        keep = Y.sum(axis=1) == 1
        return keep, Y.idxmax(axis=1)[keep]
    cls = Y.apply(lambda r: "+".join(Y.columns[r.to_numpy() == 1]), axis=1)
    big = cls.value_counts()[lambda s: s >= min_count].index
    keep = cls.isin(big)
    return keep, cls[keep]

def plot_lda_train_test(task, features="raw", scheme="genus", seed=0, fold=0,
                        shrinkage="auto", hulls=True, show=True):
    X, Y, _ = make_dataset(task, features)
    keep, cls = _single_label_classes(Y, "single", 10)   # one class per species
    X = X[keep]
    classes = sorted(cls.unique())

    tr, te = get_cv(X, scheme, seed)[fold]
    assert cls.iloc[tr].nunique() >= 3, (
        f"Only {cls.iloc[tr].nunique()} classes in the training part of fold {fold}: "
        "need >= 3 for 2 axes. Try another fold or seed.")

    # fit everything (imputer, scaler, LDA) on training species only
    lda = LinearDiscriminantAnalysis(solver="eigen", shrinkage=shrinkage)
    pipe = make_pipeline(lda, impute="median", scale=True).fit(X.iloc[tr], cls.iloc[tr])
    model = pipe.named_steps["model"]
    Z = np.asarray(model.transform(pipe[:-1].transform(X)))[:, :2]   # project train AND test
    evr = model.explained_variance_ratio_

    pred = pipe.predict(X.iloc[te])
    wrong = pred != cls.iloc[te].to_numpy()
    acc = 1 - wrong.mean()

    fig, ax = plt.subplots(figsize=(7.5, 6))
    colors = dict(zip(classes, plt.cm.tab10(np.arange(len(classes)))))
    for c in classes:
        col = colors[c]
        m_tr = (cls.iloc[tr] == c).to_numpy()
        m_te = (cls.iloc[te] == c).to_numpy()
        ptr, pte = Z[tr][m_tr], Z[te][m_te]
        if hulls and len(ptr) >= 3:
            try:
                h = ConvexHull(ptr)
                ax.fill(ptr[h.vertices, 0], ptr[h.vertices, 1], color=col, alpha=0.10)
            except Exception:
                pass                                       # collinear points: skip
        ax.scatter(ptr[:, 0], ptr[:, 1], s=20, color=col, alpha=0.35)
        ax.scatter(pte[:, 0], pte[:, 1], s=90, color=col, marker="X",
                   edgecolor="k", linewidth=1.0)
    ax.scatter(Z[te][wrong, 0], Z[te][wrong, 1], s=260, facecolors="none",
               edgecolors="red", linewidth=1.5)

    handles = [Line2D([], [], marker="o", ls="", color=colors[c], label=c) for c in classes]
    handles += [Line2D([], [], marker="o", ls="", color="grey", alpha=0.5, label="train"),
                Line2D([], [], marker="X", ls="", color="grey", mec="k", ms=9, label="test"),
                Line2D([], [], marker="o", ls="", mfc="none", mec="red", ms=12, label="test, misclassified")]
    ax.legend(handles=handles, fontsize=8, loc="best")
    ax.set_xlabel(f"Linear discriminant 1 ({evr[0]:.1%})")
    ax.set_ylabel(f"Linear discriminant 2 ({evr[1]:.1%})")
    ax.set_title(f"{task} | {features} | {scheme} fold {fold} (seed {seed})\n"
                 f"train n={len(tr)}, test n={len(te)}, test accuracy {acc:.2f}")
    fig.tight_layout()
    out = ROOT / "results" / f"lda_split_{task}_{features}_{scheme}_f{fold}.png"
    out.parent.mkdir(exist_ok=True)
    fig.savefig(out, dpi=150)
    if show:
        plt.show()
    plt.close(fig)


if __name__ == "__main__":
    plot_lda_train_test("nesting", "raw", scheme="genus", fold=0)
    # all 5 folds, saved without showing:
    # for f in range(5):
    #     plot_lda_train_test("nesting", "raw", scheme="genus", fold=f, show=False)