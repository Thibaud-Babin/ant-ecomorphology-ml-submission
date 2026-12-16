import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # parent folder holds the shared modules
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score, roc_curve

from evaluate import oof_proba          # out-of-fold predictions
from models import build
from prepare import ROOT, get_cv, make_dataset

OUT = ROOT / "results"


# ---------- 1. Coefficients, with stability across folds ----------
def coef_by_fold(X, Y, scheme="genus", seed=0, model="lda"):
    """OvR LDA coefficients (per SD of each trait) refitted on every training fold."""
    rows = {}
    for k, (tr, _) in enumerate(get_cv(X, scheme, seed)):
        pipe = build(model).fit(X.iloc[tr], Y.iloc[tr].to_numpy())
        names = pipe[:-1].get_feature_names_out()
        for lab, est in zip(Y.columns, pipe.named_steps["model"].estimators_):
            rows[(k, lab)] = pd.Series(est.coef_[0], index=names)
    df = pd.DataFrame(rows).T
    df.index.names = ["fold", "label"]
    return df


def plot_coefficients(task, features="ratio", scheme="genus", seed=0, min_consistency=0.8):
    X, Y, _ = make_dataset(task, features)
    C = coef_by_fold(X, Y, scheme, seed)
    mean = C.groupby("label").mean()
    consistency = C.apply(np.sign).groupby("label").agg(lambda s: abs(s.mean()))  # 1 = same sign in all folds
    mean = mean.reindex(Y.columns)
    consistency = consistency.reindex(Y.columns)

    lim = np.abs(mean.to_numpy()).max()
    fig, ax = plt.subplots(figsize=(1.0 * mean.shape[1] + 2, 0.6 * len(mean) + 2))
    im = ax.imshow(mean.to_numpy(), cmap="RdBu_r", vmin=-lim, vmax=lim, aspect="auto")
    for i in range(mean.shape[0]):
        for j in range(mean.shape[1]):
            unstable = consistency.iloc[i, j] < min_consistency
            ax.text(j, i, "×" if unstable else f"{mean.iloc[i, j]:.1f}",
                    ha="center", va="center", fontsize=8, color="grey" if unstable else "k")
    ax.set_xticks(range(mean.shape[1]), mean.columns, rotation=60, ha="right")
    ax.set_yticks(range(mean.shape[0]), mean.index)
    fig.colorbar(im, label="coefficient (per SD of trait)")
    ax.set_title(f"{task} | {features} | LDA coefficients, mean over {scheme} folds\n"
                 f"× = sign not consistent in ≥{min_consistency:.0%} of folds")
    fig.tight_layout()
    fig.savefig(OUT / f"lda_coef_{task}_{features}.png", dpi=150)


# ---------- 2. Out-of-fold score distributions ----------
def plot_score_distributions(task, features="ratio", scheme="genus", seed=0):
    X, Y, _ = make_dataset(task, features)
    P, _ = oof_proba(X, Y, "lda", scheme, seed)
    n = Y.shape[1]
    fig, axes = plt.subplots(1, n, figsize=(3.2 * n, 3), squeeze=False, sharey=False)
    bins = np.linspace(0, 1, 21)
    for j, (ax, lab) in enumerate(zip(axes[0], Y.columns)):
        y = Y[lab].to_numpy()
        ax.hist(P[y == 0, j], bins, alpha=0.6, density=True, label=f"absent (n={(y == 0).sum()})")
        ax.hist(P[y == 1, j], bins, alpha=0.6, density=True, label=f"present (n={(y == 1).sum()})")
        ax.axvline(0.5, color="k", ls="--", lw=0.8)
        ax.set_title(lab); ax.set_xlabel("predicted probability"); ax.legend(fontsize=7)
    fig.suptitle(f"{task} | LDA out-of-fold scores ({scheme} folds)")
    fig.tight_layout()
    fig.savefig(OUT / f"lda_scores_{task}_{scheme}.png", dpi=150)


# ---------- 3. ROC per label ----------
def plot_roc(task, features="ratio", scheme="genus", seed=0):
    X, Y, _ = make_dataset(task, features)
    P, _ = oof_proba(X, Y, "lda", scheme, seed)
    fig, ax = plt.subplots(figsize=(5, 5))
    for j, lab in enumerate(Y.columns):
        y = Y[lab].to_numpy()
        fpr, tpr, _ = roc_curve(y, P[:, j])
        ax.plot(fpr, tpr, label=f"{lab}  AUC={roc_auc_score(y, P[:, j]):.2f}  (n={y.sum()})")
    ax.plot([0, 1], [0, 1], "k--", lw=0.8)
    ax.set_xlabel("false positive rate"); ax.set_ylabel("true positive rate")
    ax.set_title(f"{task} | LDA ROC ({scheme} folds)"); ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(OUT / f"lda_roc_{task}_{scheme}.png", dpi=150)


# ---------- 4. LDA vs dummy, random vs genus ----------
def plot_model_comparison(metric="macro_f1"):
    df = pd.read_csv(OUT / "overall_scores.csv")
    t = df.groupby(["task", "scheme", "model"])[metric].agg(["mean", "std"]).reset_index()
    tasks = list(t.task.unique())
    combos = [(m, s) for m in ("dummy", "lda") for s in ("random", "genus")]
    w = 0.2
    fig, ax = plt.subplots(figsize=(8, 4))
    for i, (m, s) in enumerate(combos):
        d = t[(t.model == m) & (t.scheme == s)].set_index("task").loc[tasks]
        ax.bar(np.arange(len(tasks)) + (i - 1.5) * w, d["mean"], w, yerr=d["std"],
               label=f"{m} | {s}", hatch="//" if s == "genus" else None)
    ax.set_xticks(range(len(tasks)), tasks)
    ax.set_ylabel(metric); ax.legend(fontsize=8)
    ax.set_title("LDA vs dummy; hatched = genus folds, error bars = SD over seeds")
    fig.tight_layout()
    fig.savefig(OUT / f"compare_{metric}.png", dpi=150)


if __name__ == "__main__":
    OUT.mkdir(exist_ok=True)
    for task in ("diet", "nesting", "foraging"):
        plot_coefficients(task)
        plot_score_distributions(task)
        plot_roc(task)
    plot_model_comparison()
    plt.show()