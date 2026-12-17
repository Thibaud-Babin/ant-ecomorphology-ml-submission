"""Cross-validated evaluation of the models in ``models.py``.

Out-of-fold probabilities are produced with random or genus-held-out folds
(``prepare.get_cv``); ranking metrics (AUC, average precision) are computed inside
each test fold and averaged. Run ``python src/evaluate.py`` to write
``results/overall_scores.csv`` and per-label scores and confusion matrices.
"""
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.metrics import (accuracy_score, average_precision_score, confusion_matrix,
                             f1_score, multilabel_confusion_matrix,
                             precision_recall_fscore_support, roc_auc_score)

try:
    from .models import build, ACTIVE, GRID_N_JOBS
    from .prepare import CONFIG, ROOT, TASKS, get_cv, make_dataset
except ImportError:  # scripts run with src/ on sys.path
    from models import build, ACTIVE, GRID_N_JOBS
    from prepare import CONFIG, ROOT, TASKS, get_cv, make_dataset

THRESHOLD = 0.5
OUT = ROOT / "results"


def oof_proba(X, Y, model, scheme, seed, **pipe_kw):
    """Out-of-fold probabilities: each species is predicted by a model that never saw it.

    Parameters
    ----------
    X : pandas.DataFrame
        Species x features.
    Y : pandas.DataFrame
        Species x labels (0/1).
    model : str
        Name of a model registered in ``models.py``.
    scheme : {"genus", "random"}
        Cross-validation scheme (see ``prepare.get_cv``).
    seed : int
        Fold assignment to use.
    **pipe_kw
        Passed to ``models.build`` (e.g. preprocessing options).

    Returns
    -------
    P : numpy.ndarray
        Species x labels predicted probabilities.
    fold : numpy.ndarray
        Test-fold index of each species, so ranking metrics can be computed within folds
        instead of on pooled predictions.
    """
    P = np.zeros(Y.shape)
    fold = np.full(len(Y), -1)
    n_jobs = GRID_N_JOBS if model == "rf" else 1
    for k, (tr, te) in enumerate(get_cv(X, scheme, seed)):
        pipe = build(model, n_jobs=n_jobs, **pipe_kw).fit(X.iloc[tr], Y.iloc[tr].to_numpy())
        P[te] = pipe.predict_proba(X.iloc[te])
        fold[te] = k
    return P, fold


def _foldwise(metric, y, p, fold):
    """Mean of a ranking metric over test folds where both classes are present.

    Genus-held-out folds have very different label prevalence, so pooling their
    probabilities mixes different scales and biases AUC/AP (the dummy falls below
    0.5). Averaging within folds keeps each fold's ranking on its own scale.
    """
    vals = [metric(y[fold == k], p[fold == k]) for k in np.unique(fold)
            if 0 < y[fold == k].sum() < (fold == k).sum()]
    return float(np.mean(vals)) if vals else np.nan


def per_label_scores(Y, P, fold):
    """Per-label metrics of out-of-fold probabilities.

        Threshold metrics (precision, recall, F1, accuracy) use P >= 0.5; AUC and average
        precision are computed within each test fold and averaged (see ``_foldwise``).

        Parameters
        ----------
        Y : DataFrame (species x labels), 0/1 targets.
        P : ndarray, same shape, predicted probabilities.
        fold : ndarray, test-fold index of each species.
    """
    y = Y.to_numpy()
    pred = (P >= THRESHOLD).astype(int)
    prec, rec, f1, support = precision_recall_fscore_support(y, pred, zero_division=0)
    df = pd.DataFrame({"precision": prec, "recall": rec, "f1": f1, "n_pos": support,
                       "prevalence": y.mean(axis=0),
                       "accuracy": (y == pred).mean(axis=0)}, index=Y.columns)
    df["auc"] = [_foldwise(roc_auc_score, y[:, j], P[:, j], fold) for j in range(y.shape[1])]
    df["ap"] = [_foldwise(average_precision_score, y[:, j], P[:, j], fold) for j in range(y.shape[1])]
    return df


def overall_scores(Y, P, fold):
    """Summary metrics over all labels of one task.

        Returns accuracy-type scores, macro/micro/samples F1 at threshold 0.5, and the
        macro AUC / average precision computed fold by fold.
    """
    y = Y.to_numpy()
    pred = (P >= THRESHOLD).astype(int)
    aucs = [_foldwise(roc_auc_score, y[:, j], P[:, j], fold) for j in range(y.shape[1])]
    aps = [_foldwise(average_precision_score, y[:, j], P[:, j], fold) for j in range(y.shape[1])]
    aucs = [a for a in aucs if not np.isnan(a)]
    aps = [a for a in aps if not np.isnan(a)]
    return {
        "mean_label_accuracy": (y == pred).mean(),
        "subset_accuracy": accuracy_score(y, pred),
        "macro_f1": f1_score(y, pred, average="macro", zero_division=0),
        "micro_f1": f1_score(y, pred, average="micro", zero_division=0),
        "samples_f1": f1_score(y, pred, average="samples", zero_division=0),
        "macro_auc": float(np.mean(aucs)) if aucs else np.nan,
        "macro_ap": float(np.mean(aps)) if aps else np.nan,
    }

def global_summary(overall, baseline="dummy", exclude_tasks=(), metrics=None):
    """One row per (scheme, model): equal-weight mean over tasks, plus skill vs a baseline.

    skill = (score_model - score_baseline) / (1 - score_baseline): the share of the gap to a
    perfect score that the model closes. Seed SD is the spread over seeds of the global score
    (fold randomness only, not sampling uncertainty).

    Parameters
    ----------
    overall : pandas.DataFrame
        Per-run scores as produced by ``run`` (one row per scheme, model, task and seed).
    baseline : str, default "dummy"
        Model used as reference for the skill score.
    exclude_tasks : sequence of str, default ()
        Tasks left out of the mean.
    metrics : list of str, optional
        Metrics to summarise; defaults to F1 (macro, micro, samples), macro AUC and macro AP.

    Returns
    -------
    pandas.DataFrame
        Mean score and skill per metric, indexed by (scheme, model).
    """
    m = list(metrics or ["macro_f1", "micro_f1", "samples_f1", "macro_auc", "macro_ap"])
    d = overall[~overall.task.isin(exclude_tasks)]
    per_task = d.groupby(["scheme", "model", "task"])[m].mean()
    g = per_task.groupby(["scheme", "model"]).mean()
    base = g.xs(baseline, level="model")
    out = g.copy()
    for c in m:
        out[f"{c}_skill"] = [(v - base.loc[s, c]) / (1 - base.loc[s, c])
                             for (s, _), v in g[c].items()]
    seed_sd = (d.groupby(["scheme", "model", "seed"])[m].mean()
                 .groupby(["scheme", "model"]).std().add_suffix("_seed_sd"))
    return out.join(seed_sd).round(3)

def run(tasks=TASKS, features="ratio", models=None,
        schemes=("random", "genus"), seeds=CONFIG["seeds"], species=None, **pipe_kw):
    """Cross-validate models on tasks and collect their scores.

        Parameters
        ----------
        tasks : iterable of str
            Ecological categories ('diet', 'foraging', 'habitat', 'nesting').
        features : str
            Feature set passed to ``prepare.make_dataset`` (e.g. 'ratio', 'ratio+phylo').
        models : list of str, optional
            Names from ``models.MODELS``; defaults to the active models.
        schemes : tuple of str
            'random' and/or 'genus' (whole genera held out).
        seeds : iterable of int
            Fold seeds.
        species : index, optional
            Restrict the analysis to these species.
        **pipe_kw
            Extra options for ``prepare.make_pipeline``.

        Returns
        -------
        overall, per_label, confusion : DataFrame
            One row per (task, model, scheme, seed), per label, and per label 2x2 matrix.
        multiclass : list of dict
            Full confusion matrices for single-label tasks.
    """
    models = models or ACTIVE
    print("models:", models)
    overall, labels, cms, multiclass = [], [], [], []
    for task in tasks:
        X, Y, _ = make_dataset(task, features)
        if species is not None:
            keep = X.index.intersection(species)
            X, Y = X.loc[keep], Y.loc[keep]
        single_label = Y.sum(axis=1).max() == 1
        print(f"{task}: {Y.shape[0]} species, {Y.shape[1]} labels, "
              f"{'single-label (multiclass)' if single_label else 'multilabel'}")
        for model in models:
            for scheme in schemes:
                for seed in seeds:
                    P, fold = oof_proba(X, Y, model, scheme, seed, **pipe_kw)
                    key = dict(task=task, features=features, model=model, scheme=scheme, seed=seed)
                    overall.append({**key, **overall_scores(Y, P, fold)})
                    labels.append(per_label_scores(Y, P, fold)
                                  .assign(**key).rename_axis("label").reset_index())
                    # one 2x2 matrix per label: [[tn, fp], [fn, tp]]
                    mcm = multilabel_confusion_matrix(Y.to_numpy(), (P >= THRESHOLD).astype(int))
                    for lab, m in zip(Y.columns, mcm):
                        cms.append({**key, "label": lab, "tn": m[0, 0], "fp": m[0, 1],
                                    "fn": m[1, 0], "tp": m[1, 1]})
                    if single_label:
                        cm = confusion_matrix(Y.to_numpy().argmax(1), P.argmax(1),
                                              labels=range(Y.shape[1]))
                        multiclass.append({**key, "classes": list(Y.columns), "cm": cm})
    return (pd.DataFrame(overall), pd.concat(labels, ignore_index=True),
            pd.DataFrame(cms), multiclass)


def plot_confusion(cms, task, model="lda", scheme="genus"):
    """Grid of 2x2 confusion matrices (one per label), averaged over seeds, saved as PNG.

    Parameters
    ----------
    cms : pandas.DataFrame
        Per-label confusion counts (tn, fp, fn, tp) as produced by ``run``.
    task : str
        Ecological category to plot.
    model : str, default "lda"
        Registered model name.
    scheme : {"genus", "random"}, default "genus"
        Cross-validation scheme.
    """
    d = cms[(cms.task == task) & (cms.model == model) & (cms.scheme == scheme)]
    d = d.groupby("label")[["tn", "fp", "fn", "tp"]].mean()
    n = len(d)
    fig, axes = plt.subplots(1, n, figsize=(2.6 * n, 2.8), squeeze=False)
    for ax, (lab, r) in zip(axes[0], d.iterrows()):
        m = np.array([[r.tn, r.fp], [r.fn, r.tp]])
        ax.imshow(m, cmap="Blues")
        for i in range(2):
            for j in range(2):
                ax.text(j, i, f"{m[i, j]:.0f}", ha="center", va="center")
        ax.set_xticks([0, 1], ["pred 0", "pred 1"])
        ax.set_yticks([0, 1], ["true 0", "true 1"])
        ax.set_title(lab)
    fig.suptitle(f"{task} | {model} | {scheme} folds (mean over seeds)")
    fig.tight_layout()
    fig.savefig(OUT / f"confusion_{task}_{model}_{scheme}.png", dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    OUT.mkdir(exist_ok=True)
    overall, labels, cms, multiclass = run()
    overall.to_csv(OUT / "overall_scores.csv", index=False)
    glob = global_summary(overall)
    glob.to_csv(OUT / "global_scores.csv")
    print("\n=== Global (equal-weight mean over tasks) ===")
    print(glob)
    print("\n=== Global without habitat ===")
    print(global_summary(overall, exclude_tasks=("habitat",)))
    labels.to_csv(OUT / "label_scores.csv", index=False)
    cms.to_csv(OUT / "confusion_matrices.csv", index=False)

    pd.set_option("display.width", 200)
    metrics = ["mean_label_accuracy", "subset_accuracy", "macro_f1", "micro_f1", "samples_f1", "macro_auc", "macro_ap"]
    summ = overall.groupby(["task", "scheme", "model"])[metrics].mean().round(3)
    print("\n=== Overall (mean over seeds) ===")
    print(summ)


    print("\n=== Model minus dummy ===")
    wide = summ.unstack("model")
    for mod in [c for c in wide["macro_f1"].columns if c != "dummy"]:
        print(f"\n-- {mod} --")
        print(pd.concat({m: wide[m][mod] - wide[m]["dummy"] for m in metrics}, axis=1).round(3))

    print("\n=== Per label, genus folds ===")
    pl = (labels[labels.scheme == "genus"]
          .groupby(["task", "label", "model"])[["n_pos", "prevalence", "accuracy", "f1", "auc", "ap"]]
          .mean().round(3))
    print(pl)

    for task in TASKS:
        for model in [m for m in ACTIVE if m != "dummy"]:
            for scheme in ("random", "genus"):
                plot_confusion(cms, task, model, scheme)
    print(f"\nSaved to {OUT.relative_to(ROOT)}")