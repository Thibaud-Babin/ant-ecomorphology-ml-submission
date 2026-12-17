"""Generalization decay across evolutionary distance (error-vs-distance curves).

Under the existing random and genus CV folds, tag every out-of-fold test species
with its patristic distance to the nearest training species, pool observations
over schemes/seeds, and report per-distance-bin macro-AUC/AP for each feature
representation. Phylogeny should decay toward chance as distance grows;
convergent morphology should plateau above it.

Self-contained: no changes to prepare/evaluate. Models: the registered ACTIVE set
from models.py (dummy/logreg/lda/rf/svm/knn). tune=False.
Every distance bin is scored on a FIXED label set (labels with both classes
present in all bins), so the curve measures one constant task instead of silently
dropping rare labels in far bins. Bins are annotated with n and %random-CV.

Outputs: results/decay/{a2_observations.csv, a2_scores.csv, a2_label_sets.csv,
macro_auc_curves.png}
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # parent folder holds the shared modules
import os
import time

for _var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_var, "1")

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.metrics import average_precision_score, roc_auc_score

from models import ACTIVE, build
from prepare import CONFIG, ROOT, TASKS, _data, get_cv, make_dataset

OUT = ROOT / "results" / "decay"
SCHEMES = ("random", "genus")
SEEDS = CONFIG["seeds"]
FEATURES = ("ratio", "phylo:20", "ratio+phylo:20")
N_JOBS = int(os.environ.get("ANT_SWEEP_N_JOBS", min(14, max(1, (os.cpu_count() or 2) - 2))))
BINS = (0, 20, 40, 60, 80, 100, 200)
MIN_BIN_N = 30


def make_model(name):
    return build(name, tune=False)


MODELS = tuple(ACTIVE)


def _macro_ranking(y, P, cols=None):
    """Macro-AUC/AP over a FIXED label set (cols); skips labels single-class in-bin.

    `cols` fixes which labels the task is scored on, so every distance bin measures
    the same task. Without it, rare labels silently drop out of far bins and the
    curve compares different tasks at different distances.
    """
    idx = range(y.shape[1]) if cols is None else cols
    aucs, aps = [], []
    for j in idx:
        if 0 < y[:, j].sum() < len(y):
            aucs.append(roc_auc_score(y[:, j], P[:, j]))
            aps.append(average_precision_score(y[:, j], P[:, j]))
    return (float(np.mean(aucs)) if aucs else np.nan,
            float(np.mean(aps)) if aps else np.nan, len(aucs))


def fixed_label_set(y, bin_masks):
    """Labels with both classes present in EVERY bin -> constant task across bins."""
    keep = []
    for j in range(y.shape[1]):
        if all(0 < y[m, j].sum() < m.sum() for m in bin_masks if m.sum() > 0):
            keep.append(j)
    return keep


# --------------------------------------------------------------------------------------
# OOF predictions tagged with nearest-train distance
# --------------------------------------------------------------------------------------
def _a2_run(task, feat, model, scheme, seed):
    X, Y, _ = make_dataset(task, feat)
    D = _data()["phy_dist"]
    y = Y.to_numpy()
    rows = []
    for tr, te in get_cv(X, scheme, seed):
        est = make_model(model).fit(X.iloc[tr], y[tr])
        P = est.predict_proba(X.iloc[te])
        nn = D.loc[X.index[te], X.index[tr]].to_numpy().min(axis=1)
        for i, sp_i in enumerate(te):
            rows.append(dict(task=task, features=feat, model=model, scheme=scheme,
                             seed=seed, species=X.index[sp_i], nn_dist=float(nn[i])))
            for j, lab in enumerate(Y.columns):
                rows[-1][f"y_{lab}"] = int(y[sp_i, j])
                rows[-1][f"p_{lab}"] = float(P[i, j])
    return rows


def run_a2():
    jobs = [(t, f, m, s, sd) for t in TASKS for f in FEATURES for m in MODELS
            for s in SCHEMES for sd in SEEDS]
    print(f"Decay experiment: {len(jobs)} OOF runs", flush=True)
    t0 = time.perf_counter()
    nested = Parallel(n_jobs=N_JOBS)(delayed(_a2_run)(*j) for j in jobs)
    obs = pd.DataFrame([r for chunk in nested for r in chunk])
    obs.to_csv(OUT / "a2_observations.csv", index=False)
    print(f"OOF fits done in {time.perf_counter() - t0:.0f}s", flush=True)

    labels = {t: list(make_dataset(t, "ratio")[1].columns) for t in TASKS}
    rows, label_rows = [], []
    for (task, feat, model), d in obs.groupby(["task", "features", "model"]):
        labs = labels[task]
        y = d[[f"y_{l}" for l in labs]].to_numpy()
        P = d[[f"p_{l}" for l in labs]].to_numpy()
        masks = [((d.nn_dist >= lo) & (d.nn_dist < hi)).to_numpy()
                 for lo, hi in zip(BINS[:-1], BINS[1:])]
        # Fix the label set so every bin scores the SAME task (see fixed_label_set).
        keep = fixed_label_set(y, masks)
        dropped = [labs[j] for j in range(len(labs)) if j not in keep]
        label_rows.append(dict(task=task, features=feat, model=model,
                               n_labels_total=len(labs), n_labels_scored=len(keep),
                               scored=";".join(labs[j] for j in keep),
                               dropped=";".join(dropped)))
        for (lo, hi), m in zip(zip(BINS[:-1], BINS[1:]), masks):
            if m.sum() == 0:
                continue
            auc, ap, nlab = _macro_ranking(y[m], P[m], cols=keep)
            n_random = int((m & (d.scheme == "random").to_numpy()).sum())
            rows.append(dict(task=task, features=feat, model=model, bin=f"{lo}-{hi}",
                             bin_lo=lo, n=int(m.sum()), n_labels=nlab,
                             n_labels_fixed=len(keep), pct_random=100.0 * n_random / m.sum(),
                             macro_auc=auc, macro_ap=ap,
                             enough=m.sum() >= MIN_BIN_N))
    scores = pd.DataFrame(rows)
    scores.to_csv(OUT / "a2_scores.csv", index=False)
    pd.DataFrame(label_rows).to_csv(OUT / "a2_label_sets.csv", index=False)
    return obs, scores


def plot_a2(scores):
    """4 tasks (rows) x 3 feature sets (cols); each panel compares models."""
    model_styles = {"logreg": "-", "svm": "--", "rf": ":",
                    "lda": "-.", "knn": (0, (3, 1, 1, 1))}
    model_colors = {"logreg": "#1f77b4", "svm": "#d62728", "rf": "#2ca02c",
                    "lda": "#9467bd", "knn": "#8c564b"}
    fig, axes = plt.subplots(len(TASKS), len(FEATURES),
                             figsize=(15, 14), sharex=True, sharey=True)
    for r, task in enumerate(TASKS):
        for c, feat in enumerate(FEATURES):
            ax = axes[r, c]
            for model, ls in model_styles.items():
                d = scores[(scores.task == task) & (scores.features == feat)
                           & (scores.model == model) & scores.enough]
                if d.empty:
                    continue
                ax.plot(d.bin_lo + 10, d.macro_auc, linestyle=ls,
                        color=model_colors[model], lw=1.8, alpha=0.9, label=model)
            ax.axhline(0.5, color="gray", ls="--", lw=1)
            ref = scores[(scores.task == task) & (scores.features == feat)
                         & (scores.model == "logreg")]
            nfix = int(ref.n_labels_fixed.iloc[0]) if not ref.empty else 0
            ax.set_title(f"{task} | {feat}  ({nfix} fixed labels)", fontsize=11)
            ax.grid(alpha=0.3)
            ax.set_ylim(0.4, 0.9)
            # Annotate each bin: n rows and % random-CV (scheme mix), so composition
            # shifts are visible rather than mistaken for biology.
            for _, b in ref.iterrows():
                ax.annotate(f"n={int(b.n)}\n{b.pct_random:.0f}%r",
                            (b.bin_lo + 10, 0.415), ha="center", va="bottom",
                            fontsize=6.5, color="#555555")
            if c == 0:
                ax.set_ylabel("macro-AUC")
            if r == len(TASKS) - 1:
                ax.set_xlabel("distance to nearest training species (Myr)")
    handles, labs = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labs, loc="lower center", ncol=5, fontsize=10,
               bbox_to_anchor=(0.5, -0.01))
    fig.suptitle("Generalization decay vs evolutionary distance — fixed label set per task "
                 "(tune=False; bin annotations: n rows, %random-CV)", y=0.995)
    fig.tight_layout(rect=(0, 0.02, 1, 0.98))
    fig.savefig(OUT / "macro_auc_curves.png", dpi=150, bbox_inches="tight")
    plt.close(fig)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    pd.set_option("display.width", 220)
    obs, a2 = run_a2()
    plot_a2(a2)
    ls = pd.read_csv(OUT / "a2_label_sets.csv")
    print("\n== Fixed label sets (labels scored in EVERY bin) ==", flush=True)
    print(ls[ls.model == "logreg"][["task", "n_labels_total", "n_labels_scored",
                                    "scored", "dropped"]].to_string(index=False), flush=True)
    print("\n== macro-AUC by distance bin (logreg; enough=True bins) ==", flush=True)
    print(a2[(a2.model == "logreg") & a2.enough]
          .pivot_table(index=["task", "bin_lo"], columns="features", values="macro_auc")
          .round(3).to_string(), flush=True)
    print(f"\nSaved to {OUT.relative_to(ROOT)}", flush=True)


if __name__ == "__main__":
    main()
