"""Per-fold study of the fixed genus-blocked CV folds.

The project uses five genus-blocked folds (69/69/69/68/68 species on the full
343-species pool). Two questions can be asked "one fold at a time":

  A) FOLD DIFFICULTY  -- train on the other four folds, score each held-out fold
     separately instead of pooling all out-of-fold predictions. This shows how
     much a single fold's score depends on *which* genera happened to land in it,
     i.e. how large the fold-to-fold spread is around the CV mean.

  B) TRAINING-SET SIZE -- train on ONE fold only (~69 species) and predict the
     other four (~274). This is the pessimistic end of a learning curve: it
     answers the biologist's "would one genus-sized group be enough to train a
     model?". Training genera are still disjoint from test genera in both
     variants, so there is no relative leakage either way.

Both variants use the same model, features and folds as the main pipeline, so the
numbers are directly comparable with `evaluate.py` (tune=False).

Design notes
------------
* One model (logistic regression, ``class_weight="balanced"``) is used on
  purpose: fold difficulty is a property of the split, not of the estimator, and
  a single model keeps the runtime at a couple of minutes.
* Labels are fitted one at a time so that a rare label which happens to be
  single-class inside a 69-species training fold cannot crash the run; those
  labels fall back to the training prevalence (a constant score, AUC undefined).
* Reference score: the same constant-prevalence predictor ("prior" dummy). Its
  AP equals the label prevalence, so it is the honest chance level for AP.
* Metrics are threshold-free (AUC, AP), for the reasons documented in
  ``docs/phylo_distance_decay.md``: at a fixed 0.5 cut, per-fold F1 differences
  mostly measure calibration.

Run from the repo root::

    python src/exploratory/fold_study.py

Outputs:
    results/folds/per_fold_scores.csv   one row per (variant, task, fold)
    results/folds/per_fold_scores.png   spread of per-fold AUC / AP
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score

ROOT = Path(__file__).resolve().parents[2]  # repository root
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from prepare import CONFIG, TASKS, get_cv, make_dataset, make_pipeline  # noqa: E402

FEATURES = "ratio+phylo"
SEED = 0
OUT = ROOT / "results" / "folds"


def _fit_predict(X_tr: pd.DataFrame, y_tr: np.ndarray, X_te: pd.DataFrame) -> np.ndarray:
    """Per-label probabilities; degenerate labels (single class in train) fall back
    to the training prevalence so a rare fold cannot abort the study."""
    P = np.zeros((len(X_te), y_tr.shape[1]))
    for j in range(y_tr.shape[1]):
        col = y_tr[:, j]
        if col.min() == col.max():
            P[:, j] = float(col.mean())
            continue
        est = LogisticRegression(max_iter=5000, class_weight="balanced")
        pipe = make_pipeline(est, impute="knn", scale=True)
        pipe.fit(X_tr, col)
        p = pipe.predict_proba(X_te)[:, 1]
        P[:, j] = np.nan_to_num(p, nan=float(col.mean()))
    return P


def _score(y: np.ndarray, P: np.ndarray) -> dict:
    """Macro AUC/AP over the labels that are evaluable in this block, plus the
    constant-prevalence reference (AP = prevalence, AUC = 0.5)."""
    aucs, aps, base_aps = [], [], []
    for j in range(y.shape[1]):
        col = y[:, j]
        if col.sum() == 0 or col.sum() == len(col):
            continue
        aucs.append(roc_auc_score(col, P[:, j]))
        aps.append(average_precision_score(col, P[:, j]))
        base_aps.append(float(col.mean()))
    if not aucs:
        return dict(macro_auc=np.nan, macro_ap=np.nan, base_ap=np.nan, n_labels=0)
    return dict(
        macro_auc=float(np.mean(aucs)),
        macro_ap=float(np.mean(aps)),
        base_ap=float(np.mean(base_aps)),
        n_labels=len(aucs),
    )


def run() -> pd.DataFrame:
    rows = []
    for task in TASKS:
        X, Y, _ = make_dataset(task, FEATURES)
        y = Y.to_numpy()
        folds = get_cv(X, "genus", SEED)
        n_per_fold = [len(te) for _, te in folds]

        for k, (tr, te) in enumerate(folds):
            # A) train on the other four folds, score fold k alone
            P = _fit_predict(X.iloc[tr], y[tr], X.iloc[te])
            rows.append(dict(variant="A_holdout_of_four", task=task, fold=k,
                             n_train=len(tr), n_test=len(te), **_score(y[te], P)))
            # B) train on fold k alone, score the rest
            rest = np.setdiff1d(np.arange(len(X)), te)
            Pb = _fit_predict(X.iloc[te], y[te], X.iloc[rest])
            rows.append(dict(variant="B_train_on_one", task=task, fold=k,
                             n_train=len(te), n_test=len(rest), **_score(y[rest], Pb)))

        print(f"{task}: folds of {n_per_fold} species -> scored", flush=True)

    df = pd.DataFrame(rows)
    OUT.mkdir(parents=True, exist_ok=True)
    df.to_csv(OUT / "per_fold_scores.csv", index=False)
    return df


def report(df: pd.DataFrame) -> None:
    pd.set_option("display.width", 200)

    for variant, label in (
        ("A_holdout_of_four", "A — train on 4 folds, score the 5th (identical to the main CV)"),
        ("B_train_on_one", "B — train on 1 fold only (~69 spp), score the other 4"),
    ):
        d = df[df.variant == variant]
        print("\n" + "=" * 92)
        print(label)
        print("=" * 92)
        for task in TASKS:
            t = d[d.task == task]
            print(f"\n{task}: per-fold macro AUC (n_train={t.n_train.iloc[0]}, "
                  f"n_test={t.n_test.iloc[0]}, {t.n_labels.iloc[0]} labels)")
            line = "  ".join(f"f{int(r.fold)}={r.macro_auc:.3f}" for r in t.itertuples())
            print("  " + line)
            print(f"  mean={t.macro_auc.mean():.3f}  sd={t.macro_auc.std(ddof=0):.3f}  "
                  f"range={t.macro_auc.max() - t.macro_auc.min():.3f}  |  "
                  f"AP mean={t.macro_ap.mean():.3f} vs baseline {t.base_ap.mean():.3f}")

        print("\n  pooled summary (mean of per-fold means):")
        s = (d.groupby("task")[["macro_auc", "macro_ap", "base_ap"]].mean()
             .reindex(TASKS).round(3))
        s["sd_auc"] = d.groupby("task").macro_auc.std(ddof=0).round(3)
        s["ap - baseline"] = (s.macro_ap - s.base_ap).round(3)
        print(s.to_string())

    # ---- comparison table ------------------------------------------------
    print("\n" + "=" * 92)
    print("Does 69 training species suffice?  (A minus B, same folds, same model)")
    print("=" * 92)
    a = df[df.variant == "A_holdout_of_four"].groupby("task")[["macro_auc", "macro_ap"]].mean()
    b = df[df.variant == "B_train_on_one"].groupby("task")[["macro_auc", "macro_ap"]].mean()
    cmp = pd.DataFrame({
        "A_auc_274train": a.macro_auc, "B_auc_69train": b.macro_auc,
        "A-B_auc": a.macro_auc - b.macro_auc,
        "A_ap": a.macro_ap, "B_ap": b.macro_ap, "A-B_ap": a.macro_ap - b.macro_ap,
    }).reindex(TASKS).round(3)
    print(cmp.to_string())
    print(f"\n  mean loss from training on one fold instead of four: "
          f"AUC {cmp['A-B_auc'].mean():+.3f}, AP {cmp['A-B_ap'].mean():+.3f}")


def plot(df: pd.DataFrame) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 2, figsize=(13, 4.6))
    styles = {"A_holdout_of_four": dict(marker="o", color="#264653", label="A: train on 4 folds"),
              "B_train_on_one": dict(marker="s", color="#e76f51", label="B: train on 1 fold")}
    for ax, metric in zip(axes, ("macro_auc", "macro_ap")):
        for i, (variant, st) in enumerate(styles.items()):
            d = df[df.variant == variant]
            for task in TASKS:
                t = d[d.task == task]
                x = np.arange(len(t)) + (i - 0.5) * 0.28
                ax.scatter(x, t[metric], s=42, alpha=0.85, **{k: v for k, v in st.items()
                                                              if k in ("marker", "color")})
            ax.scatter([], [], **st)   # legend handle
        d0 = df[df.variant == "A_holdout_of_four"]
        ax.plot([], [], ":", color="grey", label="chance (0.50 / prevalence)")
        ax.axhline(0.5 if metric == "macro_auc" else d0.base_ap.mean(), color="grey", ls=":", lw=1.3)
        ax.set_xticks(range(5), [f"fold {i}" for i in range(5)])
        ax.set_ylabel(metric)
        ax.grid(alpha=0.3, axis="y")
        ax.legend(fontsize=8.5, loc="lower left")
    axes[0].set_title("Per-fold macro AUC — five genus-blocked folds", fontsize=11, loc="left")
    axes[1].set_title("Per-fold macro AP (dotted = constant-prevalence baseline)",
                      fontsize=11, loc="left")
    fig.suptitle("Genus folds one at a time: how much does a single fold tell you?", y=1.02)
    fig.tight_layout()
    path = OUT / "per_fold_scores.png"
    fig.savefig(path, dpi=140, bbox_inches="tight")
    print(f"\nsaved {path.relative_to(ROOT)}")


if __name__ == "__main__":
    scores = run()
    report(scores)
    plot(scores)
    print(f"saved {(OUT / 'per_fold_scores.csv').relative_to(ROOT)}")
