"""Alternative metrics for the decay experiment (reuses saved OOF observations).

Three blind spots of the macro-AUC view, addressed here:

1. PER-LABEL curves: macro-AUC averages labels, hiding that only some lifestyles
   carry transferable signal. Here every label gets its own decay curve.
2. MACRO-AP curves: prevalence-sensitive companion to AUC (a random ranker's AP
   equals the label prevalence, so AP shows whether ranking translates into
   retrieval of a rare lifestyle).
3. GENUS-LEVEL BOOTSTRAP CIs: rows within a bin are not independent - the far bin
   holds ~38 species from ~13 genera, repeated over seeds/schemes. Resampling
   rows would understate uncertainty; we resample GENERA with replacement.

Reads results/decay/a2_observations.csv (written by decay_experiment.py).
Outputs: results/decay/{per_label_scores.csv, per_label_curves.png,
macro_ap_curves.png, genus_bootstrap.csv, bootstrap_curves.png}
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # parent folder holds the shared modules
import os

for _var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_var, "1")

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score

from decay_experiment import BINS, FEATURES, MIN_BIN_N, OUT, fixed_label_set
from prepare import ROOT, TASKS, _data

N_BOOT = int(os.environ.get("ANT_N_BOOT", 400))
RNG = np.random.default_rng(0)
BIN_LABELS = [f"{a}-{b}" for a, b in zip(BINS[:-1], BINS[1:])]
MODEL_COLORS = {"logreg": "#1f77b4", "svm": "#d62728", "rf": "#2ca02c",
                "lda": "#9467bd", "knn": "#8c564b"}


def _masks(d):
    return [((d.nn_dist >= lo) & (d.nn_dist < hi)).to_numpy()
            for lo, hi in zip(BINS[:-1], BINS[1:])]


def _labels(d):
    return [c[2:] for c in d.columns if c.startswith("y_")]


def per_label_scores(obs, model="logreg"):
    """AUC and AP per label per bin, on the fixed label set, for one model."""
    rows = []
    for (task, feat), d in obs[obs.model == model].groupby(["task", "features"]):
        labs = _labels(d)
        masks = _masks(d)
        y = d[[f"y_{l}" for l in labs]].to_numpy()
        keep = fixed_label_set(y, masks)
        for j in keep:
            lab = labs[j]
            yy = d[f"y_{lab}"].to_numpy()
            pp = d[f"p_{lab}"].to_numpy()
            for (lo, hi), m in zip(zip(BINS[:-1], BINS[1:]), masks):
                if m.sum() < MIN_BIN_N:
                    continue
                rows.append(dict(task=task, features=feat, model=model, label=lab,
                                 bin=f"{lo}-{hi}", bin_lo=lo, n=int(m.sum()),
                                 prevalence=float(yy[m].mean()),
                                 auc=float(roc_auc_score(yy[m], pp[m])),
                                 ap=float(average_precision_score(yy[m], pp[m])),
                                 ap_lift=float(average_precision_score(yy[m], pp[m])
                                               / max(yy[m].mean(), 1e-9))))
    return pd.DataFrame(rows)


def plot_per_label(pl, feat="ratio"):
    """One panel per task; one line per label; chance line at 0.5."""
    fig, axes = plt.subplots(2, 2, figsize=(13, 9), sharex=True)
    for ax, task in zip(axes.ravel(), TASKS):
        d = pl[(pl.task == task) & (pl.features == feat)]
        for lab, g in d.groupby("label"):
            g = g.sort_values("bin_lo")
            ax.plot(g.bin_lo + 10, g.auc, marker="o", lw=1.8, label=lab)
        ax.axhline(0.5, color="gray", ls="--", lw=1)
        ax.set_title(f"{task} | {feat} | logreg")
        ax.set_ylabel("per-label AUC")
        ax.grid(alpha=0.3)
        ax.set_ylim(0.35, 0.95)
        ax.legend(fontsize=8, ncol=2)
    for ax in axes[1]:
        ax.set_xlabel("distance to nearest training species (Myr)")
    fig.suptitle("Per-label decay: which lifestyles keep transferable signal?", y=0.995)
    fig.tight_layout()
    fig.savefig(OUT / "per_label_curves.png", dpi=150, bbox_inches="tight")
    plt.close(fig)


def plot_macro_ap(scores):
    """Same 12-panel layout as the AUC figure but for macro-AP (prevalence-aware)."""
    styles = {"logreg": "-", "svm": "--", "rf": ":", "lda": "-.",
              "knn": (0, (3, 1, 1, 1))}
    fig, axes = plt.subplots(len(TASKS), len(FEATURES), figsize=(15, 13),
                             sharex=True, sharey=True)
    for r, task in enumerate(TASKS):
        for c, feat in enumerate(FEATURES):
            ax = axes[r, c]
            for model, ls in styles.items():
                d = scores[(scores.task == task) & (scores.features == feat)
                           & (scores.model == model) & scores.enough]
                if d.empty:
                    continue
                ax.plot(d.bin_lo + 10, d.macro_ap, linestyle=ls,
                        color=MODEL_COLORS[model], lw=1.8, label=model)
            # chance level for macro-AP = mean prevalence of the scored labels
            ref = scores[(scores.task == task) & (scores.features == feat)
                         & (scores.model == "dummy")]
            if not ref.empty:
                ax.plot(ref.bin_lo + 10, ref.macro_ap, color="gray", ls="--", lw=1.2,
                        label="dummy (= prevalence)")
            ax.set_title(f"{task} | {feat}", fontsize=11)
            ax.grid(alpha=0.3)
            if c == 0:
                ax.set_ylabel("macro-AP")
            if r == len(TASKS) - 1:
                ax.set_xlabel("distance to nearest training species (Myr)")
    h, l = axes[0, 0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=6, fontsize=9)
    fig.suptitle("macro-AP decay (prevalence-aware; dashed = dummy baseline)", y=0.995)
    fig.tight_layout(rect=(0, 0.03, 1, 0.98))
    fig.savefig(OUT / "macro_ap_curves.png", dpi=150, bbox_inches="tight")
    plt.close(fig)


def genus_bootstrap(obs, model="logreg", feat="ratio", n_boot=None):
    """Macro-AUC CIs resampling GENERA (rows within a genus are dependent)."""
    n_boot = n_boot or N_BOOT
    genus = _data()["genus"]
    rows = []
    for task in TASKS:
        d = obs[(obs.task == task) & (obs.features == feat) & (obs.model == model)].copy()
        d["genus"] = d.species.map(genus)
        labs = _labels(d)
        masks = _masks(d)
        y = d[[f"y_{l}" for l in labs]].to_numpy()
        keep = fixed_label_set(y, masks)
        P = d[[f"p_{labs[j]}" for j in keep]].to_numpy()
        Y = d[[f"y_{labs[j]}" for j in keep]].to_numpy()
        gcodes = pd.factorize(d.genus)[0]
        for (lo, hi), m in zip(zip(BINS[:-1], BINS[1:]), masks):
            idx = np.where(m)[0]
            if len(idx) < MIN_BIN_N:
                continue
            point = _macro_auc(Y[idx], P[idx])
            uniq = np.unique(gcodes[idx])
            by_g = {g: idx[gcodes[idx] == g] for g in uniq}
            boots = []
            for _ in range(n_boot):
                pick = RNG.choice(uniq, size=len(uniq), replace=True)
                sel = np.concatenate([by_g[g] for g in pick])
                v = _macro_auc(Y[sel], P[sel])
                if np.isfinite(v):
                    boots.append(v)
            lo_ci, hi_ci = (np.percentile(boots, [2.5, 97.5]) if boots else (np.nan, np.nan))
            rows.append(dict(task=task, features=feat, model=model, bin=f"{lo}-{hi}",
                             bin_lo=lo, n_rows=len(idx), n_species=d.iloc[idx].species.nunique(),
                             n_genera=len(uniq), macro_auc=point,
                             ci_lo=float(lo_ci), ci_hi=float(hi_ci)))
    return pd.DataFrame(rows)


def _macro_auc(Y, P):
    vals = [roc_auc_score(Y[:, j], P[:, j]) for j in range(Y.shape[1])
            if 0 < Y[:, j].sum() < len(Y)]
    return float(np.mean(vals)) if vals else np.nan


def plot_bootstrap(bs):
    fig, axes = plt.subplots(1, len(TASKS), figsize=(16, 4.2), sharey=True)
    for ax, task in zip(axes, TASKS):
        d = bs[bs.task == task].sort_values("bin_lo")
        x = d.bin_lo + 10
        ax.plot(x, d.macro_auc, marker="o", color="#1f77b4", lw=2, label="logreg")
        ax.fill_between(x, d.ci_lo, d.ci_hi, color="#1f77b4", alpha=0.2,
                        label="95% CI (genus bootstrap)")
        ax.axhline(0.5, color="gray", ls="--", lw=1)
        ax.set_title(f"{task} | ratio")
        ax.set_xlabel("distance (Myr)")
        ax.grid(alpha=0.3)
        ax.set_ylim(0.35, 0.85)
        for _, r in d.iterrows():
            ax.annotate(f"{int(r.n_genera)}g", (r.bin_lo + 10, 0.36),
                        ha="center", fontsize=7, color="#555555")
    axes[0].set_ylabel("macro-AUC")
    axes[0].legend(fontsize=8)
    fig.suptitle("Genus-level bootstrap: uncertainty is wide where few genera remain "
                 "(annotations = genera per bin)", y=1.02)
    fig.tight_layout()
    fig.savefig(OUT / "bootstrap_curves.png", dpi=150, bbox_inches="tight")
    plt.close(fig)


def main():
    pd.set_option("display.width", 240)
    obs = pd.read_csv(OUT / "a2_observations.csv")
    scores = pd.read_csv(OUT / "a2_scores.csv")

    pl = per_label_scores(obs)
    pl.to_csv(OUT / "per_label_scores.csv", index=False)
    plot_per_label(pl)
    print("== PER-LABEL AUC (ratio, logreg) ==", flush=True)
    for task in TASKS:
        d = pl[(pl.task == task) & (pl.features == "ratio")]
        print(f"\n-- {task} --")
        print(d.pivot_table(index="label", columns="bin_lo", values="auc").round(3).to_string())

    plot_macro_ap(scores)
    print("\n== macro-AP (ratio, logreg) vs dummy ==", flush=True)
    ap = scores[(scores.features == "ratio") & (scores.model.isin(["logreg", "dummy"]))]
    print(ap.pivot_table(index=["task", "bin_lo"], columns="model",
                         values="macro_ap").round(3).to_string(), flush=True)

    bs = genus_bootstrap(obs)
    bs.to_csv(OUT / "genus_bootstrap.csv", index=False)
    plot_bootstrap(bs)
    print("\n== GENUS BOOTSTRAP (ratio, logreg) ==", flush=True)
    print(bs[["task", "bin", "n_rows", "n_species", "n_genera", "macro_auc",
              "ci_lo", "ci_hi"]].round(3).to_string(index=False), flush=True)
    print(f"\nSaved to {OUT.relative_to(ROOT)}", flush=True)


if __name__ == "__main__":
    main()
