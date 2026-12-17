"""Variant C: "train within a group, predict the rest of that group".

Three groupings are compared with the same models and metrics:

  R  real genus, leave-one-out     51 genera of 2-37 species, train on g-1
  P  pseudo-genus = one genus-blocked fold   5 groups of 66-69 species, train on 67-68
  K  real genus with g >= 10, 3-fold inside the genus, incl. a fitted logreg

Why P must be run twice
-----------------------
A fold is a union of whole genera, so a leave-one-out inside a fold keeps the
held-out species' *congeners* in the training set (89.9% of fold species have at
least one, 3.31 on average). That makes P behave like random CV, which is
optimistic by construction. Therefore:

  P_keep_relatives  congeners kept   -> comparable to random CV (optimistic)
  P_no_relatives    congeners removed-> comparable to genus CV (leak-free, same n)

R vs P_no_relatives is then a clean question: does breadth (68 mixed species)
beat depth (a handful of congeners)?

Models (weak -> strong), all per group
--------------------------------------
  prevalence  constant = training mean of the label     (AUC = 0.5 by construction)
  congener    fraction of the OTHER congeners carrying the label
  knn1        label of the nearest group member in trait space
  knn3        fraction of the 3 nearest group members carrying the label
  logreg      K only: fitted on the group's training part (median impute + scale)

KNN needs no fitting: standardise once, build the g x g distance matrix once, and
predict each species by leaving itself out. One matrix per group, not g fits.

Metric
------
Macro-averaged over (group, label) cells -- never pooled, otherwise Camponotus
(37 of the 69 species in fold 0) would dominate. For each cell we need both
classes among the held-out species, otherwise AUC is undefined and the cell is
counted as "not testable". The headline is the paired difference
knn - congener, because at g = 3 a raw score is confounded by how strongly the
label is conserved within the genus.

Run from the repo root::

    python src/within_group_study.py

Outputs:
    results/groups/within_group_raw.csv       one row per (grouping, group, label, model)
    results/groups/within_group_summary.csv   macro means + paired deltas
    results/groups/within_group_compare.png
"""
from __future__ import annotations

import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from prepare import (  # noqa: E402
    TASKS, _data, get_cv, make_dataset, make_pipeline,
)

from sklearn.base import BaseEstimator  # noqa: E402

FEATURES = "ratio+phylo"
SEED = 0
MIN_GENUS_FOR_KFOLD = 10
KFOLD_SPLITS = 3
OUT = ROOT / "results" / "groups"
LOG = ROOT / "experiments" / "outputs" / "logs" / "within_group_25axes.log"

MODELS = ("prevalence", "congener", "knn1", "knn3")


class _Tee:
    """Write to the terminal and to the experiment log file."""

    def __init__(self, *streams):
        self.streams = streams

    def write(self, data):
        for stream in self.streams:
            stream.write(data)
        return len(data)

    def flush(self):
        for stream in self.streams:
            stream.flush()


def start_log(path: Path) -> None:
    """Mirror stdout/stderr to ``path``."""
    path.parent.mkdir(parents=True, exist_ok=True)
    log = open(path, "w", encoding="utf-8", errors="replace")
    sys.stdout = _Tee(sys.stdout, log)
    sys.stderr = _Tee(sys.stderr, log)


# ----------------------------------------------------------------------------------
# feature preprocessing
# ----------------------------------------------------------------------------------
def preprocessed(task: str):
    """Imputed + standardised features and the 0/1 target frame for one task.

    The imputer/scaler are fitted once on all species of the task (unsupervised:
    they never see a label), then reused inside every group. With group sizes of
    2-10 a per-group scaler is not estimable, so this is the only workable choice;
    it is the same transductive-but-label-free setting already used for the PCoA
    axes in prepare.phylo_axes.
    """
    X, Y, _ = make_dataset(task, FEATURES)
    pipe = make_pipeline(_Identity(), impute="knn", scale=True).fit(X, None)
    Xs = pipe[:-1].transform(X)
    Xs = Xs.fillna(Xs.median()).fillna(0.0)
    return Xs, Y


class _Identity(BaseEstimator):
    """Stand-in estimator so make_pipeline can be used as a preprocessor."""

    def fit(self, X, y=None):
        """Nothing to fit."""
        return self

    def predict_proba(self, X):
        """Not used: this estimator only closes a preprocessing pipeline."""
        raise NotImplementedError


# ----------------------------------------------------------------------------------
# per-group scoring
# ----------------------------------------------------------------------------------
def _distances(Xg: np.ndarray) -> np.ndarray:
    """Euclidean distances between species in feature space, with +inf on the diagonal."""
    D = np.linalg.norm(Xg[:, None, :] - Xg[None, :, :], axis=-1)
    np.fill_diagonal(D, np.inf)      # a species is never its own neighbour
    return D


def group_scores(Xs: pd.DataFrame, Y: pd.DataFrame, members: list, genus: pd.Series,
                 mode: str = "keep_relatives") -> pd.DataFrame:
    """Score every held-out species of one group under the free models.

    `members` are the group's species (index labels of Xs). `mode` only matters for
    pseudo-genus groups: 'keep_relatives' leaves congeners in the training set,
    'no_relatives' removes every species of the held-out species' genus.

    The constant baseline is the label prevalence over species OUTSIDE the group,
    not the leave-one-out training mean. Under LOO the training mean is
    (sum - y_i)/(g-1), a deterministic function of the held-out label: for g=2 it
    is exactly 1 - y_i (AUC = 0.000) and for g=3 nearly as degenerate. An
    out-of-group constant has AUC 0.5 by construction and is the honest floor.
    """
    Xg = Xs.loc[members].to_numpy()
    idx = Xs.loc[members].index
    Yg = Y.loc[members].to_numpy()
    gen = genus.loc[members].to_numpy()
    outside = ~Y.index.isin(list(idx))
    D = _distances(Xg)
    n = len(members)

    rows = []
    for j, label in enumerate(Y.columns):
        col = Yg[:, j]
        if col.min() == col.max():
            continue                      # nothing to predict inside this group
        out_prev = float(Y.loc[outside, label].mean()) if outside.any() else float(col.mean())

        for i in range(n):
            keep = np.ones(n, dtype=bool)
            keep[i] = False               # hold the species out
            if mode == "no_relatives":
                keep &= gen != gen[i]     # and remove its congeners
            if keep.sum() == 0:
                continue                  # nothing left to train on for this species
            ytr = col[keep]
            rel = keep & (gen == gen[i])   # congeners actually available in train

            row = dict(label=label, species=idx[i], n_train=int(keep.sum()),
                       n_congeners=int(rel.sum()), y_true=float(col[i]),
                       prevalence_score=out_prev)
            # congener: fraction of the OTHER congeners. Species that sit alone in
            # their genus inside the group fall back to the out-of-group prevalence
            # (keep mode only). In no_relatives mode there are no congeners by
            # construction, so it stays NaN and the cell drops out.
            if rel.sum() >= 1:
                row["congener_score"] = float(col[rel].mean())
            elif mode == "keep_relatives":
                row["congener_score"] = out_prev
            else:
                row["congener_score"] = np.nan
            # kNN over the training members, nearest first
            order = np.argsort(D[i][keep])
            yk = ytr[order]
            row["knn1_score"] = float(yk[0])
            row["knn3_score"] = float(yk[:min(3, len(yk))].mean())
            rows.append(row)
    return pd.DataFrame(rows)


def cell_auc(df: pd.DataFrame, score_col: str) -> float:
    """AUC of one (group, label) cell; NaN if a single class is present, 0.5 for a constant score."""
    y = df.y_true.to_numpy()
    s = df[score_col].to_numpy(dtype=float)
    if np.isnan(s).any() or y.min() == y.max():
        return np.nan
    if s.min() == s.max():
        return 0.5            # a constant score ties everything
    return roc_auc_score(y, s)


def group_aucs(scores: pd.DataFrame) -> list[dict]:
    """One row per (label, model) for a single group.

    A cell is kept only when the held-out species of the group hold at least
    2 positives and 2 negatives. Below that the AUC is one tie-break away from
    0 or 1, and the congener baseline degenerates to 1 - y_i at g = 2.
    """
    out = []
    if scores.empty or "label" not in scores.columns:
        return out
    for label, df in scores.groupby("label"):
        n_pos = int((df.y_true > 0.5).sum())
        n_neg = int((df.y_true <= 0.5).sum())
        if n_pos < 2 or n_neg < 2:
            continue
        for model in MODELS:
            col = f"{model}_score"
            if col not in df.columns or df[col].isna().all():
                continue
            out.append(dict(label=label, model=model,
                            auc=cell_auc(df, col),
                            accuracy=float(((df[col] >= 0.5)
                                            == (df.y_true >= 0.5)).mean()),
                            n=len(df), n_pos=n_pos, n_neg=n_neg,
                            n_congeners=float(df.n_congeners.mean())))
    return out


# ----------------------------------------------------------------------------------
# grouping R: real genus, leave-one-out
# ----------------------------------------------------------------------------------
def run_real_genera() -> pd.DataFrame:
    """Do the morphologically nearest congeners share ecology more than chance?

    AUC is not usable here. Inside a closed group the label count is fixed, so
    "copy the majority of the other g-1 members" is *by construction* 0% accurate
    for any balanced composition (g=2 with 1/1, g=4 with 2/2, g=10 with 5/5 ...):
    if you carry the trait the others must be short of it. LOO AUC therefore only
    recovers the group composition, not any signal.

    The composition-corrected statistic used instead is the *concordance* of
    nearest-congener labels:

        observed = share of species whose nearest congener shares their label
        expected = [k(k-1) + (n-k)(n-k-1)] / [n(n-1)]      (random pairing)

    with n species and k carriers in that genus. delta = observed - expected > 0
    means morphology puts ecologically similar congeners next to each other more
    often than a random pairing of the same genus would.
    """
    genus = _data()["genus"]
    rows = []
    for task in TASKS:
        Xs, Y = preprocessed(task)
        g = genus.loc[Xs.index]
        for gname, idx in g.groupby(g).groups.items():
            members = list(idx)
            n = len(members)
            if n < 3:
                continue                    # a pair is one comparison, no information
            Xg = Xs.loc[members].to_numpy()
            D = _distances(Xg)
            nn = D.argmin(axis=1)           # nearest congener by morphology
            Yg = Y.loc[members].to_numpy()
            for j, label in enumerate(Y.columns):
                col = Yg[:, j]
                k = int(col.sum())
                if k < 2 or (n - k) < 2:
                    continue                # both classes needed for a fair expectation
                observed = float((col == col[nn]).mean())
                expected = (k * (k - 1) + (n - k) * (n - k - 1)) / (n * (n - 1))
                rows.append(dict(task=task, group=gname, label=label, n=n, k=k,
                                 observed=observed, expected=expected,
                                 delta=observed - expected))
        print(f"  R {task}: done", flush=True)
    return pd.DataFrame(rows)


# ----------------------------------------------------------------------------------
# grouping P: pseudo-genus = one genus-blocked fold, both leak modes
# ----------------------------------------------------------------------------------
def run_pseudo_groups() -> pd.DataFrame:
    """Grouping P: each genus-held-out fold is a pseudo-group, scored with and without relatives in training."""
    genus = _data()["genus"]
    rows = []
    for task in TASKS:
        Xs, Y = preprocessed(task)
        for k, (_, te) in enumerate(get_cv(Xs, "genus", SEED)):
            members = list(Xs.index[te])          # get_cv returns positions
            for mode in ("keep_relatives", "no_relatives"):
                sc = group_scores(Xs, Y, members, genus, mode=mode)
                for r in group_aucs(sc):
                    rows.append(dict(grouping=f"P_{mode}", task=task, group=f"fold{k}",
                                     n_group=len(members), **r))
        print(f"  P {task}: done", flush=True)
    return pd.DataFrame(rows)


# ----------------------------------------------------------------------------------
# grouping K: real genus with g >= 10, 3-fold inside the genus
# ----------------------------------------------------------------------------------
def _within_genus_folds(members: list, n_splits: int, seed: int) -> list[np.ndarray]:
    """Split the members of one genus into ``n_splits`` random folds (positions)."""
    rng = np.random.default_rng(seed)
    perm = rng.permutation(len(members))
    return [perm[i::n_splits] for i in range(n_splits)]


def run_big_genera() -> pd.DataFrame:
    """Grouping K: 3-fold CV inside each genus with at least 10 species, including a fitted logistic regression."""
    genus = _data()["genus"]
    rows = []
    for task in TASKS:
        Xs, Y = preprocessed(task)
        g = genus.loc[Xs.index]
        sizes = g.value_counts()
        for gname in sizes[sizes >= MIN_GENUS_FOR_KFOLD].index:
            members = list(g.groupby(g).groups[gname])
            Xg, Yg = Xs.loc[members], Y.loc[members]
            for f, test_pos in enumerate(_within_genus_folds(members, KFOLD_SPLITS, SEED)):
                test_idx = [members[i] for i in test_pos]
                train_idx = [m for m in members if m not in set(test_idx)]
                Xtr, Xte = Xs.loc[train_idx], Xs.loc[test_idx]
                Ytr = Y.loc[train_idx]
                for j, label in enumerate(Y.columns):
                    ytr, yte = Ytr[label].to_numpy(), Y.loc[test_idx, label].to_numpy()
                    if yte.sum() < 2 or (len(yte) - yte.sum()) < 2:
                        continue           # AUC degenerate in this block
                    base = float(ytr.mean()) if len(ytr) else float(Yg[label].mean())
                    outside = ~Y.index.isin(members)
                    floor = float(Y.loc[outside, label].mean()) if outside.any() else base
                    # 'prevalence' = out-of-genus constant floor (AUC 0.5);
                    # 'congener'  = training-genus mean, i.e. copy your congeners'
                    # average. Both are constants here but they answer different
                    # questions, and neither depends on the held-out block's labels.
                    preds = {"prevalence": np.full(len(yte), floor),
                             "congener": np.full(len(yte), base)}
                    # knn inside the training part of the genus
                    D = np.linalg.norm(Xte.to_numpy()[:, None, :] - Xtr.to_numpy()[None, :, :], axis=-1)
                    order = np.argsort(D, axis=1)
                    yk = ytr[order]
                    preds["knn1"] = yk[:, 0]
                    preds["knn3"] = yk[:, :min(3, yk.shape[1])].mean(axis=1)
                    # fitted model, only affordable here
                    if ytr.min() != ytr.max():
                        with warnings.catch_warnings():
                            warnings.simplefilter("ignore")
                            pipe = make_pipeline(
                                LogisticRegression(max_iter=2000, class_weight="balanced"),
                                impute="median", scale=True).fit(Xtr, ytr)
                            preds["logreg"] = pipe.predict_proba(Xte)[:, 1]
                    for model, p in preds.items():
                        rows.append(dict(grouping="K_big_genus", task=task, group=gname,
                                         label=label, model=model,
                                         auc=roc_auc_score(yte, p),
                                         accuracy=float(((p >= 0.5) == yte).mean()),
                                         n=len(yte), n_pos=int(yte.sum()),
                                         n_neg=int(len(yte) - yte.sum()),
                                         n_congeners=len(train_idx)))
        print(f"  K {task}: done", flush=True)
    return pd.DataFrame(rows)


# ----------------------------------------------------------------------------------
# reporting
# ----------------------------------------------------------------------------------
def summarise(df: pd.DataFrame) -> pd.DataFrame:
    """Macro mean over (group, label) cells, plus the paired delta vs congener.

    Models are compared on a *common* cell set: only cells where the free models
    (prevalence, knn1, knn3) all produced an AUC are used, so a model that fails
    on a hard cell cannot improve its average by dropping it.
    """
    core = [m for m in ("prevalence", "knn1", "knn3") if m in set(df.model)]
    out = []
    for keys, d in df.groupby(["grouping", "task"]):
        aucs = d.pivot_table(index=["group", "label"], columns="model", values="auc")
        accs = d.pivot_table(index=["group", "label"], columns="model", values="accuracy")
        usable = aucs[core].notna().all(axis=1) if core else pd.Series(True, index=aucs.index)
        aucs, accs = aucs[usable], accs.reindex(aucs.index[usable]) if len(accs) else accs
        for model in aucs.columns:
            a = aucs[model].dropna()
            row = dict(grouping=keys[0], task=keys[1], model=model,
                       macro_auc=a.mean() if len(a) else np.nan, n_cells=len(a),
                       macro_acc=accs[model].mean() if model in accs else np.nan)
            if model != "congener" and "congener" in aucs.columns:
                paired = aucs[[model, "congener"]].dropna()
                row["delta_vs_congener"] = (paired[model] - paired["congener"]).mean()
                row["n_paired"] = len(paired)
                row["wins"] = int((paired[model] > paired["congener"]).sum())
            out.append(row)
    return pd.DataFrame(out).sort_values(["grouping", "task", "model"])


def report_real_genera(r: pd.DataFrame) -> pd.DataFrame:
    """Composition-corrected within-genus concordance, per task."""
    rows = []
    for task in TASKS:
        d = r[r.task == task]
        if d.empty:
            rows.append(dict(task=task, n_cells=0, mean_delta=np.nan))
            continue
        # one-sided sign test: is the nearest congener ecologically closer than chance?
        n_pos = int((d.delta > 0).sum())
        n = len(d)
        if n:
            from scipy.stats import binomtest
            p = binomtest(n_pos, n, 0.5, alternative="greater").pvalue
        else:
            p = np.nan
        rows.append(dict(task=task, n_cells=n, observed=d.observed.mean(),
                         expected=d.expected.mean(), mean_delta=d.delta.mean(),
                         share_positive=n_pos / n if n else np.nan,
                         sign_test_p=p, median_n=int(d.n.median())))
    return pd.DataFrame(rows)


def plot(summary: pd.DataFrame, r_report: pd.DataFrame) -> None:
    """Bar charts of the P and K results and the R concordance test."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    groups = ["P_keep_relatives", "P_no_relatives", "K_big_genus"]
    labels = {"P_keep_relatives": "P: pseudo-group, relatives kept",
              "P_no_relatives": "P: pseudo-group, relatives removed",
              "K_big_genus": "K: genus ≥10, 3-fold"}
    tasks = list(TASKS)
    colors = {"prevalence": "#9aa5b1", "congener": "#e76f51",
              "knn1": "#264653", "knn3": "#2a9d8f", "logreg": "#f4a261"}

    fig, axes = plt.subplots(1, 3, figsize=(20, 5.4),
                             gridspec_kw=dict(width_ratios=[1.15, 1.15, 1.0]))

    # ---- P and K: macro AUC ------------------------------------------------
    for ax, grp in zip(axes[:2], ["P_keep_relatives|P_no_relatives", "K_big_genus"]):
        gs = grp.split("|")
        for gi, g in enumerate(gs):
            d = summary[summary.grouping == g]
            models = [m for m in ("prevalence", "congener", "knn1", "knn3", "logreg")
                      if m in set(d.model)]
            w = 0.8 / (len(models) * len(gs))
            hatch = "//" if g == "P_no_relatives" else None
            for mi, m in enumerate(models):
                vals = [d[(d.task == t) & (d.model == m)].macro_auc.mean() for t in tasks]
                x = np.arange(len(tasks)) + (gi - (len(gs) - 1) / 2) * w * len(models) \
                    + (mi - (len(models) - 1) / 2) * w
                bars = ax.bar(x, vals, w, color=colors[m], edgecolor="white", linewidth=0.5,
                              hatch=hatch)
                for b, v in zip(bars, vals):
                    if np.isfinite(v):
                        ax.text(b.get_x() + b.get_width() / 2, v + 0.008, f"{v:.2f}",
                                ha="center", fontsize=6.6, rotation=90, va="bottom")
        ax.axhline(0.5, color="grey", ls=":", lw=1.3)
        ax.text(len(tasks) - 0.45, 0.505, "chance", fontsize=8, color="grey", ha="right")
        ax.set_xticks(range(len(tasks)), tasks)
        ax.set_ylim(0.40, 0.86)
        ax.set_ylabel("macro AUC over (group, label) cells")
        ax.grid(alpha=0.25, axis="y")
        title = ("P — pseudo-genus fold (68 spp)\nsolid = relatives kept, hatched = relatives removed"
                 if len(gs) > 1 else "K — the 6 genera with ≥10 species\n3-fold inside each genus")
        ax.set_title(title, fontsize=10.5, loc="left")

    # ---- R: composition-corrected concordance ------------------------------
    ax = axes[2]
    d = r_report.set_index("task").reindex(tasks)
    bars = ax.bar(range(len(tasks)), d.mean_delta.to_numpy(), 0.55, color="#6a4c93")
    ax.axhline(0, color="k", lw=1)
    ymin, ymax = d.mean_delta.min(), d.mean_delta.max()
    span = max(0.02, ymax - ymin)
    ax.set_ylim(ymin - 0.6 * span, ymax + 0.9 * span)
    for i, row in enumerate(d.itertuples()):
        off = 0.06 * span if row.mean_delta >= 0 else -0.10 * span
        ax.text(i, row.mean_delta + off,
                f"Δ={row.mean_delta:+.3f}\n{int(row.n_cells)} cells\np={row.sign_test_p:.2f}",
                ha="center", fontsize=8.5,
                va="bottom" if row.mean_delta >= 0 else "top")
    ax.set_xticks(range(len(tasks)), tasks)
    ax.set_ylabel("observed − expected concordance")
    ax.set_title("R — real genus, nearest congener vs random congener\n"
                 "(AUC unusable here: group size is fixed)", fontsize=10.5, loc="left")
    ax.grid(alpha=0.25, axis="y")

    handles = [plt.Rectangle((0, 0), 1, 1, color=c, label=m)
               for m, c in colors.items()
               if m in set(summary.model)]
    axes[0].legend(handles=handles, fontsize=8, ncol=2, loc="lower left",
                   title="model", title_fontsize=8)
    fig.suptitle("Within-group prediction: does morphology tell congeners apart?",
                 y=1.02, fontsize=13)
    fig.tight_layout()
    path = OUT / "within_group_compare.png"
    fig.savefig(path, dpi=140, bbox_inches="tight")
    print(f"saved {path.relative_to(ROOT)}")


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    start_log(LOG)
    pd.set_option("display.width", 200)

    print("R — real genus, composition-corrected concordance ...", flush=True)
    r = run_real_genera()
    print("P — pseudo-genus fold, keep vs no relatives ...", flush=True)
    p = run_pseudo_groups()
    print("K — genera with g >= 10, 3-fold ...", flush=True)
    k = run_big_genera()

    r.to_csv(OUT / "within_genus_concordance.csv", index=False)
    raw = pd.concat([p, k], ignore_index=True)
    raw.to_csv(OUT / "within_group_raw.csv", index=False)

    summary = summarise(raw)
    summary.to_csv(OUT / "within_group_summary.csv", index=False)
    r_report = report_real_genera(r)
    r_report.to_csv(OUT / "within_genus_report.csv", index=False)

    print("\n=== R (real genus): nearest congener vs a random congener ===")
    print("(AUC is not usable inside a closed group: the label count is fixed, so")
    print(" 'copy your congeners' is 0% accurate for any balanced composition.)")
    print(r_report.round(3).to_string(index=False))

    print("\n=== P + K: macro AUC over (group, label) cells ===")
    print(summary.pivot_table(index=["grouping", "task"], columns="model",
                              values="macro_auc").round(3).to_string())
    print("\n=== paired delta vs congener (AUC) ===")
    print(summary.dropna(subset=["delta_vs_congener"])
          .pivot_table(index=["grouping", "task"], columns="model",
                       values="delta_vs_congener").round(3).to_string())
    print("\n=== cells and wins ===")
    print(summary.dropna(subset=["delta_vs_congener"])
          [["grouping", "task", "model", "n_paired", "wins"]].to_string(index=False))

    plot(summary, r_report)
    print(f"\nsaved outputs to {OUT.relative_to(ROOT)}")
