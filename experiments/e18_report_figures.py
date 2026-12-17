"""Exp 18: the two report figures.

Figure (distance): out-of-fold predictions (random and genus-held-out folds, 3 seeds) are
tagged with the tree distance from each test species to its closest training species and
binned by distance. Every bin is scored on the same labels (those with both classes in
every bin), so all bins measure the same task. Bins pool folds, so the share of random-fold
rows per bin is reported, and a genus-held-out-only version (no confound between distance
and fold type) is printed and saved.
Figure (traits): share of the 20 genus subsamples of e10 in which each trait is among the
last 3 kept by backward elimination, without and with the tree axes.
Outputs: outputs/exp18_distance*.csv, ../report/Images/distance.png, ../report/Images/traits.png
Run: python e18_report_figures.py            (add --plot-only to redraw from the saved CSV)
"""
import sys
from common import *
from phylo_axes import pcoa_fit_project, D_ALL
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.multiclass import OneVsRestClassifier
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

IMG = Path(__file__).resolve().parent.parent / "report" / "Images"
IMG.mkdir(parents=True, exist_ok=True)
LR = lambda: make_pipeline(OneVsRestClassifier(LogisticRegression(C=1.0, class_weight="balanced", max_iter=3000)))
EDGES = [0, 20, 40, 70, 100, 200]          # Myr
NAMES = {"logreg morph": "Morphology", "logreg tree": "Tree (25 axes)", "logreg morph+tree": "Morphology + tree",
         "nn5 (tree)": "5 nearest relatives"}


def observations():
    """Out-of-fold predictions of the 4 models for every task, scheme, seed and fold, with each test species' distance to its closest training species."""
    rows = []
    for task in TASKS:
        Xm, Y, _ = make_dataset(task, "ratio"); sp = Y.index; y = Y.to_numpy()
        D = D_ALL.loc[sp, sp].to_numpy(); D2 = D ** 2
        for scheme in ("random", "genus"):
            for seed in SEEDS:
                for fold, (tr, te) in enumerate(get_cv(Xm, scheme, seed)):
                    Dte = D[np.ix_(te, tr)]
                    P = {"nn5 (tree)": y[tr][np.argsort(Dte, 1)[:, :5]].mean(1)}
                    Atr, Ate = pcoa_fit_project(D2[np.ix_(tr, tr)], D2[np.ix_(te, tr)], 25)
                    At = pd.DataFrame(Atr, index=sp[tr]).add_prefix("p")
                    Ae = pd.DataFrame(Ate, index=sp[te]).add_prefix("p")
                    for name, Ftr, Fte in (("logreg morph", Xm.iloc[tr], Xm.iloc[te]),
                                           ("logreg tree", At, Ae),
                                           ("logreg morph+tree", pd.concat([Xm.iloc[tr], At], axis=1),
                                            pd.concat([Xm.iloc[te], Ae], axis=1))):
                        P[name] = LR().fit(Ftr, y[tr]).predict_proba(Fte)
                    for name, p in P.items():
                        rows.append(dict(task=task, scheme=scheme, seed=seed, fold=fold, model=name,
                                         sp=np.asarray(sp[te]), d=Dte.min(1), y=y[te], p=np.asarray(p)))
        print(task, flush=True)
    return rows


def binned(rows, schemes, edges):
    """Macro AUC per distance bin (bins with fewer than 30 rows skipped), scored on the labels present with both classes in every bin."""
    out = []
    for task in TASKS:
        for model in NAMES:
            R = [r for r in rows if r["task"] == task and r["model"] == model and r["scheme"] in schemes]
            d = np.concatenate([r["d"] for r in R]); y = np.vstack([r["y"] for r in R])
            p = np.vstack([r["p"] for r in R]); rnd = np.concatenate([[r["scheme"] == "random"] * len(r["d"]) for r in R])
            b = np.digitize(d, edges[1:-1])
            masks = [b == k for k in range(len(edges) - 1)]
            masks = [m for m in masks if m.sum() >= 30]
            keep = [j for j in range(y.shape[1]) if all(0 < y[m, j].sum() < m.sum() for m in masks)]
            for k in range(len(edges) - 1):
                m = b == k
                if m.sum() < 30:
                    continue
                out.append(dict(task=task, model=model, lo=edges[k], hi=edges[k + 1], n=int(m.sum()),
                                d_mean=d[m].mean(), random_share=rnd[m].mean(), n_labels=len(keep),
                                auc=np.mean([roc_auc_score(y[m, j], p[m, j]) for j in keep])))
    return pd.DataFrame(out)


def figure_distance(res):
    """Draw the AUC-vs-distance figure for nesting and diet."""
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.6), sharey=True)
    colors = {"logreg morph": "#1b7837", "logreg tree": "#762a83", "logreg morph+tree": "#2166ac",
              "nn5 (tree)": "#999999"}
    for ax, task in zip(axes, ("nesting", "diet")):
        for model, c in colors.items():
            g = res[(res.task == task) & (res.model == model)]
            ax.plot(g.d_mean, g.auc, "o-", color=c, ms=3.5, lw=1.4, label=NAMES[model],
                    ls="--" if model == "nn5 (tree)" else "-")
        ax.axhline(0.5, color="k", lw=0.6, ls=":")
        ax.set_title(f"{task.capitalize()} ({g.n_labels.iloc[0]} labels)", fontsize=9)
        ax.set_xlabel("Distance to closest training species (Myr)", fontsize=8)
        ax.tick_params(labelsize=7)
    axes[0].set_ylabel("Macro AUC", fontsize=8)
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, fontsize=7, frameon=False, loc="lower center", ncol=4)
    fig.tight_layout(rect=(0, 0.08, 1, 1))
    fig.savefig(IMG / "distance.png", dpi=300)


def figure_traits():
    """Draw the trait-stability heatmap from the e10 output."""
    d = pd.read_csv(OUT / "exp10_stability.csv")
    n = d.b.nunique(); top = d["rank"].max() - 2
    share = (d[d["rank"] >= top].groupby(["tree", "task", "trait"]).size() / n).unstack(["tree", "task"]).fillna(0)
    label = {"Eye_L_EL_rel": "Eye length", "Head_L_HL_rel": "Head length", "Head_W_HW_rel": "Head width",
             "Mand_L_H_MLF_rel": "Mandible length", "Meta_Femur_L_ML_rel": "Femur length",
             "Pronotal_W_PW_rel": "Pronotum width", "Scape_L_SL_rel": "Scape length",
             "eyeless": "Eyeless", "log_size": "Body size (WL)"}
    share = share.reindex(list(label)).rename(index=label)
    cols = [(False, t) for t in ("diet", "foraging", "nesting")] + [(True, t) for t in ("diet", "foraging", "nesting")]
    share = share[cols]
    fig, ax = plt.subplots(figsize=(3.4, 2.8))
    im = ax.imshow(share.to_numpy(), cmap="Blues", vmin=0, vmax=1, aspect="auto")
    for i in range(share.shape[0]):
        for j in range(share.shape[1]):
            v = share.iat[i, j]
            ax.text(j, i, f"{v:.0%}" if v else "", ha="center", va="center", fontsize=6,
                    color="white" if v > 0.6 else "black")
    ax.set_xticks(range(6), [{"diet": "Diet", "foraging": "Forag.", "nesting": "Nest."}[t] for _, t in cols], fontsize=7)
    ax.set_yticks(range(share.shape[0]), share.index, fontsize=7)
    ax.axvline(2.5, color="k", lw=1)
    ax.text(1, -1.1, "Morphology only", ha="center", fontsize=7)
    ax.text(4, -1.1, "Morphology + tree", ha="center", fontsize=7)
    fig.tight_layout()
    fig.savefig(IMG / "traits.png", dpi=300)


if __name__ == "__main__":
    start_log("e18.log")
    figure_traits()
    if "--plot-only" in sys.argv:
        figure_distance(pd.read_csv(OUT / "exp18_distance.csv")); sys.exit()
    rows = observations()
    res = binned(rows, ("random", "genus"), EDGES)
    res.to_csv(OUT / "exp18_distance.csv", index=False)
    pd.set_option("display.width", 200)
    print(res.pivot_table(index=["task", "model"], columns="lo", values="auc").round(3).to_string())
    print(res.groupby(["task", "lo"]).random_share.first().unstack().round(2).to_string())
    print("\n=== genus CV only (no scheme confound), distance tertiles ===")
    dg = np.concatenate([r["d"] for r in rows if r["scheme"] == "genus"])
    q = [0, *np.quantile(dg, [1 / 3, 2 / 3]).round(1), 300]
    g = binned(rows, ("genus",), q)
    print(q); print(g.pivot_table(index=["task", "model"], columns="lo", values="auc").round(3).to_string())
    g.to_csv(OUT / "exp18_distance_genus_only.csv", index=False)
    figure_distance(res)
