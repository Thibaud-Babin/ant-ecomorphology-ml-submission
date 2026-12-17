"""Appendix figure: test AUC as a function of the number of training species (learning curves).

Reads outputs/exp7_curve.csv written by e07_learning_curve.py (logistic regression trained on
25-100% of the training genera of each genus-held-out fold; 3 seeds). Shown for C = 0.01, the
value chosen in most folds by the inner cross-validation of e06.

Output: report/Images/learning_curve.png
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

HERE = Path(__file__).resolve().parent
IMG = HERE.parent / "report" / "Images"
TASKS = {"diet": ("Diet", "#d95f02"), "foraging": ("Foraging", "#7570b3"),
         "nesting": ("Nesting", "#1b9e77"), "habitat": ("Habitat", "#666666")}
PANELS = {"m": "Morphology", "mt25": "Morphology + tree"}


def main():
    """Plot mean test AUC against the mean number of training species, one panel per feature set."""
    d = pd.read_csv(HERE / "outputs" / "exp7_curve.csv")
    d = d[d.C == 0.01]
    g = d.groupby(["kind", "task", "frac"]).agg(n=("n_train", "mean"), auc=("test_auc", "mean")).reset_index()
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.8), sharey=True)
    for ax, (kind, title) in zip(axes, PANELS.items()):
        for task, (name, c) in TASKS.items():
            s = g[(g.kind == kind) & (g.task == task)].sort_values("n")
            ax.plot(s.n, s.auc, "o-", color=c, ms=3.5, lw=1.4, label=name)
        ax.axhline(0.5, color="k", lw=0.6, ls=":")
        ax.set_title(title, fontsize=10)
        ax.set_xlabel("Number of training species", fontsize=9)
        ax.tick_params(labelsize=8)
    axes[0].set_ylabel("Test AUC (genus-held-out)", fontsize=9)
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, fontsize=8, frameon=False, loc="lower center", ncol=4)
    fig.tight_layout(rect=(0, 0.08, 1, 1))
    fig.savefig(IMG / "learning_curve.png", dpi=300)
    print(g.pivot_table(index=["kind", "task"], columns="frac", values="auc").round(3))


if __name__ == "__main__":
    main()
