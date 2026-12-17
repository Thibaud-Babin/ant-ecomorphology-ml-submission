"""Pearson correlation heatmaps for raw, ratio, GM and allometry-removed features.

Run from src:  python correlation_analysis.py
Outputs: report/Images/{raw,ratio,GM,allometry_removed}_correlation_matrix.png (report appendix)
"""
import pandas as pd
import matplotlib.pyplot as plt

try:
    from .prepare import ROOT, make_features, SizeResidualizer
except ImportError:
    from prepare import ROOT, make_features, SizeResidualizer

PLOT_DIR = ROOT / "report" / "Images"
MIN_PERIODS = 3


def plot_heatmap(corr: pd.DataFrame, title: str, path) -> None:
    corr = corr.dropna(axis=0, how="all").dropna(axis=1, how="all")
    if corr.empty:
        print(f"Skipping empty matrix: {path.name}")
        return

    n_rows, n_cols = corr.shape
    figsize = (
        max(18, min(40, 1.35 * n_cols + 8)),
        max(15, min(40, 1.20 * n_rows + 7)),
    )
    fig, ax = plt.subplots(figsize=figsize)
    image = ax.imshow(corr.to_numpy(), vmin=-1, vmax=1, cmap="coolwarm", aspect="auto")

    ax.set_title(title, fontsize=28, fontweight="bold", pad=24)
    ax.set_xticks(range(n_cols))
    ax.set_xticklabels(corr.columns, rotation=90, fontsize=24, ha="center")
    ax.set_yticks(range(n_rows))
    ax.set_yticklabels(corr.index, fontsize=24)

    cbar = fig.colorbar(image, ax=ax, fraction=0.055, pad=0.04)
    cbar.set_label("Pearson correlation (r)", fontsize=24, labelpad=16)
    cbar.ax.tick_params(labelsize=20, length=7, width=1.3)

    if n_rows <= 30 and n_cols <= 30:
        for i in range(n_rows):
            for j in range(n_cols):
                value = corr.iloc[i, j]
                if pd.notna(value):
                    ax.text(j, i, f"{value:.2f}", ha="center", va="center", fontsize=13)

    fig.tight_layout(pad=3.0)
    # 72 dpi gives ~1400 px wide images: sharp at their printed size, and keeps the PDF small
    fig.savefig(path, dpi=72, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved plot: {path}")


def main() -> None:
    PLOT_DIR.mkdir(parents=True, exist_ok=True)

    raw = make_features("raw")
    representations = {
        "raw": raw,
        "ratio": make_features("ratio"),
        "GM": make_features("GM"),
        # Size residuals from prepare.py; drop the size column itself.
        "allometry_removed": SizeResidualizer().fit_transform(raw).drop(columns="log_Weber_L_WL"),
    }

    for name, matrix in representations.items():
        corr = matrix.corr(method="pearson", min_periods=MIN_PERIODS)
        plot_heatmap(corr, f"Pearson correlation matrix — {name}",
                     PLOT_DIR / f"{name}_correlation_matrix.png")


if __name__ == "__main__":
    main()
