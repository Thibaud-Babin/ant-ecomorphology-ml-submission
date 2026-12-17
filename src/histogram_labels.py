"""Figure: number of species carrying each ecological label, one panel per category.

Run ``python src/histogram_labels.py``; used for the label histogram of the report appendix.
"""
import matplotlib.pyplot as plt
try:
    from .prepare import ROOT, TASKS, make_targets
except ImportError:  # run as `python src/histogram_labels.py`
    from prepare import ROOT, TASKS, make_targets

fig, axes = plt.subplots(2, 2, figsize=(10, 8))

for ax, task in zip(axes.flat, TASKS):
    counts = make_targets(task).sum().sort_values(ascending=False)
    ax.bar(counts.index, counts.values)
    ax.set_title(task)
    ax.set_ylabel("Species")

plt.tight_layout()
plt.savefig(ROOT / "report" / "Images" / "label_histograms.png", dpi=300)

