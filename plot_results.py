"""Draw the charts for the report from full_results.csv.

  python plot_results.py

Saves PNG files in the figures folder. Error bars show the standard deviation
across rounds. They may be too small to see.
"""
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

BLUE, ORANGE, GREY = "#2a78d6", "#eb6834", "#c3c2b7"
INK = "#0b0b0b"
WIDTH = 3.5  # width of one IEEE column, in inches

plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["Times New Roman", "STIXGeneral"],
    "font.size": 8, "axes.labelsize": 8, "legend.fontsize": 7.5,
    "text.color": INK, "axes.edgecolor": "#898781", "axes.linewidth": 0.6,
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "axes.grid.axis": "y", "grid.color": "#e1e0d9",
    "grid.linewidth": 0.5, "axes.axisbelow": True,
    "legend.frameon": False, "savefig.dpi": 600,
})

d = pd.read_csv(sys.argv[1] if len(sys.argv) > 1 else "full_results.csv")
os.makedirs("figures", exist_ok=True)
base = d[(d.stage == "built") & (d.delete_fraction == 0) & ~d.metadata
         & (d.m == 16) & (d.ef_construction == 100)]


def stats(rows, by, column):
    """Average and standard deviation across rounds."""
    g = rows.groupby(by)[column]
    return g.mean(), g.std().fillna(0)


def save(fig, name):
    path = os.path.join("figures", name + ".png")
    fig.savefig(path, bbox_inches="tight", pad_inches=0.03)
    plt.close(fig)
    print("Saved", path)


def line(ax, mean, sd, color, marker, label, style="-", x=None):
    ax.errorbar(range(len(mean)) if x is None else x, mean, yerr=sd,
                color=color, marker=marker, linestyle=style, linewidth=1.5,
                markersize=5, capsize=2, elinewidth=0.8, label=label)


# Chart 1: ef_search against accuracy, ChromaDB
rows = base[(base.store == "chroma") & (base.n == 50000)]
fig, ax = plt.subplots(figsize=(WIDTH, 2.3))
for column, color, marker, style, label, dy in (
        ("recall_mean", BLUE, "o", "-", "Recall@10", 6),
        ("recall_p1", ORANGE, "s", "--", "P1 recall", -11)):
    mean, sd = stats(rows, "ef_search", column)
    line(ax, mean * 100, sd * 100, color, marker, label, style)
    for i, value in enumerate(mean * 100):
        ax.annotate(f"{value:.1f}" if column == "recall_mean" else f"{value:.0f}",
                    (i, value), xytext=(0, dy), textcoords="offset points",
                    ha="center", fontsize=7)
ax.set_xticks(range(len(mean)), mean.index)
ax.set(xlabel="ef_search", ylabel="Recall (%)", ylim=(-14, 110),
       xlim=(-0.3, 3.3), yticks=range(0, 101, 20))
ax.legend(loc="lower right")
save(fig, "fig_ef_search")

# Chart 2: dataset size against latency, both systems
fig, ax = plt.subplots(figsize=(WIDTH, 2.3))
for store, color, marker, style, label in (
        ("chroma", ORANGE, "s", "--", "ChromaDB"),
        ("hnswlib", BLUE, "o", "-", "hnswlib")):
    rows = base[(base.store == store) & (base.ef_search == 100)]
    mean, sd = stats(rows, "n", "latency_mean_ms")
    line(ax, mean, sd, color, marker, label, style, x=mean.index / 1000)
    for n, value in mean.items():
        ax.annotate(f"{value:.2f}", (n / 1000, value), xytext=(0, 6),
                    textcoords="offset points", ha="center", fontsize=7)
ax.set_xticks([10, 50, 100], ["10,000", "50,000", "100,000"])
ax.set(xlabel="Number of vectors", ylabel="Mean query latency (ms)",
       xlim=(3, 107))
ax.set_ylim(0, ax.get_ylim()[1] * 1.12)
ax.legend(loc="center right")
save(fig, "fig_dataset_size")

# Chart 3: disk size after deleting and after rebuilding, both systems
fig, axes = plt.subplots(1, 2, figsize=(WIDTH, 2.4), sharey=True)
gone = d[(d.delete_fraction > 0) & (d.ef_search == 100)]
for ax, (store, title) in zip(axes, (("hnswlib", "hnswlib"),
                                     ("chroma", "ChromaDB"))):
    rows = gone[gone.store == store]
    for shift, stage, color, label in (
            (-0.2, "deleted", GREY, "After deleting"),
            (0.2, "rebuilt", BLUE, "After rebuilding")):
        mean, _ = stats(rows[rows.stage == stage], "delete_fraction",
                        "disk_total_mb")
        x = [i + shift for i in range(len(mean))]
        ax.bar(x, mean, width=0.38, color=color, label=label)
        for xi, value in zip(x, mean):
            ax.annotate(f"{value:.1f}", (xi, value), xytext=(0, 1.5),
                        textcoords="offset points", ha="center", fontsize=6)
    ax.set_xticks(range(len(mean)), [f"{v:.0%}" for v in mean.index])
    ax.set_title(title, fontsize=8)
    ax.tick_params(axis="x", length=0)
axes[0].set_ylabel("Disk size (MB)")
axes[0].set(ylim=(0, 42), yticks=range(0, 41, 10))
fig.supxlabel("Vectors deleted", fontsize=8, y=0.07)
fig.legend(*axes[0].get_legend_handles_labels(), loc="upper center", ncol=2,
           bbox_to_anchor=(0.54, 1.06))
fig.tight_layout(w_pad=1)
save(fig, "fig_rebuild")
