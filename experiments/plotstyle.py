"""
Figure style for the report: static PNGs on a white page.

Categorical colours are the first slots of a colour-blind-validated order (blue, orange, aqua,
yellow), used in this fixed order and never cycled; at most four series per chart. Magnitude
uses one blue ramp, light to dark. Text stays in gray/black inks, never in a series colour.
"""
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt                                  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap           # noqa: E402
from matplotlib.ticker import FuncFormatter                     # noqa: E402

SERIES = ["#257de0", "#f47230", "#00b894", "#f2a600"]
TEXT, TEXT2, GRID, AXIS = "#191919", "#666666", "#e8e8e8", "#bdbdbd"
BLUES = LinearSegmentedColormap.from_list(
    "blues", ["#cce3fd", "#9dc8f7", "#6aabf1", "#338ced", "#2370cd", "#1757ac", "#0e3d7e"])

plt.rcParams.update({
    "figure.dpi": 110, "savefig.dpi": 160, "font.size": 9,
    "axes.edgecolor": AXIS, "axes.labelcolor": TEXT, "axes.titlesize": 10, "axes.titleweight": "bold",
    "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "axes.axisbelow": True,
    "grid.color": GRID, "grid.linewidth": 0.8, "xtick.color": TEXT2, "ytick.color": TEXT2,
    "legend.frameon": False, "lines.linewidth": 2.0, "lines.markersize": 6,
})


def figure(w=6.4, h=3.4, ncols=1, nrows=1):
    fig, ax = plt.subplots(nrows, ncols, figsize=(w, h), constrained_layout=True)
    return fig, ax


def log_y(ax):
    """Log y-axis with plain-number tick labels (0.1, 0.2 ... instead of 2x10^-1)."""
    ax.set_yscale("log")
    def minor(v, _):                                  # label only the 2x and 5x minor ticks
        if v <= 0:
            return ""
        m = v / 10 ** np.floor(np.log10(v))
        return f"{v:g}" if round(m) in (2, 5) else ""

    ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
    ax.yaxis.set_minor_formatter(FuncFormatter(minor))


def bar_labels(ax, bars, fmt="{:.2f}"):
    """Value labels above bars (used selectively: one chart, few bars)."""
    for b in bars:
        h = b.get_height()
        if h == h:                                   # skip NaN
            ax.annotate(fmt.format(h), (b.get_x() + b.get_width() / 2, h), xytext=(0, 2),
                        textcoords="offset points", ha="center", va="bottom", fontsize=7, color=TEXT2)


def heatmap(ax, data, row_labels, col_labels, fmt="{:.2f}", title=None, xlabel=None, ylabel=None):
    """Annotated sequential heatmap (one blue ramp)."""
    im = ax.imshow(data, cmap=BLUES, aspect="auto")
    ax.set_xticks(range(len(col_labels)), [str(c) for c in col_labels])
    ax.set_yticks(range(len(row_labels)), [str(r) for r in row_labels])
    ax.grid(False)
    lo, hi = float(data.min()), float(data.max())
    for i in range(data.shape[0]):
        for j in range(data.shape[1]):
            v = data[i, j]
            dark = hi > lo and (v - lo) / (hi - lo) > 0.55
            ax.text(j, i, fmt.format(v), ha="center", va="center", fontsize=8,
                    color="white" if dark else TEXT)
    if title:
        ax.set_title(title)
    if xlabel:
        ax.set_xlabel(xlabel)
    if ylabel:
        ax.set_ylabel(ylabel)
    return im
