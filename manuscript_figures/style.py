"""Shared style for the manuscript figures (GIRK1/2 vs GIRK2)."""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

COLOR = {"GIRK1/2": "#257de0", "GIRK2": "#f47230"}   # blue, orange
INK = "#191919"     # text and error bars
GREY = "#666666"    # secondary text, reference lines
POINT = "#9a9a9a"   # frames with no residue nearby (Fig. 6B)

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Arial", "Liberation Sans", "Helvetica", "DejaVu Sans"],
    "font.size": 7, "axes.linewidth": 0.6,
    "xtick.major.width": 0.6, "ytick.major.width": 0.6,
    "xtick.major.size": 2.5, "ytick.major.size": 2.5,
    "axes.spines.top": False, "axes.spines.right": False,
    "pdf.fonttype": 42,  # keep text editable in Illustrator
    "text.color": INK, "axes.labelcolor": INK,
    "xtick.color": "#444444", "ytick.color": "#444444", "axes.edgecolor": "#444444",
})


def save(fig, out, dpi=600):
    """Write <out>.png (600 dpi) and <out>.pdf."""
    fig.savefig(f"{out}.png", dpi=dpi, bbox_inches="tight")
    fig.savefig(f"{out}.pdf", bbox_inches="tight")
    print(f"saved {out}.png and {out}.pdf")


def panel_letter(ax, letter, dx=-0.13, dy=1.03):
    ax.text(dx, dy, letter, transform=ax.transAxes, fontsize=10,
            fontweight="bold", ha="right", va="bottom")
