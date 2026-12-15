"""Style graphique commun (palette catégorielle validée, marques fines, grille discrète)."""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

PALETTE = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
GREY = "#8a8a8a"
TEXT = "#191919"


def setup():
    plt.rcParams.update({
        "figure.dpi": 110, "savefig.dpi": 130, "savefig.bbox": "tight",
        "axes.spines.top": False, "axes.spines.right": False,
        "axes.edgecolor": "#bdbdbd", "axes.labelcolor": TEXT, "axes.titleweight": "bold",
        "axes.titlesize": 11, "axes.labelsize": 9.5, "xtick.labelsize": 8.5, "ytick.labelsize": 8.5,
        "xtick.color": "#555555", "ytick.color": "#555555",
        "axes.grid": True, "grid.color": "#e6e6e6", "grid.linewidth": 0.6,
        "lines.linewidth": 2.0, "legend.frameon": False, "legend.fontsize": 8.5,
        "axes.prop_cycle": matplotlib.cycler(color=PALETTE), "font.family": "DejaVu Sans",
    })


def save(fig, path):
    fig.savefig(path)
    plt.close(fig)
