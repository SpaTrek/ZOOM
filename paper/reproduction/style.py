"""Consistent, editable vector output for the paper panels."""
import matplotlib as mpl
import matplotlib.pyplot as plt

METHODS = ["Seurat", "VISION", "VAM", "UCell", "scDRS", "ZOOM"]
METHOD_COLORS = dict(
    zip(METHODS, ["#6e99ce", "#eead59", "#8bb7a3", "#c1a0c9", "#d88b97", "#293d66"])
)


def configure():
    mpl.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 8,
            "axes.labelsize": 8,
            "axes.titlesize": 9,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "svg.fonttype": "none",
            "figure.dpi": 120,
            "savefig.dpi": 300,
        }
    )


def save(fig, paths, name):
    for extension in ("pdf", "png"):
        fig.savefig(
            paths.figure(f"{name}.{extension}"), bbox_inches="tight", facecolor="white"
        )
    return fig


def panel(ax, letter):
    ax.text(
        -0.08,
        1.04,
        letter,
        transform=ax.transAxes,
        fontweight="bold",
        fontsize=11,
        va="bottom",
        ha="left",
    )
