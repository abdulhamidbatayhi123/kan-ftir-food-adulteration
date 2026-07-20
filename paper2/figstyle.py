"""Shared publication figure style for Paper #2 (Food Chemistry). Apply once per module at import;
`save()` writes a vector PDF alongside the PNG (Food Chemistry accepts vector artwork)."""
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

RC = {
    "figure.dpi": 150, "savefig.dpi": 300, "savefig.bbox": "tight",
    "font.size": 10, "font.family": "serif", "font.serif": ["Times New Roman", "DejaVu Serif"],
    "axes.titlesize": 11, "axes.labelsize": 10, "legend.fontsize": 8,
    "xtick.labelsize": 9, "ytick.labelsize": 9, "axes.linewidth": 1.0,
    "axes.spines.top": False, "axes.spines.right": False,
    "pdf.fonttype": 42, "ps.fonttype": 42,   # embed editable TrueType in vector output
}


def apply():
    plt.rcParams.update(RC)


def save(fig, path):
    """Save both PNG and vector PDF. `path` may end in any suffix or be a stem."""
    stem = Path(path).with_suffix("")
    fig.savefig(f"{stem}.png", dpi=300, bbox_inches="tight")
    fig.savefig(f"{stem}.pdf", bbox_inches="tight")
