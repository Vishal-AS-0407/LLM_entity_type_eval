"""Shared figure style for the rewrite (adapted from sci_reports/figures/figstyle.py).

Journal rules: sans serif lettering (Liberation Sans, metrically equal to Arial), panel labels as bold
lower case letters, labels with only the first letter capital, vector PDF with embedded fonts.
Widths: 89 mm single column, 182 mm double column.
Colours (validated with the dataviz palette script, light mode, all pairs: CVD dE 24.7, normal dE 33.6):
Qwen3.8-27B blue #2a78d6, gpt-oss-120b orange #eb6834. Trained extractors are one neutral grey that
differs by marker shape, so colour never carries identity alone and the two models stay in front.
"""
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

HERE = Path(__file__).resolve().parent
V2 = HERE.parent
OUT_DIR = PREVIEW_DIR = HERE / "output"
OUT_DIR.mkdir(exist_ok=True)
N = json.loads((V2 / "analysis" / "numbers.json").read_text())

COL_W = 3.5
FULL_W = 7.16
TEXT_W = 5.14  # text width of the manuscript template (372 pt), so lettering prints at its set size
QWEN, GPTOSS = "#2a78d6", "#eb6834"
MODEL = {"qwen": ("Qwen3.8-27B", QWEN, "o"), "gptoss": ("gpt-oss-120b", GPTOSS, "D")}
EXTRACTOR_GREY = "#6e6d69"
INK, INK2, MUTED, GRID = "#0b0b0b", "#52514e", "#8a8984", "#e4e3df"

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Liberation Sans", "Arial", "Helvetica", "DejaVu Sans"],
    "mathtext.fontset": "custom", "mathtext.rm": "Liberation Sans",
    "mathtext.it": "Liberation Sans:italic", "mathtext.bf": "Liberation Sans:bold",
    "font.size": 8, "axes.titlesize": 8, "axes.labelsize": 8, "xtick.labelsize": 7.5,
    "ytick.labelsize": 7.5, "legend.fontsize": 7.5, "axes.linewidth": 0.6, "axes.edgecolor": INK2,
    "axes.labelcolor": INK, "xtick.color": INK2, "ytick.color": INK2, "xtick.major.width": 0.6,
    "ytick.major.width": 0.6, "xtick.major.size": 2.5, "ytick.major.size": 2.5, "lines.linewidth": 1.0,
    "legend.frameon": False, "pdf.fonttype": 42, "ps.fonttype": 42, "savefig.dpi": 600, "figure.dpi": 150,
})


def clean_axes(ax, grid_axis="x"):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    if grid_axis:
        ax.grid(axis=grid_axis, color=GRID, linewidth=0.5, zorder=0)
        ax.set_axisbelow(True)


def panel(ax, letter, x=-0.02, y=1.04):
    ax.text(x, y, letter, transform=ax.transAxes, fontweight="bold", fontsize=10, va="bottom", ha="right")


def save(fig, name):
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    PREVIEW_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT_DIR / f"{name}.pdf", bbox_inches="tight", pad_inches=0.02)
    fig.savefig(PREVIEW_DIR / f"{name}.png", bbox_inches="tight", pad_inches=0.02, dpi=300)
    print("wrote", OUT_DIR / f"{name}.pdf")
