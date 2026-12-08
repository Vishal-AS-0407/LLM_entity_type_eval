"""Shared figure style for the figures of the article.

Changes from the IEEE style, following the Scientific Reports figure guidelines
(rules/SCIREP_RULES.md): sans-serif lettering (Liberation Sans, metrically equal to Arial; TrueType embeds cleanly), and panel
labels set as bold lower-case letters (a, b) by the figure scripts. Sizes are unchanged:
3.5 in (89 mm) and 7.16 in (182 mm) are also the Nature single and double column widths.
Vector PDF with embedded fonts. Colours follow the validated reference palette (first three
categorical slots, all-pairs safe on a white page); every series also differs by
marker so colour never carries identity alone.
"""
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

HERE = Path(__file__).resolve().parent          # analysis/figures
SREP = HERE.parent                               # analysis
REPO = SREP                                      # analysis (data/ and tools/ live here)
OUT_DIR = HERE / "output"
PREVIEW_DIR = HERE / "preview"
sys.path.insert(0, str(REPO / "tools"))

COL_W = 3.5
FULL_W = 7.16

# categorical slots 1-3 (reference palette, light mode)
OURS = "#2a78d6"       # blue: the schema-prompted LLM
BASE = "#eb6834"       # orange: GLiNER-large / strongest baseline
BASE2 = "#1baf7a"      # aqua: NuNER Zero
BASE3 = "#8e5bb5"      # purple: GLiNER2
# text and structure
INK = "#0b0b0b"
INK2 = "#52514e"
MUTED = "#8a8984"
GRID = "#e4e3df"
DET = "#52514e"        # detection marks: dark neutral
CONF = OURS            # conformance marks: blue

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Liberation Sans", "Arial", "Helvetica", "DejaVu Sans"],
    "mathtext.fontset": "custom",
    "mathtext.rm": "Liberation Sans",
    "mathtext.it": "Liberation Sans:italic",
    "mathtext.bf": "Liberation Sans:bold",
    "font.size": 8.5,
    "axes.titlesize": 8.5,
    "axes.labelsize": 8.5,
    "xtick.labelsize": 8,
    "ytick.labelsize": 8,
    "legend.fontsize": 8,
    "axes.linewidth": 0.6,
    "axes.edgecolor": INK2,
    "axes.labelcolor": INK,
    "xtick.color": INK2,
    "ytick.color": INK2,
    "xtick.major.width": 0.6,
    "ytick.major.width": 0.6,
    "xtick.major.size": 2.5,
    "ytick.major.size": 2.5,
    "lines.linewidth": 1.0,
    "legend.frameon": False,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "savefig.dpi": 600,
    "figure.dpi": 150,
})


def clean_axes(ax, grid_axis="x"):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    if grid_axis:
        ax.grid(axis=grid_axis, color=GRID, linewidth=0.5, zorder=0)
        ax.set_axisbelow(True)


def save(fig, name):
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    PREVIEW_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT_DIR / f"{name}.pdf", bbox_inches="tight", pad_inches=0.02)
    fig.savefig(PREVIEW_DIR / f"{name}.png", bbox_inches="tight", pad_inches=0.02, dpi=300)
    print("wrote", OUT_DIR / f"{name}.pdf")
