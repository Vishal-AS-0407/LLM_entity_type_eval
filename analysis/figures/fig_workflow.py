"""Fig. 1: study workflow (full width).

Inputs -> two extraction routes (schema-guided language model; trained zero-shot
extractors given the same labels) -> one scorer applied to every system -> outputs.
"""
from matplotlib.patches import FancyBboxPatch

from figstyle import FULL_W, INK, INK2, plt, save

W, H = FULL_W, 2.84
OURS_FILL, OURS_EDGE = "#e3eefb", "#2a78d6"
BASE_FILL, BASE_EDGE = "#fde8de", "#eb6834"
NEUT_FILL, NEUT_EDGE = "#f1f0ec", "#8a8984"
WHITE = "#ffffff"


def box(ax, x, y, w, h, fill, edge, lw=0.8, r=0.06, z=1):
    p = FancyBboxPatch((x, y), w, h, boxstyle=f"round,pad=0,rounding_size={r}",
                       fc=fill, ec=edge, lw=lw, zorder=z)
    ax.add_patch(p)
    return p


def txt(ax, x, y, s, size=8.0, weight="normal", color=INK, ha="center", va="center"):
    ax.text(x, y, s, fontsize=size, fontweight=weight, color=color, ha=ha, va=va,
            linespacing=1.18, zorder=5)


def arrow(ax, x0, y0, x1, y1, color=INK2, lw=0.8):
    ax.annotate("", xy=(x1, y1), xytext=(x0, y0),
                arrowprops=dict(arrowstyle="-|>", color=color, lw=lw, mutation_scale=7,
                                shrinkA=0, shrinkB=0), zorder=4)


def main():
    fig = plt.figure(figsize=(W, H))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, W)
    ax.set_ylim(0, H)
    ax.axis("off")

    # column geometry (inches)
    x_in, w_in = 0.04, 0.92
    x_ln, w_ln = 1.16, 3.50
    x_sc, w_sc = 4.88, 1.42
    x_out, w_out = 6.42, 0.72
    top_y, top_h = 1.60, 1.12          # upper lane: language model
    bot_y, bot_h = 0.40, 1.02          # lower lane: trained extractors

    # inputs
    box(ax, x_in, 0.98, w_in, 1.34, NEUT_FILL, NEUT_EDGE)
    txt(ax, x_in + w_in / 2, 2.15, "Benchmark text", weight="bold")
    txt(ax, x_in + w_in / 2, 2.03, "documents or\nsentences", size=7.4, color=INK2, va="top")
    txt(ax, x_in + w_in / 2, 1.52, "Target schema", weight="bold")
    txt(ax, x_in + w_in / 2, 1.40, "type names with\nshort definitions", size=7.4,
        color=INK2, va="top")
    box(ax, x_in, 0.04, w_in, 0.36, NEUT_FILL, NEUT_EDGE)
    txt(ax, x_in + w_in / 2, 0.22, "Gold annotation", weight="bold")

    # upper lane: schema-guided extraction with a language model
    box(ax, x_ln, top_y, w_ln, top_h, OURS_FILL, OURS_EDGE, lw=0.9)
    txt(ax, x_ln + 0.10, top_y + top_h - 0.15,
        "Extraction with the schema in the prompt", weight="bold", ha="left")
    sub_w, gap = 0.715, 0.13
    sx0 = x_ln + 0.12
    sy, sh = top_y + 0.12, 0.70
    upper = [("Schema", "full schema\nnames only\nrestricted\nno schema"),
             ("Prompt", "type list\nspan rules\none example\nJSON format"),
             ("Model", "gpt-oss-120b\nLlama-3.1-8B\noptional enum\non type field"),
             ("Parser", "(span, type)\npairs")]
    for i, (head, body) in enumerate(upper):
        x = sx0 + i * (sub_w + gap)
        box(ax, x, sy, sub_w, sh, WHITE, OURS_EDGE, lw=0.6, r=0.04, z=2)
        txt(ax, x + sub_w / 2, sy + sh - 0.11, head, size=7.4, weight="bold")
        txt(ax, x + sub_w / 2, sy + sh - 0.21, body, size=7.2, color=INK2, va="top")
        if i:
            arrow(ax, x - gap, sy + sh / 2, x, sy + sh / 2, color=OURS_EDGE)

    # lower lane: trained zero-shot extractors
    box(ax, x_ln, bot_y, w_ln, bot_h, BASE_FILL, BASE_EDGE, lw=0.9)
    txt(ax, x_ln + 0.10, bot_y + bot_h - 0.15, "Trained extractors",
        weight="bold", ha="left")
    lw3, g3 = 1.02, 0.14
    ly, lh = bot_y + 0.10, 0.60
    lower = [("Same type labels", "GLiNER2 also with\ndefinitions; spaCy\nkeeps its own labels"),
             ("Extractor", "GLiNER-large\nGLiNER2, NuNER Zero\nspaCy, GoLLIE-7B"),
             ("Threshold sweep", "best setting\nper metric")]
    for i, (head, body) in enumerate(lower):
        x = sx0 + i * (lw3 + g3)
        box(ax, x, ly, lw3, lh, WHITE, BASE_EDGE, lw=0.6, r=0.04, z=2)
        txt(ax, x + lw3 / 2, ly + lh - 0.11, head, size=7.8, weight="bold")
        txt(ax, x + lw3 / 2, ly + lh - 0.21, body, size=(6.7 if head == "Extractor" else 7.2),
            color=INK2, va="top")
        if i:
            arrow(ax, x - g3, ly + lh / 2, x, ly + lh / 2, color=BASE_EDGE)

    # inputs -> lanes
    arrow(ax, x_in + w_in, 1.92, sx0, sy + sh / 2, color=INK2)
    arrow(ax, x_in + w_in, 1.30, sx0, ly + lh / 2, color=INK2)

    # one scorer
    sc_y, sc_h = 0.04, 2.72
    box(ax, x_sc, sc_y, w_sc, sc_h, NEUT_FILL, INK2, lw=0.9)
    txt(ax, x_sc + w_sc / 2, sc_y + sc_h - 0.15, "One scorer for every system",
        weight="bold", size=7.4)
    steps = [("Canonical types", "same rule for gold\nand predictions", 0.38),
             ("Collapse repeats", "distinct strings per\nunit, both sides", 0.38),
             ("Align strings", "exact, fuzzy (≥ 0.80),\nor substring", 0.38),
             ("Score", "detection: aligned\nconformance: aligned\nand same type", 0.47),
             ("Paired bootstrap", "5,000 resamples\nof units", 0.38)]
    st_gap = 0.07
    y = sc_y + sc_h - 0.31
    for k, (head, body, h) in enumerate(steps):
        y0 = y - h
        box(ax, x_sc + 0.08, y0, w_sc - 0.16, h, WHITE, NEUT_EDGE, lw=0.5, r=0.03, z=2)
        txt(ax, x_sc + 0.16, y - 0.085, f"{k + 1}  {head}", size=7.7, weight="bold", ha="left")
        txt(ax, x_sc + 0.30, y - 0.165, body, size=7.1, color=INK2, ha="left", va="top")
        if k:
            arrow(ax, x_sc + w_sc / 2, y + st_gap, x_sc + w_sc / 2, y, color=INK2, lw=0.6)
        y = y0 - st_gap

    # lanes -> scorer; gold -> scorer
    arrow(ax, x_ln + w_ln, top_y + top_h / 2, x_sc, top_y + top_h / 2, color=OURS_EDGE, lw=0.9)
    arrow(ax, x_ln + w_ln, bot_y + bot_h / 2, x_sc, bot_y + bot_h / 2, color=BASE_EDGE, lw=0.9)
    arrow(ax, x_in + w_in, 0.22, x_sc, 0.22, color=INK2, lw=0.8)

    # outputs
    box(ax, x_out, 0.74, w_out, 1.30, NEUT_FILL, NEUT_EDGE)
    txt(ax, x_out + w_out / 2, 1.90, "Outputs", weight="bold", size=8.0)
    txt(ax, x_out + w_out / 2, 1.78,
        "detection F1\n\nconformance F1\n\ntype accuracy\ngiven detection\n\nmargins with\n95% intervals",
        size=7.1, color=INK2, va="top")
    arrow(ax, x_sc + w_sc, 1.39, x_out, 1.39, color=INK2, lw=0.9)

    save(fig, "fig_workflow")


if __name__ == "__main__":
    main()
