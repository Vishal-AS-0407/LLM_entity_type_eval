"""Fig. 1: how the study is set up and scored. Drawn on 1 Dec 2026 at the manuscript's text width (TEXT_W), so that
its lettering prints at 6.8 to 7.6 pt; the earlier version was drawn 7.16 in wide and shrunk to 72% in the PDF.

Lanes are drawn in neutral colours, because blue and orange mean Qwen3.8-27B and gpt-oss-120b in Figs. 2 and 3.
Flow: inputs -> two extraction routes side by side in time (schema in the prompt; trained zero-shot extractors given
the same labels) -> one scorer applied to every system, which alone sees the gold annotation -> outputs.
"""
from matplotlib.patches import FancyBboxPatch

from figstyle import INK, INK2, TEXT_W, plt, save

W, H = TEXT_W, 3.42
LANE_FILL, OURS_EDGE, BASE_EDGE, NEUT_EDGE = "#f1f0ec", "#0b0b0b", "#6e6d69", "#8a8984"
WHITE = "#ffffff"
TITLE, HEAD, BODY = 7.6, 7.2, 6.8


def box(ax, x, y, w, h, fill, edge, lw=0.8, r=0.05, z=1):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle=f"round,pad=0,rounding_size={r}",
                                fc=fill, ec=edge, lw=lw, zorder=z))


def txt(ax, x, y, s, size=BODY, weight="normal", color=INK, ha="center", va="center"):
    ax.text(x, y, s, fontsize=size, fontweight=weight, color=color, ha=ha, va=va, linespacing=1.15, zorder=5)


def arrow(ax, x0, y0, x1, y1, color=INK2, lw=0.8):
    ax.annotate("", xy=(x1, y1), xytext=(x0, y0),
                arrowprops=dict(arrowstyle="-|>", color=color, lw=lw, mutation_scale=7, shrinkA=0, shrinkB=0),
                zorder=4)


def line(ax, xs, ys, color=INK2, lw=0.8):
    ax.plot(xs, ys, color=color, lw=lw, zorder=4, solid_capstyle="butt", solid_joinstyle="miter")


def steps(ax, x0, x1, y, h, items, edge, gap=0.11, numbered=False):
    """Equal boxes from x0 to x1 joined by arrows."""
    n = len(items)
    w = (x1 - x0 - gap * (n - 1)) / n
    for i, (head, body) in enumerate(items):
        x = x0 + i * (w + gap)
        box(ax, x, y, w, h, WHITE, edge, lw=0.6, r=0.04, z=2)
        txt(ax, x + w / 2, y + h - 0.125, f"{i + 1}  {head}" if numbered else head, size=HEAD, weight="bold",
            va="baseline")
        txt(ax, x + w / 2, y + h - 0.17, body, color=INK2, va="top")
        if i:
            arrow(ax, x - gap, y + h / 2, x, y + h / 2, color=edge, lw=0.7)


def main():
    fig = plt.figure(figsize=(W, H))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, W)
    ax.set_ylim(0, H)
    ax.axis("off")
    L, R = 0.02, W - 0.02

    # geometry (inches)
    x_in, w_in = L, 0.80                  # inputs column
    x_ln = x_in + w_in + 0.14             # lanes start
    bus = R - 0.10                        # lanes -> scorer, down the right edge
    x_ln_end = bus - 0.10
    l1_y, l1_h = 2.24, 1.16               # language model lane
    l2_y, l2_h = 1.34, 0.80               # extractor lane
    sc_y, sc_h = 0.42, 0.80               # scorer
    out_y, out_h = 0.01, 0.30             # outputs strip

    # inputs
    box(ax, x_in, l2_y + 0.10, w_in, l1_y + l1_h - l2_y - 0.10, LANE_FILL, NEUT_EDGE)
    cx = x_in + w_in / 2
    txt(ax, cx, 3.20, "Benchmark\ntext", size=HEAD, weight="bold")
    txt(ax, cx, 2.92, "documents\nor sentences", color=INK2, va="top")
    txt(ax, cx, 2.38, "Target\nschema", size=HEAD, weight="bold")
    txt(ax, cx, 2.10, "type names\nwith short\ndefinitions", color=INK2, va="top")

    # lane 1: extraction with the schema in the prompt
    box(ax, x_ln, l1_y, x_ln_end - x_ln, l1_h, LANE_FILL, OURS_EDGE, lw=0.9)
    txt(ax, x_ln + 0.08, l1_y + l1_h - 0.11, "Language models, schema in the prompt", size=TITLE, weight="bold",
        ha="left")
    s1_y, s1_h = l1_y + 0.07, 0.85
    steps(ax, x_ln + 0.07, x_ln_end - 0.07, s1_y, s1_h,
          [("Schema", "full schema\nnames only\nreduced\nschema\nno schema"),
           ("Prompt", "type list\nJSON format\nspan rules and\none example (main\nprompt, SciERC\nand DocRED)"),
           ("Model", "Qwen3.8-27B\ngpt-oss-120b\noptional list\nof allowed\nlabels"),
           ("Parser", "(span, type)\npairs")], OURS_EDGE)

    # lane 2: trained zero shot extractors
    box(ax, x_ln, l2_y, x_ln_end - x_ln, l2_h, LANE_FILL, BASE_EDGE, lw=0.9)
    txt(ax, x_ln + 0.08, l2_y + l2_h - 0.11, "Trained zero shot extractors", size=TITLE, weight="bold", ha="left")
    s2_y, s2_h = l2_y + 0.07, 0.50
    steps(ax, x_ln + 0.07, x_ln_end - 0.07, s2_y, s2_h,
          [("Same type labels", "GLiNER2 also with\ndefinitions; GoLLIE-7B\ndefinitions or guidelines"),
           ("Extractor", "GLiNER-large, GLiNER2\nNuNER Zero, GoLLIE-7B\nspaCy (its own labels)"),
           ("Threshold sweep", "best threshold\nfor each score")], BASE_EDGE)

    # inputs -> both lanes
    arrow(ax, x_in + w_in, s1_y + s1_h / 2, x_ln + 0.07, s1_y + s1_h / 2)
    arrow(ax, x_in + w_in, s2_y + s2_h / 2, x_ln + 0.07, s2_y + s2_h / 2)

    # both lanes -> scorer, through a bus on the right
    line(ax, [x_ln_end, bus], [l1_y + l1_h / 2] * 2, color=OURS_EDGE, lw=0.9)
    line(ax, [x_ln_end, bus], [l2_y + l2_h / 2] * 2, color=BASE_EDGE, lw=0.9)
    line(ax, [bus, bus], [l1_y + l1_h / 2, l2_y - 0.04], color=INK2, lw=0.9)
    arrow(ax, bus, l2_y - 0.04, bus, sc_y + sc_h, color=INK2, lw=0.9)

    # gold annotation -> scorer
    g_w = 0.80
    box(ax, x_in, sc_y + 0.12, g_w, sc_h - 0.24, LANE_FILL, NEUT_EDGE)
    txt(ax, x_in + g_w / 2, sc_y + sc_h / 2 + 0.07, "Gold\nannotation", size=HEAD, weight="bold")
    txt(ax, x_in + g_w / 2, sc_y + sc_h / 2 - 0.13, "human labels", color=INK2)

    # scorer
    x_sc = x_in + g_w + 0.14
    box(ax, x_sc, sc_y, R - x_sc, sc_h, LANE_FILL, INK2, lw=0.9)
    arrow(ax, x_in + g_w, sc_y + sc_h / 2, x_sc + 0.07, sc_y + sc_h / 2)
    txt(ax, x_sc + 0.08, sc_y + sc_h - 0.11, "One scorer for every system", size=TITLE, weight="bold", ha="left")
    steps(ax, x_sc + 0.07, R - 0.07, sc_y + 0.07, 0.50,
          [("Label map", "one label\nrule for\nboth sides"),
           ("Repeats", "distinct\nstrings\nper unit"),
           ("Align", "exact, fuzzy\n(≥ 0.80) or\ncontainment"),
           ("Score", "detection;\nconformance\n(same type)"),
           ("Bootstrap", "5000\nresamples\nof units")], NEUT_EDGE, gap=0.09, numbered=True)

    # outputs
    box(ax, L, out_y, R - L, out_h, LANE_FILL, NEUT_EDGE)
    txt(ax, 0.30, out_y + out_h / 2, "Outputs", size=HEAD, weight="bold", ha="left")
    txt(ax, 0.92, out_y + out_h / 2, "detection F1,  conformance F1,  type accuracy given detection,  "
        "margins with 95% intervals", color=INK2, ha="left")
    arrow(ax, (x_sc + R) / 2, sc_y, (x_sc + R) / 2, out_y + out_h, color=INK2, lw=0.9)

    save(fig, "fig_workflow")


if __name__ == "__main__":
    main()
