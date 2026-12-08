"""Where each system fails, per entity type.

(a) SciERC: type accuracy given detection (of the gold mentions a system located,
    the share it labelled with the right type), per gold type.
(b) GENIA: detection recall per gold type for our prompt, for the same prompt with
    one paragraph stating the cell_line / cell_type convention, and for GLiNER-large.
Source: data/consolidated.json (unified scorer; fuzzy alignment).
"""
from figstyle import BASE, BASE2, BASE3, COL_W, INK, INK2, MUTED, OURS, clean_axes, plt, save
from ledger import get

C = "consolidated.json"


def pt(path, t, metric):
    v = get(C, path)[t]
    if metric == "tagd":
        return v["type_correct"] / v["aligned"] if v["aligned"] else 0.0
    return v["aligned"] / v["gold"]


def best_conf_threshold(system):
    """Threshold at which a trained extractor reaches its highest conformance (fuzzy) on SciERC."""
    by = get(C, f"scierc|systems|{system}")
    return max((t for t, e in by.items() if e.get("typed")), key=lambda t: by[t]["conf_fuzzy"]["f1"])


def main():
    fig, (ax, bx) = plt.subplots(2, 1, figsize=(COL_W, 4.1),
                                 gridspec_kw={"height_ratios": [1.0, 0.86], "hspace": 0.55})

    # (a) SciERC
    types = ["Task", "Method", "Metric", "Material", "OtherScientificTerm", "Generic"]
    names = {"OtherScientificTerm": "OtherSciTerm"}
    systems = [("gpt-oss-120b", "scierc|ours_per_type", OURS, "o", OURS)]
    for lab, sysname, c, mk, face in [("GLiNER2 + definitions", "GLiNER2 (descriptions)", BASE3, "s", "white"),
                                      ("GLiNER2", "GLiNER2", BASE3, "s", BASE3),
                                      ("NuNER Zero", "NuNER Zero", BASE2, "^", BASE2),
                                      ("GLiNER-large", "GLiNER-large", BASE, "D", BASE)]:
        th = best_conf_threshold(sysname)
        systems.append((lab, f"scierc|systems|{sysname}|{th}|per_type", c, mk, face))
    n = len(types)
    for i, t in enumerate(types):
        y = n - 1 - i
        for k, (lab, path, c, mk, fc) in enumerate(systems):
            ax.plot(pt(path, t, "tagd"), y + (2 - k) * 0.15, marker=mk, ms=4.0, mfc=fc, mec=c, mew=0.9,
                    ls="none", zorder=3, label=lab if i == 0 else None)
    ax.axhline(2.5, color=MUTED, lw=0.5, ls=(0, (2, 2)))
    ax.text(0.30, 4.0, "restrictive types", ha="center", va="center", fontsize=7,
            color=INK2, style="italic")
    ax.text(0.37, 1.5, "catchall types", ha="center", va="center", fontsize=7,
            color=INK2, style="italic")
    ax.set_yticks(range(n))
    ax.set_yticklabels([names.get(t, t) for t in types][::-1])
    ax.set_xlim(-0.02, 1.02)
    ax.set_ylim(-0.6, n - 0.4)
    ax.set_xlabel("Type accuracy given detection")
    clean_axes(ax, "x")
    ax.tick_params(axis="y", length=0)
    ax.legend(loc="lower center", bbox_to_anchor=(0.36, 1.0), ncol=3, handlelength=1.0,
              columnspacing=0.8, handletextpad=0.3, borderaxespad=0.15, labelcolor=INK)
    ax.set_title("a", loc="left", x=-0.33, y=1.0, fontsize=8, fontweight="bold", color=INK)

    # (b) GENIA
    gtypes = ["cell_line", "cell_type", "protein", "DNA", "RNA"]
    before = "genia|ours_per_type"
    after = "genia|llm_extra|with convention paragraph|per_type"
    gl = "genia|systems|GLiNER-large|0.4|per_type"
    m = len(gtypes)
    for i, t in enumerate(gtypes):
        y = m - 1 - i
        b, a, g = pt(before, t, "rec"), pt(after, t, "rec"), pt(gl, t, "rec")
        bx.annotate("", xy=(a, y), xytext=(b, y),
                    arrowprops=dict(arrowstyle="-|>", color=OURS, lw=0.9, mutation_scale=7,
                                    shrinkA=3, shrinkB=3))
        bx.plot(b, y, marker="o", ms=4.4, mfc="white", mec=OURS, ls="none", zorder=3,
                label="gpt-oss-120b" if i == 0 else None)
        bx.plot(a, y, marker="o", ms=4.4, mfc=OURS, mec=OURS, ls="none", zorder=3,
                label="+ convention paragraph" if i == 0 else None)
        bx.plot(g, y - 0.22, marker="D", ms=4.0, mfc=BASE, mec=BASE, ls="none", zorder=3,
                label="GLiNER-large" if i == 0 else None)
    bx.set_yticks(range(m))
    bx.set_yticklabels(gtypes[::-1])
    bx.set_xlim(0.25, 0.85)
    bx.set_ylim(-0.6, m - 0.4)
    bx.set_xlabel("Detection recall (GENIA)")
    clean_axes(bx, "x")
    bx.tick_params(axis="y", length=0)
    bx.legend(loc="lower center", bbox_to_anchor=(0.36, 1.0), ncol=3, handlelength=1.0,
              columnspacing=0.8, handletextpad=0.3, borderaxespad=0.15, labelcolor=INK)
    bx.set_title("b", loc="left", x=-0.33, y=1.0, fontsize=8, fontweight="bold", color=INK)

    fig.canvas.draw()
    pa, pb = ax.get_position(), bx.get_position()
    bx.set_position([pa.x0, pb.y0, pa.width, pb.height])
    save(fig, "fig_per_type")


if __name__ == "__main__":
    main()
