"""What supplying the schema changes, and how a restrictive schema achieves it.

(a) Difference in detection F1 and in conformance F1 between two prompts, with
    paired-bootstrap 95% intervals. Rows marked * are scored against the gold mentions of
    the three retained SciERC types; only detection is shown for them.
(b) Relative reduction in recall caused by the restricted (three-type) prompt, on the
    retained types and on the three deleted catch-all types:
    1 - recall(three types) / recall(reference prompt).
Source: data/ablations_unified.json (round 2; the article's scorer throughout).
"""
from figstyle import COL_W, CONF, DET, INK, INK2, MUTED, clean_axes, plt, save
from ledger import get

U = "ablations_unified.json"


def ab(ds, contrast, metric):
    sec = "scierc_ablation" if ds == "scierc" else "docred_ablation"
    d = get(U, f"{sec}|contrasts|{contrast}|{metric}")
    return d["diff"], d["ci_low"], d["ci_high"]


def rs(contrast, metric="det_fuzzy"):
    d = get(U, f"scierc_restricted|contrasts|retained|{contrast}|{metric}")
    return d["diff"], d["ci_low"], d["ci_high"]


MINUS = "−"
ROWS = [
    (f"SciERC, full {MINUS} none", ab("scierc", "full_schema_minus_no_schema", "det_fuzzy"),
     ab("scierc", "full_schema_minus_no_schema", "conf_fuzzy")),
    (f"SciERC, names {MINUS} none", ab("scierc", "names_only_minus_no_schema", "det_fuzzy"),
     ab("scierc", "names_only_minus_no_schema", "conf_fuzzy")),
    (f"DocRED, full {MINUS} none", ab("docred", "full_schema_minus_no_schema", "det_fuzzy"),
     ab("docred", "full_schema_minus_no_schema", "conf_fuzzy")),
    (f"DocRED, full {MINUS} none, lenient", ab("docred", "full_schema_minus_no_schema", "det_lenient"), None),
    (f"SciERC*, six {MINUS} none", rs("full_schema_minus_no_schema"), None),
    (f"SciERC*, three {MINUS} six", rs("restricted_minus_full_schema"), None),
]


def main():
    fig, (ax, bx) = plt.subplots(2, 1, figsize=(COL_W, 3.9),
                                 gridspec_kw={"height_ratios": [1.7, 1.0], "hspace": 0.75})
    n = len(ROWS)
    off = 0.16
    for i, (label, det, conf) in enumerate(ROWS):
        y = n - 1 - i
        for est, dy, color, marker, face in [(conf, off, CONF, "o", CONF),
                                             (det, -off if conf else 0.0, DET, "s", "white")]:
            if est is None:
                continue
            d, lo, hi = est
            ax.plot([lo, hi], [y + dy, y + dy], color=color, lw=1.1, zorder=2)
            ax.plot(d, y + dy, marker=marker, ms=4.6, mfc=face, mec=color, mew=1.0, ls="none", zorder=3)
    ax.axvline(0, color=INK2, lw=0.7, zorder=1)
    ax.set_yticks(range(n))
    ax.set_yticklabels([r[0] for r in ROWS][::-1])
    ax.set_xlim(-0.06, 0.40)
    ax.set_ylim(-0.6, n - 0.4)
    ax.set_xlabel("Difference in F1")
    clean_axes(ax, "x")
    ax.tick_params(axis="y", length=0)
    ax.plot([], [], marker="o", ms=4.6, mfc=CONF, mec=CONF, color=CONF, lw=1.1, label="Conformance")
    ax.plot([], [], marker="s", ms=4.6, mfc="white", mec=DET, color=DET, lw=1.1, label="Detection")
    ax.legend(loc="lower center", bbox_to_anchor=(0.4, 1.0), ncol=2, handlelength=1.6,
              columnspacing=1.2, borderaxespad=0.15, labelcolor=INK)
    ax.set_title("a", loc="left", x=-0.42, y=1.0, fontsize=8, fontweight="bold", color=INK)

    # (b) selective suppression by the three-type prompt
    S_ = "scierc_restricted|suppression"
    sup = {"Relative to\nsix types": (get(U, f"{S_}|restricted_vs_full_schema|suppression_retained"),
                                      get(U, f"{S_}|restricted_vs_full_schema|suppression_dropped")),
           "Relative to\nno schema": (get(U, f"{S_}|restricted|suppression_retained"),
                                      get(U, f"{S_}|restricted|suppression_dropped"))}
    labels = list(sup)
    w = 0.34
    retained_c, dropped_c = "#c9c8c2", INK2
    for j, lab in enumerate(labels):
        kept, dropped = sup[lab]
        for k, (v, c, name) in enumerate([(kept, retained_c, "Retained types"),
                                          (dropped, dropped_c, "Deleted catchall types")]):
            x = j + (k - 0.5) * (w + 0.04)
            bx.bar(x, v * 100, width=w, color=c, edgecolor="none", zorder=2,
                   label=name if j == 0 else None)
            bx.text(x, v * 100 + 2.0, f"{v * 100:.1f}%", ha="center", va="bottom", fontsize=7, color=INK)
    bx.set_xticks(range(len(labels)))
    bx.set_xticklabels(labels)
    bx.set_ylim(0, 100)
    bx.set_yticks([0, 25, 50, 75, 100])
    bx.set_ylabel("Recall reduction (%)")
    clean_axes(bx, "y")
    bx.tick_params(axis="x", length=0)
    bx.legend(loc="lower center", bbox_to_anchor=(0.45, 1.0), ncol=2, handlelength=1.0,
              columnspacing=1.2, borderaxespad=0.15, labelcolor=INK)
    bx.set_title("b", loc="left", x=-0.42, y=1.0, fontsize=8, fontweight="bold", color=INK)
    # align the plotting areas of the two panels
    fig.canvas.draw()
    pa, pb = ax.get_position(), bx.get_position()
    bx.set_position([pa.x0, pb.y0, pa.width, pb.height])
    bx.set_title("b", loc="left", x=-0.42, y=1.0, fontsize=8, fontweight="bold", color=INK)
    save(fig, "fig_schema_effect")


if __name__ == "__main__":
    main()
