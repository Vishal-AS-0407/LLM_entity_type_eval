"""Margin over the strongest trained baseline on all eight label sets.

Detection and conformance (fuzzy matching), each against the strongest baseline for
that metric, with paired-bootstrap 95% intervals. Source: data/consolidated.json.
"""
from figstyle import COL_W, CONF, DET, INK, INK2, MUTED, clean_axes, plt, save
from ledger import get

C = "consolidated.json"
ROWS = [("scierc", "SciERC"), ("docred", "DocRED"), ("genia", "GENIA"),
        ("crossner_ai", "CrossNER AI"), ("crossner_literature", "CrossNER Literature"),
        ("crossner_music", "CrossNER Music"), ("crossner_politics", "CrossNER Politics"),
        ("crossner_science", "CrossNER Science")]


def main():
    fig, ax = plt.subplots(figsize=(COL_W, 2.75))
    n = len(ROWS)
    off = 0.17
    for i, (key, label) in enumerate(ROWS):
        y = n - 1 - i
        for metric, dy, color, marker, face in [
                ("conf_fuzzy", +off, CONF, "o", CONF),
                ("det_fuzzy", -off, DET, "s", "white")]:
            m = get(C, f"{key}|margins|{metric}")
            ax.plot([m["ci_low"], m["ci_high"]], [y + dy, y + dy], color=color, lw=1.1,
                    solid_capstyle="butt", zorder=2)
            ax.plot(m["diff"], y + dy, marker=marker, ms=4.6, mfc=face, mec=color,
                    mew=1.0, zorder=3, ls="none")
    ax.axvline(0, color=INK2, lw=0.7, zorder=1)
    # separator between the three single-schema benchmarks and the five CrossNER domains
    ax.axhline(n - 3 - 0.5, color=MUTED, lw=0.5, ls=(0, (2, 2)), zorder=1)
    ax.set_yticks(range(n))
    ax.set_yticklabels([lab for _, lab in ROWS][::-1])
    ax.set_xlabel("Margin over the strongest trained extractor (F1)")
    ax.set_xlim(-0.04, 0.18)
    ax.set_ylim(-0.6, n - 0.4)
    clean_axes(ax, "x")
    ax.tick_params(axis="y", length=0)
    # legend in one row above the plot, clear of every mark
    ax.plot([], [], marker="o", ms=4.6, mfc=CONF, mec=CONF, ls="-", color=CONF, lw=1.1,
            label="Conformance (string and type)")
    ax.plot([], [], marker="s", ms=4.6, mfc="white", mec=DET, ls="-", color=DET, lw=1.1,
            label="Detection (string match)")
    ax.legend(loc="lower center", bbox_to_anchor=(0.42, 1.0), ncol=2, handlelength=1.6,
              columnspacing=1.2, borderaxespad=0.15, labelcolor=INK)
    save(fig, "fig_eight_sets")


if __name__ == "__main__":
    main()
