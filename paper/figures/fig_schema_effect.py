"""Fig. 2. Changing the schema moves conformance far more than detection.

a: change in F1 (95% bootstrap interval) for each prompt change, detection and conformance (fuzzy matching),
   both models. b: relative recall drop on each SciERC type when three types are deleted, against the full schema.
Every value comes from analysis/numbers.json (sections A and F).
"""
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

from figstyle import FULL_W, INK2, MODEL, MUTED, N, clean_axes, panel, save

ROWS = [  # (label, source, key)
    ("SciERC: names only\nagainst no schema", "A", "names_only-no_schema"),
    ("SciERC: full schema\nagainst names only", "A", "full_schema-names_only"),
    ("SciERC: full schema\nagainst no schema", "A", "full_schema-no_schema"),
    ("SciERC: allowed labels only\nagainst no schema", "E", "enum_no_schema-no_schema"),
    ("DocRED: full schema\nagainst no schema", "F", "full_schema-no_schema"),
]
SCORES = [("det_fuzzy", "Detection"), ("conf_fuzzy", "Conformance")]
KEPT, DELETED = ["Task", "Method", "Metric"], ["OtherScientificTerm", "Material", "Generic"]
TYPE_LABEL = {}


def contrast(model, src, key, score):
    if src == "A":
        return N["A"][model]["contrasts"][key][score]
    if src == "E":
        return N["A"][model]["allowed_labels"][key][score]
    return N["F"][model][key][score]


fig = plt.figure(figsize=(FULL_W, 3.0))
gs = fig.add_gridspec(1, 3, width_ratios=[1, 1, 1.05], wspace=0.12)
axes = [fig.add_subplot(gs[0, 0]), fig.add_subplot(gs[0, 1])]
axes[1].sharey(axes[0])
y = list(range(len(ROWS)))[::-1]
off = {"qwen": 0.14, "gptoss": -0.14}
for ax, (score, title) in zip(axes, SCORES):
    for m, (name, col, mk) in MODEL.items():
        for yi, (_, src, key) in zip(y, ROWS):
            d = contrast(m, src, key, score)
            ax.errorbar(d["diff"], yi + off[m], xerr=[[d["diff"] - d["ci_low"]], [d["ci_high"] - d["diff"]]],
                        fmt=mk, ms=4.5, color=col, mfc=col, mec="white", mew=0.6, elinewidth=1.0, capsize=0, zorder=3)
    ax.axvline(0, color=INK2, lw=0.6, zorder=2)
    ax.set_xlim(-0.06, 0.45)
    ax.set_xticks([0, 0.1, 0.2, 0.3, 0.4])
    ax.set_title(title, loc="left", fontweight="bold")
    ax.set_xlabel("Change in F1")
    clean_axes(ax, "x")
axes[0].set_yticks(y)
axes[0].set_yticklabels([r[0] for r in ROWS])
axes[0].set_ylim(-0.6, len(ROWS) - 0.4)
plt.setp(axes[1].get_yticklabels(), visible=False)
axes[1].tick_params(axis="y", length=0)
panel(axes[0], "a", x=-0.78)

# b: relative recall drop by type when three types are deleted
ax = fig.add_subplot(gs[0, 2])
types = KEPT + DELETED
yb = list(range(len(types)))[::-1]
for m, (name, col, mk) in MODEL.items():
    drop = N["A"][m]["three_types"]["recall_drop"]["vs_full_schema_by_type"]
    ax.scatter([100 * drop[t] for t in types], [v + off[m] for v in yb], marker=mk, s=22, color=col,
               edgecolor="white", linewidth=0.6, zorder=3)
ax.axhline(2.5, color=MUTED, lw=0.6, ls=(0, (2, 2)))
ax.text(50, 2.62, "Types kept", color=INK2, fontsize=7, va="bottom", ha="center", style="italic")
ax.text(50, 2.38, "Types removed", color=INK2, fontsize=7, va="top", ha="center", style="italic")
ax.set_yticks(yb)
ax.set_yticklabels([TYPE_LABEL.get(t, t) for t in types])
ax.yaxis.tick_right()
ax.set_xlim(0, 102)
ax.set_xticks([0, 25, 50, 75, 100])
ax.set_xlabel("Recall lost against the full schema (%)")
ax.set_title("Reduced schema (SciERC)", loc="left", fontweight="bold")
clean_axes(ax, "x")
ax.spines["right"].set_visible(False)
ax.spines["left"].set_visible(True)
ax.tick_params(axis="y", length=0)
panel(ax, "b", x=-0.03)

handles = [Line2D([], [], marker=mk, ls="", color=col, mec="white", ms=5, label=name) for name, col, mk in MODEL.values()]
fig.legend(handles=handles, loc="upper center", ncol=2, bbox_to_anchor=(0.5, 1.06))
save(fig, "fig_schema_effect")
