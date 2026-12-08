"""Fig. 3. Both models against the strongest trained extractor.

a: margin in F1 over the strongest trained extractor on each of the eight label sets (95% bootstrap interval),
   detection and conformance under fuzzy matching. b: type accuracy given detection by SciERC type, both models
   and four trained extractors (each at its threshold with the highest conformance F1).
Every value comes from analysis/numbers.json (section G).
"""
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

from figstyle import EXTRACTOR_GREY, FULL_W, INK2, MODEL, N, clean_axes, panel, save

SETS = {"scierc": "SciERC", "docred": "DocRED", "genia": "GENIA", "crossner_ai": "CrossNER AI",
        "crossner_literature": "CrossNER literature", "crossner_music": "CrossNER music",
        "crossner_politics": "CrossNER politics", "crossner_science": "CrossNER science"}
SCORES = [("det_fuzzy", "Detection margin"), ("conf_fuzzy", "Conformance margin")]
EXTRACTORS = {"GLiNER-large": ("GLiNER-large", "s", EXTRACTOR_GREY),
              "NuNER Zero": ("NuNER Zero", "^", "none"),
              "GLiNER2": ("GLiNER2, names only", "v", "none"),
              "GLiNER2 (descriptions)": ("GLiNER2 with definitions", "X", EXTRACTOR_GREY)}
TYPES = ["Task", "Method", "Metric", "Material", "OtherScientificTerm", "Generic"]
TYPE_LABEL = {}

fig = plt.figure(figsize=(FULL_W, 3.1))
gs = fig.add_gridspec(1, 3, width_ratios=[1, 1, 1.05], wspace=0.12)
axes = [fig.add_subplot(gs[0, 0]), fig.add_subplot(gs[0, 1])]
axes[1].sharey(axes[0])
y = list(range(len(SETS)))[::-1]
off = {"qwen": 0.14, "gptoss": -0.14}
for ax, (score, title) in zip(axes, SCORES):
    for m, (name, col, mk) in MODEL.items():
        for yi, ls in zip(y, SETS):
            d = N["G"][ls][m]["margins"][score]
            ax.errorbar(d["diff"], yi + off[m], xerr=[[d["diff"] - d["ci_low"]], [d["ci_high"] - d["diff"]]],
                        fmt=mk, ms=4.5, color=col, mfc=col, mec="white", mew=0.6, elinewidth=1.0, capsize=0, zorder=3)
    ax.axvline(0, color=INK2, lw=0.6, zorder=2)
    ax.set_title(title, loc="left", fontweight="bold")
    ax.set_xlabel("Model F1 minus extractor F1")
    clean_axes(ax, "x")
lo = min(N["G"][ls][m]["margins"][s]["ci_low"] for ls in SETS for m in MODEL for s, _ in SCORES)
hi = max(N["G"][ls][m]["margins"][s]["ci_high"] for ls in SETS for m in MODEL for s, _ in SCORES)
for ax in axes:
    ax.set_xlim(min(-0.02, lo - 0.02), hi + 0.02)
axes[0].set_yticks(y)
axes[0].set_yticklabels(list(SETS.values()))
axes[0].set_ylim(-0.6, len(SETS) - 0.4)
plt.setp(axes[1].get_yticklabels(), visible=False)
axes[1].tick_params(axis="y", length=0)
panel(axes[0], "a", x=-0.52)

# b: type accuracy given detection by type on SciERC
ax = fig.add_subplot(gs[0, 2])
G = N["G"]["scierc"]
yb = list(range(len(TYPES)))[::-1]
# one row per system inside each type, so that no two markers share a height (reviewer point m17)
step = {"qwen": 0.375, "gptoss": 0.225, "GLiNER-large": 0.075, "NuNER Zero": -0.075, "GLiNER2": -0.225,
        "GLiNER2 (descriptions)": -0.375}


def acc(v):
    return v["type_correct"] / v["aligned"] if v.get("aligned") else None


for m, (name, col, mk) in MODEL.items():
    pt = G[m]["per_type"]
    ax.scatter([100 * acc(pt[t]) for t in TYPES], [v + step[m] for v in yb], marker=mk, s=15, color=col,
               edgecolor="white", linewidth=0.6, zorder=4)
for s, (name, mk, face) in EXTRACTORS.items():
    by = G["systems"][s]
    th = max(by, key=lambda t: by[t]["conf_fuzzy"]["f1"] if "conf_fuzzy" in by[t] else -1)
    pt = by[th]["per_type"]
    ax.scatter([100 * acc(pt[t]) for t in TYPES], [v + step[s] for v in yb], marker=mk, s=13,
               facecolor=face, edgecolor=EXTRACTOR_GREY, linewidth=0.8, zorder=3)
for v in yb[:-1]:
    ax.axhline(v - 0.5, color="#e4e3df", lw=0.5, zorder=1)
ax.set_ylim(-0.5, len(TYPES) - 0.5)
ax.set_yticks(yb)
ax.set_yticklabels([TYPE_LABEL.get(t, t) for t in TYPES])
ax.yaxis.tick_right()
ax.set_xlim(-2, 102)
ax.set_xticks([0, 25, 50, 75, 100])
ax.set_xlabel("Correct type among mentions found (%)")
ax.set_title("Type accuracy by type (SciERC)", loc="left", fontweight="bold")
clean_axes(ax, "x")
ax.tick_params(axis="y", length=0)
panel(ax, "b", x=-0.03)

handles = [Line2D([], [], marker=mk, ls="", color=col, mec="white", ms=5, label=name) for name, col, mk in MODEL.values()]
handles += [Line2D([], [], marker=mk, ls="", mfc=face, mec=EXTRACTOR_GREY, color=EXTRACTOR_GREY, ms=5, label=name)
            for name, mk, face in EXTRACTORS.values()]
fig.legend(handles=handles, loc="upper center", ncol=6, bbox_to_anchor=(0.5, 1.06), columnspacing=1.0, handletextpad=0.3)
save(fig, "fig_margins")
