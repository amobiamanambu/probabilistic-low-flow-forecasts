# make_figure_07.py
# Figure 7 - basin-level breadth and estimand sensitivity
# for each target and horizon: primary ratio-of-means gain (filled dot),
# mean of basin-specific ratios (open dot) and the share of basins improved
# (bar from 50%). (a) all basins, (b) reference basins

import os
import sys

import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.colors import to_rgb
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

HERE = os.path.dirname(os.path.abspath(__file__))
out_dir = os.path.join(HERE, "output")
os.makedirs(out_dir, exist_ok=True)
stem = "figure_07_breadth_and_sensitivity"

csv_name = "estimand_sensitivity.csv"
for data_dir in (HERE, os.path.join(HERE, "data")):
    if os.path.exists(os.path.join(data_dir, csv_name)):
        break
else:
    sys.exit("Missing input file in " + HERE + ":\n  " + csv_name)

sys.path.insert(0, os.path.join(HERE, ".."))
import che_style as che
che.use()
plt.rcParams.update({"text.color": "#000000", "axes.labelcolor": "#000000",
                     "axes.titlecolor": "#000000", "legend.labelcolor": "#000000"})

ink, gray = "#000000", "#555555"
targets = ["occurrence", "onset", "duration", "deficit", "minimum"]
names = {"occurrence": "Occurrence", "onset": "Onset", "duration": "Duration",
         "deficit": "Deficit", "minimum": "Minimum"}
target_col = {"occurrence": "#2F4858", "onset": "#5B7A92", "duration": "#6F9A93",
              "deficit": "#C29A72", "minimum": "#9E4A3F"}
cohorts = [("all_tier1_tier2", "a", "All basins"), ("reference_tier1_tier2", "b", "Reference basins")]
gap = 0.6          # extra space between targets


def tint(color, f):
    # mix a colour with white; f = 0 keeps it, f = 1 gives white
    r, g, b = to_rgb(color)
    return (r + (1 - r) * f, g + (1 - g) * f, b + (1 - b) * f)


def panel(ax, letter, title, y=1.02):
    ax.text(0, y, rf"$\mathbf{{({letter})}}$ {title}", transform=ax.transAxes, fontsize=8.5,
            ha="left", va="bottom")


d = pd.read_csv(os.path.join(data_dir, csv_name))
d["breadth"] = 100 * d["fraction_basins_improved"]

fig, axs = plt.subplots(1, 4, figsize=(180 / 25.4, 118 / 25.4), sharey=True,
                        gridspec_kw={"width_ratios": [1.5, 0.55, 1.5, 0.55]})
fig.subplots_adjust(wspace=0.08, left=0.13, right=0.99, top=0.93, bottom=0.14)

for k, (cohort, letter, title) in enumerate(cohorts):
    ax, bx = axs[2 * k], axs[2 * k + 1]
    y = 0
    ticks, labels = [], []
    for i, t in enumerate(targets):
        c = target_col[t]
        for a in (ax, bx):
            a.axhspan(y - 0.5, y + 3.5, color=tint(c, 0.9), lw=0, zorder=0)
        g = d[(d["cohort"] == cohort) & (d["target"] == t)].sort_values("lead_days")
        for r in g.itertuples():
            ax.plot([r.mean_basin_ratio_gain_percent, r.gain_percent], [y, y], color=tint(c, 0.45), lw=1.0, zorder=1)
            ax.plot(r.gain_percent, y, "o", ms=4.2, mfc=c, mec=c, zorder=3)
            ax.plot(r.mean_basin_ratio_gain_percent, y, "o", ms=4.2, mfc="white", mec=c, mew=1.0, zorder=3)
            bx.barh(y, r.breadth - 50, left=50, height=0.6, color=tint(c, 0.35), edgecolor="none", zorder=2)
            bx.text(r.breadth + 1.5, y, f"{r.breadth:.0f}", va="center", fontsize=6)
            ticks.append(y)
            labels.append(f"{r.lead_days} d")
            y += 1
        if k == 0:
            ax.text(-0.17, y - 2.5, names[t], transform=ax.get_yaxis_transform(), ha="right", va="center",
                    fontsize=7.8, color=ink)
        if i < len(targets) - 1:
            y += gap

    ax.axvline(0, color=ink, lw=0.6, zorder=2)
    ax.set_xlim(-4, 37)
    ax.set_ylim(y - 0.5, -0.5)
    ax.set_xlabel("Gain (%)")
    ax.tick_params(axis="y", length=0)
    bx.axvline(50, color=ink, lw=0.6)
    bx.set_xlim(50, 112)
    bx.set_xticks([50, 75, 100])
    bx.set_xlabel("Improved (%)")
    bx.tick_params(axis="y", length=0)
    panel(ax, letter, title)

axs[0].set_yticks(ticks, labels)
axs[0].tick_params(axis="y", labelsize=6.3)

fig.legend(handles=[
    Line2D([], [], ls="none", marker="o", ms=4.2, mfc=gray, mec=gray, label="Ratio of mean scores across basins"),
    Line2D([], [], ls="none", marker="o", ms=4.2, mfc="white", mec=gray, mew=1, label="Mean of basin-level score ratios"),
    Patch(facecolor=tint(gray, 0.35), label="Basins with lower scores"),
], loc="lower center", ncol=3, bbox_to_anchor=(0.55, 0.0), columnspacing=2)

fig.savefig(os.path.join(out_dir, stem + ".png"), dpi=1200, bbox_inches="tight", pad_inches=0.03, facecolor="white")
fig.savefig(os.path.join(out_dir, stem + ".pdf"), bbox_inches="tight", pad_inches=0.03, facecolor="white")
fig.savefig(os.path.join(out_dir, stem + ".svg"), bbox_inches="tight", pad_inches=0.03, facecolor="white")
print("saved to", out_dir)

if "--no-show" not in sys.argv:
    plt.show()
