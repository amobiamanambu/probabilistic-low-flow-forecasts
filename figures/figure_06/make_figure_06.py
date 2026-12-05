# make_figure_06.py
# Figure 6 - baseline decomposition across forecast horizons
# each row starts at seasonal climatology (0); the bar is the change from
# state conditioning (uniform state analog vs. climatology) and the arrow is
# the further change from probability sharpening, ending at the selected joint
# forecast (joint vs. climatology). (a) all basins, (b) reference basins

import os
import sys

import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch, Rectangle

HERE = os.path.dirname(os.path.abspath(__file__))
out_dir = os.path.join(HERE, "output")
os.makedirs(out_dir, exist_ok=True)
stem = "figure_06_hidden_baseline_decomposition"

csv_name = "baseline_decomposition.csv"
for data_dir in (HERE, os.path.join(HERE, "data")):
    if os.path.exists(os.path.join(data_dir, csv_name)):
        break
else:
    sys.exit("Missing input file in " + HERE + ":\n  " + csv_name)

sys.path.insert(0, os.path.join(HERE, ".."))
import che_style as che
che.use()
plt.rcParams.update({"text.color": "#000000", "axes.labelcolor": "#000000",
                     "axes.titlecolor": "#000000", "legend.labelcolor": "#000000",
                     "hatch.linewidth": 0.35})

ink, gain_fill, sep_col = "#000000", "#D9D9D9", "#CFCFCF"
targets = ["occurrence", "onset", "duration", "deficit", "minimum"]
names = {"occurrence": "Occurrence", "onset": "Onset", "duration": "Duration",
         "deficit": "Deficit", "minimum": "Minimum"}
bar_h = 0.52       # bar height in row units
gap = 0.6          # extra space between targets


def panel(ax, letter, title, y=1.015):
    ax.text(0, y, rf"$\mathbf{{({letter})}}$ {title}", transform=ax.transAxes, fontsize=8.5,
            ha="left", va="bottom")


d = pd.read_csv(os.path.join(data_dir, csv_name))
d["state"] = d["gain_percent_uniform_vs_seasonal"]
d["total"] = d["gain_percent_joint_vs_seasonal"]
decomposition = pd.read_csv(os.path.join(data_dir, "member_selection_and_weighting.csv"))
decomposition = decomposition.loc[decomposition["baseline"].eq("seasonal_climatology")]
contrasts = decomposition.pivot(index=["cohort", "lead_days", "characteristic"],
                                columns="model", values="gain_percent")

fig, axs = plt.subplots(1, 2, figsize=(180 / 25.4, 112 / 25.4), sharey=True)
fig.subplots_adjust(wspace=0.06, left=0.13, right=0.99, top=0.92, bottom=0.18)

for k, (ax, cohort, letter, title) in enumerate(((axs[0], "all_tier1_tier2", "a", "All basins"),
                                                 (axs[1], "reference_tier1_tier2", "b", "Reference basins"))):
    y = 0
    ticks, labels = [], []
    for i, t in enumerate(targets):
        g = d[(d["cohort"] == cohort) & (d["target"] == t)].sort_values("lead_days")
        for r in g.itertuples():
            comparison = contrasts.loc[(cohort, r.lead_days, t)]
            assert abs(comparison["uniform_state_analog"] - r.state) < 0.001
            assert abs(comparison["submitted_maximin"] - r.total) < 0.001
            # state conditioning: gray bar for a gain, hatched bar for a loss
            if r.state >= 0:
                ax.add_patch(Rectangle((0, y - bar_h / 2), r.state, bar_h, facecolor=gain_fill,
                                       edgecolor=ink, lw=0.45, zorder=2))
            else:
                ax.add_patch(Rectangle((r.state, y - bar_h / 2), -r.state, bar_h, facecolor="white",
                                       edgecolor=ink, lw=0.45, hatch="//////", zorder=2))
            # probability sharpening: arrow to the joint forecast
            ax.annotate("", xy=(r.total, y), xytext=(r.state, y),
                        arrowprops=dict(arrowstyle="-|>", color=ink, lw=0.7, mutation_scale=6,
                                        shrinkA=0, shrinkB=2), zorder=3)
            ax.plot(r.total, y, "o", ms=3.1, mfc=ink, mec=ink, zorder=4)
            ax.plot(comparison["equal_k40"], y - 0.20, "s", ms=2.9, mew=0.75,
                    mfc="white", mec="#1F4E79", zorder=5)
            ax.plot(comparison["k101_tau0.25"], y + 0.20, "D", ms=2.9, mew=0.75,
                    mfc="white", mec="#A94134", zorder=5)
            ticks.append(y)
            labels.append(f"{r.lead_days} d")
            y += 1
        if k == 0:
            ax.text(-0.11, y - 2.5, names[t], transform=ax.get_yaxis_transform(), ha="right", va="center", fontsize=7.8)
        if i < len(targets) - 1:
            ax.axhline(y - 0.5 + gap / 2, color=sep_col, lw=0.5, zorder=0)
            y += gap

    ax.set_ylim(y - 0.5, -0.5)
    ax.axvline(0, color=ink, lw=0.6)
    ax.set_xlim(-40, 62)
    ax.set_xlabel("Score reduction from seasonal climatology (%)")
    ax.tick_params(axis="y", length=0)
    panel(ax, letter, title)

axs[0].set_yticks(ticks, labels)
axs[0].tick_params(axis="y", labelsize=6.2, pad=1)

# legend sits 3 mm higher than the bottom edge to close the gap to the axes
fig.legend(handles=[
    Patch(facecolor=gain_fill, edgecolor=ink, lw=0.45, label="101 equal weights (gain)"),
    Patch(facecolor="white", edgecolor=ink, lw=0.45, hatch="//////", label="101 equal weights (loss)"),
    Line2D([], [], color=ink, lw=0.7, marker=">", ms=3.5, label="Combined change"),
    Line2D([], [], ls="none", marker="s", ms=3.0, mfc="white", mec="#1F4E79", label="40 equal weights"),
    Line2D([], [], ls="none", marker="D", ms=3.0, mfc="white", mec="#A94134", label="101 distance weights"),
    Line2D([], [], ls="none", marker="o", ms=3.1, mfc=ink, mec=ink, label="40 distance weights (selected)"),
], loc="lower center", ncol=3, bbox_to_anchor=(0.55, 0.004), columnspacing=1.7)

fig.savefig(os.path.join(out_dir, stem + ".png"), dpi=1200, bbox_inches="tight", pad_inches=0.03, facecolor="white")
fig.savefig(os.path.join(out_dir, stem + ".pdf"), bbox_inches="tight", pad_inches=0.03, facecolor="white")
fig.savefig(os.path.join(out_dir, stem + ".svg"), bbox_inches="tight", pad_inches=0.03, facecolor="white")
print("saved to", out_dir)

if "--no-show" not in sys.argv:
    plt.show()
