# make_figure_10.py
# Figure 10 - secondary neural comparison with the selected joint rule
# gain of the standard LSTM and MC-LSTM over the coherent joint rule for each
# target and horizon, with paired 95% intervals. (a) all basins, (b) reference
# basins. Filled markers are significant changes, open markers are not.

import os
import sys

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

HERE = os.path.dirname(os.path.abspath(__file__))
out_dir = os.path.join(HERE, "output")
os.makedirs(out_dir, exist_ok=True)
stem = "figure_10_neural_stress_test"

csv_name = "neural_comparisons.csv"
for data_dir in (HERE, os.path.join(HERE, "data")):
    if os.path.exists(os.path.join(data_dir, csv_name)):
        break
else:
    sys.exit("Missing input file in " + HERE + ":\n  " + csv_name)

sys.path.insert(0, os.path.join(HERE, ".."))
sys.path.insert(0, HERE)          # the copy of che_style.py in this folder is used first
import che_style as che
che.use()
plt.rcParams.update({"text.color": "#000000", "axes.labelcolor": "#000000",
                     "axes.titlecolor": "#000000", "legend.labelcolor": "#000000"})

ink, gray, grid_col = "#000000", "#555555", "#E4E4E4"
targets = ["occurrence", "onset", "duration", "deficit", "minimum"]
names = {"occurrence": "Occurrence", "onset": "Onset", "duration": "Duration",
         "deficit": "Deficit", "minimum": "Minimum"}
target_col = {"occurrence": "#2F4858", "onset": "#5B7A92", "duration": "#6F9A93",
              "deficit": "#C29A72", "minimum": "#9E4A3F"}
models = [("standard_lstm_ensemble", "Standard LSTM", "#2F4858", "o"),
          ("mc_lstm_ensemble", "MC-LSTM", "#D0803A", "s")]
cohorts = [("all_tier1_tier2", "a", "All basins"), ("reference_tier1_tier2", "b", "Reference basins")]
leads = [30, 60, 90, 120]
# minimum flow needs a wider scale than the four chronology targets
ylims = {"minimum": (-16, 17)}
small = (-4, 2.5)


def panel(ax, letter, title, y=1.02):
    ax.text(0, y, rf"$\mathbf{{({letter})}}$ {title}", transform=ax.transAxes, fontsize=8.5,
            ha="left", va="bottom")


d = pd.read_csv(os.path.join(data_dir, csv_name))
for col in ("significant_improvement", "significant_degradation"):
    d[col] = d[col].astype(str).str.lower().eq("true")
d["significant"] = d["significant_improvement"] | d["significant_degradation"]
for target_rows, original, key in (
    (d.loc[d["target"].ne("minimum")], small, "other"),
    (d.loc[d["target"].eq("minimum")], ylims["minimum"], "minimum"),
):
    lower = float(target_rows["lower95_percent"].min())
    upper = float(target_rows["upper95_percent"].max())
    ylims[key] = (min(original[0], lower * 1.04), max(original[1], upper * 1.04))

fig, axs = plt.subplots(2, 5, figsize=(180 / 25.4, 94 / 25.4), sharex=True)
fig.subplots_adjust(wspace=0.32, hspace=0.2, left=0.075, right=0.99, top=0.9, bottom=0.2)

for r, (cohort, letter, title) in enumerate(cohorts):
    for j, t in enumerate(targets):
        ax = axs[r, j]
        ax.axhline(0, color=ink, lw=0.6)
        for model, label, c, mk in models:
            g = d[(d["candidate_model"] == model) & (d["cohort"] == cohort) & (d["target"] == t)].sort_values("lead_days")
            x = g["lead_days"].to_numpy()
            ax.fill_between(x, g["lower95_percent"], g["upper95_percent"], color=c, alpha=0.15, lw=0)
            ax.plot(x, g["gain_percent"], color=c, lw=1.0, zorder=3)
            for row in g.itertuples():
                ax.plot(row.lead_days, row.gain_percent, mk, ms=3.4, mfc=c if row.significant else "white",
                        mec=c, mew=0.8, zorder=4)
        ax.set_ylim(*ylims.get(t, ylims["other"]))
        ax.set_xticks(leads)
        ax.set_xlim(22, 128)
        ax.tick_params(axis="x", labelsize=6.4)
        ax.grid(axis="y", color=grid_col, lw=0.4)
        ax.set_axisbelow(True)
        if r == 0:
            ax.set_title(names[t], fontsize=8, pad=4, color=ink)
    panel(axs[r, 0], letter, title, y=1.17 if r == 0 else 1.02)

axs[1, 2].set_xlabel("Forecast horizon (days)")
fig.supylabel("Score reduction vs. selected analog ensemble (%)", x=0.012, y=0.55, fontsize=8)

fig.legend(handles=[
    Line2D([], [], color=models[0][2], lw=1, marker="o", ms=3.4, label="Standard LSTM"),
    Line2D([], [], color=models[1][2], lw=1, marker="s", ms=3.4, label="MC-LSTM"),
    Line2D([], [], ls="none", marker="o", ms=3.4, mfc=gray, mec=gray, label="Significant"),
    Line2D([], [], ls="none", marker="o", ms=3.4, mfc="white", mec=gray, mew=0.8, label="Not significant"),
    Patch(color=gray, alpha=0.2, label="95% interval"),
], loc="lower center", ncol=5, bbox_to_anchor=(0.53, 0.045), columnspacing=1.6)

fig.savefig(os.path.join(out_dir, stem + ".png"), dpi=1200, bbox_inches="tight", pad_inches=0.03, facecolor="white")
fig.savefig(os.path.join(out_dir, stem + ".pdf"), bbox_inches="tight", pad_inches=0.03, facecolor="white")
fig.savefig(os.path.join(out_dir, stem + ".svg"), bbox_inches="tight", pad_inches=0.03, facecolor="white")
print("saved to", out_dir)

if "--no-show" not in sys.argv:
    plt.show()
