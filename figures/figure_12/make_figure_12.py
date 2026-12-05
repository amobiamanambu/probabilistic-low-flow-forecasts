"""Figure 12. Sensitivity to the weight given to each low-flow characteristic.

(a) The ensemble size was selected again under 10,626 combinations of weights
    on the five characteristics (5-point steps, development basins, 2014-2015).
    Each bar shows, for one weight on one characteristic, the share of weight
    combinations that select 60, 40, 30, 20 or 15 members. The weighting
    parameter stayed at 0.25 in every case.
(b, c) The other four ensemble sizes are scored on the evaluation basins
    (2016-2025) against the selected analog ensemble (40 members). Values
    above zero mean a lower (better) score than the selected ensemble.
    Bars are 95% intervals.

Run:  python make_figure_12.py            (shows the figure and saves it)
      python make_figure_12.py --no-show  (saves only)
"""

from pathlib import Path
import sys

import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
import che_style as che

C = che.use()
INK = "#000000"
plt.rcParams.update({"text.color": INK, "axes.labelcolor": INK, "axes.titlecolor": INK,
                     "legend.labelcolor": INK, "xtick.labelcolor": INK, "ytick.labelcolor": INK})

STEM = "figure_12_characteristic_weight_sensitivity"
W_MM, H_MM = 180.0, 141.5
HORIZONS = [30, 60, 90, 120]
CHARACTERISTICS = {"occurrence": "Occurrence", "onset": "Onset", "duration": "Duration",
                   "deficit": "Deficit", "minimum": "Minimum"}
SELECTED = 40
# slate ramp for the smaller ensembles (darkest = the selected 40 members);
# the one larger ensemble has its own muted earth tone
SIZES = (60, 40, 30, 20, 15)
SIZE_COLOUR = {60: "#B9976F", 40: "#2F4858", 30: "#5F7F98", 20: "#9CB4C6", 15: "#D5E0E8"}
LINE = {  # line style, marker and x offset of the other ensemble sizes in (b) and (c)
    60: ((0, (5, 1.4, 1.2, 1.4)), "D", -4.5),
    30: ("-", "o", -1.5),
    20: ((0, (4, 1.6)), "s", 1.5),
    15: ((0, (1.2, 1.3)), "^", 4.5),
}
EDGE = "#2F4858"
BASINS = [("all_tier1_tier2", "b", "all basins"), ("reference_tier1_tier2", "c", "reference basins")]


def mm_axes(fig, left, bottom, width, height):
    """Axes placed by position in millimetres from the lower-left corner."""
    return fig.add_axes([left / W_MM, bottom / H_MM, width / W_MM, height / H_MM])


def main():
    share = pd.read_csv(HERE / "ensemble_size_by_characteristic_weight.csv")
    scores = pd.read_csv(HERE / "evaluation_paired_comparisons.csv")
    counts = pd.read_csv(HERE / "parameter_selection_frequencies.csv").set_index("k")["all_grid_scenarios"]
    scores = scores[scores["baseline"].eq("submitted_maximin") & scores["k"].ne(SELECTED)]
    assert len(scores) == 2 * 5 * 4 * len(LINE)
    assert share.groupby(["characteristic", "weight_percent"])["n_combinations"].sum().eq(
        share.groupby(["characteristic", "weight_percent"])["n_combinations_at_weight"].first()).all()
    n_total = int(counts.sum())
    n_basins = scores.groupby("cohort")["n_basins"].first()

    fig = plt.figure(figsize=(W_MM / 25.4, H_MM / 25.4))
    left, gap, n = 14.5, 2.6, 5
    width = (W_MM - left - 2.2 - gap * (n - 1)) / n
    x0 = [left + j * (width + gap) for j in range(n)]
    row_a, row_b, row_c = 101.0, 49.5, 16.5      # bottom edge of each row (mm)
    height_a, height = 29.5, 25.0                # panel heights (mm)
    label_x = 4.6 / W_MM

    # ---------------------------------------------------------------- (a) selected ensemble size
    for j, (key, name) in enumerate(CHARACTERISTICS.items()):
        ax = mm_axes(fig, x0[j], row_a, width, height_a)
        part = share[share["characteristic"].eq(key)]
        table = part.pivot(index="weight_percent", columns="k", values="n_combinations")
        table = 100 * table.div(table.sum(axis=1), axis=0)
        base = np.zeros(len(table))
        table = table.reindex(columns=SIZES, fill_value=0)
        for k in SIZES:
            ax.bar(table.index, table[k], bottom=base, width=4.1, color=SIZE_COLOUR[k],
                   edgecolor=EDGE, linewidth=0.25, zorder=3)
            base += table[k].to_numpy()
        ax.set_xlim(-4.5, 104.5)
        ax.set_ylim(0, 100)
        ax.set_xticks([0, 25, 50, 75, 100])
        ax.set_yticks([0, 25, 50, 75, 100])
        che.style_axes(ax)
        ax.tick_params(labelsize=7.5, labelleft=j == 0)
        ax.set_title(name, fontsize=8, pad=4)
    fig.text(label_x, (row_a + height_a / 2) / H_MM, "Share of weight\ncombinations (%)",
             rotation=90, ha="center", va="center", fontsize=8, linespacing=1.15)
    fig.text(left / W_MM, (row_a + height_a + 6.6) / H_MM,
             rf"$\mathbf{{(a)}}$ Ensemble size selected under {n_total:,} combinations of weights on the five characteristics",
             fontsize=8.5, va="bottom")
    centre = (left + (W_MM - 2.2)) / 2 / W_MM
    fig.text(centre, (row_a - 7.6) / H_MM, "Weight on the characteristic (%)", ha="center", va="center", fontsize=8)
    handles = [Patch(facecolor=SIZE_COLOUR[k], edgecolor=EDGE, linewidth=0.4,
                     label=(f"{k} members, selected ({counts[k]:,})" if k == SELECTED
                            else f"{k} members ({counts[k]:,})"))
               for k in SIZES]
    fig.legend(handles=handles, loc="center", ncol=5, bbox_to_anchor=(centre, (row_a - 12.7) / H_MM),
               fontsize=7.5, handlelength=1.5, handleheight=0.9, columnspacing=1.6)

    # ---------------------------------------------------------------- (b, c) evaluation of the smaller ensembles
    for bottom, (cohort, letter, label) in zip((row_b, row_c), BASINS):
        for j, (key, name) in enumerate(CHARACTERISTICS.items()):
            ax = mm_axes(fig, x0[j], bottom, width, height)
            ax.axhline(0, color=INK, lw=0.9, zorder=2)
            for k, (style, marker, offset) in LINE.items():
                part = scores[scores["cohort"].eq(cohort) & scores["characteristic"].eq(key)
                              & scores["k"].eq(k)].sort_values("lead_days")
                assert part["lead_days"].tolist() == HORIZONS
                x = part["lead_days"].to_numpy() + offset
                y = part["gain_percent"].to_numpy()
                error = np.vstack((y - part["lower95_percent"], part["upper95_percent"] - y))
                ax.errorbar(x, y, yerr=error, color=EDGE, lw=0.85, linestyle=style, marker=marker,
                            ms=3.4, mfc=SIZE_COLOUR[k], mec=EDGE, mew=0.6, elinewidth=0.65,
                            capsize=1.5, capthick=0.65, zorder=4)
            ax.set_xlim(20, 130)
            ax.set_xticks(HORIZONS)
            ax.set_ylim(-6.2, 6.6)
            ax.set_yticks([-6, -4, -2, 0, 2, 4, 6])
            che.style_axes(ax, grid_axis="y")
            ax.tick_params(labelsize=7.5, labelleft=j == 0, labelbottom=letter == "c")
            if letter == "b":
                ax.set_title(name, fontsize=8, pad=4)
        top = bottom + height + (6.6 if letter == "b" else 1.6)
        fig.text(left / W_MM, top / H_MM,
                 rf"$\mathbf{{({letter})}}$ Scores of the other ensemble sizes, {label} ({n_basins[cohort]:,})",
                 fontsize=8.5, va="bottom")
    fig.text(label_x, (row_c + (row_b + height - row_c) / 2) / H_MM,
             "Score reduction relative to the\nselected analog ensemble (%)",
             rotation=90, ha="center", va="center", fontsize=8, linespacing=1.15)
    fig.text(centre, (row_c - 7.6) / H_MM, "Forecast horizon (days)", ha="center", va="center", fontsize=8)
    handles = [Line2D([], [], color=INK, lw=0.9, label=f"Selected analog ensemble ({SELECTED} members)")]
    handles += [Line2D([], [], color=EDGE, lw=0.85, linestyle=style, marker=marker, ms=3.6,
                       mfc=SIZE_COLOUR[k], mec=EDGE, mew=0.6, label=f"{k} members")
                for k, (style, marker, _) in LINE.items()]
    fig.legend(handles=handles, loc="center", ncol=5, bbox_to_anchor=(centre, (row_c - 12.9) / H_MM),
               fontsize=7.5, handlelength=2.6, columnspacing=1.6)

    che.save(fig, STEM, output_dir=HERE / "output", close=False)
    print("saved to", HERE / "output")
    if "--no-show" not in sys.argv:
        plt.show()


if __name__ == "__main__":
    main()
