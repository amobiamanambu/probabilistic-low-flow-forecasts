"""Figure 11. Sensitivity of the score reductions to the low-flow threshold.

The selected analog ensemble (40 nearest members, weighting parameter 0.25) is
scored again under four other threshold definitions: the 5th and 20th
percentiles of the record through 2015, and the 10th percentile estimated from
1980-2009 and from 1996-2015. Each line is the score reduction of the selected
analog ensemble relative to one comparison forecast, with its 95% interval.
Minimum discharge is not shown because it does not depend on the threshold.

Run:  python make_figure_11.py            (shows the figure and saves it)
      python make_figure_11.py --no-show  (saves only)
"""

from pathlib import Path
import sys

import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
import che_style as che

C = che.use()
INK = "#000000"
plt.rcParams.update({"text.color": INK, "axes.labelcolor": INK, "axes.titlecolor": INK,
                     "legend.labelcolor": INK, "xtick.labelcolor": INK, "ytick.labelcolor": INK})

STEM = "figure_11_threshold_sensitivity"
HORIZONS = [30, 60, 90, 120]
CHARACTERISTICS = {"occurrence": "Occurrence", "onset": "Onset",
                   "duration": "Duration", "deficit": "Deficit"}
BASINS = "all_tier1_tier2"
ROWS = [
    ("uniform_state_analog", "a", "Relative to the equal-weight analog ensemble", (0, 16), [0, 4, 8, 12, 16]),
    ("seasonal_climatology", "b", "Relative to seasonal climatology", (-7, 64), [0, 15, 30, 45, 60]),
]
# colour = threshold percentile (red: drier, stricter; blue: wetter, looser);
# dashed lines with open markers = the same 10th percentile from another period
THRESHOLDS = {
    #  key            label               colour     line style        marker  filled  offset  width  order
    "q05_full":      ("Q5",               "#9E4A3F", "-",              "o",    True,   -4.4,   0.95,  4),
    "q20_full":      ("Q20",              "#3F6C8F", "-",              "o",    True,   -2.2,   0.95,  4),
    "original":      ("Q10 (original)",   INK,       "-",              "o",    True,    0.0,   1.3,   3),
    "q10_1980_2009": ("Q10, 1980–2009", "#3E8279", (0, (4, 1.6)),    "s",    False,   2.2,   0.95,  5),
    "q10_1996_2015": ("Q10, 1996–2015", "#B5843C", (0, (1.2, 1.2)),  "D",    False,   4.4,   0.95,  5),
}
LEGEND_ORDER = ["q05_full", "original", "q20_full", "q10_1980_2009", "q10_1996_2015"]


def load():
    scores = pd.read_csv(HERE / "threshold_sensitivity_scores.csv")
    scores = scores[scores["cohort"].eq(BASINS) & scores["target"].isin(CHARACTERISTICS)]
    keys = ["scenario", "baseline", "target", "lead_days"]
    assert len(scores) == 5 * 2 * 4 * 4 and not scores.duplicated(keys).any()
    limits = scores[["lower95_percent", "gain_percent", "upper95_percent"]].to_numpy()
    assert np.isfinite(limits).all() and (np.diff(limits, axis=1) >= 0).all()
    return scores


def main():
    scores = load()
    fig, axs = che.subplots(nrows=2, ncols=4, height_mm=108, sharex=True, sharey="row")
    fig.subplots_adjust(left=0.066, right=0.988, top=0.892, bottom=0.172, wspace=0.07, hspace=0.27)

    for i, (baseline, letter, heading, ylim, yticks) in enumerate(ROWS):
        for j, (target, name) in enumerate(CHARACTERISTICS.items()):
            ax = axs[i, j]
            ax.axhline(0, color=INK, lw=0.6, zorder=2)
            for key, (_, colour, style, marker, filled, offset, width, order) in THRESHOLDS.items():
                part = scores[scores["scenario"].eq(key) & scores["baseline"].eq(baseline)
                              & scores["target"].eq(target)].sort_values("lead_days")
                assert part["lead_days"].tolist() == HORIZONS
                x = part["lead_days"].to_numpy() + offset
                y = part["gain_percent"].to_numpy()
                error = np.vstack((y - part["lower95_percent"], part["upper95_percent"] - y))
                ax.errorbar(x, y, yerr=error, color=colour, lw=width, linestyle=style,
                            marker=marker, ms=3.0 if marker == "o" else 2.7,
                            mfc=colour if filled else "white", mec=colour, mew=0.65,
                            elinewidth=0.7, capsize=1.5, capthick=0.7, zorder=order)
            ax.set_xticks(HORIZONS)
            ax.set_xlim(20, 130)
            ax.set_ylim(*ylim)
            ax.set_yticks(yticks)
            che.style_axes(ax, grid_axis="y")
            ax.tick_params(labelsize=7.5)
            if i == 0:
                ax.set_title(name, fontsize=8, pad=4)
        axs[i, 0].set_ylabel("Score reduction (%)")
        top = axs[i, 0].get_position().y1
        fig.text(0.066, top + (0.055 if i == 0 else 0.017),
                 rf"$\mathbf{{({letter})}}$ {heading}", fontsize=8.5, va="bottom")

    fig.text(0.527, 0.094, "Forecast horizon (days)", ha="center", va="center", fontsize=8)
    handles = []
    for key in LEGEND_ORDER:
        label, colour, style, marker, filled, _, width, _ = THRESHOLDS[key]
        handles.append(Line2D([], [], color=colour, lw=width, linestyle=style, marker=marker,
                              ms=3.4, mfc=colour if filled else "white", mec=colour, mew=0.7,
                              label=label))
    fig.legend(handles=handles, loc="lower center", ncol=5, bbox_to_anchor=(0.527, 0.006),
               handlelength=2.6, columnspacing=1.9, fontsize=7.5)

    che.save(fig, STEM, output_dir=HERE / "output", close=False)
    print("saved to", HERE / "output")
    if "--no-show" not in sys.argv:
        plt.show()


if __name__ == "__main__":
    main()
