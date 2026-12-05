"""Figure 2. How the three forecasts are built from historical dates at the same basin.

The tree gives the steps. The three panels show the result for one real
forecast: the Newaukum River near Chehalis, Washington, issued 15 July 2020
(forecast_example_members.csv and forecast_example_observed.csv).

    python make_figure_02.py              shows the figure and saves it
    python make_figure_02.py --no-show    saves only
"""

from pathlib import Path
import sys

import matplotlib

if "--no-show" in sys.argv:
    matplotlib.use("Agg")

import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
import che_style as che

STEM = "figure_02_forecast_construction"
INK, MEMBER = "#000000", "#2F4858"
MM = 1 / 25.4
WIDTH, HEIGHT = 180.0, 113.0                     # figure size (mm)
PANEL_X, PANEL_W, PANEL_Y, PANEL_H = (14.0, 70.0, 126.0), 50.0, 15.0, 45.0
CENTRE = [x + PANEL_W / 2 for x in PANEL_X]      # 39, 95, 151

ROOT = "Eligible historical dates at the same basin"
# The words follow the manuscript: time of year, closest matches, current
# discharge, same probability, greater probability to closer matches.
MATCH = [
    ("Match by time of year",
     "Take the 101 closest dates.\nKeep each hydrograph at its observed discharge."),
    ("Match by season, discharge on the issue date,\nrecent flow conditions, and dry-spell length",
     "Take the 101 closest matches.\nRescale each hydrograph to current discharge."),
]
FORECASTS = [
    ("seasonal_climatology", "Seasonal climatology", "All 101 hydrographs,\nsame probability."),
    ("equal_weight_analog", "Equal-weight analog ensemble", "All 101 hydrographs,\nsame probability."),
    ("selected_analog", "Selected analog ensemble", "The 40 closest matches, with greater\nprobability for closer matches."),
]


def segment(ax, xs, ys):
    ax.plot(xs, ys, color=INK, lw=0.6, solid_capstyle="butt", zorder=1)


def arrow(ax, x, y_from, y_to):
    ax.annotate("", xy=(x, y_to), xytext=(x, y_from), zorder=3,
                arrowprops=dict(arrowstyle="-|>,head_length=0.45,head_width=0.17", lw=0.6, color=INK,
                                shrinkA=0, shrinkB=0, mutation_scale=9))


def label(ax, x, y, text, size, ha="center"):
    ax.text(x, y, text, fontsize=size, ha=ha, va="center", color=INK, linespacing=1.25, zorder=4)


def members_panel(fig, x, key, members, observed, first):
    """Member hydrographs of one forecast for the example issue date."""
    ax = fig.add_axes([x / WIDTH, PANEL_Y / HEIGHT, PANEL_W / WIDTH, PANEL_H / HEIGHT])
    part = members[members["forecast"].eq(key)]
    paths = part.pivot(index="member_rank", columns="day", values="discharge_mm_day")
    probability = part.groupby("member_rank")["probability"].first()
    issue_discharge = float(observed["observed_mm_day"].iloc[0])
    weighted = key == "selected_analog"
    for rank in probability.sort_values().index:            # most probable members drawn last
        p = probability[rank]
        if p <= 0:
            continue
        days, values = paths.columns.to_numpy(), paths.loc[rank].to_numpy()
        if key != "seasonal_climatology":                   # analog members start at the current discharge
            days, values = np.r_[0, days], np.r_[issue_discharge, values]
        share = p / probability.max()
        ax.plot(days, values, color=MEMBER, zorder=2,
                lw=0.3 + 0.6 * share if weighted else 0.35,
                alpha=0.16 + 0.78 * share if weighted else 0.30)
    ax.plot(observed["day"], observed["observed_mm_day"], color=INK, lw=1.0, zorder=4)
    ax.axhline(float(observed["threshold_mm_day"].iloc[0]), color=INK, lw=0.6, ls=(0, (4, 2)), zorder=3)
    ax.plot(0, issue_discharge, "o", ms=3.4, mfc="white", mec=INK, mew=0.8, zorder=6, clip_on=False)
    ax.set_yscale("log")
    ax.set_xlim(0, 120)
    ax.set_ylim(0.1, 160)
    ax.set_xticks([0, 30, 60, 90, 120])
    ax.set_yticks([0.1, 1, 10, 100], ["0.1", "1", "10", "100"])
    ax.minorticks_off()
    che.style_axes(ax)
    ax.tick_params(labelsize=7, length=2.4, labelleft=first)
    if first:
        ax.set_ylabel("Discharge (mm d$^{-1}$)", fontsize=7.6, labelpad=2)
    return ax


def main():
    che.use()
    plt.rcParams.update({"text.color": INK, "axes.labelcolor": INK, "xtick.labelcolor": INK, "ytick.labelcolor": INK})
    members = pd.read_csv(HERE / "forecast_example_members.csv")
    observed = pd.read_csv(HERE / "forecast_example_observed.csv")
    assert set(members["forecast"]) == {key for key, _, _ in FORECASTS}
    assert members.groupby("forecast")["member_rank"].nunique().eq(101).all()
    totals = members.drop_duplicates(["forecast", "member_rank"]).groupby("forecast")["probability"].sum()
    assert np.allclose(totals, 1.0, atol=1e-4)

    fig = plt.figure(figsize=(WIDTH * MM, HEIGHT * MM))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, WIDTH)
    ax.set_ylim(0, HEIGHT)
    ax.axis("off")

    # ---- the tree
    branch = (CENTRE[1] + CENTRE[2]) / 2                    # the two analog ensembles share one matching step
    ax.add_patch(Rectangle((CENTRE[1] - 42, 103.5), 84, 8, fc="white", ec=INK, lw=0.6, zorder=2))
    label(ax, CENTRE[1], 107.5, ROOT, 8.6)
    segment(ax, [CENTRE[1], CENTRE[1]], [103.5, 99.5])
    segment(ax, [CENTRE[0], branch], [99.5, 99.5])
    arrow(ax, CENTRE[0], 99.5, 94.6)
    arrow(ax, branch, 99.5, 94.6)
    for x, (title, note) in zip((CENTRE[0], branch), MATCH):
        label(ax, x, 92.0, title, 8.2)
        label(ax, x, 84.6, note, 7.4)
    arrow(ax, CENTRE[0], 80.4, 74.4)
    segment(ax, [branch, branch], [80.4, 77.4])
    segment(ax, [CENTRE[1], CENTRE[2]], [77.4, 77.4])
    arrow(ax, CENTRE[1], 77.4, 74.4)
    arrow(ax, CENTRE[2], 77.4, 74.4)

    # ---- the three forecasts, with their members for one real issue date
    for j, (x, (key, title, note)) in enumerate(zip(PANEL_X, FORECASTS)):
        label(ax, x, 71.2, rf"$\mathbf{{({'abc'[j]})}}$ {title}", 8.2, ha="left")
        label(ax, x, 65.3, note, 7.3, ha="left")
        members_panel(fig, x, key, members, observed, first=j == 0)
    label(ax, CENTRE[1], 7.0, "Days after forecast issue", 7.8)

    handles = [
        Line2D([], [], color=INK, lw=1.0, label="Observed discharge"),
        Line2D([], [], color=INK, lw=0, marker="o", ms=3.4, mfc="white", mec=INK, mew=0.8, label="Current discharge"),
        Line2D([], [], color=INK, lw=0.6, ls=(0, (4, 2)), label="Q10 threshold"),
        Line2D([], [], color=MEMBER, lw=0.9, alpha=0.85, label="Ensemble member (panel c: darker means greater probability)"),
    ]
    fig.legend(handles=handles, loc="center", ncol=4, bbox_to_anchor=(CENTRE[1] / WIDTH, 2.3 / HEIGHT),
               fontsize=7.2, handlelength=2.4, columnspacing=1.8, frameon=False)

    output = HERE / "output"
    output.mkdir(exist_ok=True)
    for suffix in ("png", "pdf", "svg"):
        fig.savefig(output / f"{STEM}.{suffix}", dpi=600 if suffix == "png" else None, facecolor="white")
    print("saved to", output)
    if "--no-show" not in sys.argv:
        plt.show()
    return fig


if __name__ == "__main__":
    main()
