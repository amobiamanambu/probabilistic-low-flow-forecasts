# make_figure_09.py
# Figure 9 - one station forecast case in the context of all cases
# (a) 15 highest-weight historical futures and observed streamflow,
# (b) cumulative Q10 risk, (c) window minimum, (d) event frequency across
# all cases, (e) continental reliability.
# The four horizons are nested windows, not forecasts for a single day.
# The case was picked by its forecast probability, not by its outcome.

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
stem = "figure_09_named_gages_within_regions"

needed = ["case_daily.csv", "case_top_weighted_paths.csv", "case_window_minimum.csv", "case_metadata.csv",
          "population_occurrence_metrics.csv", "population_occurrence_reliability.csv"]
for data_dir in (HERE, os.path.join(HERE, "data")):
    if all(os.path.exists(os.path.join(data_dir, f)) for f in needed):
        break
else:
    missing = [f for f in needed if not os.path.exists(os.path.join(HERE, f))]
    sys.exit("Missing input files in " + HERE + ":\n  " + "\n  ".join(missing))

sys.path.insert(0, os.path.join(HERE, ".."))
import che_style as che
che.use()
plt.rcParams.update({"text.color": "#000000", "axes.labelcolor": "#000000",
                     "axes.titlecolor": "#000000", "legend.labelcolor": "#000000"})

ink, gray, grid_col = "#000000", "#555555", "#E4E4E4"
path_col, thr_col, below_col = "#5B7A92", "#D0803A", "#C8906B"
prob_col, med_col, band_col = "#6F9A93", "#2F4858", "#D3E1EC"
hz_col = {30: "#2F4858", 60: "#6F9A93", 90: "#D0803A", 120: "#9E4A3F"}
leads = [30, 60, 90, 120]
dashed = (0, (4, 2))


def panel(ax, letter, title, y=1.02):
    ax.text(0, y, rf"$\mathbf{{({letter})}}$ {title}", transform=ax.transAxes, fontsize=8.5,
            ha="left", va="bottom")


def legend_below(ax, handles, ncol=1, y=-0.3):
    ax.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, y), ncol=ncol, fontsize=6.3,
              handlelength=1.5, columnspacing=0.7, labelspacing=0.25, handletextpad=0.35, borderaxespad=0)


def grid_y(ax):
    ax.grid(axis="y", color=grid_col, lw=0.4)
    ax.set_axisbelow(True)


# ---------------------------------------------------------------- data
daily = pd.read_csv(os.path.join(data_dir, "case_daily.csv"))
daily["observed_below"] = daily["observed_below"].astype(str).str.lower().eq("true")
paths = pd.read_csv(os.path.join(data_dir, "case_top_weighted_paths.csv"))
minimum = pd.read_csv(os.path.join(data_dir, "case_window_minimum.csv")).sort_values("horizon")
meta = pd.read_csv(os.path.join(data_dir, "case_metadata.csv")).iloc[0]
metrics = pd.read_csv(os.path.join(data_dir, "population_occurrence_metrics.csv"))
rel = pd.read_csv(os.path.join(data_dir, "population_occurrence_reliability.csv"))
thr = float(daily["threshold"].iloc[0])

station = str(meta["station"]).replace(", Washington", ", WA")
issue = pd.to_datetime(meta["issue_date"])
case_title = f"{station}, issued {issue.day} {issue.strftime('%B %Y')}"

fig = plt.figure(figsize=(180 / 25.4, 150 / 25.4))
top = fig.add_gridspec(1, 1, left=0.075, right=0.985, top=0.955, bottom=0.53)
bot = fig.add_gridspec(1, 4, left=0.075, right=0.985, top=0.39, bottom=0.17, wspace=0.55)

# ---------------------------------------------------------------- (a) historical futures
ax = fig.add_subplot(top[0])
for _, g in paths.sort_values(["path_rank", "day"]).groupby("path_rank"):
    w = float(g["relative_weight"].iloc[0])
    ax.plot(g["day"], g["streamflow_mm_day"], color=path_col, lw=0.45 + 0.4 * w, alpha=0.18 + 0.4 * w, zorder=2)
ax.axhline(thr, color=thr_col, lw=0.9, ls=dashed, zorder=4)
ax.fill_between(daily["day"], thr, daily["observed"], where=daily["observed_below"], color=below_col,
                alpha=0.55, interpolate=True, lw=0, zorder=4)
ax.plot(daily["day"], daily["observed"], color=ink, lw=1.25, zorder=5)
for L in leads[:-1]:
    ax.axvline(L, color=hz_col[L], lw=0.6, ls=":", zorder=1)
vals = np.concatenate([daily["observed"], daily["q10"], paths["streamflow_mm_day"]])
vals = vals[vals > 0]
ax.set_yscale("log")
ax.set_ylim(np.quantile(vals, 0.003) * 0.75, np.quantile(vals, 0.997) * 1.35)
ax.set_xlim(0, 120)
ax.set_xticks(range(0, 121, 20))
ax.set_xlabel("Days after forecast issue")
ax.set_ylabel("Streamflow (mm d$^{-1}$)")
ax.grid(axis="y", which="major", color=grid_col, lw=0.4)
ax.set_axisbelow(True)
panel(ax, "a", case_title)
ax.legend(handles=[
    Line2D([], [], color=path_col, lw=0.9, alpha=0.6, label="15 highest-weight historical ensemble members"),
    Line2D([], [], color=ink, lw=1.25, label="Observed streamflow"),
    Line2D([], [], color=thr_col, lw=0.9, ls=dashed, label="10th-percentile threshold"),
    Patch(color=below_col, alpha=0.55, label="Observed at or below threshold"),
], loc="upper center", bbox_to_anchor=(0.5, -0.14), ncol=4, fontsize=6.7, handlelength=1.8,
    columnspacing=1.2, borderaxespad=0)

axs = [fig.add_subplot(bot[i]) for i in range(4)]

# ---------------------------------------------------------------- (b) cumulative risk
ax = axs[0]
ax.plot(daily["day"], daily["cumulative_probability"], color=prob_col, lw=1.4, zorder=3)
ax.step(daily["day"], daily["observed_event_by_day"], where="post", color=ink, lw=1.0, ls=dashed, zorder=2)
# label offsets keep each number clear of the curves
offsets = {30: (-5, 3, "right", "bottom"), 60: (0, 6, "center", "bottom"),
           90: (0, -6, "center", "top"), 120: (-2, 6, "right", "bottom")}
for L in leads:
    p = float(daily.loc[daily["day"] == L, "cumulative_probability"].iloc[0])
    ax.plot(L, p, "o", ms=4.2, mfc=hz_col[L], mec="white", mew=0.5, zorder=4)
    dx, dy, ha, va = offsets[L]
    ax.annotate(f"{p:.2f}", (L, p), xytext=(dx, dy), textcoords="offset points", ha=ha, va=va,
                fontsize=6.6, color=ink)
ax.set_xlim(0, 123)
ax.set_ylim(-0.03, 1.06)
ax.set_xticks([0, 40, 80, 120])
ax.set_xlabel("Days after issue")
ax.set_ylabel("Probability")
grid_y(ax)
panel(ax, "b", "Cumulative Q10 risk")
legend_below(ax, [Line2D([], [], color=prob_col, lw=1.4, label="Forecast P(Q10 crossed by day t)"),
                  Line2D([], [], color=ink, lw=1.0, ls=dashed, label="Observed crossing")])

# ---------------------------------------------------------------- (c) window minimum
ax = axs[1]
x = minimum["horizon"].to_numpy()
ax.fill_between(x, minimum["q10"], minimum["q90"], color=band_col, lw=0, zorder=1)
ax.plot(x, minimum["median"], color=med_col, lw=1.2, marker="o", ms=3.6, zorder=3)
ax.plot(x, minimum["observed"], color=ink, lw=1.0, ls=dashed, marker="s", ms=3.4, zorder=3)
ax.axhline(1.0, color=thr_col, lw=0.8, ls=":", zorder=2)
ax.set_xticks(leads)
ax.set_xlim(24, 126)
ax.set_ylim(0.45, max(1.75, 1.04 * minimum["q90"].max()))
ax.set_xlabel("Window length (days)")
ax.set_ylabel("Window minimum (Q/Q10)")
grid_y(ax)
panel(ax, "c", "Window minimum")
legend_below(ax, [Patch(color=band_col, label="Forecast 10–90%"),
                  Line2D([], [], color=med_col, lw=1.2, marker="o", ms=3.6, label="Forecast median"),
                  Line2D([], [], color=ink, lw=1.0, ls=dashed, marker="s", ms=3.4, label="Observed minimum"),
                  Line2D([], [], color=thr_col, lw=0.8, ls=":", label="Q10 threshold")])

# ---------------------------------------------------------------- (d) event frequency, all cases
ax = axs[2]
ax.plot(metrics["lead_days"], metrics["prevalence"], color=ink, lw=1.1, marker="s", ms=3.6, zorder=3)
ax.plot(metrics["lead_days"], metrics["mean_probability"], color=prob_col, lw=1.1, ls=dashed, marker="o",
        ms=3.6, mfc="white", mew=0.9, zorder=4)
ax.set_xticks(leads)
ax.set_xlim(24, 126)
ax.set_ylim(0, 0.4)
ax.set_xlabel("Window length (days)")
ax.set_ylabel("Event frequency")
grid_y(ax)
panel(ax, "d", "All forecasts")
legend_below(ax, [Line2D([], [], color=ink, lw=1.1, marker="s", ms=3.6, label="Observed"),
                  Line2D([], [], color=prob_col, lw=1.1, ls=dashed, marker="o", ms=3.6, mfc="white",
                         label="Mean forecast")])

# ---------------------------------------------------------------- (e) reliability
ax = axs[3]
ax.plot([0, 1], [0, 1], color=gray, lw=0.7, ls=dashed, zorder=1)
for L in leads:
    g = rel[rel["lead_days"] == L].sort_values("forecast_probability")
    ax.plot(g["forecast_probability"], g["observed_frequency"], color=hz_col[L], lw=0.9, marker="o", ms=3, zorder=3)
ax.set_xlim(0, 1)
ax.set_ylim(0, 1)
ax.set_xticks([0, 0.5, 1])
ax.set_yticks([0, 0.5, 1])
ax.set_xlabel("Forecast probability")
ax.set_ylabel("Observed frequency")
ax.grid(color=grid_col, lw=0.4)
ax.set_axisbelow(True)
panel(ax, "e", "Reliability")
legend_below(ax, [Line2D([], [], color=hz_col[L], lw=0.9, marker="o", ms=3, label=f"{L} d") for L in leads]
             + [Line2D([], [], color=gray, lw=0.7, ls=dashed, label="1:1")], ncol=3)

fig.savefig(os.path.join(out_dir, stem + ".png"), dpi=1200, bbox_inches="tight", pad_inches=0.03, facecolor="white")
fig.savefig(os.path.join(out_dir, stem + ".pdf"), bbox_inches="tight", pad_inches=0.03, facecolor="white")
fig.savefig(os.path.join(out_dir, stem + ".svg"), bbox_inches="tight", pad_inches=0.03, facecolor="white")
print("saved to", out_dir)

if "--no-show" not in sys.argv:
    plt.show()
