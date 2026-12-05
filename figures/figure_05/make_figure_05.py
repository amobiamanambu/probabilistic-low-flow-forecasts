# make_figure_05.py
# Figure 5 - station-level joint improvement across CONUS
# (a)-(d) gages colored by how many of the five low-flow characteristics
# improved at 30, 60, 90 and 120 days, with the share of gages under each map

import os
import sys
from pathlib import Path

import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.collections import LineCollection
from matplotlib.patches import Patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import che_style as che

che.use()

HERE = os.path.dirname(os.path.abspath(__file__))
out_dir = os.path.join(HERE, "output")
os.makedirs(out_dir, exist_ok=True)
stem = "figure_05_conus_station_results"

# station results and ecoregions sit next to this script; the state lines
# can also be picked up from the Figure 1 folder
folders = [HERE, os.path.join(HERE, "data"),
           os.path.join(HERE, "..", "figure_01"), os.path.join(HERE, "..", "figure_01", "data")]


def find(name):
    for f in folders:
        if os.path.exists(os.path.join(f, name)):
            return os.path.join(f, name)
    return None


needed = ["conus_station_results.csv", "conus_boundary_vertices.csv", "conus_state_boundaries.csv.gz"]
missing = [f for f in needed if find(f) is None]
if missing:
    sys.exit("Missing input files (looked in " + HERE + " and ../figure_01):\n  " + "\n  ".join(missing))

che.use()
plt.rcParams.update({"text.color": "#000000", "axes.labelcolor": "#000000",
                     "axes.titlecolor": "#000000", "legend.labelcolor": "#000000"})

ink = "#000000"
# 0 to 5 characteristics improved: clay for few, slate for all five
count_col = ["#9E4A3F", "#C8906B", "#EADBC8", "#D3E1EC", "#8BA6BB", "#2F4858"]
leads = [30, 60, 90, 120]


def panel(ax, letter, title, y=1.015):
    ax.text(0, y, rf"$\mathbf{{({letter})}}$ {title}", transform=ax.transAxes, fontsize=8.5,
            ha="left", va="bottom")


# ---------------------------------------------------------------- data
d = pd.read_csv(find("conus_station_results.csv"), dtype={"GAGE_ID": str})
d["GAGE_ID"] = d["GAGE_ID"].str.zfill(8)

eco = pd.read_csv(find("conus_boundary_vertices.csv"))
rings = [g[["x_albers_m", "y_albers_m"]].to_numpy()
         for _, g in eco.sort_values(["ecoregion_id", "part", "vertex_order"])
         .groupby(["ecoregion_id", "part", "ring_type"], sort=False)]
states = pd.read_csv(find("conus_state_boundaries.csv.gz"))
state_lines = [g[["x", "y"]].to_numpy()
               for _, g in states.sort_values(["feature", "part", "vertex"]).groupby(["feature", "part"], sort=False)]

fig = plt.figure(figsize=(180 / 25.4, 140 / 25.4))
grid = fig.add_gridspec(2, 2, left=0.005, right=0.995, top=0.955, bottom=0.1, wspace=0.025, hspace=0.17)

for k, (lead, letter) in enumerate(zip(leads, "abcd")):
    cell = grid[k // 2, k % 2].subgridspec(2, 1, height_ratios=[1, 0.07], hspace=0.04)
    ax = fig.add_subplot(cell[0])
    bx = fig.add_subplot(cell[1])

    # random but fixed drawing order so no class sits on top of the others
    part = d[d["lead_days"] == lead].sample(frac=1, random_state=4)
    ax.scatter(part["x_albers_m"], part["y_albers_m"], s=8.0, linewidths=0.20, edgecolors="white",
               c=[count_col[c] for c in part["characteristics_improved"]], zorder=7, rasterized=True)
    ax.add_collection(LineCollection(state_lines, colors="#B0B0B0", linewidths=0.2, zorder=5))
    ax.add_collection(LineCollection(rings, colors="#6A6A6A", linewidths=0.3, zorder=6))
    ax.set_xlim(-2_420_000, 2_330_000)
    ax.set_ylim(240_000, 3_230_000)
    ax.set_aspect("equal", adjustable="datalim")
    ax.set_xticks([])
    ax.set_yticks([])
    panel(ax, letter, f"{lead}-day forecasts")

    # share of gages with 0 to 5 characteristics improved
    share = part["characteristics_improved"].value_counts(normalize=True).reindex(range(6), fill_value=0)
    left = 0
    for c in range(6):
        bx.barh(0, share[c], left=left, color=count_col[c], height=1, edgecolor="white", lw=0.4)
        if share[c] > 0.07:
            bx.text(left + share[c] / 2, -0.7, f"{100 * share[c]:.0f}%", ha="center", va="top",
                    fontsize=6.5, color=ink)
        left += share[c]
    bx.set_xlim(0, 1)
    bx.set_ylim(-0.5, 0.5)
    bx.axis("off")

    # scale bar on the first map only
    if k == 0:
        x0, x1, y0, tick = -2_250_000, -1_750_000, 400_000, 35_000
        ax.plot([x0, x1], [y0, y0], color=ink, lw=1.1, zorder=9)
        for x in (x0, (x0 + x1) / 2, x1):
            ax.plot([x, x], [y0, y0 + tick], color=ink, lw=0.5, zorder=9)
        ax.text(x0, y0 + 1.8 * tick, "0", ha="center", va="bottom", fontsize=6.2)
        ax.text((x0 + x1) / 2, y0 + 1.8 * tick, "250", ha="center", va="bottom", fontsize=6.2)
        ax.text(x1, y0 + 1.8 * tick, "500 km", ha="left", va="bottom", fontsize=6.2)

fig.legend(handles=[Patch(facecolor=count_col[c], edgecolor="#7D7D7D", lw=0.3, label=str(c)) for c in range(6)],
           loc="lower center", ncol=6, bbox_to_anchor=(0.5, 0.0), handlelength=1.6, handleheight=0.9,
           columnspacing=1.2, handletextpad=0.4, title="Characteristics improved (of five)", title_fontsize=7.3)

fig.savefig(os.path.join(out_dir, stem + ".png"), dpi=1200, bbox_inches="tight", pad_inches=0.03, facecolor="white")
fig.savefig(os.path.join(out_dir, stem + ".pdf"), dpi=600, bbox_inches="tight", pad_inches=0.03, facecolor="white")
fig.savefig(os.path.join(out_dir, stem + ".svg"), dpi=600, bbox_inches="tight", pad_inches=0.03, facecolor="white")
print("saved to", out_dir)

if "--no-show" not in sys.argv:
    plt.show()
