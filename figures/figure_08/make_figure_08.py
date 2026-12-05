"""Reproduce the six-panel station comparison from its four CSV files."""

import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import ListedColormap
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
import che_style as che
from figure_common import HORIZONS, TARGETS, TARGET_LABELS, finish, load_csv, panel, parse_bool, plot_boundaries

che.use()
plt.rcParams.update({"text.color": "#000000", "axes.labelcolor": "#000000",
                     "axes.titlecolor": "#000000", "legend.labelcolor": "#000000"})
COLORS = dict(zip(TARGETS, ["#2f4858", "#5b7a92", "#6f9a93", "#c29a72", "#9e4a3f"], strict=True))
BASELINES = [("uniform_state_analog", "Equal-weight analog ensemble"),
             ("seasonal_climatology", "Seasonal climatology")]
STATION_LABELS = ["Newaukum R., WA", "Ford R., MI", "White R., VT", "Bonita Cr., AZ",
                  "Chariton R., IA", "Richland Cr., AR", "Sweetwater Ck., TX",
                  "Leaf R., MS", "Horse Cr., FL"]
TILE_COLORS = ["#bc865e", "#e7d8c5", "#b2c4d3", "#2f4858"]
TILE_LABELS = ["Higher score, evidence of deterioration", "Higher score, inconclusive",
               "Lower score, inconclusive", "Lower score, evidence of improvement"]

named = load_csv(HERE / "named_gage_repeated_skill.csv", gage_id=True)
station = load_csv(HERE / "basin_locations.csv", gage_id=True)
distribution = load_csv(HERE / "station_gain_distributions.csv", gage_id=True)
for column in ("directional_improvement", "fdr_supported_improvement", "fdr_supported_degradation"):
    named[column] = parse_bool(named[column])
assert len(named) == 9 * 2 * len(HORIZONS) * len(TARGETS)
assert not named.duplicated(["place_number", "baseline", "target", "lead_days"]).any()

fig = plt.figure(figsize=che.figure_size("double", height_mm=173))
# the two columns sit close together: 4 mm between the lower panels and
# between the map and the gage names
top = fig.add_gridspec(1, 2, left=0.012, right=0.985, top=0.95, bottom=0.66,
                       width_ratios=(0.98, 1.06), wspace=0.03)
bottom = fig.add_gridspec(2, 2, left=0.075, right=0.985, top=0.57, bottom=0.11,
                          wspace=0.045, hspace=0.49)
map_ax = fig.add_subplot(top[0, 0])
plot_boundaries(map_ax, HERE / "conus_boundary_vertices.csv", linewidth=0.28)
locations = named[["place_number", "GAGE_ID"]].drop_duplicates().merge(
    station, on="GAGE_ID", validate="one_to_one"
)
assert len(locations) == 9 and parse_bool(locations["is_reference"]).all()
map_ax.scatter(station["x_albers_m"], station["y_albers_m"], s=1.5, c="#879fb3",
               alpha=0.45, linewidths=0, rasterized=True)
map_ax.scatter(locations["x_albers_m"], locations["y_albers_m"], s=9, c="black",
               edgecolors="white", linewidths=0.4, zorder=3)
for row in locations.itertuples():
    map_ax.annotate(str(row.place_number), (row.x_albers_m, row.y_albers_m),
                    xytext=(2, 2), textcoords="offset points", fontsize=7)
che.format_map(map_ax, frame=True)
panel(map_ax, "a", "Named reference gages")

tile_ax = fig.add_subplot(top[0, 1])
panel(tile_ax, "b", "Results by characteristic and horizon")
tile_ax.set_axis_off()
tile_ax.set_xlim(-16.2, 49.6)
tile_ax.set_ylim(10.8, -2.5)
for start, (baseline, title) in zip((0, 25.2), BASELINES, strict=True):
    tile_ax.text(start + 10, -1.75, title, ha="center", va="center", fontsize=7)
    indexed = named[named["baseline"].eq(baseline)].set_index(["place_number", "target", "lead_days"])
    for t, target in enumerate(TARGETS):
        origin = start + t * 4.1
        short = ["Occ.", "Ons.", "Dur.", "Def.", "Min."][t]
        tile_ax.text(origin + 2, -0.64, short, ha="center", va="center", fontsize=6.5, color="black")
        for h, lead in enumerate(HORIZONS):
            for place in range(1, 10):
                row = indexed.loc[place, target, lead]
                if row.fdr_supported_improvement:
                    category = 3
                elif row.fdr_supported_degradation:
                    category = 0
                else:
                    category = 2 if row.directional_improvement else 1
                tile_ax.add_patch(plt.Rectangle((origin + h, place - 1 - 0.39), 0.91, 0.78,
                                                facecolor=TILE_COLORS[category], edgecolor="none"))
    for place in range(1, 10):
        rows = indexed.loc[place]
        improved = int(rows["directional_improvement"].sum())
        supported = int(rows["fdr_supported_improvement"].sum())
        tile_ax.text(start + 22.6, place - 1, f"{improved}/{supported}", ha="center", va="center", fontsize=6)
    tile_ax.text(start + 22.6, -0.64, "Counts", ha="center", va="center", fontsize=5.5)
for place, label in enumerate(STATION_LABELS, start=1):
    tile_ax.text(-0.55, place - 1, f"{place}  {label}", ha="right", va="center", fontsize=6.6)
tile_ax.text(-8.9, 9.1, "Within each group: 30, 60, 90, 120 days. Counts: lower score / supported improvement.",
             ha="left", va="center", fontsize=5.35)
tile_ax.legend(handles=[Patch(color=TILE_COLORS[i], label=TILE_LABELS[i]) for i in (3, 2, 0, 1)],
               ncol=2, loc="upper center", bbox_to_anchor=(0.48, 0.087), fontsize=5.9,
               columnspacing=1.0, handlelength=1.3)

is_reference = parse_bool(distribution["is_reference"])
limits = [(-80, 60), (-50, 70), (-45, 100), (-160, 85)]
for index, (baseline, title, lead) in enumerate(
    (b, t, h) for b, t in BASELINES for h in (30, 120)
):
    ax = fig.add_subplot(bottom[index // 2, index % 2])
    for target in TARGETS:
        selection = (distribution["baseline"].eq(baseline) & distribution["lead_days"].eq(lead)
                     & distribution["target"].eq(target))
        for sample, style in ((selection, "-"), (selection & is_reference, "--")):
            values = distribution.loc[sample, "gain_percent"].to_numpy()
            values = np.sort(values[np.isfinite(values)])
            ax.plot(values, np.arange(1, len(values) + 1) / len(values), linestyle=style,
                    color=COLORS[target], lw=0.9)
    ax.axhline(0.5, color="0.45", lw=0.55, ls=":")
    ax.axvline(0, color="black", lw=0.65)
    ax.set(xlim=limits[index], ylim=(0, 1))
    if index % 2 == 0:
        ax.set_ylabel("Fraction of gages")
    else:
        ax.tick_params(labelleft=False)   # same scale as the left panel
    if index >= 2:
        ax.set_xlabel("Station score reduction (%)")
    che.style_axes(ax, grid_axis="both")
    panel(ax, "cdef"[index], f"{title}, {lead} days", fontsize=7.7)
fig.legend(handles=[Line2D([], [], color=COLORS[t], label=TARGET_LABELS[t]) for t in TARGETS]
           + [Line2D([], [], color="0.3", label="All gages"),
              Line2D([], [], color="0.3", ls="--", label="Reference gages")],
           loc="lower center", bbox_to_anchor=(0.52, 0.012), ncol=7,
           columnspacing=0.9, fontsize=6.8)
che.save(fig, "figure_08_named_gage_repeated_skill", output_dir=HERE / "output",
         formats=("png", "pdf", "svg"), dpi=600, close=False)
print("saved to", HERE / "output")
if "--no-show" not in sys.argv:
    plt.show()
