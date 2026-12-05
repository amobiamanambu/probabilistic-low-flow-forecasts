"""Figure 1. Study basins, the five low-flow characteristics, and the development and evaluation design.

The five characteristic colours defined in THEME are the colours used for occurrence, onset,
duration, deficit and minimum flow in every later figure of the paper, so panel (b) also
serves as the colour key for the manuscript.
"""

from pathlib import Path
import sys

import matplotlib.pyplot as plt
from matplotlib.collections import LineCollection, PolyCollection
from matplotlib.lines import Line2D
from matplotlib.patches import Patch, Rectangle
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
import che_style as che

C = che.use()
INK, TEXT = "#000000", "#1A1A1A"
plt.rcParams.update({"text.color": TEXT, "axes.labelcolor": TEXT,
                     "axes.titlecolor": TEXT, "legend.labelcolor": TEXT})

# Paper-wide theme. Characteristic colours match Figures 3 to 10.
THEME = {
    "occurrence": "#2F4858",   # slate
    "onset": "#5B7A92",        # steel blue
    "duration": "#6F9A93",     # sage
    "deficit": "#C29A72",      # sand
    "minimum": "#9E4A3F",      # brick
    "land": "#F3F2EE",         # map land
    "basin": "#D3DEE6",        # pale steel, evaluation basins
    "state": "#A9A9A9",
    "outline": "#3B3B3B",
    "reference": "#3E3E3E",    # charcoal, reference basins only (keeps slate for occurrence)
}
STEM = "figure_01_study_area_and_design"


# ------------------------------------------------------------------ (a) map
def conus_outline(state_rings):
    """National outline dissolved from the state polygons (needs shapely, installed with geopandas)."""
    try:
        from shapely.geometry import Polygon
        from shapely.ops import unary_union
    except ImportError:
        return []
    union = unary_union([Polygon(r).buffer(0) for r in state_rings if len(r) > 3]).buffer(1500).buffer(-1500)
    geoms = getattr(union, "geoms", [union])
    return [np.asarray(g.exterior.coords) for g in geoms if g.area > 2e8]


XLIM, YLIM = (-2_400_000, 2_300_000), (250_000, 3_200_000)


def graticule(ax):
    """Latitude and longitude lines in the map projection (EPSG:5070), labelled on the frame."""
    try:
        from pyproj import Transformer
    except ImportError:
        ax.set_xticks([]); ax.set_yticks([])
        return
    to_map = Transformer.from_crs(4326, 5070, always_xy=True).transform
    lines, xt, yt = [], {}, {}
    for lat in range(25, 55, 5):
        lon = np.linspace(-135, -55, 400)
        x, y = to_map(lon, np.full_like(lon, lat))
        lines.append(np.c_[x, y])
        if lat >= 30:
            k = np.argmin(np.abs(x - XLIM[0]))
            if YLIM[0] < y[k] < YLIM[1]:
                yt[f"{lat}\u00b0N"] = y[k]
    for lon in range(-125, -60, 10):
        lat = np.linspace(15, 55, 400)
        x, y = to_map(np.full_like(lat, lon), lat)
        lines.append(np.c_[x, y])
        k = np.argmin(np.abs(y - YLIM[0]))
        if XLIM[0] < x[k] < XLIM[1]:
            xt[f"{abs(lon)}\u00b0W"] = x[k]
    ax.add_collection(LineCollection(lines, colors="#C9C9C9", linewidths=0.3, zorder=0.5))
    ax.set_xticks(list(xt.values()), list(xt.keys()))
    ax.set_yticks(list(yt.values()), list(yt.keys()))
    ax.tick_params(length=2.2, width=0.5, labelsize=6.6, pad=2)


def area_inset(ax, basins, polygons):
    """Drainage-area distribution of the two evaluation samples."""
    area = polygons.drop_duplicates("GAGE_ID").set_index("GAGE_ID")["area_m2"] / 1e6
    ev = basins.loc[basins["study_role"].eq("evaluation")].set_index("GAGE_ID")
    ins = ax.inset_axes([0.05, 0.088, 0.222, 0.145])
    ins.set_facecolor("white")
    bins = np.logspace(0, 5, 26)
    for ref, face, edge, lw, lab in ((False, THEME["basin"], "#6F8798", 0.6, "Other"),
                                     (True, "none", THEME["reference"], 1.1, "Reference")):
        a = area.reindex(ev.index[ev["is_reference"].eq(ref)]).dropna()
        w = np.full(len(a), 100.0 / len(a))
        ins.hist(a, bins=bins, weights=w, histtype="stepfilled", color=face, edgecolor=edge, lw=lw,
                 label=f"{lab}: n = {len(a):,}, median {np.median(a):,.0f} km\u00b2")
    ins.set_xscale("log")
    ins.set_xlim(1, 1e5)
    ins.set_xticks([1, 10, 100, 1e3, 1e4, 1e5], ["1", "10", "10\u00b2", "10\u00b3", r"$10^4$", r"$10^5$"])
    ins.tick_params(labelsize=5.4, length=1.8, width=0.45, pad=1.2)
    ins.set_xlabel("Drainage area (km\u00b2)", fontsize=6.0, labelpad=1.5)
    ins.set_ylabel("Basins (%)", fontsize=6.0, labelpad=1.5)
    for sp in ins.spines.values():
        sp.set_linewidth(0.5)
    ins.legend(loc="upper left", fontsize=5.2, frameon=False, handlelength=1.0, borderaxespad=0.3,
               handletextpad=0.4, labelspacing=0.2)
    ins.set_ylim(0, ins.get_ylim()[1] * 1.6)


def study_map(ax):
    states = pd.read_csv(HERE / "conus_state_boundaries.csv.gz").sort_values("vertex")
    state_rings = [g[["x", "y"]].to_numpy() for _, g in states.groupby(["feature", "part"], sort=False)]
    graticule(ax)
    ax.add_collection(PolyCollection(state_rings, facecolors=THEME["land"], edgecolors="none", zorder=1))

    basins = pd.read_csv(HERE / "study_basin_locations.csv", dtype={"GAGE_ID": str})
    polygons = pd.read_csv(HERE / "basin_polygon_vertices.csv.gz", dtype={"GAGE_ID": str}).sort_values(
        ["area_m2", "GAGE_ID", "part", "vertex"], ascending=[False, True, True, True])
    evaluation = basins["study_role"].eq("evaluation")
    reference = set(basins.loc[basins["is_reference"] & evaluation, "GAGE_ID"])
    other_shapes, ref_shapes = [], []
    for (gage_id, _), part in polygons.groupby(["GAGE_ID", "part"], sort=False):
        (ref_shapes if gage_id in reference else other_shapes).append(part[["x", "y"]].to_numpy())
    ax.add_collection(PolyCollection(other_shapes, facecolors=THEME["basin"], edgecolors="#8EA3B3",
                                     lw=0.12, rasterized=True, zorder=2))
    ax.add_collection(PolyCollection(ref_shapes, facecolors=THEME["reference"], edgecolors="#1F1F1F",
                                     lw=0.12, rasterized=True, zorder=3))
    point_only = basins.loc[evaluation & ~basins["GAGE_ID"].isin(polygons["GAGE_ID"])]
    ax.scatter(point_only["x_albers_m"], point_only["y_albers_m"], s=2.2, lw=0, zorder=3, rasterized=True,
               c=np.where(point_only["is_reference"], THEME["reference"], "#8EA3B3"))

    ax.add_collection(LineCollection(state_rings, colors="#7E7E7E", linewidths=0.25, zorder=4))
    outline = conus_outline(state_rings)
    if outline:
        ax.add_collection(LineCollection(outline, colors=INK, linewidths=0.55, zorder=5))

    dev = basins.loc[basins["study_role"].eq("development")]
    sep = basins.loc[basins["study_role"].eq("separate experiment")]
    ax.scatter(dev["x_albers_m"], dev["y_albers_m"], s=8.5, marker="D", facecolor="white",
               edgecolor=INK, linewidths=0.45, zorder=6, rasterized=True)
    ax.scatter(sep["x_albers_m"], sep["y_albers_m"], s=11, marker="^", facecolor=THEME["minimum"],
               edgecolor="white", linewidths=0.3, zorder=6, rasterized=True)

    n_ref, n_other = len(reference), int(evaluation.sum()) - len(reference)
    handles = [
        Patch(facecolor=THEME["reference"], edgecolor="#1F1F1F", lw=0.4, label=f"Reference evaluation basins ({n_ref:,})"),
        Patch(facecolor=THEME["basin"], edgecolor="#8EA3B3", lw=0.4, label=f"Other evaluation basins ({n_other:,})"),
        Line2D([], [], marker="D", ls="none", mfc="white", mec=INK, mew=0.6, ms=3.6,
               label=f"Development basins ({len(dev):,})"),
        Line2D([], [], marker="^", ls="none", mfc=THEME["minimum"], mec="white", mew=0.3, ms=4.6,
               label=f"Separate minimum-flow experiment ({len(sep):,})"),
    ]
    ax.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, -0.045), ncol=4, frameon=False,
              fontsize=7.0, handlelength=1.3, handleheight=0.9, handletextpad=0.45, columnspacing=1.6,
              borderaxespad=0.0)
    area_inset(ax, basins, polygons)

    # scale bar in the Atlantic
    x0, x1, yb = 1_640_000, 2_140_000, 400_000
    ax.add_patch(Rectangle((x0, yb), (x1 - x0) / 2, 24_000, facecolor=INK, edgecolor=INK, lw=0.4, zorder=6))
    ax.add_patch(Rectangle(((x0 + x1) / 2, yb), (x1 - x0) / 2, 24_000, facecolor="white", edgecolor=INK,
                           lw=0.4, zorder=6))
    for x, lab in ((x0, "0"), ((x0 + x1) / 2, "250"), (x1, "500 km")):
        ax.text(x, yb + 55_000, lab, fontsize=6.4, ha="center", va="bottom")

    ax.set_xlim(*XLIM)
    ax.set_ylim(*YLIM)
    ax.set_aspect("equal")
    for sp in ax.spines.values():
        sp.set_visible(True); sp.set_linewidth(0.6)
    che.panel_label(ax, "a", "Study basins", pad=3)


# ------------------------------------------------------------------ (b) characteristics
def low_flow_example(ax):
    """Threshold-level view of one illustrative low-flow window (after Fleig et al., 2006)."""
    from matplotlib.patches import FancyArrowPatch
    from scipy.interpolate import PchipInterpolator

    hydro = pd.read_csv(HERE / "schematic_hydrograph.csv")
    day = np.linspace(hydro["day"].min(), hydro["day"].max(), 2400)
    q = PchipInterpolator(hydro["day"], hydro["illustrative_discharge"])(day)   # smooth, passes every point
    thr = float(hydro["low_flow_threshold"].iloc[0])
    below = q <= thr
    edges = np.flatnonzero(np.diff(below.astype(int)))
    starts, ends = day[edges[::2] + 1], day[edges[1::2]]
    imin = int(q.argmin())
    base = 0.18

    ax.fill_between(day, base, q, color="#EEF2F5", lw=0, zorder=0)                 # streamflow
    ax.fill_between(day, q, thr, where=below, color=THEME["deficit"], alpha=0.9, lw=0,
                    interpolate=True, zorder=1)                                    # deficit volumes
    ax.axhline(thr, color=INK, ls=(0, (4, 2.5)), lw=0.8, zorder=2)
    ax.plot(day, q, color=INK, lw=1.3, zorder=3)

    # duration of each episode: double-headed arrows above the threshold
    yd = thr + 0.085
    for i, (a, b) in enumerate(zip(starts, ends, strict=True), start=1):
        ax.add_patch(FancyArrowPatch((a, yd), (b, yd), arrowstyle="<|-|>", mutation_scale=6,
                                     color=THEME["duration"], lw=1.1, shrinkA=0, shrinkB=0, zorder=4))
        ax.vlines([a, b], thr, yd + 0.03, color=THEME["duration"], lw=0.6, zorder=4)
        ax.text((a + b) / 2, yd + 0.035, f"$d_{i}$", fontsize=8, ha="center", va="bottom")
        # deficit volume label inside each shaded area
        sel = (day >= a) & (day <= b)
        xc = float(np.sum(day[sel] * (thr - q[sel])) / np.sum(thr - q[sel]))
        ax.text(xc, thr - 0.12, f"$v_{i}$", fontsize=8, ha="center", va="center")
    # onset of the first episode
    ax.vlines(starts[0], base, thr, color=THEME["onset"], lw=0.9, ls=(0, (1.5, 1.5)), zorder=2)
    ax.scatter([starts[0]], [thr], s=24, color=THEME["onset"], edgecolor="white", lw=0.6, zorder=5)
    ax.scatter([starts[1]], [thr], s=20, facecolor="white", edgecolor=THEME["onset"], lw=1.0, zorder=5)
    for i, t in enumerate(starts, start=1):
        ax.text(t - 1.6, thr - 0.04, f"$t_{i}$", fontsize=8, ha="right", va="top")
    ax.text(starts[0] - 1.8, base + 0.05, "Onset", fontsize=7, ha="right", va="bottom")
    # minimum flow
    ax.scatter(day[imin], q[imin], s=26, color=THEME["minimum"], edgecolor="white", lw=0.6, zorder=5)
    ax.text(day[imin] + 2.6, q[imin] - 0.015, r"$Q_{\min}$", fontsize=8, ha="left", va="center")
    # occurrence: days at or below the threshold, drawn as a strip on the time axis
    for a, b in zip(starts, ends, strict=True):
        ax.add_patch(Rectangle((a, base), b - a, 0.045, facecolor=THEME["occurrence"], edgecolor="none", zorder=4))
    ax.text(121.5, thr, "$Q_{10}$", fontsize=8, ha="left", va="center")

    ax.set_xlim(0, 120.5)
    ax.set_ylim(base, 1.55)
    ax.set_xticks([1, 30, 60, 90, 120])
    ax.set_yticks([])
    ax.set_xlabel("Day of the illustrative record")
    ax.set_ylabel("Discharge")
    ax.spines[["top", "right"]].set_visible(False)

    key = {
        "occ": Patch(facecolor=THEME["occurrence"], edgecolor="none", label="Occurrence: at least one day $\\leq Q_{10}$"),
        "ons": Patch(facecolor=THEME["onset"], edgecolor="none", label="Onset: first crossing, $t_1$"),
        "dur": Patch(facecolor=THEME["duration"], edgecolor="none", label="Duration: $d_1 + d_2$"),
        "def": Patch(facecolor=THEME["deficit"], edgecolor="none", label="Deficit: $v_1 + v_2$"),
        "min": Patch(facecolor=THEME["minimum"], edgecolor="none", label="Minimum: $Q_{\\min}$"),
    }
    key = [key[k] for k in ("occ", "def", "ons", "min", "dur")]   # reads row by row in a 3-column legend
    ax.legend(handles=key, loc="upper center", bbox_to_anchor=(0.5, -0.25), ncol=3, frameon=False,
              fontsize=6.8, handlelength=1.0, handleheight=0.8, handletextpad=0.4, columnspacing=1.1,
              labelspacing=0.35, title="Color of each characteristic in Figures 3, 7 and 8", title_fontsize=6.8)
    che.panel_label(ax, "b", "Five low-flow characteristics", pad=2)


# ------------------------------------------------------------------ (c) design
def design_timeline(ax):
    """Calendar strip of the four stages: one hollow cell per year, counts in a table on the right."""
    from matplotlib.ticker import MultipleLocator
    design = pd.read_csv(HERE / "design_timeline.csv")
    names = ["Neural network\ntraining", "Analog parameter\nselection", "Neural model\nselection",
             "Evaluation in\nseparate basins"]
    rows = [3, 2, 1, 0]
    for y, row in zip(rows, design.itertuples(), strict=True):
        for yr in range(row.first_year, row.last_year + 1):
            ax.add_patch(Rectangle((yr + 0.08, y - 0.21), 0.84, 0.42, facecolor="none", edgecolor=INK, lw=0.55))
        tx = ax.get_yaxis_transform()
        ax.text(1.31, y, f"{row.n_forecasts:,}", transform=tx, fontsize=6.8, ha="right", va="center")
        ax.text(1.53, y, f"{row.n_basins:,}", transform=tx, fontsize=6.8, ha="right", va="center")
    tx = ax.get_yaxis_transform()
    ax.text(1.31, 3.62, "Forecasts", transform=tx, fontsize=6.6, ha="right", va="bottom")
    ax.text(1.53, 3.62, "Basins", transform=tx, fontsize=6.6, ha="right", va="bottom")
    ax.plot([1.08, 1.53], [3.55, 3.55], transform=tx, color=INK, lw=0.5, clip_on=False)

    # period brackets above the strip
    for x0, x1, lab in ((2010.06, 2015.94, "Development"), (2016.06, 2025.94, "Evaluation")):
        yb = 3.6
        ax.plot([x0, x0, x1, x1], [yb - 0.1, yb, yb, yb - 0.1], color=INK, lw=0.55, clip_on=False)
        ax.text((x0 + x1) / 2, yb + 0.06, lab, fontsize=6.8, ha="center", va="bottom")
    ax.axvline(2016, color=INK, lw=0.55, ls=(0, (2, 2)), zorder=0, ymax=0.93)

    ax.set_xlim(2009.8, 2026.2)
    ax.set_ylim(-0.55, 3.62)
    ax.set_yticks(rows, names, fontsize=6.8)
    ax.tick_params(axis="y", length=0, pad=4)
    ax.set_xticks([2010.5, 2016.5, 2020.5, 2025.5], ["2010", "2016", "2020", "2025"])
    ax.xaxis.set_minor_locator(MultipleLocator(1, offset=0.5))
    ax.tick_params(axis="x", which="major", labelsize=7.0, length=3)
    ax.tick_params(axis="x", which="minor", length=1.6, width=0.45)
    ax.set_xlabel("Year of forecast issue")
    ax.spines[["top", "right", "left"]].set_visible(False)
    che.panel_label(ax, "c", "Development and evaluation design", pad=14)


def main():
    fig = plt.figure(figsize=che.figure_size("double", height_mm=168))
    study_map(fig.add_axes([0.045, 0.415, 0.94, 0.56]))
    low_flow_example(fig.add_axes([0.055, 0.115, 0.44, 0.225]))
    design_timeline(fig.add_axes([0.655, 0.115, 0.215, 0.205]))
    che.save(fig, STEM, output_dir=HERE / "output", dpi=1200, close=False)
    print("saved to", HERE / "output")
    if "--no-show" not in sys.argv:
        plt.show()


if __name__ == "__main__":
    main()
