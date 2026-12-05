"""Figure 3. Validation of the analog-ensemble parameters (square layout, CHE style).

All options use the same data: validation_surfaces.csv, validation_configuration_cells.csv and
selected_configurations.csv. Gains are relative to the equal-weight analog ensemble (2014-2015).
"""

from pathlib import Path
import sys

import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm, Normalize
from matplotlib.patches import Patch, Rectangle
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
import che_style as che

che.use()
INK = "#000000"
GRID = "#E6E6E6"
plt.rcParams.update({"text.color": INK, "axes.labelcolor": INK, "axes.titlecolor": INK,
                     "legend.labelcolor": INK})

CHARS = ["occurrence", "onset", "duration", "deficit", "minimum"]
CHAR = {"occurrence": "#2F4858", "onset": "#5B7A92", "duration": "#6F9A93",
        "deficit": "#C29A72", "minimum": "#9E4A3F"}
METRIC = {"occurrence": "event_brier", "onset": "onset_rps", "duration": "duration_crps",
          "deficit": "deficit_crps", "minimum": "minimum_crps"}
TAU_COL = {0.25: "#2F4858", 0.5: "#5B7A92", 1.0: "#8BA6BB", 2.0: "#B5C9D8", 4.0: "#D3DFE8"}
KS = [5, 10, 15, 20, 30, 40, 60, 80, 101]
TAUS = [0.25, 0.5, 1.0, 2.0, 4.0]
LEADS = [60, 90, 120]

surf = pd.read_csv(HERE / "validation_surfaces.csv")
cells = pd.read_csv(HERE / "validation_configuration_cells.csv")
conf = pd.read_csv(HERE / "selected_configurations.csv").set_index("target")
K, TAU = int(conf.loc["joint", "k"]), float(conf.loc["joint", "temperature"])
K_MIN, TAU_MIN = int(conf.loc["minimum", "k"]), float(conf.loc["minimum", "temperature"])


def gains(k, tau):
    """Gain (%) table: rows = characteristics, columns = horizons."""
    c = cells[(cells["k"] == k) & (cells["temperature"] == tau)]
    t = c.pivot_table(index="metric", columns="lead_days", values="gain") * 100
    return t.loc[[METRIC[n] for n in CHARS], LEADS].set_axis(CHARS)


SEL, ALONE = gains(K, TAU), gains(K_MIN, TAU_MIN)


def title(ax, letter, text, pad=4):
    ax.set_title(rf"$\mathbf{{({letter})}}$ {text}", loc="left", pad=pad, fontsize=8.5)


def tidy(ax, grid="y"):
    ax.spines[["top", "right"]].set_visible(False)
    if grid:
        ax.grid(axis=grid, color=GRID, lw=0.45)
        ax.set_axisbelow(True)


def spread(values, gap):
    out, last = {}, -1e9
    for key, v in sorted(values.items(), key=lambda kv: kv[1]):
        last = max(v, last + gap)
        out[key] = last
    return out


# ---------------------------------------------------------------- top row, style 1: lines over k
def surface_lines(ax, col, letter, text):
    s = surf.assign(y=surf[col] * 100)
    if col == "worst_gain":
        ax.axhline(0, color=INK, lw=0.6, zorder=2)
    for tau in TAUS[::-1]:
        g = s[s["temperature"] == tau].sort_values("k")
        sel = tau == TAU
        ax.plot(g["k"], g["y"], color=TAU_COL[tau], lw=1.6 if sel else 0.9, zorder=4 if sel else 3,
                marker="o", ms=3.2 if sel else 2.2, mfc=TAU_COL[tau], mec="white", mew=0.4)
    v = s[(s["k"] == K) & (s["temperature"] == TAU)]["y"].iloc[0]
    ax.plot(K, v, "o", ms=7.5, mfc="none", mec="#D0803A", mew=1.1, zorder=6)
    lo, hi = ax.get_ylim()
    ty = lo + 0.30 * (hi - lo)
    ax.annotate(f"selected parameters\n$k$ = {K}, $\\tau$ = {TAU:g}", (K, v), xytext=(22, ty),
                textcoords="data", fontsize=6.8, ha="center", va="top",
                arrowprops=dict(arrowstyle="-", lw=0.5, color="#555555", shrinkB=5))
    ends = {t: s[(s["temperature"] == t) & (s["k"] == 101)]["y"].iloc[0] for t in TAUS}
    for t, y in spread(ends, 0.055 * (s["y"].max() - s["y"].min())).items():
        ax.text(112, y, f"{t:g}", fontsize=6.6, ha="left", va="center")
    ax.text(112, ax.get_ylim()[1], r"$\tau$", fontsize=7.4, ha="left", va="bottom")
    ax.set_xscale("log")
    ax.set_xticks(KS, [str(k) for k in KS])
    ax.minorticks_off()
    ax.set_xlim(4.4, 106)
    ax.set_xlabel("Retained ensemble members, $k$")
    ax.set_ylabel("Validation gain (%)")
    tidy(ax)
    title(ax, letter, text)


# ---------------------------------------------------------------- top row, style 2: k x tau heat map
SLATE_CMAP = LinearSegmentedColormap.from_list("slate", ["#FFFFFF", "#DCE5EC", "#9DB2C3", "#6F8CA3"])
DIV_CMAP = LinearSegmentedColormap.from_list("div", ["#C29A72", "#EBDCCB", "#FFFFFF", "#DCE5EC", "#6F8CA3"])


def surface_heat(ax, col, letter, text):
    m = surf.pivot_table(index="temperature", columns="k", values=col).loc[TAUS, KS] * 100
    if col == "worst_gain":
        norm = TwoSlopeNorm(vmin=m.values.min(), vcenter=0, vmax=m.values.max())
        cmap = DIV_CMAP
    else:
        norm, cmap = Normalize(0, m.values.max()), SLATE_CMAP
    ax.imshow(m.values, cmap=cmap, norm=norm, aspect="auto", origin="upper")
    for i, t in enumerate(TAUS):
        for j, k in enumerate(KS):
            ax.text(j, i, f"{m.loc[t, k]:.1f}", fontsize=6.0, ha="center", va="center")
    i, j = TAUS.index(TAU), KS.index(K)
    ax.add_patch(Rectangle((j - 0.5, i - 0.5), 1, 1, fill=False, edgecolor=INK, lw=1.4))
    ax.set_xticks(range(len(KS)), [str(k) for k in KS])
    ax.set_yticks(range(len(TAUS)), [f"{t:g}" for t in TAUS])
    ax.set_xlabel("Retained ensemble members, $k$")
    ax.set_ylabel(r"Temperature, $\tau$")
    ax.tick_params(length=0)
    for sp in ax.spines.values():
        sp.set_linewidth(0.6)
    title(ax, letter, text)


# ---------------------------------------------------------------- bottom designs
def bottom_grouped(fig, spec):
    """One row: the four timing and volume characteristics on 0-10 %, minimum on its own 0-30 % axis.
    Solid bars: selected ensemble. Outline bars on minimum: ensemble selected for minimum flow alone."""
    sub = spec.subgridspec(1, 2, width_ratios=[4, 1.55], wspace=0.22)
    ax = fig.add_subplot(sub[0])
    w, tints = 0.24, (0.45, 0.72, 1.0)
    for i, n in enumerate(CHARS[:4]):
        for j, lead in enumerate(LEADS):
            v = SEL.loc[n, lead]
            ax.bar(i + (j - 1) * w, v, w * 0.9, color=CHAR[n], alpha=tints[j], edgecolor=CHAR[n], lw=0.5)
            ax.text(i + (j - 1) * w, v + 0.15, f"{v:.1f}", fontsize=5.8, ha="center", va="bottom")
    ax.set_xticks(range(4), [n.capitalize() for n in CHARS[:4]])
    ax.tick_params(axis="x", length=0)
    ax.set_ylim(0, 10)
    ax.set_ylabel("Gain over equal-weight\nanalog ensemble (%)")
    tidy(ax)
    title(ax, "c", f"Gains of the selected ensemble ($k$ = {K}, $\\tau$ = {TAU:g}) at 60, 90 and 120 days")
    key = [Patch(facecolor="#7A7A7A", alpha=a, edgecolor="#7A7A7A", lw=0.5, label=f"{d} days")
           for a, d in zip(tints, LEADS)]
    ax.legend(handles=key, loc="upper left", ncol=3, frameon=False, fontsize=6.6, handlelength=1.0,
              columnspacing=1.0, borderaxespad=0.1)

    ax2 = fig.add_subplot(sub[1])
    for j, lead in enumerate(LEADS):
        a, b = SEL.loc["minimum", lead], ALONE.loc["minimum", lead]
        ax2.bar(j - 0.18, a, 0.34, color=CHAR["minimum"], edgecolor=CHAR["minimum"], lw=0.5)
        ax2.bar(j + 0.18, b, 0.34, facecolor="none", edgecolor=INK, lw=0.7)
        ax2.text(j - 0.18, a + 0.4, f"{a:.1f}", fontsize=5.8, ha="center", va="bottom")
        ax2.text(j + 0.18, b + 0.4, f"{b:.1f}", fontsize=5.8, ha="center", va="bottom")
    ax2.set_xticks(range(3), [str(d) for d in LEADS])
    ax2.tick_params(axis="x", length=0)
    ax2.set_xlabel("Days")
    ax2.set_ylim(0, 32)
    tidy(ax2)
    title(ax2, "d", "Minimum")
    ax2.legend(handles=[Patch(facecolor=CHAR["minimum"], label=f"$k$ = {K}"),
                        Patch(facecolor="none", edgecolor=INK, lw=0.7, label=f"$k$ = {K_MIN}, minimum alone")],
               loc="upper left", frameon=False, fontsize=6.3, handlelength=1.0, borderaxespad=0.1,
               bbox_to_anchor=(0.0, 1.02))


def bottom_matrix(fig, spec):
    """Gain table: rows = characteristics, columns = horizons, for the selected ensemble and for the
    ensemble selected for minimum flow alone. Cells shaded by gain; every value printed."""
    sub = spec.subgridspec(1, 2, wspace=0.08)
    norm = Normalize(0, 27)
    for p, (tab, letter, text) in enumerate(((SEL, "c", f"Selected for all five ($k$ = {K})"),
                                             (ALONE, "d", f"Selected for minimum alone ($k$ = {K_MIN})"))):
        ax = fig.add_subplot(sub[p])
        ax.imshow(tab.values, cmap=SLATE_CMAP, norm=norm, aspect="auto")
        for i, n in enumerate(CHARS):
            for j, lead in enumerate(LEADS):
                v = tab.loc[n, lead]
                d = v - SEL.loc[n, lead]
                txt = f"{v:.1f}" if p == 0 else f"{v:.1f}  ({d:+.1f})".replace("-", "\u2212")
                ax.text(j, i, txt, fontsize=6.6, ha="center", va="center")
            ax.add_patch(Rectangle((-0.62, i - 0.32), 0.07, 0.64, color=CHAR[n], clip_on=False))
        ax.set_xticks(range(3), [f"{d} days" for d in LEADS])
        ax.set_yticks(range(5), [n.capitalize() for n in CHARS] if p == 0 else [])
        ax.tick_params(length=0)
        ax.tick_params(axis="y", pad=9)
        for sp in ax.spines.values():
            sp.set_linewidth(0.6)
        ax.set_xticks(np.arange(-0.5, 3), minor=True)
        ax.set_yticks(np.arange(-0.5, 5), minor=True)
        ax.grid(which="minor", color="white", lw=1.6)
        ax.tick_params(which="minor", length=0)
        title(ax, letter, text)
    fig.text(0.5, 0.012, "Gain over the equal-weight analog ensemble (%); brackets: change from the selected ensemble",
             ha="center", va="bottom", fontsize=7)


def bottom_horizontal(fig, spec):
    """Three horizons side by side, characteristics as rows. Solid: selected ensemble.
    Outline: ensemble selected for minimum flow alone."""
    sub = spec.subgridspec(1, 3, wspace=0.12)
    for j, lead in enumerate(LEADS):
        ax = fig.add_subplot(sub[j])
        for i, n in enumerate(CHARS):
            y = 4 - i
            a, b = SEL.loc[n, lead], ALONE.loc[n, lead]
            ax.barh(y + 0.17, a, 0.32, color=CHAR[n], edgecolor=CHAR[n], lw=0.5)
            ax.barh(y - 0.17, b, 0.32, facecolor="none", edgecolor=INK, lw=0.6)
            ax.text(a + 0.5, y + 0.17, f"{a:.1f}", fontsize=5.9, va="center")
            ax.text(b + 0.5, y - 0.17, f"{b:.1f}", fontsize=5.9, va="center")
        ax.set_yticks(range(5), [n.capitalize() for n in CHARS[::-1]] if j == 0 else [])
        ax.tick_params(axis="y", length=0)
        ax.set_xlim(0, 31)
        ax.set_xticks([0, 10, 20, 30])
        if j == 1:
            ax.set_xlabel("Gain over equal-weight analog ensemble (%)")
        tidy(ax, grid="x")
        title(ax, "cde"[j], f"{lead} days")
    fig.axes[-1].legend(handles=[Patch(facecolor="#7A7A7A", label=f"Solid: selected, $k$ = {K}"),
                                 Patch(facecolor="none", edgecolor=INK, lw=0.6,
                                       label=f"Outline: minimum alone, $k$ = {K_MIN}")],
                        loc="center right", bbox_to_anchor=(1.0, 0.62), frameon=False, fontsize=6.4,
                        handlelength=1.0)


def bottom_small_multiples(fig, spec):
    """Five equal panels, one per characteristic, each on its own scale. Paired bars per horizon:
    solid = selected ensemble, outline = ensemble selected for minimum flow alone."""
    sub = spec.subgridspec(1, 5, wspace=0.42)
    for i, n in enumerate(CHARS):
        ax = fig.add_subplot(sub[i])
        top = 30 if n == "minimum" else 15
        for j, lead in enumerate(LEADS):
            a, b = SEL.loc[n, lead], ALONE.loc[n, lead]
            ax.bar(j - 0.19, a, 0.36, color=CHAR[n], edgecolor=CHAR[n], lw=0.5)
            ax.bar(j + 0.19, b, 0.36, facecolor="none", edgecolor=INK, lw=0.6)
            ax.text(j - 0.19, a + top * 0.015, f"{a:.1f}", fontsize=5.4, ha="center", va="bottom", rotation=90)
            ax.text(j + 0.19, b + top * 0.015, f"{b:.1f}", fontsize=5.4, ha="center", va="bottom", rotation=90)
        ax.set_ylim(0, top * 1.12)
        ax.set_yticks(np.linspace(0, top, 4))
        ax.set_xticks(range(3), [str(d) for d in LEADS])
        ax.tick_params(axis="x", length=0)
        ax.set_title(n.capitalize(), fontsize=7.6, pad=3)
        if i == 0:
            ax.set_ylabel("Gain over equal-weight\nanalog ensemble (%)")
            ax.text(0, 1.085, r"$\mathbf{(c)}$ Selected ensemble (solid, $k$ = " + f"{K}" +
                    ") and ensemble selected for minimum flow alone (outline, $k$ = " + f"{K_MIN})",
                    transform=ax.transAxes, fontsize=8.5, ha="left", va="bottom")
        if i == 2:
            ax.set_xlabel("Forecast horizon (days)")
        tidy(ax)


def bottom_dot_table(fig, spec):
    """Cleveland dot plot on one shared scale: characteristics as rows, horizons as three dot shades,
    with the 'minimum alone' values as open circles."""
    ax = fig.add_subplot(spec)
    shades = {60: 0.4, 90: 0.7, 120: 1.0}
    for i, n in enumerate(CHARS):
        y = 4 - i
        ax.axhline(y, color=GRID, lw=0.5, zorder=0)
        for j, lead in enumerate(LEADS):
            yy = y + (j - 1) * 0.2
            ax.plot(SEL.loc[n, lead], yy, "o", ms=5.0, mfc=CHAR[n], mec="white", mew=0.5, alpha=shades[lead], zorder=3)
            ax.plot(ALONE.loc[n, lead], yy, "o", ms=4.6, mfc="none", mec=INK, mew=0.6, zorder=3)
        ax.text(31.0, y, " ".join(f"{SEL.loc[n, d]:.1f}" for d in LEADS), fontsize=6.4, va="center", ha="left")
    ax.text(31.0, 4.55, "60 / 90 / 120 d", fontsize=6.4, va="bottom", ha="left")
    ax.set_yticks(range(5), [n.capitalize() for n in CHARS[::-1]])
    ax.tick_params(axis="y", length=0)
    ax.set_xlim(0, 30)
    ax.set_ylim(-0.6, 4.6)
    ax.set_xlabel("Gain over equal-weight analog ensemble (%)")
    tidy(ax, grid="x")
    ax.spines["left"].set_visible(False)
    title(ax, "c", f"Selected ensemble (filled; light to dark = 60, 90, 120 days) and minimum alone "
                   f"(open, $k$ = {K_MIN})")



def main():
    side = 180 / 25.4
    fig = plt.figure(figsize=(side, side))
    top = fig.add_gridspec(1, 2, wspace=0.28, left=0.085, right=0.955, top=0.955, bottom=0.615)
    bot = fig.add_gridspec(1, 1, left=0.085, right=0.955, top=0.47, bottom=0.065)
    surface_lines(fig.add_subplot(top[0]), "mean_gain", "a", "Mean gain across characteristics and horizons")
    surface_lines(fig.add_subplot(top[1]), "worst_gain", "b", "Worst characteristic\u2013horizon gain")
    bottom_small_multiples(fig, bot[0])
    che.save(fig, "figure_03_configuration_lock", output_dir=HERE / "output", dpi=1200, close=False)
    print("saved to", HERE / "output")
    if "--no-show" not in sys.argv:
        plt.show()


if __name__ == "__main__":
    main()
