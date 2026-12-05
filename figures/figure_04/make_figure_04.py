"""Score gains, basin-resampled confidence intervals, and station improvement."""

from pathlib import Path
import sys

import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
import che_style as che
from figure_common import HORIZONS, TARGETS, TARGET_LABELS

C = che.use()
plt.rcParams.update({"text.color": C.ink, "axes.labelcolor": C.ink,
                     "axes.titlecolor": C.ink, "legend.labelcolor": C.ink})
STEM = "figure_04_primary_joint_improvement"
BASELINES = {
    "uniform_state_analog": ("#2F4858", "Equal-weight analog ensemble"),
    "seasonal_climatology": ("#B0754F", "Seasonal climatology"),
}
GROUPS = {
    "all_tier1_tier2": ("-", "o", -1.35, "All basins"),
    "reference_tier1_tier2": ((0, (3, 1.5)), "s", 1.35, "Reference basins"),
}
TARGET_COLORS = ["#2F4858", "#5B7A92", "#6F9A93", "#C29A72", "#9E4A3F"]


def main():
    evidence = pd.read_csv(HERE / "primary_evidence_atlas.csv")
    identifiers = ["cohort", "baseline", "target", "lead_days"]
    assert len(evidence) == 80 and not evidence.duplicated(identifiers).any()
    limits = evidence[["lower95_percent", "gain_percent", "upper95_percent"]].to_numpy()
    assert np.isfinite(limits).all() and (np.diff(limits, axis=1) >= 0).all()
    n_basins = evidence.groupby("cohort")["n_basins"].first()

    fig, axs = che.subplots(nrows=2, ncols=5, height_mm=111, sharex=True)
    fig.subplots_adjust(wspace=0.38, hspace=0.25, left=0.073, right=0.986, top=0.895, bottom=0.19)

    for j, target in enumerate(TARGETS):
        top, bottom = axs[:, j]
        for baseline, (color, _) in BASELINES.items():
            for cohort, (style, marker, offset, _) in GROUPS.items():
                part = evidence.loc[
                    evidence["target"].eq(target) & evidence["baseline"].eq(baseline)
                    & evidence["cohort"].eq(cohort)
                ].sort_values("lead_days")
                x = part["lead_days"].to_numpy() + offset
                y = part["gain_percent"].to_numpy()
                error = np.vstack((y - part["lower95_percent"], part["upper95_percent"] - y))
                filled = color if offset < 0 else "white"
                top.errorbar(
                    x, y, yerr=error, color=color, lw=0.83, linestyle=style,
                    marker=marker, ms=2.5, mfc=filled, mec=color, mew=0.6,
                    elinewidth=0.95, capsize=2.1, capthick=0.95, barsabove=True,
                )
                bottom.plot(
                    x, 100 * part["fraction_basins_improved"], color=color, lw=0.83,
                    linestyle=style, marker=marker, ms=2.5, mfc=filled, mec=color, mew=0.6,
                )
        top.set_title(TARGET_LABELS[target], color=C.ink, fontsize=8, pad=4)
        top.set_ylim(0, 64)
        top.set_yticks([0, 15, 30, 45, 60])
        bottom.set_ylim(49, 101)
        bottom.axhline(50, color=C.ink, lw=0.5)
        for ax in (top, bottom):
            ax.set_xticks(HORIZONS)
            ax.set_xlim(22, 130)
            che.style_axes(ax, grid_axis="y")
            ax.tick_params(labelsize=7)

    axs[0, 0].set_ylabel("Score reduction (%)")
    axs[1, 0].set_ylabel("Gages improved (%)")
    axs[1, 2].set_xlabel("Forecast horizon (days)")
    handles = [
        Line2D([], [], color=color, lw=1.0, label=label)
        for color, label in BASELINES.values()
    ]
    handles += [
        Line2D([], [], color=C.muted, linestyle=style, marker=marker, ms=2.8, lw=0.86,
               mfc=C.muted if offset < 0 else "white", label=f"{label} ({n_basins[cohort]:,})")
        for cohort, (style, marker, offset, label) in GROUPS.items()
    ]
    fig.text(0.073, 0.948, r"$\mathbf{(a)}$ Score reductions with 95% confidence intervals",
             fontsize=8.5, va="bottom")
    fig.text(0.073, 0.5165, r"$\mathbf{(b)}$ Geographic extent of improvement",
             fontsize=8.5, va="bottom")
    fig.legend(handles=handles, loc="lower center", ncol=2, bbox_to_anchor=(0.52, 0.01))
    che.save(fig, STEM, output_dir=HERE / "output", close=False)
    print("saved to", HERE / "output")
    if "--no-show" not in sys.argv:
        plt.show()


if __name__ == "__main__":
    main()
