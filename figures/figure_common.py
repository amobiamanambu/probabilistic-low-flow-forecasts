"""Shared constants and CSV-only helpers for the portable figure scripts."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from matplotlib.collections import LineCollection

import che_style as che


HORIZONS = [30, 60, 90, 120]
TARGETS = ["occurrence", "onset", "duration", "deficit", "minimum"]
TARGET_LABELS = {
    "occurrence": "Occurrence",
    "onset": "Onset",
    "duration": "Duration",
    "deficit": "Deficit",
    "minimum": "Minimum",
}
GROUP_LABELS = {
    "NorthEast": "Northeast",
    "EastHghlnds": "Eastern Highlands",
    "SECstPlain": "Southeast Coastal Plain",
    "SEPlains": "Southeast Plains",
    "CntlPlains": "Central Plains",
    "MxWdShld": "Mixed Wood Shield",
    "WestPlains": "West Plains",
    "WestMnts": "Western Mountains",
    "WestXeric": "Western Xeric",
}
GEOGRAPHIC_ORDER = [
    "WestMnts", "MxWdShld", "NorthEast",
    "WestXeric", "CntlPlains", "EastHghlnds",
    "WestPlains", "SEPlains", "SECstPlain",
]


def target_colors():
    c = che.colors()
    return {
        "occurrence": c.blue,
        "onset": "#5C87AD",
        "duration": c.teal,
        "deficit": c.orange,
        "minimum": c.red,
    }


def panel(ax, letter: str, title: str, fontsize: float | None = None) -> None:
    che.panel_label(ax, letter, title, pad=5.0, fontsize=fontsize)


def load_csv(path: Path, *, gage_id: bool = False) -> pd.DataFrame:
    dtype = {"GAGE_ID": "string"} if gage_id else None
    frame = pd.read_csv(path, dtype=dtype)
    if gage_id and "GAGE_ID" in frame:
        frame["GAGE_ID"] = frame["GAGE_ID"].str.zfill(8)
    return frame


def parse_bool(series: pd.Series) -> pd.Series:
    if series.dtype == bool:
        return series
    return series.astype(str).str.strip().str.lower().isin({"true", "1", "yes"})


def boundary_parts(path: Path) -> list[np.ndarray]:
    rows = pd.read_csv(path)
    parts = []
    for _, group in rows.sort_values(["part", "vertex_order"]).groupby("part", sort=False):
        vertices = group[["x_albers_m", "y_albers_m"]].to_numpy(float)
        if len(vertices) >= 2:
            parts.append(vertices)
    return parts


def plot_boundaries(ax, path: Path, *, linewidth: float = 0.3, zorder: float = 1):
    collection = LineCollection(boundary_parts(path), colors=che.colors().light_gray,
                                linewidths=linewidth, zorder=zorder)
    ax.add_collection(collection)
    ax.autoscale_view()
    return collection


def finish(fig, folder: Path, stem: str) -> None:
    che.save(fig, stem, output_dir=folder / "output", formats=("png", "pdf", "svg"),
             dpi=600, close=True)
