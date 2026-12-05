"""Portable Classical Hydrologic Evidence (CHE) Matplotlib style.

This single-file module is the exact style surface used by the nine portable
figure scripts in this directory.  It intentionally has no project-specific
dependencies.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

import matplotlib as mpl
import matplotlib.pyplot as plt
from cycler import cycler
from matplotlib.colors import LinearSegmentedColormap


MM = 1.0 / 25.4
WIDTH_MM = {"single": 88.0, "onehalf": 135.0, "double": 180.0, "full": 180.0}


@dataclass(frozen=True)
class Palette:
    ink: str = "#000000"
    text: str = "#1A1A1A"
    muted: str = "#555555"
    grid: str = "#DADADA"
    grid_light: str = "#E8E8E8"
    blue: str = "#1F4E79"
    orange: str = "#D0803A"
    teal: str = "#447A73"
    red: str = "#A94134"
    gray: str = "#7F7F7F"
    light_gray: str = "#CFCFCF"
    pale_blue: str = "#EAF1F7"
    pale_orange: str = "#F5E6D5"
    state: str = "#7A7A7A"
    no_data: str = "#E6E6E6"
    white: str = "#FFFFFF"


_ACTIVE_PALETTE = Palette()


def colors() -> Palette:
    return _ACTIVE_PALETTE


def use(*, font_scale: float = 1.0, frame: str = "box") -> Palette:
    if frame not in {"box", "open"}:
        raise ValueError("frame must be 'box' or 'open'")
    p = colors()
    base = 8.0 * font_scale
    show_box = frame == "box"
    mpl.rcParams.update({
        "font.family": "serif",
        "font.serif": ["Times New Roman", "Times", "Liberation Serif", "Nimbus Roman", "DejaVu Serif"],
        "mathtext.fontset": "stix",
        "mathtext.default": "regular",
        "font.size": base,
        "axes.titlesize": 8.5 * font_scale,
        "axes.titleweight": "normal",
        "axes.labelsize": base,
        "xtick.labelsize": 7.5 * font_scale,
        "ytick.labelsize": 7.5 * font_scale,
        "legend.fontsize": 7.0 * font_scale,
        "axes.linewidth": 0.65,
        "axes.edgecolor": p.ink,
        "axes.labelcolor": p.text,
        "axes.prop_cycle": cycler(color=[p.blue, p.orange, p.ink, p.gray, p.red, p.teal]),
        "xtick.color": p.ink,
        "ytick.color": p.ink,
        "xtick.major.size": 3.0,
        "ytick.major.size": 3.0,
        "xtick.major.width": 0.65,
        "ytick.major.width": 0.65,
        "xtick.direction": "out",
        "ytick.direction": "out",
        "axes.spines.top": show_box,
        "axes.spines.right": show_box,
        "axes.axisbelow": True,
        "grid.color": p.grid,
        "grid.linewidth": 0.4,
        "grid.linestyle": "-",
        "grid.alpha": 1.0,
        "lines.linewidth": 1.25,
        "lines.markersize": 4.5,
        "lines.solid_capstyle": "round",
        "legend.frameon": False,
        "legend.handlelength": 2.0,
        "legend.borderaxespad": 0.3,
        "figure.facecolor": p.white,
        "axes.facecolor": p.white,
        "savefig.facecolor": p.white,
        "savefig.dpi": 600,
        "savefig.bbox": "tight",
        "savefig.pad_inches": 0.03,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "svg.fonttype": "none",
        "path.simplify": False,
    })
    return p


def figure_size(width: str | float = "double", *, height_mm: float | None = None,
                aspect: float = 0.62) -> tuple[float, float]:
    width_mm = WIDTH_MM[width] if isinstance(width, str) else float(width)
    resolved_height = float(height_mm) if height_mm is not None else width_mm * aspect
    return width_mm * MM, resolved_height * MM


def subplots(nrows: int = 1, ncols: int = 1, *, width: str | float = "double",
             height_mm: float | None = None, aspect: float = 0.62, **kwargs):
    return plt.subplots(nrows, ncols, figsize=figure_size(width, height_mm=height_mm,
                                                         aspect=aspect), **kwargs)


def style_axes(ax, *, grid_axis: str | None = None, frame: str = "box") -> None:
    for side, spine in ax.spines.items():
        spine.set_color(colors().ink)
        spine.set_linewidth(0.65)
        spine.set_visible(frame == "box" or (frame == "open" and side in {"left", "bottom"}))
    if grid_axis is not None:
        ax.grid(axis=grid_axis, color=colors().grid, lw=0.4, ls="-")
    ax.set_axisbelow(True)
    ax.tick_params(direction="out", width=0.65, length=3.0, colors=colors().ink)


def panel_label(ax, label: str, title: str | None = None, *, pad: float = 6.0,
                fontsize: float | None = None) -> None:
    label = str(label).strip().strip("()")
    text = rf"$\mathbf{{({label})}}$"
    if title:
        text += f" {title}"
    ax.set_title(text, loc="left", pad=pad, fontsize=fontsize, fontweight="normal")


def reference_line(ax, *, x: float | None = None, y: float | None = None,
                   color: str | None = None, linestyle: str = ":",
                   linewidth: float = 0.9, zorder: float = 1.5, **kwargs):
    if (x is None) == (y is None):
        raise ValueError("provide exactly one of x or y")
    color = color or colors().ink
    if x is not None:
        return ax.axvline(x, color=color, ls=linestyle, lw=linewidth, zorder=zorder, **kwargs)
    return ax.axhline(y, color=color, ls=linestyle, lw=linewidth, zorder=zorder, **kwargs)


def legend(ax, *, below: bool = False, ncol: int = 1, **kwargs):
    defaults = {"frameon": False, "ncol": ncol}
    if below:
        defaults.update({"loc": "upper center", "bbox_to_anchor": (0.5, -0.16)})
    defaults.update(kwargs)
    return ax.legend(**defaults)


def format_map(ax, *, frame: bool = True) -> None:
    ax.set_aspect("equal", adjustable="box")
    ax.set_xticks([])
    ax.set_yticks([])
    for spine in ax.spines.values():
        spine.set_visible(frame)
        spine.set_color(colors().ink)
        spine.set_linewidth(0.65)


def sequential_blue() -> LinearSegmentedColormap:
    p = colors()
    return LinearSegmentedColormap.from_list(
        "che_sequential_blue", ["#F2F5F9", "#D4E2EE", "#9EBAD2", "#5C87AD", p.blue], 256,
    )


def blue_orange_diverging() -> LinearSegmentedColormap:
    p = colors()
    return LinearSegmentedColormap.from_list(
        "che_blue_orange", [p.blue, "#9AB7CF", p.white, "#E9B889", p.orange], 256,
    )


def save(fig, stem: str | Path, *, output_dir: str | Path | None = None,
         formats: Sequence[str] = ("png", "pdf", "svg"), dpi: int = 600,
         close: bool = False) -> list[Path]:
    stem_path = Path(stem)
    if output_dir is not None:
        stem_path = Path(output_dir) / stem_path.name
    stem_path.parent.mkdir(parents=True, exist_ok=True)
    if stem_path.suffix:
        stem_path = stem_path.with_suffix("")
    paths = []
    for suffix in formats:
        path = stem_path.with_suffix(f".{suffix.lstrip('.')}")
        fig.savefig(path, dpi=dpi if suffix == "png" else None,
                    bbox_inches="tight", pad_inches=0.03, facecolor=colors().white)
        paths.append(path)
    if close:
        plt.close(fig)
    return paths
