#!/usr/bin/env python3
"""Render the manuscript figures from local tables without modifying the checkout."""

from __future__ import annotations

import argparse
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

from design_tables import write_design_table

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
FIGURE_TABLES = {
    1: ("study_basin_locations.csv", "conus_state_boundaries.csv.gz",
        "basin_polygon_vertices.csv.gz", "design_timeline.csv", "schematic_hydrograph.csv"),
    2: ("forecast_example_members.csv", "forecast_example_observed.csv"),
    3: ("validation_surfaces.csv", "validation_configuration_cells.csv", "selected_configurations.csv"),
    4: ("primary_evidence_atlas.csv",),
    5: ("conus_station_results.csv", "conus_boundary_vertices.csv", "conus_state_boundaries.csv.gz"),
    6: ("baseline_decomposition.csv", "member_selection_and_weighting.csv"),
    7: ("estimand_sensitivity.csv",),
    8: ("named_gage_repeated_skill.csv", "station_gain_distributions.csv", "basin_locations.csv",
        "conus_boundary_vertices.csv"),
    9: ("case_daily.csv", "case_top_weighted_paths.csv", "case_window_minimum.csv", "case_metadata.csv",
        "population_occurrence_metrics.csv", "population_occurrence_reliability.csv"),
    10: ("neural_comparisons.csv",),
    11: ("threshold_sensitivity_scores.csv",),
    12: ("ensemble_size_by_characteristic_weight.csv", "evaluation_paired_comparisons.csv",
         "parameter_selection_frequencies.csv"),
}


def source_table(figure: str, name: str, tables: Path, analysis: Path) -> Path | None:
    candidates = (
        tables / figure / name,
        analysis / f"{figure}_{name}",
        tables / f"{figure}_{name}",
        tables / name,
        tables / "figure_01" / name,
    )
    return next((file for file in candidates if file.is_file()), None)


def prepare(numbers: list[int], table_dir: Path, analysis_dir: Path, staging: Path) -> None:
    """Gather all inputs before the first plot. Report missing dependencies together."""
    missing = []
    for number in numbers:
        figure = f"figure_{number:02d}"
        destination = staging / figure
        destination.mkdir()
        shutil.copy2(HERE / figure / f"make_{figure}.py", destination)
        for name in FIGURE_TABLES[number]:
            source = source_table(figure, name, table_dir, analysis_dir)
            if source is not None:
                shutil.copy2(source, destination / name)
            elif not (number == 1 and write_design_table(destination / name)):
                missing.append(f"{figure}/{name}")
    if missing:
        paths = "\n  ".join(missing)
        raise SystemExit(
            f"Missing figure inputs in {table_dir} or {analysis_dir}:\n  {paths}\n"
            "See figures/README.md for sources and table schemas."
        )
    for filename in ("che_style.py", "figure_common.py"):
        shutil.copy2(HERE / filename, staging)


def render(numbers: list[int], tables: Path, analysis: Path, output: Path) -> None:
    with tempfile.TemporaryDirectory(prefix="serra_figures_") as temp:
        staging = Path(temp)
        prepare(numbers, tables, analysis, staging)
        env = dict(os.environ, MPLBACKEND="Agg")
        env.setdefault("MPLCONFIGDIR", str(staging / "matplotlib"))
        for number in numbers:
            figure = f"figure_{number:02d}"
            folder = staging / figure
            print(f"Rendering Figure {number}", flush=True)
            subprocess.run([sys.executable, f"make_{figure}.py", "--no-show"],
                           check=True, cwd=folder, env=env)
            exports = sorted((folder / "output").glob(f"{figure}_*"))
            if {file.suffix for file in exports} != {".png", ".pdf", ".svg"} or len(exports) != 3:
                raise RuntimeError(f"Expected one PNG, PDF, and SVG for Figure {number}.")
            output.mkdir(parents=True, exist_ok=True)
            for file in exports:
                shutil.copy2(file, output / file.name)
    print(f"Saved the figure exports to {output}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--figures", type=int, nargs="+", choices=tuple(FIGURE_TABLES),
                        default=list(FIGURE_TABLES), metavar="N", help="Figure numbers. Default: all 12.")
    parser.add_argument("--tables-dir", type=Path, default=ROOT / "inputs" / "figure_tables",
                        help="Directory containing geographic or exact reproduction tables.")
    parser.add_argument("--analysis-tables", type=Path,
                        default=ROOT / "outputs" / "weighted_matching" / "figure_tables",
                        help="Directory with the numbered figure tables produced by the analysis.")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "outputs" / "figures")
    parser.add_argument("--list-inputs", action="store_true", help="Print table requirements without processing data.")
    args = parser.parse_args()
    if len(set(args.figures)) != len(args.figures):
        parser.error("List each requested figure only once.")
    if args.list_inputs:
        for number in args.figures:
            print(f"Figure {number:2d}  " + ", ".join(FIGURE_TABLES[number]))
    else:
        render(args.figures, args.tables_dir.resolve(), args.analysis_tables.resolve(), args.output_dir.resolve())


if __name__ == "__main__":
    main()
