#!/usr/bin/env python3
"""Prepare the local plotting tables for manuscript Figures 1, 5, and 8."""

from __future__ import annotations

import argparse
from pathlib import Path

import geopandas as gpd
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
ALBERS = 5070
GAGE_COLUMNS = ("GAGE_ID", "STANAME", "STATE", "x_albers_m", "y_albers_m")
EXCLUDED_STATES = {"AK", "HI", "PR", "AS", "GU", "MP", "VI"}


def read_projected(file: Path) -> gpd.GeoDataFrame:
    data = gpd.read_file(file)
    if data.crs is None:
        raise ValueError(f"Coordinate reference system is missing for {file}.")
    return data.to_crs(ALBERS)


def ids(values: pd.Series) -> pd.Series:
    return values.astype(str).str.zfill(8)


def read_basin_sample(file: Path, role: str, expected: int) -> pd.DataFrame:
    frame = pd.read_csv(file, dtype={"GAGE_ID": str})
    if role == "evaluation" and len(frame) > expected and "status" in frame:
        frame = frame[frame["status"].eq("eligible")]
    frame = frame[["GAGE_ID", "spatial_group", "is_reference"]].copy()
    frame["GAGE_ID"] = ids(frame["GAGE_ID"])
    frame["is_reference"] = frame["is_reference"].astype(str).str.lower().isin({"true", "1", "yes"})
    frame["study_role"] = role
    if len(frame) != expected or not frame["GAGE_ID"].is_unique:
        raise ValueError(f"Expected {expected} distinct {role} basins in {file}, found {len(frame)}.")
    return frame


def polygons(geometry):
    if geometry.geom_type == "Polygon":
        yield geometry
    elif geometry.geom_type == "MultiPolygon":
        yield from geometry.geoms


def write_state_vertices(path: Path, states: gpd.GeoDataFrame) -> None:
    states = states[~states["STUSPS"].isin(EXCLUDED_STATES)].sort_values("STUSPS")
    rows = [
        (feature, part, vertex, x, y)
        for feature, shape in enumerate(states.geometry)
        for part, outline in enumerate(polygons(shape.simplify(10, preserve_topology=True)))
        for vertex, (x, y) in enumerate(outline.exterior.coords)
    ]
    pd.DataFrame(rows, columns=["feature", "part", "vertex", "x", "y"]).to_csv(path, index=False)


def write_region_vertices(path: Path, regions: gpd.GeoDataFrame) -> None:
    rows = []
    part = 0
    for feature in regions.itertuples(index=False):
        for polygon in polygons(feature.geometry.simplify(1000, preserve_topology=True)):
            rings = [("exterior", polygon.exterior), *[("interior", ring) for ring in polygon.interiors]]
            for ring_type, ring in rings:
                rows.extend((feature.WSA9, feature.WSA9_NAME, part, ring_type, i, x, y)
                            for i, (x, y) in enumerate(ring.coords))
            part += 1
    columns = ["ecoregion_id", "ecoregion_name", "part", "ring_type", "vertex_order", "x_albers_m", "y_albers_m"]
    pd.DataFrame(rows, columns=columns).to_csv(path, index=False, float_format="%.4f")


def write_basin_vertices(path: Path, catchments: gpd.GeoDataFrame, evaluation_ids: pd.Series) -> None:
    catchments = catchments.assign(GAGE_ID=ids(catchments["GAGE_ID"]))
    selected = catchments[catchments["GAGE_ID"].isin(evaluation_ids)].copy()
    selected["geometry"] = selected.geometry.simplify(1200, preserve_topology=True)
    selected["area_m2"] = selected.geometry.area
    rows = [
        (basin.GAGE_ID, part, vertex, x, y, basin.area_m2)
        for basin in selected.sort_values(["area_m2", "GAGE_ID"], ascending=[False, True]).itertuples(index=False)
        for part, outline in enumerate(polygons(basin.geometry))
        if basin.area_m2 > 0
        for vertex, (x, y) in enumerate(outline.exterior.coords)
    ]
    columns = ["GAGE_ID", "part", "vertex", "x", "y", "area_m2"]
    pd.DataFrame(rows, columns=columns).to_csv(path, index=False)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    for name, help_text in (
        ("gages", "GAGES-II station point layer (STAID, STANAME, STATE)"),
        ("basin-polygons", "The dissolved GAGES-II basin polygon layer (GAGE_ID)"),
        ("states", "United States state polygons (STUSPS), e.g. Census 2025 1:20m cartographic boundaries"),
        ("ecoregions", "Aggregated EPA Level III ecoregions (WSA9, WSA9_NAME)"),
        ("evaluation", "Evaluation basin manifest"),
        ("development", "Development basin panel"),
        ("separate-experiment", "Basin manifest for the separate minimum-discharge experiment"),
    ):
        parser.add_argument("--" + name, required=True, type=Path, help=help_text)
    parser.add_argument("--tables-dir", type=Path, default=ROOT / "inputs" / "figure_tables")
    parser.add_argument("--station-metadata", type=Path, default=ROOT / "inputs" / "station_metadata.csv")
    args = parser.parse_args()

    points = read_projected(args.gages)
    coords = points.assign(GAGE_ID=ids(points["STAID"]), x_albers_m=points.geometry.x, y_albers_m=points.geometry.y)
    coords = coords[list(GAGE_COLUMNS)]
    evaluation = read_basin_sample(args.evaluation, "evaluation", 3907)
    development = read_basin_sample(args.development, "development", 192)
    separate = read_basin_sample(args.separate_experiment, "separate experiment", 216)
    basins = pd.concat([evaluation, development, separate], ignore_index=True)
    if not basins["GAGE_ID"].is_unique or int(evaluation["is_reference"].sum()) != 659:
        raise ValueError("Study basin samples must be disjoint, with 659 reference evaluation basins.")
    locations = basins.merge(coords, on="GAGE_ID", how="left", validate="one_to_one")
    if locations[["x_albers_m", "y_albers_m"]].isna().any(axis=None):
        raise ValueError("One or more study basin coordinates are missing from the station layer.")

    tables = args.tables_dir
    tables.mkdir(parents=True, exist_ok=True)
    args.station_metadata.parent.mkdir(parents=True, exist_ok=True)
    locations.sort_values(["study_role", "GAGE_ID"]).to_csv(
        tables / "study_basin_locations.csv", index=False, float_format="%.4f")
    eval_locations = locations[locations["study_role"].eq("evaluation")].drop(columns="study_role")
    eval_locations.to_csv(tables / "basin_locations.csv", index=False, float_format="%.4f")
    eval_locations[list(GAGE_COLUMNS)].to_csv(args.station_metadata, index=False, float_format="%.4f")
    write_state_vertices(tables / "conus_state_boundaries.csv.gz", read_projected(args.states))
    write_region_vertices(tables / "conus_boundary_vertices.csv", read_projected(args.ecoregions))
    write_basin_vertices(tables / "basin_polygon_vertices.csv.gz", read_projected(args.basin_polygons), evaluation["GAGE_ID"])
    print(f"Wrote geographic figure inputs to {tables} and station metadata to {args.station_metadata}")


if __name__ == "__main__":
    main()
