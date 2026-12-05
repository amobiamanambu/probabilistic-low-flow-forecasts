"""Check local inputs, prepare daily series, or screen the evaluation sample."""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from pathlib import Path

import numpy as np
import pandas as pd

from analysis.analysis_lib import MEMBERS, benchmark_config, extension_cases
from analysis.lib.daily import load_daily
from analysis.lib.snowmelt import add_temperature_index_snow_proxy, cfs_to_mm_day
from analysis.paths import DAILY, DEVELOPMENT, MANIFEST, POPULATION, required

DAILY_COLUMNS = ["GAGE_ID", "date", "q_mm_day", "pr_mm", "pet_mm", "tmean_c", "snowmelt_risk"]
NEURAL_COLUMNS = ["BFI_AVE", "aridity", "snow_fraction", "log_area", "record_years"]
POPULATION_COLUMNS = ["GAGE_ID", "spatial_group", "quality_tier", "is_reference", *NEURAL_COLUMNS]
MANIFEST_COLUMNS = [
    "GAGE_ID", "status", "spatial_group", "quality_tier",
    "is_reference", "archive_cases", "test_cases", "q10",
]
SNOW_SETTINGS = {
    "snow_temperature_c": -0.4,
    "rain_temperature_c": 2.4,
    "melt_temperature_c": 0.0,
    "degree_day_factor_mm_c_day": 3.0,
    "minimum_snow_storage_mm": 1.0,
}


def read_table(path: Path, columns: list[str]) -> pd.DataFrame:
    table = pd.read_csv(required(path), dtype={"GAGE_ID": str})
    missing = set(columns) - set(table.columns)
    if missing:
        raise ValueError(f"{path} is missing columns: {', '.join(sorted(missing))}.")
    ids = table["GAGE_ID"].str.strip().str.zfill(8)
    if table.empty or ids.duplicated().any() or not ids.str.fullmatch(r"\d{8,15}").fillna(False).all():
        raise ValueError(f"{path} must have one row per numeric USGS station ID.")
    table["GAGE_ID"] = ids
    return table


def check_inputs() -> None:
    development = read_table(DEVELOPMENT, ["GAGE_ID", *NEURAL_COLUMNS])
    candidates = read_table(POPULATION, POPULATION_COLUMNS)
    overlap = set(development["GAGE_ID"]) & set(candidates["GAGE_ID"])
    if overlap:
        raise ValueError(f"Development and evaluation metadata overlap at {len(overlap)} gages.")
    manifest = read_table(MANIFEST, MANIFEST_COLUMNS)
    eligible = manifest[manifest["status"].isin(["eligible", "resumed"])]
    if not set(eligible["GAGE_ID"]).issubset(candidates["GAGE_ID"]):
        raise ValueError("The evaluation manifest contains gages outside the evaluation candidate table.")
    identifiers = set(development["GAGE_ID"]) | set(eligible["GAGE_ID"])
    missing = [gage for gage in sorted(identifiers) if not (DAILY / f"{gage}.csv.gz").is_file()]
    if missing:
        raise FileNotFoundError(f"{len(missing)} daily series are missing under {DAILY}, including {', '.join(missing[:5])}.")
    if not eligible.empty:
        load_daily(DAILY / f"{eligible['GAGE_ID'].iloc[0]}.csv.gz")
    print(f"Development metadata: {len(development):,} gages")
    print(f"Evaluation: {len(eligible):,} gages and {eligible['test_cases'].sum():,.0f} dates")
    print(f"Daily files: {len(identifiers):,}")


def eligible_cases(row: dict) -> dict:
    gage = row["GAGE_ID"]
    frame = load_daily(required(DAILY / f"{gage}.csv.gz"))
    positive = frame.loc[frame["date"].le("2009-12-31") & frame["q_mm_day"].gt(0), "q_mm_day"]
    result = {"GAGE_ID": gage, "status": "ineligible"}
    if positive.empty:
        return result
    scale = float(positive.median())
    config = benchmark_config()
    cases = extension_cases(frame, scale, config)
    threshold = float((frame.loc[frame["date"].le("2015-12-31"), "q_mm_day"] / scale).dropna().quantile(0.10))
    archive_count = cases["future_date"].le("2015-12-31").sum()
    test_count = (cases["date"].ge("2016-01-01") & cases["future_date"].le(config["evaluation_end"])
                  & cases["q"].gt(threshold)).sum()
    if archive_count >= MEMBERS and test_count >= 50 and np.isfinite(threshold) and threshold > 0:
        result.update({name: row[name] for name in ("spatial_group", "quality_tier", "is_reference")})
        result.update(status="eligible", archive_cases=int(archive_count), test_cases=int(test_count), q10=threshold)
    return result


def screen(workers: int, replace: bool) -> None:
    if MANIFEST.exists() and not replace:
        raise FileExistsError(f"{MANIFEST} already exists. Use --replace to rebuild it.")
    candidates = read_table(POPULATION, POPULATION_COLUMNS).sort_values("GAGE_ID")
    counts = []
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for index, result in enumerate(pool.map(eligible_cases, candidates.to_dict("records"), chunksize=4), 1):
            counts.append(result)
            if index % 100 == 0:
                print(f"Screened {index:,} of {len(candidates):,} gages", flush=True)
    result = pd.DataFrame(counts, columns=MANIFEST_COLUMNS)
    MANIFEST.parent.mkdir(parents=True, exist_ok=True)
    pending = MANIFEST.with_name(MANIFEST.name + ".tmp")
    result.to_csv(pending, index=False)
    pending.replace(MANIFEST)
    print(f"{result['status'].eq('eligible').sum():,} eligible gages in {MANIFEST.name}")


def prepare_one(source: Path, areas: dict[str, float], replace: bool) -> None:
    gage = source.name.split(".")[0].zfill(8)
    output = DAILY / f"{gage}.csv.gz"
    if output.exists() and not replace:
        return
    frame = pd.read_csv(source, dtype={"GAGE_ID": str}, parse_dates=["date"])
    if "q_mm_day" not in frame:
        frame["q_mm_day"] = cfs_to_mm_day(pd.to_numeric(frame["q_cfs"], errors="coerce"), areas[gage])
    if "tmean_c" not in frame:
        frame["tmean_c"] = (frame["tmin_c"] + frame["tmax_c"]) / 2
    frame["GAGE_ID"] = gage
    augmented = add_temperature_index_snow_proxy(frame, SNOW_SETTINGS)
    pending = output.with_name(output.name + ".tmp")
    augmented[DAILY_COLUMNS].to_csv(pending, compression="gzip", index=False)
    pending.replace(output)


def prepare_daily(source: Path, basin_areas: Path | None, workers: int, replace: bool) -> None:
    paths = sorted(required(source).glob("*.csv*"))
    if not paths:
        raise ValueError(f"No basin-averaged daily source files found in {source}.")
    if source.resolve() == DAILY:
        raise ValueError("Keep merged source files separate from the prepared daily directory.")
    areas = {} if basin_areas is None else read_table(basin_areas, ["GAGE_ID", "area_km2"]).set_index("GAGE_ID")["area_km2"].to_dict()
    DAILY.mkdir(parents=True, exist_ok=True)
    with ProcessPoolExecutor(max_workers=workers) as pool:
        worker = partial(prepare_one, areas=areas, replace=replace)
        for _ in pool.map(worker, paths, chunksize=4):
            pass
    print(f"Processed {len(paths):,} daily files in {DAILY}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("check", help="Verify the required local input files.")
    screening = commands.add_parser("screen", help="Build evaluation membership from daily observations.")
    screening.add_argument("--workers", type=int, default=4)
    screening.add_argument("--replace", action="store_true")
    daily = commands.add_parser("daily", help="Compute snowfall/melt screening from basin-averaged daily inputs.")
    daily.add_argument("--source", type=Path, required=True)
    daily.add_argument("--basin-areas", type=Path)
    daily.add_argument("--workers", type=int, default=4)
    daily.add_argument("--replace", action="store_true")
    args = parser.parse_args()
    if args.command == "check":
        check_inputs()
    elif args.command == "screen":
        screen(args.workers, args.replace)
    else:
        prepare_daily(args.source, args.basin_areas, args.workers, args.replace)


if __name__ == "__main__":
    main()
