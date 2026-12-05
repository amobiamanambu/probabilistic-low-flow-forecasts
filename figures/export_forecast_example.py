#!/usr/bin/env python3
"""Export all three ensembles for the Newaukum River case in manuscript Figure 2."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

STATION = "12025000"
ISSUE_DATE = pd.Timestamp("2020-07-15")
SCALE_END = pd.Timestamp("2009-12-31")
ARCHIVE_END = pd.Timestamp("2015-12-31")


def export_example(daily_file: Path, selection_file: Path, output: Path) -> None:
    # Import lazily so --help is available before installing the analysis environment.
    from analysis.analysis_lib import (
        HYDROGRAPH_FEATURES, PATH_COLUMNS, SEASON_FEATURES, analog_candidates,
        benchmark_config, distance_weights, extension_cases, load_daily,
    )

    config = benchmark_config()
    selected = json.loads(selection_file.read_text(encoding="utf-8"))["selected"]
    daily = load_daily(daily_file)
    if daily["GAGE_ID"].astype(str).str.zfill(8).unique().tolist() != [STATION]:
        raise ValueError(f"The manuscript example uses USGS station {STATION}.")
    history = daily[daily["date"].le(ARCHIVE_END)]
    scale = history.loc[history["date"].le(SCALE_END) & history["q_mm_day"].gt(0), "q_mm_day"].median()
    if not np.isfinite(scale) or scale <= 0:
        raise ValueError("No valid positive-discharge scale for this station before 2010.")
    threshold = (history["q_mm_day"] / scale).dropna().quantile(0.1)
    cases = extension_cases(daily, scale, config)
    archive = cases[cases["future_date"].le(ARCHIVE_END)].reset_index(drop=True)
    example = cases[cases["date"].eq(ISSUE_DATE) & cases["q"].gt(threshold)]
    if len(example) != 1:
        raise ValueError(f"The manuscript issue date {ISSUE_DATE.date()} is not an eligible forecast in {daily_file}.")
    if len(archive) < 101:
        raise ValueError("The historical record must contain at least 101 eligible dates.")

    seasonal, _ = analog_candidates(archive, example, SEASON_FEATURES, False)
    multipliers = {"doy_sin": selected["season_weight"], "doy_cos": selected["season_weight"],
                   "log_q": selected["discharge_weight"]}
    matched, distance = analog_candidates(archive, example, HYDROGRAPH_FEATURES, True, multipliers)
    weights = distance_weights(distance.copy(), selected["k"], selected["temperature"])[0]
    equal = np.full(len(weights), 1 / len(weights))

    examples = [
        ("seasonal_climatology", seasonal[0], equal),
        ("equal_weight_analog", matched[0], equal),
        ("selected_analog", matched[0], weights),
    ]
    n_days = len(PATH_COLUMNS)
    members = pd.concat([
        pd.DataFrame({"forecast": forecast, "member_rank": np.repeat(np.arange(1, len(probability) + 1), n_days),
                      "day": np.tile(np.arange(1, n_days + 1), len(probability)),
                      "discharge_mm_day": paths.astype(float).ravel() * scale,
                      "probability": np.repeat(probability, n_days)})
        for forecast, paths, probability in examples
    ], ignore_index=True)
    observed = pd.DataFrame({
        "day": np.arange(n_days + 1),
        "observed_mm_day": np.r_[example["q"].to_numpy(float), example[PATH_COLUMNS].to_numpy(float).ravel()] * scale,
        "threshold_mm_day": threshold * scale,
    })
    output.mkdir(parents=True, exist_ok=True)
    members.to_csv(output / "figure_02_forecast_example_members.csv", index=False, float_format="%.6g")
    observed.to_csv(output / "figure_02_forecast_example_observed.csv", index=False, float_format="%.6g")
    print(f"Exported the {ISSUE_DATE.date()} forecast for {STATION} to {output}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    base = ROOT / "outputs" / "weighted_matching"
    parser.add_argument("--daily-file", type=Path, default=ROOT / "inputs" / "daily" / f"{STATION}.csv.gz")
    parser.add_argument("--selection-file", type=Path, default=base / "SELECTED_WEIGHTED_MATCHING.json")
    parser.add_argument("--analysis-tables", type=Path, default=base / "figure_tables")
    args = parser.parse_args()
    missing = [str(file) for file in (args.daily_file, args.selection_file) if not file.is_file()]
    if missing:
        parser.error("Missing input files: " + ", ".join(missing))
    export_example(args.daily_file, args.selection_file, args.analysis_tables)


if __name__ == "__main__":
    main()
