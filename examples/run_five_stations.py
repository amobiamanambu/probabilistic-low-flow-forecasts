#!/usr/bin/env python3
"""Run the study's analog evaluation on a small station sample.

Uses the study's selected parameters. The resulting scores describe the
supplied stations and do not estimate continental performance.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from analysis.analysis_lib import MEMBERS, TARGET_TO_METRIC  # noqa: E402
from analysis.prepare_inputs import MANIFEST_COLUMNS, read_table  # noqa: E402
from analysis.weighted_matching.run_weighted_matching import HORIZONS  # noqa: E402
from figures.export_forecast_example import STATION as EXAMPLE_GAGE  # noqa: E402

SELECTED = {"season_weight": 2, "discharge_weight": 1.5, "k": 40, "temperature": 0.25}
BASELINES = ["seasonal_climatology", "uniform_state_analog"]
KEYS = ["GAGE_ID", "lead_days", "characteristic"]


def example_manifest(inputs: Path) -> pd.DataFrame:
    manifest = read_table(inputs / "evaluation_manifest.csv", MANIFEST_COLUMNS)
    eligible = manifest.loc[manifest["status"].isin(["eligible", "resumed"])].copy()
    if eligible.empty:
        raise ValueError("The manifest does not contain any eligible stations.")
    for column, minimum in (("archive_cases", MEMBERS), ("test_cases", 50)):
        values = pd.to_numeric(eligible[column], errors="coerce")
        if not (values.ge(minimum) & values.mod(1).eq(0)).all():
            raise ValueError(f"Eligible stations need at least {minimum} integer {column}.")
    missing = [
        gage for gage in eligible["GAGE_ID"]
        if not (inputs / "daily" / f"{gage}.csv.gz").is_file()
    ]
    if missing:
        raise FileNotFoundError(f"Missing daily files for station(s): {', '.join(missing)}")
    return eligible.sort_values("GAGE_ID")


def score_reductions(scores: pd.DataFrame) -> pd.DataFrame:
    names = {metric: target for target, metric in TARGET_TO_METRIC.items()}
    long = scores.loc[
        scores["scenario"].eq("original") & scores["model"].isin(["joint", *BASELINES])
    ].rename(columns=names).melt(
        id_vars=["GAGE_ID", "lead_days", "model", "n"],
        value_vars=list(TARGET_TO_METRIC),
        var_name="characteristic", value_name="score",
    )
    selected = long.loc[long["model"].eq("joint"), [*KEYS, "n", "score"]].rename(
        columns={"n": "selected_n", "score": "selected_score"}
    )
    baseline = long.loc[long["model"].isin(BASELINES)].rename(
        columns={"model": "baseline", "score": "baseline_score"}
    )
    comparison = baseline.merge(selected, on=KEYS, validate="many_to_one")
    if not comparison["n"].equals(comparison["selected_n"]):
        raise ValueError("The selected forecast and its baselines used different issue dates.")
    positive_baseline = comparison["baseline_score"].where(comparison["baseline_score"].gt(0))
    comparison["score_reduction_percent"] = 100 * (
        1 - comparison["selected_score"] / positive_baseline
    )
    columns = [*KEYS, "baseline", "selected_score", "baseline_score", "score_reduction_percent", "n"]
    return comparison[columns].sort_values([*KEYS, "baseline"])


def run(inputs: Path, output: Path, workers: int, skip_newaukum: bool) -> None:
    eligible = example_manifest(inputs)
    ids = eligible["GAGE_ID"].tolist()
    output.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix="serra_station_example_") as folder:
        stage = Path(folder)
        results = stage / "weighted_matching"
        results.mkdir()
        selection = results / "SELECTED_WEIGHTED_MATCHING.json"
        selection.write_text(json.dumps({"selected": SELECTED}, indent=2) + "\n", encoding="utf-8")
        env = dict(os.environ, SERRA_INPUTS=str(inputs), SERRA_OUTPUTS=str(stage))
        subprocess.run(
            [sys.executable, str(ROOT / "analysis/weighted_matching/run_weighted_matching.py"),
             "evaluate", "--workers", str(workers)],
            cwd=ROOT, env=env, check=True,
        )
        parts = [results / "by_basin" / f"{gage}.csv.gz" for gage in ids]
        missing = [file.name for file in parts if not file.is_file()]
        if missing:
            raise RuntimeError(f"The study evaluator did not finish: {', '.join(missing)}")
        scores = pd.concat([pd.read_csv(file, dtype={"GAGE_ID": str}) for file in parts], ignore_index=True)
        comparison = score_reductions(scores)
        comparison_keys = [*KEYS, "baseline"]
        expected_comparisons = pd.MultiIndex.from_product(
            [ids, HORIZONS, TARGET_TO_METRIC, BASELINES], names=comparison_keys,
        )
        actual_comparisons = pd.MultiIndex.from_frame(comparison[comparison_keys])
        if not expected_comparisons.sort_values().equals(actual_comparisons.sort_values()):
            raise RuntimeError("The study evaluator did not return all expected forecast comparisons.")
        scores.to_csv(stage / "scores.csv", index=False)
        comparison.to_csv(stage / "score_reductions.csv", index=False)
        if EXAMPLE_GAGE in ids and not skip_newaukum:
            subprocess.run(
                [sys.executable, str(ROOT / "figures/export_forecast_example.py"),
                 "--daily-file", str(inputs / "daily" / f"{EXAMPLE_GAGE}.csv.gz"),
                 "--selection-file", str(selection), "--analysis-tables", str(stage)],
                cwd=ROOT, env=env, check=True,
            )
        for source in stage.glob("*.csv"):
            shutil.copyfile(source, output / source.name)
    total_dates = int(pd.to_numeric(eligible["test_cases"]).sum())
    print(
        f"Wrote station scores and {len(comparison)} baseline comparisons "
        f"for {len(ids)} gages and {total_dates} issue dates to {output}."
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inputs", type=Path, default=ROOT / "examples" / "five_stations",
                        help="Input directory with evaluation_manifest.csv and daily/<GAGE_ID>.csv.gz.")
    parser.add_argument("--output", type=Path, default=ROOT / "outputs" / "five_stations",
                        help="Directory for generated score and forecast tables.")
    parser.add_argument("--workers", type=int, default=2, help="Maximum evaluator processes.")
    parser.add_argument("--skip-newaukum-example", action="store_true",
                        help="Skip the Figure 2 forecast export even if gage 12025000 is present.")
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("--workers must be at least 1.")
    run(
        args.inputs.expanduser().resolve(), args.output.expanduser().resolve(),
        args.workers, args.skip_newaukum_example,
    )


if __name__ == "__main__":
    main()
