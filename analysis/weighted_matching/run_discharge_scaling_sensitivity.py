#!/usr/bin/env python3
"""Compare discharge scales for the revised weighted analog forecast."""

from __future__ import annotations

import argparse
import json
import os
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

import run_weighted_matching as forecast


OUTPUT = forecast.RESULTS / "discharge_scaling_sensitivity"
CONFIG = forecast.benchmark_config()
EVALUATION_END = pd.Timestamp(CONFIG["evaluation_end"])
MODELS = ("joint", "uniform_state_analog", "seasonal_climatology")
NORMALIZED = "normalized_forecasts_normalized_scores"
PHYSICAL = "physical_forecasts_physical_scores"
BACK_CONVERTED = "physical_forecasts_normalized_scores"
PHYSICAL_FROM_NORMALIZED = "normalized_forecasts_physical_scores"
SAME_SCORE_UNITS = {BACK_CONVERTED: NORMALIZED, PHYSICAL: PHYSICAL_FROM_NORMALIZED}
FLOW_SCORES = ["deficit_crps", "minimum_crps"]
KEY = ["model", "lead_days"]
FEATURE_WEIGHTS = forecast.weights_for(2.0, 1.5)


def case_tables(frame: pd.DataFrame, scale: float):
    cases = forecast.extension_cases(frame, scale, CONFIG)
    historical_discharge = frame.loc[frame["date"].le(forecast.ARCHIVE_END), "q_mm_day"]
    threshold = float((historical_discharge / scale).dropna().quantile(0.10))
    archive = cases.loc[cases["future_date"].le(forecast.ARCHIVE_END)].reset_index(drop=True)
    test = cases.loc[cases["date"].ge(forecast.EVALUATION_START)
                     & cases["future_date"].le(EVALUATION_END)
                     & cases["q"].gt(threshold)].reset_index(drop=True)
    return archive, test, threshold


def score(archive, test, threshold, gage, group):
    analogs, distances = forecast.analog_candidates(
        archive, test, forecast.HYDROGRAPH_FEATURES, True, FEATURE_WEIGHTS,
    )
    seasonal_analogs, _ = forecast.analog_candidates(archive, test, forecast.SEASON_FEATURES, False)
    equal_weights = np.full((len(test), forecast.MEMBERS), 1 / forecast.MEMBERS, dtype=np.float32)
    weighted = forecast.distance_weights(distances, 40, 0.25)
    options = (("joint", analogs, weighted), ("uniform_state_analog", analogs, equal_weights),
               ("seasonal_climatology", seasonal_analogs, equal_weights))
    scores = [forecast.score_weights_windows(
        name, weights, forecast.score_arrays(test, threshold, paths, distances, gage, group),
        forecast.HORIZONS,
    ) for name, paths, weights in options]
    return pd.concat(scores, ignore_index=True).set_index(KEY).sort_index()


def reexpress(scores: pd.DataFrame, factor: float) -> pd.DataFrame:
    converted = scores.copy()
    converted[FLOW_SCORES] *= factor
    return converted


def one_basin(row: dict):
    gage = row["GAGE_ID"]
    frame = forecast.load_daily(forecast.DAILY / f"{gage}.csv.gz")
    historical_positive = frame["date"].le(forecast.FIT_END) & frame["q_mm_day"].gt(0)
    scale = float(frame.loc[historical_positive, "q_mm_day"].median())
    if not np.isfinite(scale) or scale <= 0:
        raise ValueError(f"{gage}: invalid discharge scale")

    archive, test, threshold = case_tables(frame, scale)
    physical_archive, physical_test, physical_threshold = case_tables(frame, 1.0)
    if (len(archive), len(test)) != (int(row["archive_cases"]), int(row["test_cases"])):
        raise ValueError(f"{gage}: replay does not match the evaluation manifest")
    if not np.isclose(threshold, float(row["q10"]), rtol=1e-12, atol=1e-14):
        raise ValueError(f"{gage}: replay does not match the archived threshold")
    for original, physical in ((archive, physical_archive), (test, physical_test)):
        if not original["date"].equals(physical["date"]):
            raise ValueError(f"{gage}: discharge units changed the historical or evaluation dates")

    group = row["spatial_group"]
    normalized = score(archive, test, threshold, gage, group)
    physical = score(physical_archive, physical_test, physical_threshold, gage, group)
    archived = pd.read_csv(forecast.BY_BASIN / f"{gage}.csv.gz", float_precision="round_trip")
    archived = archived.loc[archived["scenario"].eq("original") & archived["model"].isin(MODELS)]
    archived = archived.set_index(KEY).sort_index()
    if not normalized.index.equals(archived.index) or not normalized["n"].equals(archived["n"]):
        raise ValueError(f"{gage}: archived scores do not match the replay sample")
    discrepancy = normalized[list(forecast.METRICS)].sub(archived[list(forecast.METRICS)]).abs()
    if not np.isfinite(discrepancy.to_numpy()).all():
        raise ValueError(f"{gage}: nonfinite replay discrepancy")

    # The climatological analogs depend on season alone. Preserve the archived
    # result for tied dates at the membership boundary in both unit systems.
    # Its raw discharge scores equal the archived ones times the basin scale.
    seasonal = normalized.index.get_level_values("model") == "seasonal_climatology"
    normalized.loc[seasonal, list(forecast.METRICS)] = archived.loc[seasonal, list(forecast.METRICS)]
    physical.loc[seasonal, list(forecast.METRICS)] = reexpress(archived, scale).loc[
        seasonal, list(forecast.METRICS)
    ]

    scenarios = {NORMALIZED: normalized, PHYSICAL: physical,
                 BACK_CONVERTED: reexpress(physical, 1 / scale),
                 PHYSICAL_FROM_NORMALIZED: reexpress(normalized, scale)}
    scores = pd.concat(scenarios, names=["design"]).reset_index()
    scores["quality_tier"] = row["quality_tier"]
    scores["is_reference"] = row["is_reference"]
    diagnostic = {"GAGE_ID": gage, "n_forecasts": len(test), "n_historical_analogs": len(archive),
                  "is_reference": row["is_reference"], "positive_daily_median_mm_day": scale,
                  "issue_dates_sha256": sha256(test["date"].to_csv(index=False).encode()).hexdigest(),
                  **{f"replay_{model}_{metric}": discrepancy.loc[model, metric].max()
                     for model in MODELS for metric in forecast.METRICS}}
    return scores, diagnostic


def one_batch(rows):
    with threadpool_limits(limits=1):
        results = [one_basin(row) for row in rows]
    scores, diagnostics = zip(*results, strict=True)
    return pd.concat(scores, ignore_index=True), list(diagnostics)


def paired_comparisons(scores: pd.DataFrame):
    """Use the same stratified basin counts for every design and contrast."""
    rng = np.random.default_rng(forecast.SEED)
    output = []
    samples = ((forecast.ALL, scores), (forecast.REFERENCE, scores.loc[scores["is_reference"]]))
    for cohort, sample in samples:
        for horizon, local in sample.groupby("lead_days", sort=True):
            metadata = local.drop_duplicates("GAGE_ID").set_index("GAGE_ID")
            strata = metadata["spatial_group"] + "|" + metadata["quality_tier"]
            if cohort == forecast.ALL:
                strata += "|" + metadata["is_reference"].astype(str)
            counts = forecast.resample_counts(strata.to_numpy(), rng)
            for target, metric in forecast.TARGET_TO_METRIC.items():
                table = local.pivot(index="GAGE_ID", columns=["design", "model"], values=metric)
                table = table.loc[metadata.index]
                means = table.mean()
                totals = pd.DataFrame(counts @ table.to_numpy(), columns=table.columns)
                for baseline in MODELS[1:]:
                    estimates = {design: 100 * (1 - means[design, "joint"] / means[design, baseline])
                                 for design in table.columns.levels[0]}
                    draws = {design: 100 * (1 - totals[design, "joint"] / totals[design, baseline])
                             for design in estimates}
                    for design, estimate in estimates.items():
                        lower, upper = np.quantile(draws[design], [0.025, 0.975])
                        reference = SAME_SCORE_UNITS.get(design)
                        delta = delta_lower = delta_upper = np.nan
                        if reference is not None:
                            delta = estimate - estimates[reference]
                            delta_lower, delta_upper = np.quantile(draws[design] - draws[reference],
                                                                     [0.025, 0.975])
                        output.append({
                            "design": design, "cohort": cohort, "lead_days": int(horizon),
                            "target": target, "baseline": baseline, "n_basins": len(table),
                            "n_forecasts": int(metadata["n"].sum()),
                            "candidate_mean_score": means[design, "joint"],
                            "baseline_mean_score": means[design, baseline],
                            "gain_percent": estimate, "lower95_percent": lower, "upper95_percent": upper,
                            "paired_reference_design": reference, "paired_difference_pp": delta,
                            "paired_difference_lower95_pp": delta_lower, "paired_difference_upper95_pp": delta_upper,
                        })
    return pd.DataFrame(output)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--limit", type=int, help="Only check an initial subset without publishing aggregate results.")
    args = parser.parse_args()
    params = json.loads(forecast.SELECTION.read_text())["selected"]
    if tuple(params[k] for k in ("season_weight", "discharge_weight", "k", "temperature")) != (2, 1.5, 40, 0.25):
        raise ValueError("The stored forecast parameters do not match the forecast being tested")
    rows = forecast.evaluation_rows()
    if (len(rows), sum(row["is_reference"] for row in rows),
        sum(int(row["test_cases"]) for row in rows)) != (3907, 659, 494674):
        raise ValueError("The evaluation manifest does not match the revised forecast cohort")
    if args.limit is not None:
        rows = rows[:args.limit]
    print(f"Replaying {len(rows):,} basins across four horizons, with {args.workers} workers", flush=True)

    batches = [rows[i:i + 16] for i in range(0, len(rows), 16)]
    scores, diagnostics = [], []
    with ProcessPoolExecutor(max_workers=args.workers) as executor:
        for part, details in executor.map(one_batch, batches):
            scores.append(part)
            diagnostics.extend(details)
            if len(diagnostics) % 160 == 0 or len(diagnostics) == len(rows):
                print(f"Replayed {len(diagnostics):,}/{len(rows):,} basins", flush=True)
    diagnostics = pd.DataFrame(diagnostics)
    replay_error = {model: {metric: float(diagnostics[f"replay_{model}_{metric}"].max())
                            for metric in forecast.METRICS} for model in MODELS}
    print(f"Maximum replay error by score: {replay_error}", flush=True)
    if args.limit is not None:
        return

    scores = pd.concat(scores, ignore_index=True)
    with threadpool_limits(limits=2):
        comparisons = paired_comparisons(scores)
    counts = comparisons.groupby("design")["lower95_percent"].agg(total="size", positive=lambda x: int((x > 0).sum()))
    if not counts["total"].eq(80).all() or len(counts) != 4:
        raise ValueError("Expected four designs and 80 comparisons in each")
    stored = pd.read_csv(forecast.RESULTS / "score_comparisons.csv")
    stored = stored.loc[stored["scenario"].eq("original") & stored["candidate"].eq("joint")
                        & stored["baseline"].isin(MODELS[1:])]
    replay = comparisons.loc[comparisons["design"].eq(NORMALIZED)]
    keys = ["cohort", "lead_days", "target", "baseline"]
    combined = replay.merge(stored, on=keys, validate="one_to_one", suffixes=("_replay", "_stored"))
    aggregate_error = float((combined["gain_percent_replay"] - combined["gain_percent_stored"]).abs().max())
    if len(combined) != 80 or aggregate_error > 0.01:
        raise ValueError("Replayed continental score reductions differ from the archived weighted analysis")

    verification = {"basins": len(rows), "reference_basins": sum(row["is_reference"] for row in rows),
                    "forecasts": int(diagnostics["n_forecasts"].sum()), "bootstrap_replicates": forecast.REPLICATES,
                    "paired_bootstrap_seed": forecast.SEED,
                    "same_historical_and_evaluation_dates_in_both_units": True,
                    "seasonal_climatology": "Stored scores held fixed in normalized units. CRPS for minimum and deficit was multiplied by the basin scale for physical units. Unadjusted replay discrepancies are reported below.",
                    "forecast_parameters": {k: params[k] for k in ("season_weight", "discharge_weight", "k", "temperature")},
                    "maximum_absolute_basin_score_difference_from_stored": replay_error,
                    "maximum_absolute_aggregate_gain_difference_from_stored_pp": aggregate_error,
                    "comparisons_and_positive_intervals": counts.to_dict(orient="index")}
    OUTPUT.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=OUTPUT) as temp:
        stage = Path(temp)
        scores.to_csv(stage / "basin_scores.csv.gz", index=False)
        diagnostics.to_csv(stage / "replay_diagnostics.csv", index=False)
        comparisons.to_csv(stage / "score_comparisons.csv", index=False)
        (stage / "verification.json").write_text(json.dumps(verification, indent=2) + "\n")
        for artifact in stage.iterdir():
            os.replace(artifact, OUTPUT / artifact.name)
    print(json.dumps(verification, indent=2), flush=True)
    print(f"Saved sensitivity results to {OUTPUT}", flush=True)


if __name__ == "__main__":
    main()
