#!/usr/bin/env python3
"""Paired water-year block bootstrap of frozen skill at every gage."""

from __future__ import annotations

import zlib
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import ttest_1samp


from analysis.analysis_lib import (
    HORIZON, HYDROGRAPH_FEATURES, MEMBERS, PATH_COLUMNS, SEASON_FEATURES,
    ScoreArrays, analog_candidates, benchmark_config, distance_weights,
    weighted_crps,
)
from analysis.lib.daily import load_daily, water_year
from analysis.lib.forecast_cases import extension_cases
from analysis.paths import WEIGHTED_RESULTS

PARTS = WEIGHTED_RESULTS / "station_bootstrap/by_basin"
HORIZONS = (30, 60, 90, 120)
TARGETS = ("occurrence", "onset", "duration", "deficit", "minimum")
BASELINES = ("uniform_state_analog", "seasonal_climatology")
BOOTSTRAPS = 2000
SEED = 20261010


def parse_bool(value: object) -> bool:
    if isinstance(value, bool):
        return value
    return str(value).strip().lower() in {"true", "1", "yes"}


def prepare_with_years(row: dict) -> tuple[ScoreArrays, np.ndarray, np.ndarray, dict] | None:
    """Reproduce the frozen basin preparation while retaining issue dates."""
    config = benchmark_config()
    calibration_end = pd.Timestamp("2015-12-31")
    evaluation_start = pd.Timestamp("2016-01-01")
    evaluation_end = pd.Timestamp(config["evaluation_end"])
    fit_end = pd.Timestamp("2009-12-31")
    gage = str(row["GAGE_ID"]).zfill(8)
    frame = load_daily(row["file"])
    positive = frame.loc[
        frame["date"].le(fit_end) & frame["q_mm_day"].gt(0), "q_mm_day"
    ]
    if positive.empty:
        return None
    scale = float(positive.median())
    cases = extension_cases(frame, scale, config)
    archive = cases[cases["future_date"].le(calibration_end)].copy()
    test = cases[
        cases["date"].ge(evaluation_start)
        & cases["future_date"].le(evaluation_end)
    ].copy()
    threshold = float(
        (frame.loc[frame["date"].le(calibration_end), "q_mm_day"] / scale)
        .dropna().quantile(0.10)
    )
    test = test[test["q"].gt(threshold)].reset_index(drop=True)
    if (
        len(archive) < MEMBERS or len(test) < 50
        or not np.isfinite(threshold) or threshold <= 0
    ):
        return None
    state, distance = analog_candidates(archive, test, HYDROGRAPH_FEATURES, True)
    seasonal, _ = analog_candidates(archive, test, SEASON_FEATURES, False)
    arrays = ScoreArrays(
        q0=test["q"].to_numpy(np.float32),
        threshold=np.full(len(test), threshold, dtype=np.float32),
        truth=test[PATH_COLUMNS].to_numpy(np.float32),
        candidates=state,
        distance=distance,
        gage=np.full(len(test), gage, dtype=object),
        group=np.full(len(test), str(row["spatial_group"]), dtype=object),
    )
    metadata = {
        "GAGE_ID": gage,
        "spatial_group": str(row["spatial_group"]),
        "quality_tier": str(row["quality_tier"]),
        "is_reference": bool(row["is_reference"]),
    }
    return arrays, seasonal, water_year(test["date"]), metadata


def first_event(paths: np.ndarray, threshold: np.ndarray) -> np.ndarray:
    below = paths <= threshold.reshape((-1,) + (1,) * (paths.ndim - 1))
    first = below.argmax(axis=-1)
    return np.where(below.any(axis=-1), first, HORIZON).astype(np.int64)


def case_losses(
    paths: np.ndarray,
    weights: np.ndarray,
    truth_all: np.ndarray,
    threshold: np.ndarray,
    horizon: int,
) -> dict[str, np.ndarray]:
    candidate = paths[:, :, :horizon]
    truth = truth_all[:, :horizon]
    below_candidate = candidate <= threshold[:, None, None]
    below_truth = truth <= threshold[:, None]
    event_probability = np.sum(weights * below_candidate.any(axis=2), axis=1)
    observed_event = below_truth.any(axis=1)

    member_onset = first_event(paths, threshold)
    truth_onset = first_event(truth_all[:, None, :], threshold)[:, 0]
    levels = np.arange(horizon)
    forecast_cdf = np.sum(
        weights[:, :, None]
        * (member_onset[:, :, None] <= levels[None, None, :]),
        axis=1,
    )
    truth_cdf = truth_onset[:, None] <= levels[None, :]
    onset = np.mean((forecast_cdf - truth_cdf) ** 2, axis=1)

    member_duration = below_candidate.sum(axis=2).astype(float)
    truth_duration = below_truth.sum(axis=1).astype(float)
    member_deficit = np.maximum(
        threshold[:, None, None] - candidate, 0
    ).sum(axis=2)
    truth_deficit = np.maximum(threshold[:, None] - truth, 0).sum(axis=1)
    member_minimum = candidate.min(axis=2)
    truth_minimum = truth.min(axis=1)
    return {
        "occurrence": (event_probability - observed_event) ** 2,
        "onset": onset,
        "duration": weighted_crps(member_duration, truth_duration, weights),
        "deficit": weighted_crps(member_deficit, truth_deficit, weights),
        "minimum": weighted_crps(member_minimum, truth_minimum, weights),
    }


def paired_block_result(
    gage: str,
    horizon: int,
    target: str,
    baseline: str,
    years: np.ndarray,
    joint_loss: np.ndarray,
    baseline_loss: np.ndarray,
) -> dict:
    unique_years = np.unique(years)
    joint_sum = np.array([joint_loss[years == year].sum() for year in unique_years])
    baseline_sum = np.array([baseline_loss[years == year].sum() for year in unique_years])
    counts = np.array([(years == year).sum() for year in unique_years], dtype=float)
    joint_year = joint_sum / counts
    baseline_year = baseline_sum / counts
    annual_difference = baseline_year - joint_year
    point_joint = float(joint_loss.mean())
    point_baseline = float(baseline_loss.mean())
    point_difference = point_baseline - point_joint
    point_gain = (
        point_difference / point_baseline if point_baseline > 0 else np.nan
    )

    local_seed = (
        SEED + zlib.crc32(f"{gage}|{horizon}|{target}|{baseline}".encode("utf-8"))
    ) % (2**32)
    rng = np.random.default_rng(local_seed)
    selections = rng.integers(0, len(unique_years), size=(BOOTSTRAPS, len(unique_years)))
    selected_counts = counts[selections].sum(axis=1)
    boot_joint = joint_sum[selections].sum(axis=1) / selected_counts
    boot_baseline = baseline_sum[selections].sum(axis=1) / selected_counts
    boot_difference = boot_baseline - boot_joint
    with np.errstate(divide="ignore", invalid="ignore"):
        boot_gain = boot_difference / boot_baseline
    finite_gain = boot_gain[np.isfinite(boot_gain)]
    if len(finite_gain):
        gain_lower, gain_upper = np.quantile(finite_gain, (0.025, 0.975))
    else:
        gain_lower, gain_upper = np.nan, np.nan
    difference_lower, difference_upper = np.quantile(
        boot_difference, (0.025, 0.975)
    )

    if len(unique_years) < 3:
        p_value = np.nan
    elif np.allclose(annual_difference, annual_difference[0]):
        p_value = 1.0 if np.isclose(annual_difference[0], 0.0) else 0.0
    else:
        p_value = float(ttest_1samp(annual_difference, 0.0).pvalue)
    return {
        "baseline": baseline,
        "lead_days": horizon,
        "target": target,
        "n_cases": int(len(years)),
        "n_water_years": int(len(unique_years)),
        "joint_score": point_joint,
        "baseline_score": point_baseline,
        "score_difference": point_difference,
        "gain_fraction": point_gain,
        "bootstrap_gain_lower95": float(gain_lower),
        "bootstrap_gain_upper95": float(gain_upper),
        "bootstrap_difference_lower95": float(difference_lower),
        "bootstrap_difference_upper95": float(difference_upper),
        "annual_fraction_positive": float(np.mean(annual_difference > 0)),
        "annual_mean_difference": float(annual_difference.mean()),
        "paired_annual_p_value": p_value,
    }


def process_basin(row: dict, parts_dir: str) -> dict:
    gage = str(row["GAGE_ID"]).zfill(8)
    target_file = Path(parts_dir) / f"{gage}.npz"
    if target_file.exists():
        return {"GAGE_ID": gage, "status": "resumed"}
    try:
        prepared = prepare_with_years(row)
        if prepared is None:
            return {"GAGE_ID": gage, "status": "ineligible"}
        arrays, seasonal_paths, years, metadata = prepared
        uniform_weights = np.full(
            (len(arrays.truth), MEMBERS), 1.0 / MEMBERS, dtype=np.float32
        )
        models = {
            "joint": (
                arrays.candidates,
                distance_weights(arrays.distance, 40, 0.25),
            ),
            "uniform_state_analog": (arrays.candidates, uniform_weights),
            "seasonal_climatology": (seasonal_paths, uniform_weights),
        }
        rows: list[dict] = []
        for horizon in HORIZONS:
            losses = {
                model: case_losses(
                    paths, weights, arrays.truth, arrays.threshold, horizon
                )
                for model, (paths, weights) in models.items()
            }
            for baseline in BASELINES:
                for target in TARGETS:
                    rows.append({
                        **metadata,
                        **paired_block_result(
                            gage, horizon, target, baseline, years,
                            losses["joint"][target], losses[baseline][target],
                        ),
                    })
        np.savez_compressed(target_file, rows=np.array(rows, dtype=object))
        return {"GAGE_ID": gage, "status": "eligible", "n_cases": len(years)}
    except Exception as exc:
        return {
            "GAGE_ID": gage, "status": "failed",
            "error_type": type(exc).__name__, "error": str(exc),
        }


def load_parts() -> pd.DataFrame:
    rows: list[dict] = []
    for path in sorted(PARTS.glob("*.npz")):
        with np.load(path, allow_pickle=True) as archive:
            rows.extend(archive["rows"].tolist())
    return pd.DataFrame(rows)


def bh_adjust(values: pd.Series) -> pd.Series:
    result = pd.Series(np.nan, index=values.index, dtype=float)
    valid = values.dropna().sort_values()
    if valid.empty:
        return result
    m = len(valid)
    ranks = np.arange(1, m + 1)
    adjusted = np.minimum.accumulate(
        (valid.to_numpy(float) * m / ranks)[::-1]
    )[::-1]
    result.loc[valid.index] = np.minimum(adjusted, 1.0)
    return result


def apply_multiplicity(frame: pd.DataFrame) -> pd.DataFrame:
    output = frame.copy()
    output["fdr_q_value"] = np.nan
    for _, indices in output.groupby(
        ["baseline", "lead_days", "target"]
    ).groups.items():
        output.loc[indices, "fdr_q_value"] = bh_adjust(
            output.loc[indices, "paired_annual_p_value"]
        )
    output["directional_improvement"] = output["gain_fraction"] > 0
    output["bootstrap_supported_improvement"] = (
        output["bootstrap_gain_lower95"] > 0
    )
    output["bootstrap_supported_degradation"] = (
        output["bootstrap_gain_upper95"] < 0
    )
    output["fdr_supported_improvement"] = (
        output["directional_improvement"]
        & output["bootstrap_supported_improvement"]
        & output["fdr_q_value"].le(0.05)
    )
    output["fdr_supported_degradation"] = (
        output["gain_fraction"].lt(0)
        & output["bootstrap_supported_degradation"]
        & output["fdr_q_value"].le(0.05)
    )
    return output


def aggregate(frame: pd.DataFrame) -> pd.DataFrame:
    frames = []
    for cohort, selected in (
        ("all_tier1_tier2", frame),
        ("reference_tier1_tier2", frame[frame["is_reference"].map(parse_bool)]),
    ):
        part = selected.groupby(
            ["baseline", "lead_days", "target"], as_index=False
        ).agg(
            n_gages=("GAGE_ID", "nunique"),
            fraction_directional_improvement=("directional_improvement", "mean"),
            fraction_bootstrap_supported_improvement=("bootstrap_supported_improvement", "mean"),
            fraction_fdr_supported_improvement=("fdr_supported_improvement", "mean"),
            fraction_fdr_supported_degradation=("fdr_supported_degradation", "mean"),
            median_gain_fraction=("gain_fraction", "median"),
            lower_quartile_gain_fraction=("gain_fraction", lambda x: x.quantile(0.25)),
            upper_quartile_gain_fraction=("gain_fraction", lambda x: x.quantile(0.75)),
            median_water_years=("n_water_years", "median"),
        )
        part["cohort"] = cohort
        frames.append(part)
    return pd.concat(frames, ignore_index=True)[[
        "cohort", "baseline", "lead_days", "target", "n_gages",
        "fraction_directional_improvement",
        "fraction_bootstrap_supported_improvement",
        "fraction_fdr_supported_improvement",
        "fraction_fdr_supported_degradation", "median_gain_fraction",
        "lower_quartile_gain_fraction", "upper_quartile_gain_fraction",
        "median_water_years",
    ]]


def summarize_named_gages(frame: pd.DataFrame, stations: pd.DataFrame) -> pd.DataFrame:
    local = frame.merge(stations, on="GAGE_ID", how="inner", validate="many_to_one")
    return local.groupby(
        ["GAGE_ID", "station", "region", "baseline"], as_index=False
    ).agg(
        n_cells=("target", "size"),
        n_directional_improvement=("directional_improvement", "sum"),
        n_bootstrap_supported_improvement=("bootstrap_supported_improvement", "sum"),
        n_fdr_supported_improvement=("fdr_supported_improvement", "sum"),
        n_fdr_supported_degradation=("fdr_supported_degradation", "sum"),
        median_gain_fraction=("gain_fraction", "median"),
        minimum_gain_fraction=("gain_fraction", "min"),
        maximum_gain_fraction=("gain_fraction", "max"),
    )
