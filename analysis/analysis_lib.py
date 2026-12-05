"""Shared, deterministic analysis functions for the frozen confirmation."""

from __future__ import annotations

import os
from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import StandardScaler


from analysis.lib.daily import load_daily
from analysis.lib.forecast_cases import (
    HORIZON, HYDROGRAPH_FEATURES, MEMBERS, SEASON_FEATURES, extension_cases,
)
from analysis.paths import DAILY


WINDOWS = (60, 90, 120)
METRICS = (
    "event_brier", "onset_rps", "duration_crps", "deficit_crps", "minimum_crps",
)
TARGET_TO_METRIC = {
    "occurrence": "event_brier",
    "onset": "onset_rps",
    "duration": "duration_crps",
    "deficit": "deficit_crps",
    "minimum": "minimum_crps",
}
PATH_COLUMNS = [f"q_h{day}" for day in range(1, HORIZON + 1)]


@dataclass
class ScoreArrays:
    q0: np.ndarray
    threshold: np.ndarray
    truth: np.ndarray
    candidates: np.ndarray
    distance: np.ndarray
    gage: np.ndarray
    group: np.ndarray


def benchmark_config() -> dict:
    return {"precipitation_threshold_mm_day": 0.1, "antecedent_days": 3, "evaluation_end": "2025-12-31"}


def concatenate(parts: list[ScoreArrays]) -> ScoreArrays:
    return ScoreArrays(**{
        name: np.concatenate([getattr(part, name) for part in parts], axis=0)
        for name in ScoreArrays.__dataclass_fields__
    })


STATE_WEIGHTS_VARIABLE = "LOWFLOW_STATE_WEIGHTS"


def state_weights_from_environment() -> dict[str, float] | None:
    """State-variable weights set for a whole run through the environment,
    for example LOWFLOW_STATE_WEIGHTS="doy_sin=2,doy_cos=2,log_q=1.5".
    When the variable is not set this returns None (submitted matching)."""
    text = os.environ.get(STATE_WEIGHTS_VARIABLE, "").strip()
    if not text:
        return None
    return {
        name.strip(): float(value)
        for name, value in (item.split("=") for item in text.split(","))
    }


def analog_candidates(
    archive: pd.DataFrame,
    target: pd.DataFrame,
    features: list[str],
    scale_by_initial_q: bool,
    feature_weights: dict[str, float] | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Return ordered nearest-neighbor paths and standardized distances.

    ``feature_weights`` maps a state variable to a multiplier applied to its
    standardized value before the nearest-neighbor search, so that variable
    counts more (or less) in the distance. ``None`` gives every variable the
    same weight and reproduces the submitted matching exactly, unless weights
    were set for the whole run with the LOWFLOW_STATE_WEIGHTS variable. An
    empty dictionary always means no weights.
    """
    if feature_weights is None and list(features) == list(HYDROGRAPH_FEATURES):
        feature_weights = state_weights_from_environment()
    imputer = SimpleImputer(strategy="median")
    scaler = StandardScaler()
    x_archive = scaler.fit_transform(imputer.fit_transform(archive[features]))
    x_target = scaler.transform(imputer.transform(target[features]))
    if feature_weights:
        multiplier = np.array(
            [float(feature_weights.get(name, 1.0)) for name in features]
        )
        x_archive = x_archive * multiplier
        x_target = x_target * multiplier
    neighbors = min(MEMBERS, len(archive))
    search = NearestNeighbors(n_neighbors=neighbors)
    search.fit(x_archive)
    distance, indices = search.kneighbors(x_target, return_distance=True)
    paths = archive[PATH_COLUMNS].to_numpy(np.float32)
    if scale_by_initial_q:
        paths = paths / archive["q"].to_numpy(np.float32)[:, None]
        selected = target["q"].to_numpy(np.float32)[:, None, None] * paths[indices]
    else:
        selected = paths[indices]
    if neighbors < MEMBERS:
        repeats = int(np.ceil(MEMBERS / neighbors))
        selected = np.tile(selected, (1, repeats, 1))[:, :MEMBERS]
        distance = np.tile(distance, (1, repeats))[:, :MEMBERS]
    return np.maximum(selected, 0).astype(np.float32), distance.astype(np.float32)


def distance_weights(distance: np.ndarray, k: int, temperature: float) -> np.ndarray:
    scale = np.median(distance, axis=1, keepdims=True)
    logits = -distance / np.maximum(scale * float(temperature), 1e-6)
    if int(k) < distance.shape[1]:
        logits[:, int(k):] = -np.inf
    logits -= np.max(logits, axis=1, keepdims=True)
    weights = np.exp(logits)
    return (weights / weights.sum(axis=1, keepdims=True)).astype(np.float32)


def event_time(paths: np.ndarray, threshold: np.ndarray) -> np.ndarray:
    below = paths <= threshold.reshape((-1,) + (1,) * (paths.ndim - 1))
    first = below.argmax(axis=-1)
    return np.where(below.any(axis=-1), first, HORIZON).astype(np.int64)


def weighted_crps(
    values: np.ndarray, truth: np.ndarray, weights: np.ndarray,
) -> np.ndarray:
    first = np.sum(weights * np.abs(values - truth[:, None]), axis=1)
    order = np.argsort(values, axis=1)
    x = np.take_along_axis(values, order, axis=1)
    w = np.take_along_axis(weights, order, axis=1)
    cumulative_w = np.cumsum(w, axis=1) - w
    cumulative_wx = np.cumsum(w * x, axis=1) - w * x
    half_pairwise = np.sum(w * (x * cumulative_w - cumulative_wx), axis=1)
    return first - half_pairwise


def score_weights_windows(
    name: str, weights: np.ndarray, arrays: ScoreArrays,
    windows: tuple[int, ...],
) -> pd.DataFrame:
    """Score one set of coherent-trajectory weights, with one row/basin/horizon."""
    rows: list[dict] = []
    member_onset = event_time(arrays.candidates, arrays.threshold)
    truth_onset = event_time(arrays.truth[:, None, :], arrays.threshold)[:, 0]
    for gage in np.unique(arrays.gage):
        selected = arrays.gage == gage
        group = str(arrays.group[selected][0])
        local_weights = weights[selected]
        for window in windows:
            candidate = arrays.candidates[selected, :, :window]
            truth = arrays.truth[selected, :window]
            threshold = arrays.threshold[selected]
            below_candidate = candidate <= threshold[:, None, None]
            below_truth = truth <= threshold[:, None]
            event_probability = np.sum(
                local_weights * below_candidate.any(axis=2), axis=1
            )
            observed_event = below_truth.any(axis=1)
            levels = np.arange(window)
            forecast_cdf = np.sum(
                local_weights[:, :, None]
                * (member_onset[selected, :, None] <= levels[None, None, :]),
                axis=1,
            )
            truth_cdf = truth_onset[selected, None] <= levels[None, :]
            onset_score = np.mean((forecast_cdf - truth_cdf) ** 2, axis=1)
            member_duration = below_candidate.sum(axis=2).astype(float)
            truth_duration = below_truth.sum(axis=1).astype(float)
            member_deficit = np.sum(
                np.maximum(threshold[:, None, None] - candidate, 0), axis=2
            )
            truth_deficit = np.sum(
                np.maximum(threshold[:, None] - truth, 0), axis=1
            )
            member_minimum = candidate.min(axis=2)
            truth_minimum = truth.min(axis=1)
            rows.append({
                "GAGE_ID": str(gage),
                "spatial_group": group,
                "model": name,
                "lead_days": int(window),
                "n": int(selected.sum()),
                "event_brier": float(np.mean((event_probability - observed_event) ** 2)),
                "onset_rps": float(np.mean(onset_score)),
                "duration_crps": float(np.mean(weighted_crps(
                    member_duration, truth_duration, local_weights
                ))),
                "deficit_crps": float(np.mean(weighted_crps(
                    member_deficit, truth_deficit, local_weights
                ))),
                "minimum_crps": float(np.mean(weighted_crps(
                    member_minimum, truth_minimum, local_weights
                ))),
                "mean_effective_members": float(np.mean(
                    1.0 / np.sum(local_weights ** 2, axis=1)
                )),
            })
    return pd.DataFrame(rows)


def score_weights(name: str, weights: np.ndarray, arrays: ScoreArrays) -> pd.DataFrame:
    return score_weights_windows(name, weights, arrays, WINDOWS)


def build_validation_arrays(
    development: pd.DataFrame, feature_weights: dict[str, float] | None = None,
) -> tuple[ScoreArrays, pd.DataFrame]:
    """Create 2014-2015 validation arrays from the pre-existing development panel."""
    config = benchmark_config()
    fit_end = pd.Timestamp("2009-12-31")
    validation_start = pd.Timestamp("2014-01-01")
    calibration_end = pd.Timestamp("2015-12-31")
    parts: list[ScoreArrays] = []
    manifest: list[dict] = []
    for _, row in development.reset_index(drop=True).iterrows():
        gage = str(row["GAGE_ID"]).zfill(8)
        source = DAILY / f"{gage}.csv.gz"
        if not source.exists():
            continue
        frame = load_daily(source)
        positive = frame.loc[
            frame["date"].le(fit_end) & frame["q_mm_day"].gt(0), "q_mm_day"
        ]
        if positive.empty:
            continue
        scale = float(positive.median())
        cases = extension_cases(frame, scale, config)
        archive = cases[cases["future_date"].le(fit_end)].copy()
        validation = cases[
            cases["date"].ge(validation_start)
            & cases["future_date"].le(calibration_end)
        ].copy()
        threshold = float(
            (frame.loc[frame["date"].le(fit_end), "q_mm_day"] / scale)
            .dropna().quantile(0.10)
        )
        validation = validation[validation["q"].gt(threshold)].reset_index(drop=True)
        if len(archive) < MEMBERS or len(validation) < 10 or not np.isfinite(threshold):
            continue
        candidates, distance = analog_candidates(
            archive, validation, HYDROGRAPH_FEATURES, True, feature_weights
        )
        parts.append(ScoreArrays(
            q0=validation["q"].to_numpy(np.float32),
            threshold=np.full(len(validation), threshold, dtype=np.float32),
            truth=validation[PATH_COLUMNS].to_numpy(np.float32),
            candidates=candidates,
            distance=distance,
            gage=np.full(len(validation), gage, dtype=object),
            group=np.full(
                len(validation), str(row.get("spatial_group", row.get("AGGECOREGION", "Unknown"))),
                dtype=object,
            ),
        ))
        manifest.append({
            "GAGE_ID": gage,
            "spatial_group": str(row.get("spatial_group", row.get("AGGECOREGION", "Unknown"))),
            "archive_cases": int(len(archive)),
            "validation_cases": int(len(validation)),
        })
        print(f"validation eligible {len(parts)}/{len(development)}", flush=True)
    if not parts:
        raise RuntimeError("No eligible development validation basins")
    return concatenate(parts), pd.DataFrame(manifest)


def prepare_confirmation_basin(
    row: dict, feature_weights: dict[str, float] | None = None,
) -> tuple[ScoreArrays, np.ndarray, dict] | None:
    """Prepare one locked 2016-2025 basin without scoring or model selection."""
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
    state, distance = analog_candidates(
        archive, test, HYDROGRAPH_FEATURES, True, feature_weights
    )
    seasonal, _ = analog_candidates(
        archive, test, SEASON_FEATURES, False
    )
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
        "archive_cases": int(len(archive)),
        "test_cases": int(len(test)),
        "q10": threshold,
    }
    return arrays, seasonal, metadata
