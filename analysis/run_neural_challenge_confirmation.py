#!/usr/bin/env python3
"""Apply frozen aligned LSTM and MC-LSTM checkpoints to the confirmation cohort."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import torch

from analysis.analysis_lib import (
    HYDROGRAPH_FEATURES, MEMBERS, PATH_COLUMNS, ScoreArrays,
    analog_candidates, benchmark_config, extension_cases, load_daily,
    score_weights_windows,
)
from analysis.neural_challenge_common import (
    HORIZONS, LOOKBACK, ResidualTrajectoryReweighter, SEEDS, STATIC_COLUMNS,
    challenge_candidate_features, make_base_weights,
)
from analysis.neural_inputs import input_matrix


from analysis.paths import NEURAL_RESULTS


KINDS = ("standard_lstm", "mc_lstm")
CHECKPOINTS = NEURAL_RESULTS / "checkpoints"
PREPROCESSING = NEURAL_RESULTS / "historical_preprocessing.npz"
_MODELS: dict = {}
_PREPROCESSING: dict[str, np.ndarray] = {}


def parse_bool(value) -> bool:
    if isinstance(value, bool):
        return value
    return str(value).strip().lower() in {"true", "1", "yes"}


def initialize_worker() -> None:
    global _PREPROCESSING, _MODELS
    torch.set_num_threads(1)
    archive = np.load(PREPROCESSING)
    _PREPROCESSING = {name: archive[name] for name in archive.files}
    _MODELS = {}
    for kind in KINDS:
        for seed in SEEDS:
            checkpoint = torch.load(
                CHECKPOINTS / f"{kind}_seed{seed}.pt",
                map_location="cpu", weights_only=False,
            )
            model = ResidualTrajectoryReweighter(kind)
            model.load_state_dict(checkpoint["model_state"])
            model.eval()
            _MODELS[(kind, seed)] = model


def transform_static(row: dict) -> np.ndarray:
    raw = np.array([
        pd.to_numeric(pd.Series([row.get(name)]), errors="coerce").iloc[0]
        for name in STATIC_COLUMNS
    ], dtype=float)
    raw = np.where(np.isfinite(raw), raw, _PREPROCESSING["static_median"])
    return (
        (raw - _PREPROCESSING["static_mean"]) / _PREPROCESSING["static_scale"]
    ).astype(np.float32)


def prepare_basin(row: dict):
    config = benchmark_config()
    fit_end = pd.Timestamp("2009-12-31")
    calibration_end = pd.Timestamp("2015-12-31")
    evaluation_start = pd.Timestamp("2016-01-01")
    evaluation_end = pd.Timestamp(config["evaluation_end"])
    gage = str(row["GAGE_ID"]).zfill(8)
    frame = load_daily(row["file"])
    positive = frame.loc[
        frame["date"].le(fit_end) & frame["q_mm_day"].gt(0), "q_mm_day"
    ]
    if positive.empty:
        return None
    flow_scale = float(positive.median())
    cases = extension_cases(frame, flow_scale, config)
    archive = cases[cases["future_date"].le(calibration_end)].copy()
    test = cases[
        cases["date"].ge(evaluation_start)
        & cases["future_date"].le(evaluation_end)
    ].copy()
    threshold = float(
        (frame.loc[frame["date"].le(calibration_end), "q_mm_day"] / flow_scale)
        .dropna().quantile(0.10)
    )
    test = test[test["q"].gt(threshold)].copy().reset_index(drop=True)
    by_date = pd.Series(np.arange(len(frame)), index=frame["date"]).to_dict()
    raw_index = np.array([by_date[value] for value in test["date"]], dtype=int)
    keep = raw_index >= LOOKBACK - 1
    test = test.loc[keep].reset_index(drop=True)
    raw_index = raw_index[keep]
    if (
        len(archive) < MEMBERS or len(test) < 50
        or not np.isfinite(threshold) or threshold <= 0
    ):
        return None
    paths, distance = analog_candidates(archive, test, HYDROGRAPH_FEATURES, True)
    q0 = test["q"].to_numpy(np.float32)
    thresholds = np.full(len(test), threshold, dtype=np.float32)
    arrays = ScoreArrays(
        q0=q0,
        threshold=thresholds,
        truth=test[PATH_COLUMNS].to_numpy(np.float32),
        candidates=paths,
        distance=distance,
        gage=np.full(len(test), gage, dtype=object),
        group=np.full(len(test), str(row["spatial_group"]), dtype=object),
    )
    daily_inputs = input_matrix(frame, flow_scale)
    x = np.stack([
        daily_inputs[index - LOOKBACK + 1:index + 1] for index in raw_index
    ]).astype(np.float32)
    static = np.repeat(transform_static(row)[None, :], len(test), axis=0)
    features = challenge_candidate_features(paths, distance, q0, thresholds)
    features = (
        (features - _PREPROCESSING["candidate_mean"][None, None, :])
        / _PREPROCESSING["candidate_scale"][None, None, :]
    ).astype(np.float32)
    base_weights = make_base_weights(distance)
    metadata = {
        "GAGE_ID": gage,
        "spatial_group": str(row["spatial_group"]),
        "quality_tier": str(row["quality_tier"]),
        "is_reference": bool(row["is_reference"]),
        "archive_cases": int(len(archive)),
        "test_cases": int(len(test)),
        "q10": threshold,
    }
    return arrays, x, static, features, base_weights, metadata


def predict(
    model: ResidualTrajectoryReweighter,
    x: np.ndarray,
    static: np.ndarray,
    features: np.ndarray,
    base_weights: np.ndarray,
) -> tuple[np.ndarray, float]:
    parts = []
    maximum_mass_error = 0.0
    with torch.no_grad():
        for start in range(0, len(x), 256):
            end = start + 256
            weights, error = model(
                torch.from_numpy(x[start:end]),
                torch.from_numpy(static[start:end]),
                torch.from_numpy(features[start:end]),
                torch.from_numpy(base_weights[start:end]),
            )
            parts.append(weights.numpy().astype(np.float32))
            maximum_mass_error = max(maximum_mass_error, float(error))
    return np.concatenate(parts), maximum_mass_error


def score_one(row: dict, output_directory: str) -> dict:
    gage = str(row["GAGE_ID"]).zfill(8)
    target = Path(output_directory) / f"{gage}.csv.gz"
    if target.exists():
        saved = pd.read_csv(target, dtype={"GAGE_ID": str})
        first = saved.iloc[0]
        return {
            "GAGE_ID": gage, "status": "resumed",
            "spatial_group": first["spatial_group"],
            "quality_tier": first["quality_tier"],
            "is_reference": parse_bool(first["is_reference"]),
            "archive_cases": int(first["archive_cases"]),
            "test_cases": int(first["test_cases"]),
            "q10": float(first["q10"]),
            "maximum_mass_error": float(first["maximum_mass_error"]),
        }
    try:
        prepared = prepare_basin(row)
        if prepared is None:
            return {"GAGE_ID": gage, "status": "ineligible"}
        arrays, x, static, features, base_weights, metadata = prepared
        frames = [score_weights_windows("joint", base_weights, arrays, HORIZONS)]
        maximum_mass_error = 0.0
        for kind in KINDS:
            weights_by_seed = []
            for seed in SEEDS:
                weights, mass_error = predict(
                    _MODELS[(kind, seed)], x, static, features, base_weights
                )
                maximum_mass_error = max(maximum_mass_error, mass_error)
                weights_by_seed.append(weights)
                frames.append(score_weights_windows(
                    f"{kind}_seed{seed}", weights, arrays, HORIZONS
                ))
            ensemble = np.mean(weights_by_seed, axis=0).astype(np.float32)
            ensemble /= ensemble.sum(axis=1, keepdims=True)
            frames.append(score_weights_windows(
                f"{kind}_ensemble", ensemble, arrays, HORIZONS
            ))
        output = pd.concat(frames, ignore_index=True)
        for key, value in metadata.items():
            if key not in {"GAGE_ID", "spatial_group"}:
                output[key] = value
        output["maximum_mass_error"] = maximum_mass_error
        output.to_csv(target, index=False, compression="gzip")
        return {**metadata, "status": "eligible", "maximum_mass_error": maximum_mass_error}
    except Exception as exc:
        return {
            "GAGE_ID": gage, "status": "failed",
            "error_type": type(exc).__name__, "error": str(exc),
        }
